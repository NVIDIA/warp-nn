# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import warp as wp

from warp_nn.modules._impl.normalization_module import ChannelNormalization, Launchers
from warp_nn.modules.buffer import Buffer
from warp_nn.utils import KernelLauncher


@wp.kernel(grid_stride=False, enable_backward=False)
def _update_running_stats_kernel(
    mean: wp.array1d[float],
    var: wp.array1d[float],
    momentum: float,
    count: int,
    running_mean: wp.array1d[float],
    running_var: wp.array1d[float],
):
    # exponential moving average of the mean and the (unbiased) variance
    c = wp.tid()
    unbiased_var = var[c] * float(count) / float(count - 1)
    running_mean[c] = (1.0 - momentum) * running_mean[c] + momentum * mean[c]
    running_var[c] = (1.0 - momentum) * running_var[c] + momentum * unbiased_var


class BatchNorm(ChannelNormalization):
    def __init__(
        self,
        num_features: int,
        *,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        initialize_parameters: bool = True,
        requires_grad: bool = True,
    ):
        r"""Apply Batch Normalization over the channels of the input.

        .. math::

            \text{BatchNorm}(x) = \frac{x - \text{E}[x]}{\sqrt{\text{Var}[x] + \epsilon}} \, \gamma + \beta

        The mean and the (biased) variance are computed separately for each channel
        over the batch (and all the remaining dimensions).

        In training mode (see :py:meth:`~warp_nn.modules.module.Module.train`), the statistics are computed
        from the input data and, if ``track_running_stats`` is true, their running estimates are updated
        (using the unbiased variance) as follows:

        .. math::

            \hat{x}_{\text{running}} = (1 - \text{momentum}) \, \hat{x}_{\text{running}} + \text{momentum} \, x_t

        In evaluation mode, the running estimates are used for normalization if ``track_running_stats`` is true.
        Otherwise, the statistics are computed from the input data.

        |hr|

        Learnable parameters:

        .. list-table::
            :header-rows: 1

            * -
              - Name
              - Shape
              - Description
            * - :math:`\gamma`
              - ``weight``
              - ``(num_features,)``
              - Per-channel weights. Only if ``affine`` is true
            * - :math:`\beta`
              - ``bias``
              - ``(num_features,)``
              - Per-channel bias. Only if ``affine`` is true

        The weights are initialized to ones and the bias to zeros.

        Buffers (only if ``track_running_stats`` is true):

        .. list-table::
            :header-rows: 1

            * - Name
              - Shape
              - Description
            * - ``running_mean``
              - ``(num_features,)``
              - Running mean, initialized to zeros
            * - ``running_var``
              - ``(num_features,)``
              - Running (unbiased) variance, initialized to ones

        |hr|

        :param num_features: The number of channels expected in the input.
        :param eps: The value added to the variance for numerical stability.
        :param momentum: The weight of the current statistics in the running estimates update.
        :param affine: Whether to include learnable per-channel affine parameters.
        :param track_running_stats: Whether to track running estimates of the mean and variance.
        :param initialize_parameters: Whether to initialize the parameters with their default/initial values.
            If false, the parameters are left as uninitialized memory, and reading them (e.g. during a forward pass)
            before loading their values (e.g. from a state dictionary) is undefined behavior.
            The buffers are always initialized.
        :param requires_grad: Whether the parameters and the cached output arrays of the module require gradients.
        """
        super().__init__(
            num_features,
            num_groups=None,
            eps=eps,
            affine=affine,
            initialize_parameters=initialize_parameters,
            requires_grad=requires_grad,
        )
        self.num_features = num_features
        self.momentum = momentum
        self.track_running_stats = track_running_stats
        # create/register buffers
        self.running_mean = None
        self.running_var = None
        if track_running_stats:
            self.running_mean = self.register_buffer(
                "running_mean", Buffer(wp.zeros(num_features, dtype=wp.float32, device=self.device))
            )
            self.running_var = self.register_buffer(
                "running_var", Buffer(wp.ones(num_features, dtype=wp.float32, device=self.device))
            )

    def _statistics(self, input: wp.array, launchers: Launchers) -> tuple[wp.array, wp.array]:
        # the running estimates (in evaluation mode, if tracked)
        if not self.training and self.track_running_stats:
            return self.running_mean.data, self.running_var.data
        # the batch statistics (and the update of their running estimates, in training mode)
        count = launchers.layout.count  # number of values per channel
        if self.training and count <= 1:
            raise ValueError(
                f"Expected more than 1 value per channel when training, got input shape {tuple(input.shape)}"
            )
        mean, var = super()._statistics(input, launchers)
        if self.training and self.track_running_stats:
            launcher = self._launch_cache.get(
                "running_stats",
                lambda: KernelLauncher(_update_running_stats_kernel, dim=self.num_features, device=self.device),
            )
            launcher(
                inputs=(mean, var, float(self.momentum), count),
                outputs=(self.running_mean.data, self.running_var.data),
                record_tape=False,
            )
        return mean, var

    def __call__(self, input: wp.array) -> wp.array:
        """Forward pass of the module.

        :param input: The input array, with shape ``(batch_size, num_features, *)``.

        :return: The output array, with same shape as the input array.

        :raises ValueError: If the input array's shape is not supported,
            or if there is only one value per channel in training mode.
        """
        return self._forward(input)
