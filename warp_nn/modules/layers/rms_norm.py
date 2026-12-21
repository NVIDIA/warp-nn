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

import numpy as np
import warp as wp

from warp_nn.modules._impl.normalization_module import TrailingNormalization


class RMSNorm(TrailingNormalization):
    def __init__(
        self,
        normalized_shape: int | tuple[int, ...],
        *,
        eps: float | None = None,
        elementwise_affine: bool = True,
        initialize_parameters: bool = True,
        requires_grad: bool = True,
    ):
        r"""Apply Root Mean Square (RMS) Normalization over the trailing dimensions of the input.

        .. math::

            \text{RMSNorm}(x) = \frac{x}{\sqrt{\text{E}[x^2] + \epsilon}} \, \gamma

        The mean square is computed over the last ``len(normalized_shape)`` dimensions.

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
              - ``normalized_shape``
              - Weights. Only if ``elementwise_affine`` is true

        The weights are initialized to ones.

        |hr|

        :param normalized_shape: The shape of the trailing dimensions to normalize over.
        :param eps: The value added to the mean square for numerical stability.
            If None, the machine epsilon of the 32-bit floating-point type is used.
        :param elementwise_affine: Whether to include learnable per-element weights.
        :param initialize_parameters: Whether to initialize the parameters with their default/initial values.
            If false, the parameters are left as uninitialized memory, and reading them (e.g. during a forward pass)
            before loading their values (e.g. from a state dictionary) is undefined behavior.
        :param requires_grad: Whether the parameters and the cached output arrays of the module require gradients.
        """
        super().__init__(
            normalized_shape,
            eps=float(np.finfo(np.float32).eps) if eps is None else eps,
            centered=False,
            weight=elementwise_affine,
            bias=False,
            initialize_parameters=initialize_parameters,
            requires_grad=requires_grad,
        )

    def __call__(self, input: wp.array) -> wp.array:
        """Forward pass of the module.

        :param input: The input array, with shape ``(*, *normalized_shape)``.

        :return: The output array, with same shape as the input array.

        :raises ValueError: If the trailing dimensions of the input array do not match the normalized shape.
        """
        # the variance of the non-centered input is its mean square
        return self._forward(input)
