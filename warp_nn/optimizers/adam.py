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

from typing import Any

import warp as wp

from warp_nn.optimizers.optimizer import Optimizer, _clip_by_norm_factor
from warp_nn.utils import KernelConfig, ScopedCapture, resolve_dim


def _create_kernels(
    config: KernelConfig,
    *,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    decoupled_weight_decay: bool,
    max_norm: float | None,
):
    clip = max_norm is not None
    coupled = weight_decay != 0.0 and not decoupled_weight_decay
    decoupled = weight_decay != 0.0 and decoupled_weight_decay

    @wp.func
    def ratio(m1: wp.float32, scaled_sqrt_m2: wp.float32) -> wp.float32:
        return m1 / (scaled_sqrt_m2 + wp.static(eps))

    @wp.kernel(grid_stride=False, enable_backward=False)
    def prepare(
        lr: wp.array1d[wp.float32],
        sum_squares: wp.array1d[wp.float32],
        one_minus_beta1: wp.float64,
        one_minus_beta2: wp.float64,
        bias_corrections: wp.array1d[wp.float64],
        scalars: wp.array1d[wp.float32],
    ):
        # scalars shared by all the parameters, computed once per step.
        # The bias corrections (1 - beta^t) are updated in double precision as c_t = c_{t-1} + (1 - beta) * (1 - c_{t-1}):
        # unlike computing beta^t, it only uses (1 - beta), given in double precision, so that it is accurate for betas
        # close to 1 too (in single precision, the update would stall far from 1 for them), without double-precision
        # powers or square roots (slow on most GPUs)
        bias_corrections[0] = bias_corrections[0] + one_minus_beta1 * (wp.float64(1.0) - bias_corrections[0])
        bias_corrections[1] = bias_corrections[1] + one_minus_beta2 * (wp.float64(1.0) - bias_corrections[1])
        if wp.static(clip):
            scalars[0] = _clip_by_norm_factor(sum_squares, wp.static(max_norm))  # clipping factor
        scalars[1] = lr[0] / wp.float32(bias_corrections[0])  # step size
        scalars[2] = 1.0 / wp.sqrt(wp.float32(bias_corrections[1]))
        if wp.static(decoupled):
            scalars[3] = 1.0 - lr[0] * wp.static(weight_decay)  # decoupled weight decay factor

    @wp.kernel(grid_stride=False, enable_backward=False)
    def optimizer_step(
        parameters: wp.array1d[Any],
        gradients: wp.array1d[Any],
        m1: wp.array1d[Any],
        m2: wp.array1d[Any],
        scalars: wp.array1d[wp.float32],
    ):
        i = wp.tid()
        shape = (wp.static(config.tile_1d[0]),)
        offset = (i * wp.static(config.tile_1d[0]),)
        tiled_parameters = wp.tile_load(parameters, shape=shape, offset=offset)
        tiled_gradients = wp.tile_load(gradients, shape=shape, offset=offset)
        tiled_m1 = wp.tile_load(m1, shape=shape, offset=offset)
        tiled_m2 = wp.tile_load(m2, shape=shape, offset=offset)

        if wp.static(clip):
            # clip the gradients in-place (as done by `clip_by_total_norm`)
            tiled_gradients = tiled_gradients * scalars[0]
            wp.tile_store(gradients, tiled_gradients, offset=offset)
        if wp.static(decoupled):
            tiled_parameters = tiled_parameters * scalars[3]
        if wp.static(coupled):
            wp.tile_axpy(wp.static(weight_decay), tiled_parameters, tiled_gradients)

        tiled_m1 = wp.static(betas[0]) * tiled_m1 + wp.static(1.0 - betas[0]) * tiled_gradients
        tiled_m2 = wp.static(betas[1]) * tiled_m2 + wp.static(1.0 - betas[1]) * wp.tile_map(
            wp.mul, tiled_gradients, tiled_gradients
        )
        wp.tile_store(m1, tiled_m1, offset=offset)
        wp.tile_store(m2, tiled_m2, offset=offset)

        # lr * m1_hat / (sqrt(m2_hat) + eps) == (lr / bias_correction1) * m1 / (sqrt(m2) / sqrt(bias_correction2) + eps)
        scaled_sqrt_m2 = wp.tile_map(wp.sqrt, tiled_m2) * scalars[2]
        wp.tile_axpy(-scalars[1], wp.tile_map(wp.static(ratio), tiled_m1, scaled_sqrt_m2), tiled_parameters)
        wp.tile_store(parameters, tiled_parameters, offset=offset)

    return prepare, optimizer_step


class Adam(Optimizer):
    def __init__(
        self,
        parameters: list[wp.array],
        *,
        lr: float = 1e-3,
        device: str | wp.Device | None = None,
        max_norm: float | None = None,
        disable_graph: bool = False,
        # optimizer-specific parameters
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-08,
        weight_decay: float = 0.0,
        decoupled_weight_decay: bool = False,
    ) -> None:
        """Adam optimizer.

        Adapted from the Warp's :py:class:`~warp.optim.Adam` implementation
        to support CUDA graphs, gradient clipping and state dict.

        :param parameters: Model parameters.
        :param lr: Learning rate.
        :param device: Device to use for the optimizer.
        :param max_norm: Maximum total norm of the gradients, to clip them before each optimization step.
        :param disable_graph: Whether to disable graph capture.
        :param betas: Coefficients for the running averages of the gradient and its square.
        :param eps: Term added to the denominator to improve numerical stability.
        :param weight_decay: Weight decay factor.
        :param decoupled_weight_decay: Whether to decay the parameters directly (AdamW),
            instead of adding the weight decay term (L2 penalty) to the gradients.
        """
        super().__init__(parameters, lr=lr, device=device, max_norm=max_norm, disable_graph=disable_graph)

        # specialized (as Python floats) into the kernels, where integers would not type-check
        self._betas = (float(betas[0]), float(betas[1]))
        self._eps = float(eps)
        self._weight_decay = float(weight_decay)
        self._decoupled_weight_decay = decoupled_weight_decay
        self._m1 = [wp.zeros_like(param, requires_grad=False) for param in self._parameters]
        self._m2 = [wp.zeros_like(param, requires_grad=False) for param in self._parameters]
        # bias corrections of the first and second moments (1 - beta^t), updated at each step
        self._bias_corrections = wp.zeros((2,), dtype=wp.float64, device=self.device)
        # scalars computed once per step:
        # - clipping coefficient
        # - step size
        # - inverse square root of the second moment's bias correction
        # - decoupled weight decay factor
        self._scalars = wp.zeros((4,), dtype=wp.float32, device=self.device)
        # runtime variables
        self._create_kernels()

    def _create_kernels(self) -> None:
        # the kernels are specialized for the current `max_norm` (whether and how the gradients are clipped)
        self._kernels_max_norm = self._max_norm
        self._kernel_prepare, self._kernel_step = _create_kernels(
            self._config,
            betas=self._betas,
            eps=self._eps,
            weight_decay=self._weight_decay,
            decoupled_weight_decay=self._decoupled_weight_decay,
            max_norm=self._max_norm,
        )

    def step(self, *, lr: float | None = None) -> None:
        """Perform an optimization step to update parameters.

        If the optimizer has a ``max_norm``, the gradients are clipped (in-place) by their total norm before the update.

        :param lr: Learning rate.
        """
        # update learning rate
        if lr is not None:
            self._lr.fill_(lr)
        # perform optimization step
        if self._graph_step is None:
            # recreate the kernels if `max_norm` has changed (see `clip_by_total_norm`)
            if self._kernels_max_norm != self._max_norm:
                self._create_kernels()
            with ScopedCapture(device=self.device, enabled=self._device.is_cuda and not self._disable_graph) as capture:
                if self._max_norm is not None:
                    self._launch_sum_squares()
                wp.launch(
                    self._kernel_prepare,
                    dim=1,
                    inputs=[
                        self._lr,
                        self._array_sum_squares,
                        1.0 - self._betas[0],
                        1.0 - self._betas[1],
                        self._bias_corrections,
                        self._scalars,
                    ],
                    device=self._device,
                    # same block_dim as the tiled step kernel (same module): Warp compiles a module once per block_dim,
                    # and compiling the tiled kernel with a block_dim of 1 is extremely slow on CUDA
                    block_dim=self._config.block_dim,
                )
                for parameters, gradients, m1, m2 in zip(self._parameters, self._gradients, self._m1, self._m2):
                    wp.launch_tiled(
                        self._kernel_step,
                        dim=resolve_dim(config=self._config, shape=parameters.shape, tiled=True),
                        inputs=[parameters, gradients, m1, m2, self._scalars],
                        device=self._device,
                        block_dim=self._config.block_dim,
                    )
            self._graph_step = capture.graph
        if self._graph_step is not None:
            wp.capture_launch(self._graph_step)

    def state_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        raise NotImplementedError


class AdamW(Adam):
    def __init__(
        self,
        parameters: list[wp.array],
        *,
        lr: float = 1e-3,
        device: str | wp.Device | None = None,
        max_norm: float | None = None,
        disable_graph: bool = False,
        # optimizer-specific parameters
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-08,
        weight_decay: float = 1e-2,
    ) -> None:
        """AdamW optimizer: Adam with decoupled weight decay.

        :param parameters: Model parameters.
        :param lr: Learning rate.
        :param device: Device to use for the optimizer.
        :param max_norm: Maximum total norm of the gradients, to clip them before each optimization step.
        :param disable_graph: Whether to disable graph capture.
        :param betas: Coefficients for the running averages of the gradient and its square.
        :param eps: Term added to the denominator to improve numerical stability.
        :param weight_decay: Weight decay factor.
        """
        super().__init__(
            parameters,
            lr=lr,
            device=device,
            max_norm=max_norm,
            disable_graph=disable_graph,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            decoupled_weight_decay=True,
        )
