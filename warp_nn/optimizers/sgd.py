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
    momentum: float,
    dampening: float,
    weight_decay: float,
    max_norm: float | None,
):
    clip = max_norm is not None

    @wp.kernel(grid_stride=False, enable_backward=False)
    def prepare(
        timestep: wp.array1d[wp.float32],
        lr: wp.array1d[wp.float32],
        sum_squares: wp.array1d[wp.float32],
        scalars: wp.array1d[wp.float32],
    ):
        # scalars shared by all the parameters, computed once per step
        timestep[0] += 1.0
        if wp.static(clip):
            scalars[0] = _clip_by_norm_factor(sum_squares, wp.static(max_norm))  # clipping factor
        scalars[1] = lr[0]  # learning rate
        if wp.static(momentum != 0.0):
            # whether the velocity is updated (1) or set to the gradient (0, at the first step)
            scalars[2] = wp.where(timestep[0] > 1.0, 1.0, 0.0)

    @wp.kernel(grid_stride=False, enable_backward=False)
    def optimizer_step(
        parameters: wp.array1d[Any],
        gradients: wp.array1d[Any],
        velocity: wp.array1d[Any],
        scalars: wp.array1d[wp.float32],
    ):
        i = wp.tid()
        shape = (wp.static(config.tile_1d[0]),)
        offset = (i * wp.static(config.tile_1d[0]),)
        tiled_parameters = wp.tile_load(parameters, shape=shape, offset=offset)
        tiled_gradients = wp.tile_load(gradients, shape=shape, offset=offset)
        if wp.static(clip):
            # clip the gradients in-place (as done by `clip_by_total_norm`)
            tiled_gradients = tiled_gradients * scalars[0]
            wp.tile_store(gradients, tiled_gradients, offset=offset)
        if wp.static(weight_decay != 0.0):
            wp.tile_axpy(wp.static(weight_decay), tiled_parameters, tiled_gradients)
        if wp.static(momentum != 0.0):
            tiled_velocity = wp.tile_load(velocity, shape=shape, offset=offset)
            if scalars[2] > 0.0:
                tiled_velocity = wp.static(momentum) * tiled_velocity + wp.static(1.0 - dampening) * tiled_gradients
            else:
                tiled_velocity = tiled_gradients
            wp.tile_store(velocity, tiled_velocity, offset=offset)
            tiled_gradients = tiled_velocity
        wp.tile_axpy(-scalars[1], tiled_gradients, tiled_parameters)
        wp.tile_store(parameters, tiled_parameters, offset=offset)

    return prepare, optimizer_step


class SGD(Optimizer):
    def __init__(
        self,
        parameters: list[wp.array],
        *,
        lr: float = 1e-3,
        device: str | wp.Device | None = None,
        max_norm: float | None = None,
        disable_graph: bool = False,
        # optimizer-specific parameters
        momentum: float = 0,
        dampening: float = 0,
        weight_decay: float = 0,
    ) -> None:
        """SGD optimizer.

        :param parameters: Model parameters.
        :param lr: Learning rate.
        :param device: Device to use for the optimizer.
        :param max_norm: Maximum total norm of the gradients, to clip them before each optimization step.
        :param disable_graph: Whether to disable graph capture.
        :param momentum: Momentum factor.
        :param dampening: Dampening factor.
        :param weight_decay: Weight decay factor.
        """
        super().__init__(parameters, lr=lr, device=device, max_norm=max_norm, disable_graph=disable_graph)

        # specialized (as Python floats) into the kernels, where integers would not type-check
        self._momentum = float(momentum)
        self._dampening = float(dampening)
        self._weight_decay = float(weight_decay)
        self._velocity = [wp.zeros_like(param, requires_grad=False) for param in self._parameters]
        self._timestep = wp.zeros((1,), dtype=wp.float32, device=self.device)
        # scalars computed once per step:
        # - clipping coefficient
        # - learning rate
        # - whether the velocity is updated
        self._scalars = wp.zeros((3,), dtype=wp.float32, device=self.device)
        # runtime variables
        self._create_kernels()

    def _create_kernels(self) -> None:
        # the kernels are specialized for the current `max_norm` (whether and how the gradients are clipped)
        self._kernels_max_norm = self._max_norm
        self._kernel_prepare, self._kernel_step = _create_kernels(
            self._config,
            momentum=self._momentum,
            dampening=self._dampening,
            weight_decay=self._weight_decay,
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
                    inputs=[self._timestep, self._lr, self._array_sum_squares, self._scalars],
                    device=self._device,
                    # same block_dim as the tiled step kernel (same module): Warp compiles a module once per block_dim,
                    # and compiling the tiled kernel with a block_dim of 1 is extremely slow on CUDA
                    block_dim=self._config.block_dim,
                )
                for parameters, gradients, velocity in zip(self._parameters, self._gradients, self._velocity):
                    wp.launch_tiled(
                        self._kernel_step,
                        dim=resolve_dim(config=self._config, shape=parameters.shape, tiled=True),
                        inputs=[parameters, gradients, velocity, self._scalars],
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
