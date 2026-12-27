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

from abc import ABC, abstractmethod

import warp as wp

from warp_nn.utils import KernelConfig, KernelLauncher, ScopedCapture, get_kernel_config, parse_device, resolve_dim


@wp.func
def _clip_by_norm_factor(sum_squares: wp.array1d[wp.float32], max_norm: wp.float32) -> wp.float32:
    """Factor by which the gradients are scaled to clip them by their total norm (from their sum of squares)."""
    norm = wp.sqrt(sum_squares[0])
    if norm > max_norm:
        return max_norm / norm
    return wp.float32(1.0)


def _create_clip_by_total_norm_kernels(config: KernelConfig, *, max_norm: float | None):
    @wp.kernel(module="unique", **{**config.kernel_kwargs, "enable_backward": False})
    def sum_squares(gradients: wp.array1d[Any], sum_squares: wp.array1d[Any]):
        i = wp.tid()
        shape = (wp.static(config.tile_1d[0]),)
        offset = (i * wp.static(config.tile_1d[0]),)
        tiled_gradients = wp.tile_load(gradients, shape=shape, offset=offset)
        wp.tile_atomic_add(sum_squares, wp.tile_dot(tiled_gradients, tiled_gradients))

    @wp.kernel(module="unique", **{**config.kernel_kwargs, "enable_backward": False})
    def clip_by_total_norm(gradients: wp.array1d[Any], sum_squares: wp.array1d[wp.float32]):
        i = wp.tid()
        shape = (wp.static(config.tile_1d[0]),)
        offset = (i * wp.static(config.tile_1d[0]),)
        tiled_gradients = wp.tile_load(gradients, shape=shape, offset=offset)
        if wp.static(max_norm is not None):
            tiled_gradients = tiled_gradients * _clip_by_norm_factor(sum_squares, wp.static(max_norm))
        wp.tile_store(gradients, tiled_gradients, offset=offset)

    return sum_squares, clip_by_total_norm


class Optimizer(ABC):
    def __init__(
        self,
        parameters: list[wp.array],
        *,
        lr: float = 1e-3,
        device: str | wp.Device | None = None,
        max_norm: float | None = None,
        disable_graph: bool = False,
    ) -> None:
        """Base class for all optimizers.

        :param parameters: Model parameters.
        :param lr: Learning rate.
        :param device: Device to use for the optimizer.
        :param max_norm: Maximum total norm of the gradients, to clip them before each optimization step.
        :param disable_graph: Whether to disable graph capture.
        """
        self._device = parse_device(device)
        self._parameters = [param.flatten() for param in parameters]
        self._gradients = [param.grad.flatten() for param in self._parameters]
        self._lr = wp.array([lr], dtype=wp.float32, device=self._device)
        self._disable_graph = disable_graph

        # runtime variables
        self._config = get_kernel_config()
        self._graph_step = None
        self._array_sum_squares = wp.zeros((1,), dtype=wp.float32, device=self._device)
        self._configure_clip_by_total_norm(max_norm)

    @property
    def device(self) -> wp.Device:
        return self._device

    @property
    def parameters(self) -> list[wp.array]:
        return self._parameters

    @property
    def gradients(self) -> list[wp.array]:
        return self._gradients

    @abstractmethod
    def step(self, *, lr: float | None = None) -> None:
        """Perform an optimization step to update parameters.

        :param lr: Learning rate.
        """
        pass

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        pass

    @abstractmethod
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        pass

    def _tiled_launchers(self, kernel: wp.Kernel, arrays: list[wp.array]) -> list[KernelLauncher]:
        """Create the launchers of a tiled kernel over each of the (1D) arrays."""
        return [
            KernelLauncher(
                kernel,
                dim=resolve_dim(config=self._config, shape=array.shape, tiled=True),
                device=self._device,
                block_dim=self._config.block_dim,
                tiled=True,
            )
            for array in arrays
        ]

    def _configure_clip_by_total_norm(self, max_norm: float | None) -> None:
        """Create the gradient clipping kernels (and their launchers) for ``max_norm``, discarding the captured graphs
        (if any).

        The optimizers (re)create their step kernels, which clip the gradients (with :py:func:`_clip_by_norm_factor`)
        if ``max_norm`` is not None, when ``max_norm`` differs from the one they were created with.
        """
        # specialized (as Python floats) into the kernels, where integers would not type-check
        max_norm = None if max_norm is None else float(max_norm)
        self._max_norm = max_norm
        self._graph_step = None  # captured (if any) with the previous kernels and arrays
        self._graph_clip_by_total_norm = None
        self._kernel_sum_squares, self._kernel_clip_by_total_norm = _create_clip_by_total_norm_kernels(
            self._config, max_norm=max_norm
        )
        self._launchers_sum_squares = self._tiled_launchers(self._kernel_sum_squares, self._gradients)
        self._launchers_clip_by_total_norm = self._tiled_launchers(self._kernel_clip_by_total_norm, self._gradients)

    def _launch_sum_squares(self) -> None:
        """Launch the kernels accumulating the sum of squares of all the gradients."""
        self._array_sum_squares.zero_()
        for launcher, gradient in zip(self._launchers_sum_squares, self._gradients):
            launcher(inputs=(gradient,), outputs=(self._array_sum_squares,))

    def _launch_clip_by_total_norm(self) -> None:
        """Launch the gradient clipping kernels (without graph capture/replay) for the current `max_norm`."""
        self._launch_sum_squares()
        for launcher, gradient in zip(self._launchers_clip_by_total_norm, self._gradients):
            launcher(inputs=(gradient, self._array_sum_squares))

    def clip_by_total_norm(self, max_norm: float | None, *, disable_graph: bool = False) -> None:
        """Clip (scaling down) parameters' gradients in-place by their total norm.

        https://arxiv.org/abs/1211.5063

        .. note::

            The given ``max_norm`` also becomes the one used by subsequent :py:meth:`step` calls.
            Changing it creates new kernels (compiled on first use) and discards the captured graphs.

        :param max_norm: Maximum global norm. If None, the gradients are not clipped (nor by subsequent steps).
        :param disable_graph: Whether to disable graph capture (e.g.: to capture it as part of an external graph).
        """
        # create kernels if not already done or if `max_norm` has changed
        if max_norm != self._max_norm:
            self._configure_clip_by_total_norm(max_norm)
        # clipping disabled: nothing to do (the subsequent steps do not clip the gradients either)
        if max_norm is None:
            return
        # clip gradients
        if self._device.is_cuda and not disable_graph:
            if self._graph_clip_by_total_norm is None:
                with ScopedCapture(device=self._device) as capture:
                    self._launch_clip_by_total_norm()
                self._graph_clip_by_total_norm = capture.graph
            wp.capture_launch(self._graph_clip_by_total_norm)
        else:
            self._launch_clip_by_total_norm()
