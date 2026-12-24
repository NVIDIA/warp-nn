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

import math

import warp as wp

from warp_nn.modules.module import Module
from warp_nn.utils import KernelLauncher, contiguous

from .avg_pool import _avg_pool_kernel
from .max_pool import _gather_kernel, _max_pool_indices_kernel


# The spatial dimensions are pooled with a single window over a (batch, channels, 1, spatial size) view of the input.


def _check_input(input: wp.array) -> tuple[tuple[int, ...], tuple[int, int, int, int]]:
    shape = tuple(input.shape)
    if len(shape) not in (3, 4):
        raise ValueError(f"Expected a 3D or 4D input array with shape (batch_size, channels, *spatial), got {shape}")
    return shape, (shape[0], shape[1], 1, math.prod(shape[2:]))


def _window(view_shape: tuple[int, int, int, int]) -> tuple[wp.vec2i, wp.vec2i, wp.vec2i]:
    # the window arguments of the kernels (kernel size, stride and padding) for a view of the input, cached with the
    # launchers to pass the same objects at every call (not bound again)
    return wp.vec2i(1, view_shape[3]), wp.vec2i(1, 1), wp.vec2i(0, 0)


class GlobalAvgPool(Module):
    def __init__(self, *, requires_grad: bool = True):
        """Apply a global average pooling over the spatial dimensions of the input.

        The output value for each sample and channel is the average of all the input values
        in the spatial dimensions.

        :param requires_grad: Whether the cached output arrays of the module require gradients.
        """
        super().__init__(requires_grad=requires_grad)
        # runtime variables
        self._output_cache = self.cache.group("output")
        self._launch_cache = self.cache.group("launch")

    def _allocate_output(self, shape: tuple[int, ...]) -> tuple[wp.array, wp.array]:
        """Allocate the output array and its 4D view, for the given input shape."""
        output = wp.empty(
            shape[:2] + (1,) * (len(shape) - 2),
            dtype=wp.float32,
            device=self.device,
            requires_grad=self.requires_grad,
        )
        return output, output.reshape(shape[:2] + (1, 1))

    def __call__(self, input: wp.array) -> wp.array:
        """Forward pass of the module.

        :param input: The input array, with shape ``(batch_size, channels, *spatial)``, with 1 or 2 spatial dimensions.

        :return: The output array, with shape ``(batch_size, channels, 1)`` or ``(batch_size, channels, 1, 1)``.

        :raises ValueError: If the input array's shape is not supported.
        """
        shape, view_shape = _check_input(input)
        # cache output
        output, output_view = self._output_cache.get(shape, lambda: self._allocate_output(shape))
        # cache launcher (and the window arguments)
        launcher, window = self._launch_cache.get(
            shape,
            lambda: (KernelLauncher(_avg_pool_kernel, dim=output_view.shape, device=self.device), _window(view_shape)),
        )
        # launch kernel
        launcher(inputs=(contiguous(input).reshape(view_shape), *window, True), outputs=(output_view,))
        return output


class GlobalMaxPool(Module):
    def __init__(self, *, requires_grad: bool = True):
        """Apply a global max pooling over the spatial dimensions of the input.

        The output value for each sample and channel is the maximum of all the input values
        in the spatial dimensions.

        :param requires_grad: Whether the cached output arrays of the module require gradients.
        """
        super().__init__(requires_grad=requires_grad)
        # runtime variables
        self._output_cache = self.cache.group("output")
        self._launch_cache = self.cache.group("launch")

    def _allocate_output(self, shape: tuple[int, ...]) -> tuple[wp.array, wp.array, wp.array]:
        """Allocate the output array, its 4D view and the indices array, for the given input shape."""
        output = wp.empty(
            shape[:2] + (1,) * (len(shape) - 2),
            dtype=wp.float32,
            device=self.device,
            requires_grad=self.requires_grad,
        )
        indices = wp.empty(shape[:2] + (1, 1), dtype=wp.int32, device=self.device)
        return output, output.reshape(shape[:2] + (1, 1)), indices

    def __call__(self, input: wp.array) -> wp.array:
        """Forward pass of the module.

        :param input: The input array, with shape ``(batch_size, channels, *spatial)``, with 1 or 2 spatial dimensions.

        :return: The output array, with shape ``(batch_size, channels, 1)`` or ``(batch_size, channels, 1, 1)``.

        :raises ValueError: If the input array's shape is not supported.
        """
        shape, view_shape = _check_input(input)
        # cache output and indices
        output, output_view, indices = self._output_cache.get(shape, lambda: self._allocate_output(shape))
        # cache launchers (and the window arguments, with dilation)
        indices_launcher, gather_launcher, window = self._launch_cache.get(
            shape,
            lambda: (
                KernelLauncher(_max_pool_indices_kernel, dim=indices.shape, device=self.device),
                KernelLauncher(_gather_kernel, dim=indices.shape, device=self.device),
                (*_window(view_shape), wp.vec2i(1, 1)),
            ),
        )
        # launch kernels
        input_view = contiguous(input).reshape(view_shape)
        indices_launcher(inputs=(input_view, *window), outputs=(indices,), record_tape=False)
        gather_launcher(inputs=(input_view, indices), outputs=(output_view,))
        return output
