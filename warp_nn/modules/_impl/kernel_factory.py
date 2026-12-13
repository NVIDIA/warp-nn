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

from typing import Any, Callable, Iterable, Sequence

import warp as wp

from warp_nn.utils import KernelConfig


BOOL_DTYPES = (wp.bool,)
FLOAT_DTYPES = (wp.float16, wp.float32, wp.float64)
INT_DTYPES = (wp.int8, wp.int16, wp.int32, wp.int64, wp.uint8, wp.uint16, wp.uint32, wp.uint64)
ALL_DTYPES = (*BOOL_DTYPES, *FLOAT_DTYPES, *INT_DTYPES)


# Element-wise operations are user functions (even if they only call a builtin), since tile_map can't differentiate
# builtins whose adjoint requires the forward output (e.g. wp.exp).
#
# The kernels are created in unique modules: each operation is compiled independently, and only for the launched
# dimensionality. wp.static(function) makes Warp hash the function (and the functions it calls, as well as the values
# captured by closure functions via wp.static) to specialize the kernels, whose source code is otherwise identical.
# Integer operations are not differentiable, and CUDA lacks the 8/16-bit atomics their adjoints would require,
# so their backward pass is disabled. Otherwise, it follows the global setting (wp.config.enable_backward).
#
# Like every warp-nn kernel, they are compiled without the grid-stride loop (grid_stride=False): kernels are launched
# with one thread per launch index (no max_blocks), so the loop never iterates, and removing it lowers the per-thread
# overhead and register pressure. Launching them with max_blocks > 0 on CUDA devices raises an error.


@wp.func
def log1p(x: Any):
    # log(1 + x), accurate for small |x| (Goldberg's trick, since Warp has no log1p). x must be finite
    w = x.dtype(1.0) + x
    if w == x.dtype(1.0):
        return x
    return x * (wp.log(w) / (w - x.dtype(1.0)))


class OverloadedKernels(dict):
    """Kernel overloads indexed by ``(number of dimensions, data type)``, raising TypeError for unsupported inputs."""

    def __missing__(self, key: tuple[int, type]):
        ndim, dtype = key
        supported = ", ".join(dict.fromkeys(supported_dtype.__name__ for _, supported_dtype in self))
        raise TypeError(
            f"Unsupported input: {ndim}D arrays of {dtype.__name__} (supported: 1D to 3D arrays of {supported})"
        )


def define_tiled_kernels(
    *, config: KernelConfig, function: wp.Function, num_inputs: int, enable_backward: bool | None = None
) -> tuple[wp.Kernel, wp.Kernel, wp.Kernel]:
    """Define the generic (not overloaded) tiled kernels that apply an element-wise function to 1D, 2D and 3D arrays:
    ``output = function(*inputs)``.

    :param config: The kernel configuration (tile sizes).
    :param function: The Warp function, taking one scalar per input.
    :param num_inputs: The number of input arrays (1 to 3).
    :param enable_backward: Whether the kernels are differentiable (``None`` follows the global setting).

    :return: The 1D, 2D and 3D kernels, with signature ``(*inputs, output)``.
    """
    if num_inputs == 1:

        @wp.kernel(grid_stride=False, enable_backward=enable_backward, module="unique")
        def kernel_1d(a: wp.array1d[Any], output: wp.array1d[Any]):
            i = wp.tid()
            shape = (wp.static(config.tile_1d[0]),)
            offset = (i * wp.static(config.tile_1d[0]),)
            tile = wp.tile_map(wp.static(function), wp.tile_load(a, shape=shape, offset=offset))
            wp.tile_store(output, tile, offset=offset)

        @wp.kernel(grid_stride=False, enable_backward=enable_backward, module="unique")
        def kernel_2d(a: wp.array2d[Any], output: wp.array2d[Any]):
            i, j = wp.tid()
            shape = (wp.static(config.tile_2d[0]), wp.static(config.tile_2d[1]))
            offset = (i * wp.static(config.tile_2d[0]), j * wp.static(config.tile_2d[1]))
            tile = wp.tile_map(wp.static(function), wp.tile_load(a, shape=shape, offset=offset))
            wp.tile_store(output, tile, offset=offset)

        @wp.kernel(grid_stride=False, enable_backward=enable_backward, module="unique")
        def kernel_3d(a: wp.array3d[Any], output: wp.array3d[Any]):
            i, j, k = wp.tid()
            shape = (wp.static(config.tile_3d[0]), wp.static(config.tile_3d[1]), wp.static(config.tile_3d[2]))
            offset = (
                i * wp.static(config.tile_3d[0]),
                j * wp.static(config.tile_3d[1]),
                k * wp.static(config.tile_3d[2]),
            )
            tile = wp.tile_map(wp.static(function), wp.tile_load(a, shape=shape, offset=offset))
            wp.tile_store(output, tile, offset=offset)

    elif num_inputs == 2:

        @wp.kernel(grid_stride=False, enable_backward=enable_backward, module="unique")
        def kernel_1d(a: wp.array1d[Any], b: wp.array1d[Any], output: wp.array1d[Any]):
            i = wp.tid()
            shape = (wp.static(config.tile_1d[0]),)
            offset = (i * wp.static(config.tile_1d[0]),)
            tile = wp.tile_map(
                wp.static(function),
                wp.tile_load(a, shape=shape, offset=offset),
                wp.tile_load(b, shape=shape, offset=offset),
            )
            wp.tile_store(output, tile, offset=offset)

        @wp.kernel(grid_stride=False, enable_backward=enable_backward, module="unique")
        def kernel_2d(a: wp.array2d[Any], b: wp.array2d[Any], output: wp.array2d[Any]):
            i, j = wp.tid()
            shape = (wp.static(config.tile_2d[0]), wp.static(config.tile_2d[1]))
            offset = (i * wp.static(config.tile_2d[0]), j * wp.static(config.tile_2d[1]))
            tile = wp.tile_map(
                wp.static(function),
                wp.tile_load(a, shape=shape, offset=offset),
                wp.tile_load(b, shape=shape, offset=offset),
            )
            wp.tile_store(output, tile, offset=offset)

        @wp.kernel(grid_stride=False, enable_backward=enable_backward, module="unique")
        def kernel_3d(a: wp.array3d[Any], b: wp.array3d[Any], output: wp.array3d[Any]):
            i, j, k = wp.tid()
            shape = (wp.static(config.tile_3d[0]), wp.static(config.tile_3d[1]), wp.static(config.tile_3d[2]))
            offset = (
                i * wp.static(config.tile_3d[0]),
                j * wp.static(config.tile_3d[1]),
                k * wp.static(config.tile_3d[2]),
            )
            tile = wp.tile_map(
                wp.static(function),
                wp.tile_load(a, shape=shape, offset=offset),
                wp.tile_load(b, shape=shape, offset=offset),
            )
            wp.tile_store(output, tile, offset=offset)

    elif num_inputs == 3:

        @wp.kernel(grid_stride=False, enable_backward=enable_backward, module="unique")
        def kernel_1d(a: wp.array1d[Any], b: wp.array1d[Any], c: wp.array1d[Any], output: wp.array1d[Any]):
            i = wp.tid()
            shape = (wp.static(config.tile_1d[0]),)
            offset = (i * wp.static(config.tile_1d[0]),)
            tile = wp.tile_map(
                wp.static(function),
                wp.tile_load(a, shape=shape, offset=offset),
                wp.tile_load(b, shape=shape, offset=offset),
                wp.tile_load(c, shape=shape, offset=offset),
            )
            wp.tile_store(output, tile, offset=offset)

        @wp.kernel(grid_stride=False, enable_backward=enable_backward, module="unique")
        def kernel_2d(a: wp.array2d[Any], b: wp.array2d[Any], c: wp.array2d[Any], output: wp.array2d[Any]):
            i, j = wp.tid()
            shape = (wp.static(config.tile_2d[0]), wp.static(config.tile_2d[1]))
            offset = (i * wp.static(config.tile_2d[0]), j * wp.static(config.tile_2d[1]))
            tile = wp.tile_map(
                wp.static(function),
                wp.tile_load(a, shape=shape, offset=offset),
                wp.tile_load(b, shape=shape, offset=offset),
                wp.tile_load(c, shape=shape, offset=offset),
            )
            wp.tile_store(output, tile, offset=offset)

        @wp.kernel(grid_stride=False, enable_backward=enable_backward, module="unique")
        def kernel_3d(a: wp.array3d[Any], b: wp.array3d[Any], c: wp.array3d[Any], output: wp.array3d[Any]):
            i, j, k = wp.tid()
            shape = (wp.static(config.tile_3d[0]), wp.static(config.tile_3d[1]), wp.static(config.tile_3d[2]))
            offset = (
                i * wp.static(config.tile_3d[0]),
                j * wp.static(config.tile_3d[1]),
                k * wp.static(config.tile_3d[2]),
            )
            tile = wp.tile_map(
                wp.static(function),
                wp.tile_load(a, shape=shape, offset=offset),
                wp.tile_load(b, shape=shape, offset=offset),
                wp.tile_load(c, shape=shape, offset=offset),
            )
            wp.tile_store(output, tile, offset=offset)

    else:
        raise ValueError(f"The number of inputs must be 1 to 3, got {num_inputs}")
    return kernel_1d, kernel_2d, kernel_3d


def is_differentiable(signatures: Iterable[Sequence[type]]) -> bool:
    """Whether element-wise kernels with some signatures (the data types of their arrays) are differentiable: only if
    all the arrays of all the signatures are floating-point (integer and Boolean operations are not differentiable)."""
    return all(wp.types.type_is_float(dtype) for signature in signatures for dtype in signature)


def _store_dtype(dtype: type) -> type:
    # the data type that tile_map returns and stores for outputs of a data type (uint8 for Booleans: tile_map cannot
    # return them, so the functions return 0 or 1, stored into the output's uint8 view)
    return wp.uint8 if dtype is wp.bool else dtype


def create_elementwise_kernels(
    *, config: KernelConfig, function: Callable[[type], wp.Function], signatures: dict[type, tuple[type, ...]]
) -> OverloadedKernels:
    """Create the tiled kernels that apply an element-wise function, for all the supported data types.

    :param config: The kernel configuration (tile sizes).
    :param function: A callable returning the Warp function for a data type.
    :param signatures: The data types of the kernels' arrays (inputs, then output) for each supported data type.
        The kernels are differentiable (unless disabled globally) only if all the arrays of all the signatures are
        floating-point: create the kernels of differentiable and non-differentiable data types in separate calls.

    :return: The kernels, indexed by ``(number of dimensions, data type)`` for 1D to 3D arrays. Indexing unsupported
        inputs raises TypeError.
    """
    # differentiable kernels follow the global setting (wp.config.enable_backward)
    enable_backward = None if is_differentiable(signatures.values()) else False
    kernels = OverloadedKernels()
    generic = {}  # generic kernels by function (shared by the data types with the same function)
    for dtype, (*inputs, output) in signatures.items():
        dtype_function = function(dtype)
        if dtype_function not in generic:
            generic[dtype_function] = define_tiled_kernels(
                config=config, function=dtype_function, num_inputs=len(inputs), enable_backward=enable_backward
            )
        for ndim, kernel in enumerate(generic[dtype_function], start=1):
            arrays = [wp.array(ndim=ndim, dtype=t) for t in (*inputs, _store_dtype(output))]
            kernels[(ndim, dtype)] = wp.overload(kernel, arrays)
    return kernels
