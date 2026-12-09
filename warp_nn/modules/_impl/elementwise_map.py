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

"""Element-wise operations whose output data type may differ from their inputs' (e.g. comparisons into Boolean
arrays), with tiled kernels like those of :py:mod:`~warp_nn.modules._impl.kernel_factory`.

Tiles cannot hold Booleans (``tile_map`` rejects functions returning ``bool``), so Boolean arrays are processed as
their ``uint8`` views (the same storage, holding 0 or 1): the element-wise functions take and return ``uint8`` where
the operation takes and returns Booleans.

Contiguous arrays can also be processed four elements at a time (see :py:func:`lanes_dtype`): each array as an array
of 4-vectors (or of ``uint32`` words packing four Booleans), by plain-indexed kernels with one 4-vector per thread.
Warp loads and stores aligned array elements of 8 or 16 bytes as wide words, unlike the elements of tiles, so the
elements then move with wider loads and stores (16 bytes per 4 float32 values, 4 bytes per 4 Booleans).
"""

from typing import Any, Callable, Hashable, Mapping, Sequence

import functools
from functools import partial

import warp as wp

from warp_nn.modules._impl.kernel_factory import OverloadedKernels
from warp_nn.modules.module import Module
from warp_nn.utils import KernelConfig, resolve_dim


_WORD = wp.uint32  # word packing four Booleans (bytes)
_WORDS = "words"  # key of the signature processing Booleans as words (internal: not an input data type)
_LANES = 4  # elements processed together by the kernels of contiguous arrays


def tile_dtype(dtype: type) -> type:
    """The data type that tiles hold for arrays of a data type (``uint8`` for Booleans)."""
    return wp.uint8 if dtype is wp.bool else dtype


def tile_view(array: wp.array) -> wp.array:
    """The array as tiles load and store it (its ``uint8`` view if it is Boolean)."""
    return array.view(wp.uint8) if array.dtype is wp.bool else array


@functools.cache
def lanes_dtype(dtype: type) -> type:
    """The data type holding four elements of a data type: a ``uint32`` word for Booleans, a 4-vector otherwise."""
    return _WORD if dtype is wp.bool else wp.types.vector(length=_LANES, dtype=dtype)


def lanes_view(array: wp.array) -> wp.array:
    """An array with lanes (see :py:func:`has_lanes`) as a 1D array of :py:func:`lanes_dtype` (the same storage)."""
    return wp.array(
        ptr=array.ptr, dtype=lanes_dtype(array.dtype), shape=(array.size // _LANES,), device=array.device, copy=False
    )


def has_lanes(array: wp.array) -> bool:
    """Whether an array can be viewed four elements at a time: contiguous, with a multiple of 4 elements, and aligned
    to four elements."""
    return (
        array.size > 0
        and array.size % _LANES == 0
        and array.is_contiguous
        and array.ptr % (_LANES * wp.types.type_size_in_bytes(array.dtype)) == 0
    )


@wp.func
def _word_lane(word: wp.uint32, index: int):
    # Boolean (byte) of a word packing four Booleans
    return wp.uint8((word >> wp.uint32(8 * index)) & wp.uint32(0xFF))


@wp.func
def _vector_lane(vector: Any, index: int):
    return vector[index]


@wp.func
def _pack_word(b0: wp.uint8, b1: wp.uint8, b2: wp.uint8, b3: wp.uint8):
    # word packing four Booleans (bytes)
    return (
        wp.uint32(b0)
        | (wp.uint32(b1) << wp.uint32(8))
        | (wp.uint32(b2) << wp.uint32(16))
        | (wp.uint32(b3) << wp.uint32(24))
    )


@wp.func
def _pack_vector(x0: Any, x1: Any, x2: Any, x3: Any):
    return wp.vector(x0, x1, x2, x3)


def create_lanes_function(function: wp.Function, dtypes: Sequence[type]) -> wp.Function:
    """Create the Warp function applying an element-wise function to four elements at a time.

    :param function: The element-wise Warp function, taking one scalar per input (``uint8`` for Booleans) and
        returning one scalar (``uint8`` for Booleans).
    :param dtypes: The data types of the inputs (1 to 3), then of the output.

    :return: The function taking one :py:func:`lanes_dtype` value per input and returning the four results as one
        :py:func:`lanes_dtype` value of the output data type.
    """
    # the argument types, lane accessors and packing are captured by closure: Warp resolves them when generating the
    # code
    *inputs, output = dtypes
    types = [lanes_dtype(dtype) for dtype in inputs]
    lanes = [_word_lane if dtype is wp.bool else _vector_lane for dtype in inputs]
    pack = _pack_word if output is wp.bool else _pack_vector
    if len(inputs) == 1:
        a_type, a_lane = types[0], lanes[0]

        @wp.func
        def lanes_function(a: a_type):
            return wp.static(pack)(
                wp.static(function)(wp.static(a_lane)(a, 0)),
                wp.static(function)(wp.static(a_lane)(a, 1)),
                wp.static(function)(wp.static(a_lane)(a, 2)),
                wp.static(function)(wp.static(a_lane)(a, 3)),
            )

    elif len(inputs) == 2:
        (a_type, b_type), (a_lane, b_lane) = types, lanes

        @wp.func
        def lanes_function(a: a_type, b: b_type):
            return wp.static(pack)(
                wp.static(function)(wp.static(a_lane)(a, 0), wp.static(b_lane)(b, 0)),
                wp.static(function)(wp.static(a_lane)(a, 1), wp.static(b_lane)(b, 1)),
                wp.static(function)(wp.static(a_lane)(a, 2), wp.static(b_lane)(b, 2)),
                wp.static(function)(wp.static(a_lane)(a, 3), wp.static(b_lane)(b, 3)),
            )

    elif len(inputs) == 3:
        (a_type, b_type, c_type), (a_lane, b_lane, c_lane) = types, lanes

        @wp.func
        def lanes_function(a: a_type, b: b_type, c: c_type):
            return wp.static(pack)(
                wp.static(function)(wp.static(a_lane)(a, 0), wp.static(b_lane)(b, 0), wp.static(c_lane)(c, 0)),
                wp.static(function)(wp.static(a_lane)(a, 1), wp.static(b_lane)(b, 1), wp.static(c_lane)(c, 1)),
                wp.static(function)(wp.static(a_lane)(a, 2), wp.static(b_lane)(b, 2), wp.static(c_lane)(c, 2)),
                wp.static(function)(wp.static(a_lane)(a, 3), wp.static(b_lane)(b, 3), wp.static(c_lane)(c, 3)),
            )

    else:
        raise ValueError(f"The function must have 1 to 3 inputs, got {len(inputs)}")
    return lanes_function


@functools.cache
def lanes_kernel(function: wp.Function, dtypes: tuple[type, ...]) -> wp.Kernel:
    """Get the plain-indexed kernel applying an element-wise function to four elements per thread.

    The kernels are shared by the modules (they do not depend on the kernel configuration), and created on first use.

    :param function: The element-wise Warp function (see :py:func:`create_lanes_function`).
    :param dtypes: The data types of the inputs (1 to 3), then of the output.

    :return: The kernel (with signature ``(*inputs, output)``), taking 1D arrays of :py:func:`lanes_dtype` and launched
        with one thread per 4-vector.
    """
    lanes_function = create_lanes_function(function, dtypes)
    if len(dtypes) == 2:

        @wp.kernel(grid_stride=False, enable_backward=False, module="unique")
        def kernel(a: wp.array1d[Any], output: wp.array1d[Any]):
            i = wp.tid()
            output[i] = wp.static(lanes_function)(a[i])

    elif len(dtypes) == 3:

        @wp.kernel(grid_stride=False, enable_backward=False, module="unique")
        def kernel(a: wp.array1d[Any], b: wp.array1d[Any], output: wp.array1d[Any]):
            i = wp.tid()
            output[i] = wp.static(lanes_function)(a[i], b[i])

    else:

        @wp.kernel(grid_stride=False, enable_backward=False, module="unique")
        def kernel(a: wp.array1d[Any], b: wp.array1d[Any], c: wp.array1d[Any], output: wp.array1d[Any]):
            i = wp.tid()
            output[i] = wp.static(lanes_function)(a[i], b[i], c[i])

    return wp.overload(kernel, [wp.array1d(dtype=lanes_dtype(dtype)) for dtype in dtypes])


def _define_kernels(*, config: KernelConfig, function: wp.Function, num_inputs: int, bounds_check: bool) -> tuple:
    # the 1D to 3D tiled kernels applying a function with a number of inputs (with or without bounds checks)
    if num_inputs == 1:

        @wp.kernel(grid_stride=False, enable_backward=False, module="unique")
        def kernel_1d(a: wp.array1d[Any], output: wp.array1d[Any]):
            i = wp.tid()
            shape = (wp.static(config.tile_1d[0]),)
            offset = (i * wp.static(config.tile_1d[0]),)
            tile = wp.tile_map(
                wp.static(function), wp.tile_load(a, shape=shape, offset=offset, bounds_check=wp.static(bounds_check))
            )
            wp.tile_store(output, tile, offset=offset, bounds_check=wp.static(bounds_check))

        @wp.kernel(grid_stride=False, enable_backward=False, module="unique")
        def kernel_2d(a: wp.array2d[Any], output: wp.array2d[Any]):
            i, j = wp.tid()
            shape = (wp.static(config.tile_2d[0]), wp.static(config.tile_2d[1]))
            offset = (i * wp.static(config.tile_2d[0]), j * wp.static(config.tile_2d[1]))
            tile = wp.tile_map(
                wp.static(function), wp.tile_load(a, shape=shape, offset=offset, bounds_check=wp.static(bounds_check))
            )
            wp.tile_store(output, tile, offset=offset, bounds_check=wp.static(bounds_check))

        @wp.kernel(grid_stride=False, enable_backward=False, module="unique")
        def kernel_3d(a: wp.array3d[Any], output: wp.array3d[Any]):
            i, j, k = wp.tid()
            shape = (wp.static(config.tile_3d[0]), wp.static(config.tile_3d[1]), wp.static(config.tile_3d[2]))
            offset = (
                i * wp.static(config.tile_3d[0]),
                j * wp.static(config.tile_3d[1]),
                k * wp.static(config.tile_3d[2]),
            )
            tile = wp.tile_map(
                wp.static(function), wp.tile_load(a, shape=shape, offset=offset, bounds_check=wp.static(bounds_check))
            )
            wp.tile_store(output, tile, offset=offset, bounds_check=wp.static(bounds_check))

    elif num_inputs == 2:

        @wp.kernel(grid_stride=False, enable_backward=False, module="unique")
        def kernel_1d(a: wp.array1d[Any], b: wp.array1d[Any], output: wp.array1d[Any]):
            i = wp.tid()
            shape = (wp.static(config.tile_1d[0]),)
            offset = (i * wp.static(config.tile_1d[0]),)
            tile = wp.tile_map(
                wp.static(function),
                wp.tile_load(a, shape=shape, offset=offset, bounds_check=wp.static(bounds_check)),
                wp.tile_load(b, shape=shape, offset=offset, bounds_check=wp.static(bounds_check)),
            )
            wp.tile_store(output, tile, offset=offset, bounds_check=wp.static(bounds_check))

        @wp.kernel(grid_stride=False, enable_backward=False, module="unique")
        def kernel_2d(a: wp.array2d[Any], b: wp.array2d[Any], output: wp.array2d[Any]):
            i, j = wp.tid()
            shape = (wp.static(config.tile_2d[0]), wp.static(config.tile_2d[1]))
            offset = (i * wp.static(config.tile_2d[0]), j * wp.static(config.tile_2d[1]))
            tile = wp.tile_map(
                wp.static(function),
                wp.tile_load(a, shape=shape, offset=offset, bounds_check=wp.static(bounds_check)),
                wp.tile_load(b, shape=shape, offset=offset, bounds_check=wp.static(bounds_check)),
            )
            wp.tile_store(output, tile, offset=offset, bounds_check=wp.static(bounds_check))

        @wp.kernel(grid_stride=False, enable_backward=False, module="unique")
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
                wp.tile_load(a, shape=shape, offset=offset, bounds_check=wp.static(bounds_check)),
                wp.tile_load(b, shape=shape, offset=offset, bounds_check=wp.static(bounds_check)),
            )
            wp.tile_store(output, tile, offset=offset, bounds_check=wp.static(bounds_check))

    else:

        @wp.kernel(grid_stride=False, enable_backward=False, module="unique")
        def kernel_1d(a: wp.array1d[Any], b: wp.array1d[Any], c: wp.array1d[Any], output: wp.array1d[Any]):
            i = wp.tid()
            shape = (wp.static(config.tile_1d[0]),)
            offset = (i * wp.static(config.tile_1d[0]),)
            tile = wp.tile_map(
                wp.static(function),
                wp.tile_load(a, shape=shape, offset=offset, bounds_check=wp.static(bounds_check)),
                wp.tile_load(b, shape=shape, offset=offset, bounds_check=wp.static(bounds_check)),
                wp.tile_load(c, shape=shape, offset=offset, bounds_check=wp.static(bounds_check)),
            )
            wp.tile_store(output, tile, offset=offset, bounds_check=wp.static(bounds_check))

        @wp.kernel(grid_stride=False, enable_backward=False, module="unique")
        def kernel_2d(a: wp.array2d[Any], b: wp.array2d[Any], c: wp.array2d[Any], output: wp.array2d[Any]):
            i, j = wp.tid()
            shape = (wp.static(config.tile_2d[0]), wp.static(config.tile_2d[1]))
            offset = (i * wp.static(config.tile_2d[0]), j * wp.static(config.tile_2d[1]))
            tile = wp.tile_map(
                wp.static(function),
                wp.tile_load(a, shape=shape, offset=offset, bounds_check=wp.static(bounds_check)),
                wp.tile_load(b, shape=shape, offset=offset, bounds_check=wp.static(bounds_check)),
                wp.tile_load(c, shape=shape, offset=offset, bounds_check=wp.static(bounds_check)),
            )
            wp.tile_store(output, tile, offset=offset, bounds_check=wp.static(bounds_check))

        @wp.kernel(grid_stride=False, enable_backward=False, module="unique")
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
                wp.tile_load(a, shape=shape, offset=offset, bounds_check=wp.static(bounds_check)),
                wp.tile_load(b, shape=shape, offset=offset, bounds_check=wp.static(bounds_check)),
                wp.tile_load(c, shape=shape, offset=offset, bounds_check=wp.static(bounds_check)),
            )
            wp.tile_store(output, tile, offset=offset, bounds_check=wp.static(bounds_check))

    return kernel_1d, kernel_2d, kernel_3d


class MapKernels(OverloadedKernels):
    """Kernel overloads indexed by ``(number of dimensions, key, exact)``, raising TypeError for unsupported inputs."""

    def __missing__(self, key: tuple[int, Hashable, bool]):
        ndim, dtype, _ = key
        # the words are an internal signature, not a supported input
        supported = ", ".join(dict.fromkeys(getattr(k, "__name__", str(k)) for _, k, _ in self if k != _WORDS))
        raise TypeError(
            f"Unsupported input: {ndim}D arrays of {getattr(dtype, '__name__', dtype)} "
            f"(supported: 1D to 3D arrays of {supported})"
        )


def create_map_kernels(
    *, config: KernelConfig, function: wp.Function, signatures: Mapping[Hashable, Sequence[type]]
) -> MapKernels:
    """Create the tiled kernels that apply an element-wise function: ``output = function(*inputs)``.

    :param config: The kernel configuration (tile sizes).
    :param function: The Warp function, taking one scalar per input (``uint8`` for Boolean arrays).
    :param signatures: The data types of the kernels' arrays (the inputs, then the output) by key. All the signatures
        have the same number of inputs (1 to 3). Boolean arrays are passed as their ``uint8`` views.

    :return: The kernels (with signature ``(*inputs, output)``), indexed by ``(number of dimensions, key, exact)`` for
        1D to 3D arrays, where ``exact`` tells whether the arrays' shape is a multiple of the tile shape: the exact
        kernels skip the bounds checks of their loads and stores. Indexing unsupported inputs raises TypeError.
    """
    num_inputs = {len(dtypes) - 1 for dtypes in signatures.values()}
    if len(num_inputs) != 1 or not 1 <= next(iter(num_inputs)) <= 3:
        raise ValueError(f"The signatures must have the same number of inputs (1 to 3), got {sorted(num_inputs)}")
    num_inputs = next(iter(num_inputs))

    # one overload per distinct signature of tile data types (e.g. Boolean and uint8 inputs share theirs)
    kernels = MapKernels()
    for exact in (False, True):
        defined = _define_kernels(config=config, function=function, num_inputs=num_inputs, bounds_check=not exact)
        for ndim, kernel in enumerate(defined, start=1):
            overloads = {}
            for key, dtypes in signatures.items():
                arg_dtypes = tuple(tile_dtype(dtype) for dtype in dtypes)
                if arg_dtypes not in overloads:
                    overloads[arg_dtypes] = wp.overload(
                        kernel, [wp.array(ndim=ndim, dtype=dtype) for dtype in arg_dtypes]
                    )
                kernels[(ndim, key, exact)] = overloads[arg_dtypes]
    return kernels


class LazyMapKernels(MapKernels):
    """Map kernels of a kernel configuration, indexed by ``(number of dimensions, key, exact)`` and created on first
    use with a function and a signature for each key.

    For functions that depend on the key (e.g. on the data types they convert between), or that need concrete argument
    types: ``tile_map`` with three or more tiles cannot call a generic (``Any``) function.
    """

    def __init__(
        self,
        *,
        config: KernelConfig,
        function: Callable[[Hashable], wp.Function],
        signature: Callable[[Hashable], Sequence[type] | None],
    ) -> None:
        """:param config: The kernel configuration (tile sizes).
        :param function: The Warp function for a key.
        :param signature: The data types of the kernels' arrays for a key (inputs, then output), or ``None`` if the
            key is not supported.
        """
        super().__init__()
        self._config = config
        self._function = function
        self._signature = signature

    def __missing__(self, key: tuple[int, Hashable, bool]):
        _, dtype, _ = key
        signature = self._signature(dtype)
        if signature is None:
            raise TypeError(f"Unsupported input: {getattr(dtype, '__name__', dtype)} arrays")
        kernels = create_map_kernels(config=self._config, function=self._function(dtype), signatures={dtype: signature})
        self.update(kernels)
        return kernels[key]


class MapModule(Module):
    """Base of the element-wise operations whose output data type may differ from their inputs' (not differentiable).

    Subclasses set the kernel factory with :py:meth:`_set_function` (or set it themselves, and the function processing
    four elements at a time with :py:meth:`_set_lanes`) and call :py:meth:`_map` in their forward pass.
    """

    def __init__(self) -> None:
        super().__init__(requires_grad=False)
        self._packed = False
        self._lanes: Callable[[Hashable], tuple[wp.Function, tuple[type, ...]] | None] | None = None

    def _set_function(
        self, function: wp.Function, signatures: Mapping[Hashable, Sequence[type]], *, packed: bool = False
    ) -> None:
        """Set the element-wise function, and the data types of the kernels' arrays by key (inputs, then output).

        Contiguous arrays with Boolean outputs are processed four elements at a time (see :py:func:`lanes_kernel`).

        :param function: The Warp function (see :py:func:`create_map_kernels`).
        :param signatures: The data types of the kernels' arrays by key.
        :param packed: Whether the operation maps Booleans to Booleans byte by byte (e.g. logical AND), so that the
            function also applies to ``uint32`` words packing four Booleans. Contiguous Boolean arrays are then
            processed as such words, by the function itself rather than element by element.
        """
        if packed:
            num_arrays = len(next(iter(signatures.values())))
            signatures = {**signatures, _WORDS: (_WORD,) * num_arrays}
            self._set_lanes(None)
        else:
            lanes = {key: (function, tuple(dtypes)) for key, dtypes in signatures.items() if dtypes[-1] is wp.bool}
            self._set_lanes(lanes.get)
        self._packed = packed
        self.kernels.factory = partial(create_map_kernels, function=function, signatures=signatures)

    def _set_lanes(self, lanes: Callable[[Hashable], tuple[wp.Function, tuple[type, ...]] | None] | None) -> None:
        """Set the element-wise function processing contiguous arrays four elements at a time (see
        :py:func:`lanes_kernel`).

        :param lanes: The Warp function (taking one scalar per input) and the data types of the arrays (inputs, then
            output) for a key, or ``None`` for the keys whose arrays are always processed by the tiled kernels. The
            function must be the same object for the same key (the kernels are cached by function). If ``None``, no
            array is processed four elements at a time.
        """
        self._lanes = lanes

    def _map(self, *inputs: wp.array, output_dtype: type, key: Hashable) -> wp.array:
        """Apply the element-wise function to arrays of the same shape.

        :param inputs: The input arrays, with the same shape (1D to 3D).
        :param output_dtype: The output data type.
        :param key: The key of the kernels' signature (see :py:meth:`_set_function`), e.g. the inputs' data type.

        :return: The (cached) output array.

        :raises ValueError: If the input arrays' shapes differ, or if they are not on the module's device.
        :raises TypeError: If the key or the number of dimensions is not supported.
        """
        shape = inputs[0].shape
        for input in inputs:
            if input.shape != shape:
                raise ValueError(f"The input arrays must have the same shape (got {shape} and {input.shape})")
            if input.device != self.device:
                raise ValueError(f"The input array is on device {input.device}, expected {self.device}")
        # four elements at a time, only for the supported numbers of dimensions (which other arrays are rejected for)
        if 1 <= len(shape) <= 3:
            if self._packed:
                if all(input.dtype is wp.bool and has_lanes(input) for input in inputs):
                    return self._map_words(inputs, shape)
            elif self._lanes is not None and all(has_lanes(input) for input in inputs):
                lanes = self._lanes(key)
                if lanes is not None:
                    return self._map_lanes(inputs, shape, function=lanes[0], dtypes=lanes[1])
        config = self.config.adapt(shape, self.device)
        # the tiles of exact launches cover the arrays without exceeding them, and skip the bounds checks
        exact = 1 <= len(shape) <= 3 and all(
            size % tile_size == 0 for size, tile_size in zip(shape, getattr(config, f"tile_{len(shape)}d"))
        )
        kernel = self.kernels.select(config=config, key=(len(shape), key, exact))
        # cache output (with the view that the kernels store into)
        output, stored = self.cache.get((shape, output_dtype), lambda: self._allocate(shape, output_dtype))
        # launch kernel
        wp.launch_tiled(
            kernel,
            dim=resolve_dim(config=config, shape=shape, tiled=True),
            inputs=[self._view(index, input) for index, input in enumerate(inputs)],
            outputs=[stored],
            device=self.device,
            block_dim=config.block_dim,
            record_tape=False,
        )
        return output

    def _map_lanes(
        self, inputs: Sequence[wp.array], shape: tuple[int, ...], *, function: wp.Function, dtypes: tuple[type, ...]
    ) -> wp.array:
        # contiguous arrays processed four elements at a time, by a plain-indexed kernel (see lanes_kernel)
        output_dtype = dtypes[-1]
        output, _ = self.cache.get((shape, output_dtype), lambda: self._allocate(shape, output_dtype))
        stored = self.cache.get(("lanes", shape, output_dtype), lambda: lanes_view(output))
        wp.launch(
            lanes_kernel(function, dtypes),
            dim=stored.shape,
            inputs=[self._view(index, input, lanes=True) for index, input in enumerate(inputs)],
            outputs=[stored],
            device=self.device,
            record_tape=False,
        )
        return output

    def _map_words(self, inputs: Sequence[wp.array], shape: tuple[int, ...]) -> wp.array:
        # Boolean arrays processed as uint32 words packing four Booleans (see _set_function)
        words = (inputs[0].size // _LANES,)
        config = self.config.adapt(words, self.device)
        kernel = self.kernels.select(config=config, key=(1, _WORDS, words[0] % config.tile_1d[0] == 0))
        output, _ = self.cache.get((shape, wp.bool), lambda: self._allocate(shape, wp.bool))
        stored = self.cache.get(("lanes", shape, wp.bool), lambda: lanes_view(output))
        wp.launch_tiled(
            kernel,
            dim=resolve_dim(config=config, shape=words, tiled=True),
            inputs=[self._view(index, input, lanes=True) for index, input in enumerate(inputs)],
            outputs=[stored],
            device=self.device,
            block_dim=config.block_dim,
            record_tape=False,
        )
        return output

    def _view(self, index: int, input: wp.array, *, lanes: bool = False) -> wp.array:
        # the array as the kernels process it (see tile_view and lanes_view)
        if input.dtype is not wp.bool and not lanes:
            return input
        # the last view of each input (by input position and kind) is reused while the same array is passed: creating a
        # view costs as much host time as a kernel launch. The views are kept in the module cache (cleared with it, and
        # not reused while it is disabled)
        views = self.cache.get("views", dict)
        key = (input.ptr, input.shape, input.strides, input.dtype)
        cached = views.get((index, lanes))
        if cached is None or cached[0] != key:
            cached = views[(index, lanes)] = (key, lanes_view(input) if lanes else tile_view(input))
        return cached[1]

    def _allocate(self, shape: tuple[int, ...], dtype: type) -> tuple[wp.array, wp.array]:
        output = wp.empty(shape, dtype=dtype, device=self.device)
        return output, tile_view(output)
