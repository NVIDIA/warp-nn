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

"""Base class of the reduction modules (:py:class:`ReduceModule`), applying the tiled kernels of
:py:func:`create_reduce_kernels` over some dimensions of the input.

The reduction is defined by the subclasses, with Warp functions that combine two values (``tile_reduce`` and
``tile_map`` reduce the elements with it) and, optionally, finish the reduction from its value and the number of
reduced elements (e.g. dividing the sum by it, for the mean).

The input is viewed as a 3D ``(outer, size, inner)`` array (see :py:class:`Layout`), whose middle dimension is reduced
into the ``(outer, inner)`` view of the output:

- if the reduced dimensions are adjacent, the (contiguous) input is viewed as is: e.g. the reductions over the leading
  dimensions read the columns of the reduced elements, without transposing the input.
- otherwise, the reduced dimensions are moved last, and the input is copied into a contiguous buffer (as are the
  non-contiguous inputs).

Each thread block reduces a ``(tile_outer, size, tile_inner)`` region of the view (the configuration's ``tile_3d``),
loading it by tiles of whole chunks of the reduced elements, and a tile of the remaining ones. The tiles never extend
beyond the reduced elements: ``tile_load`` reads the elements past the array's extent as zero, which is not neutral
for every reduction (e.g. the maximum of negative values). The kernels are therefore specialized on the number of
reduced elements: the first reduction of each number of elements defines (and compiles) its kernels.

The reductions that would be reduced by fewer thread blocks than the device has SMs (e.g. of the whole input) are
reduced in two passes (see :py:func:`split_parts`): the reduced elements are split into equal parts, reduced (in the
accumulated data type) into a buffer, whose parts are then reduced and finished.

The launches are recorded once per input shape and data type (see :py:class:`~warp_nn.utils.launch.KernelLauncher`).
"""

from typing import Any, Callable, Sequence

import dataclasses
import functools
import math

import warp as wp

from warp_nn.modules.module import Module
from warp_nn.utils import KernelConfig, KernelLauncher, copy


_WARP_SIZE = 32
_ELEMENTS_PER_THREAD = 4  # the elements of each tile per thread of the block


def _max_tile_elements(block_dim: int) -> int:
    """The most elements of the tiles loaded by a thread block (a few per thread)."""
    return block_dim * _ELEMENTS_PER_THREAD


def _chunk(tile: tuple[int, int, int], block_dim: int) -> int:
    """The reduced elements of each tile loaded by the thread blocks reducing ``(tile_outer, size, tile_inner)``
    regions: as many as fit in a tile, up to all of them."""
    tile_outer, size, tile_inner = tile
    return min(size, max(1, _max_tile_elements(block_dim) // (tile_outer * tile_inner)))


def _ceil_pow2(n: int) -> int:
    """The smallest power of two not less than ``n`` (1 for ``n <= 1``)."""
    return 1 << max(0, n - 1).bit_length()


def _accumulator(combine: wp.Function) -> type:
    """The data type in which a combine function accumulates the values: the type of its arguments."""
    return next(iter(combine.input_types.values()))


@wp.func
def _keep(value: Any, size: int):
    return value


def define_reduce_kernel(
    *, config: KernelConfig, combine: wp.Function, finish: wp.Function | None, input_dtype: type, output_dtype: type
) -> wp.Kernel:
    """Define the tiled kernel that reduces the middle dimension of a 3D array.

    Each thread block reduces a ``config.tile_3d`` region ``(tile_outer, size, tile_inner)`` of the input array into
    the corresponding ``(tile_outer, tile_inner)`` tile of the output array (``size`` is the number of reduced
    elements): the regions beyond the outer and inner extents are padded (with zeros, which are reduced but not
    stored), the reduced elements are not.

    :param config: The kernel configuration (the reduced regions, the block dimension and the ``wp.kernel`` arguments).
    :param combine: The Warp function combining two values, ``(a, b) -> c``, with concrete argument types: the type in
        which the values are accumulated (the elements are converted to it).
    :param finish: The Warp function finishing the reduction from its value and the number of reduced elements (the
        kernel's ``count`` argument), ``(value, count) -> value`` (e.g. the mean of a sum). If None, the reduction is
        its value.
    :param input_dtype: The data type of the input array.
    :param output_dtype: The data type of the output array (the finished reductions are converted to it).

    :return: The kernel, with signature ``(input: array3d, count: int, output: array2d)``.
    """
    tile_outer, size, tile_inner = config.tile_3d
    # chunks of the reduced elements that fit in a tile, and the remaining elements
    chunk = _chunk(config.tile_3d, config.block_dim)
    num_chunks, remainder = divmod(size, chunk)
    accumulator = _accumulator(combine)

    finish = finish or _keep

    @wp.kernel(module="unique", **{**config.kernel_kwargs, "enable_backward": False})
    def kernel(input: wp.array3d[input_dtype], count: int, output: wp.array2d[output_dtype]):
        i, j = wp.tid()
        outer = i * wp.static(tile_outer)
        inner = j * wp.static(tile_inner)
        shape = (wp.static(tile_outer), wp.static(chunk), wp.static(tile_inner))
        # the chunks combined element-wise (without synchronizing the block), then reduced once
        tile = wp.tile_astype(wp.tile_load(input, shape=shape, offset=(outer, 0, inner)), accumulator)
        for k in range(1, wp.static(num_chunks)):
            other = wp.tile_load(input, shape=shape, offset=(outer, k * wp.static(chunk), inner))
            tile = wp.tile_map(wp.static(combine), tile, wp.tile_astype(other, accumulator))
        values = wp.tile_reduce(wp.static(combine), tile, axis=1)
        # the remaining elements
        if wp.static(remainder > 0):
            rest_shape = (wp.static(tile_outer), wp.static(remainder), wp.static(tile_inner))
            rest = wp.tile_load(input, shape=rest_shape, offset=(outer, wp.static(num_chunks * chunk), inner))
            rest_values = wp.tile_reduce(wp.static(combine), wp.tile_astype(rest, accumulator), axis=1)
            values = wp.tile_map(wp.static(combine), values, rest_values)
        # finish the reductions (from their value and size), converted to the output data type
        counts = wp.tile_full(shape=(wp.static(tile_outer), wp.static(tile_inner)), value=count, dtype=int)
        finished = wp.tile_map(wp.static(finish), values, counts)
        wp.tile_store(output, wp.tile_astype(finished, output_dtype), offset=(outer, inner))

    return kernel


class ReduceKernels(dict):
    """Kernels indexed by ``(data type, kind)`` (see :py:func:`create_reduce_kernels`), raising TypeError for
    unsupported inputs."""

    def __missing__(self, key: tuple[type, str]):
        supported = ", ".join(dict.fromkeys(dtype.__name__ for dtype, _ in self))
        raise TypeError(f"Unsupported input: {key[0].__name__} arrays (supported: {supported})")


def create_reduce_kernels(
    *,
    config: KernelConfig,
    combine: Callable[[type], wp.Function],
    finish: Callable[[type], wp.Function] | None,
    dtypes: Sequence[type],
) -> ReduceKernels:
    """Create the tiled kernels of a reduction (see :py:func:`define_reduce_kernel`), for all the supported data types.

    :param config: The kernel configuration (the reduced regions, the block dimension and the ``wp.kernel`` arguments).
    :param combine: A callable returning the Warp function combining two values, for a data type.
    :param finish: A callable returning the Warp function finishing the reduction, for a data type (None if the
        reduction is its value).
    :param dtypes: The supported data types.

    :return: The kernels, indexed by ``(data type, kind)``: the ``"full"`` reduction of arrays of the data type, and the
        two passes of the reductions in parts, the ``"partial"`` reduction of the parts (not finished, in the
        accumulated data type) and the ``"final"`` reduction of their results (the same kernel as the full reduction if
        the elements are accumulated in their data type). Indexing unsupported data types raises TypeError.
    """
    kernels = ReduceKernels()
    for dtype in dtypes:
        dtype_combine = combine(dtype)
        dtype_finish = finish(dtype) if finish else None
        accumulator = _accumulator(dtype_combine)
        kernels[dtype, "full"] = define_reduce_kernel(
            config=config, combine=dtype_combine, finish=dtype_finish, input_dtype=dtype, output_dtype=dtype
        )
        kernels[dtype, "partial"] = define_reduce_kernel(
            config=config, combine=dtype_combine, finish=None, input_dtype=dtype, output_dtype=accumulator
        )
        kernels[dtype, "final"] = (
            kernels[dtype, "full"]
            if accumulator is dtype
            else define_reduce_kernel(
                config=config, combine=dtype_combine, finish=dtype_finish, input_dtype=accumulator, output_dtype=dtype
            )
        )
    return kernels


def tile_shape(view_shape: tuple[int, int, int], block_dim: int) -> tuple[int, int, int]:
    """The ``(tile_outer, size, tile_inner)`` regions of an ``(outer, size, inner)`` view reduced by each thread block.

    The regions cover all the reduced elements of up to a warp of inner elements (consecutive in memory, read
    together). The reductions that fit in a tile have at least one outer element per warp of the block (``tile_reduce``
    reduces up to 256 elements per output element with a warp), or as many as fit. The longer ones have a single outer
    element: the whole block reduces it.
    """
    outer, size, inner = view_shape
    max_elements = _max_tile_elements(block_dim)
    tile_inner = min(_ceil_pow2(inner), _WARP_SIZE)
    if size * tile_inner > max_elements:
        return 1, size, tile_inner
    warps = max(1, block_dim // _WARP_SIZE)
    tile_outer = max(1, warps // tile_inner, max_elements // (size * tile_inner))
    return min(_ceil_pow2(outer), tile_outer), size, tile_inner


def _divisors(n: int, low: int, high: int) -> list[int]:
    """The divisors of ``n`` between ``low`` and ``high`` (included), in increasing order."""
    pairs = (divisor for d in range(1, math.isqrt(n) + 1) if n % d == 0 for divisor in (d, n // d))
    return sorted({divisor for divisor in pairs if low <= divisor <= high})


def num_blocks(view_shape: tuple[int, int, int], block_dim: int) -> int:
    """The number of thread blocks reducing an ``(outer, size, inner)`` view (see :py:func:`tile_shape`)."""
    outer, _, inner = view_shape
    tile_outer, _, tile_inner = tile_shape(view_shape, block_dim)
    return math.ceil(outer / tile_outer) * math.ceil(inner / tile_inner)


def split_parts(view_shape: tuple[int, int, int], block_dim: int, num_sms: int) -> int:
    """The number of equal parts in which the reduced elements of an ``(outer, size, inner)`` view are split.

    The view is reduced in a single pass (one part) if it is empty, or if there are at least as many thread blocks
    (see :py:func:`num_blocks`) as the device's ``num_sms`` SMs (0 on CPU devices, which have no SMs to keep busy).
    Otherwise, the reduced elements are split into the fewest parts whose ``(outer * parts, size / parts, inner)``
    view keeps every SM busy (or that has the most blocks, if none does), among the divisors of their number that
    leave at least a chunk of elements in each part: one part if none has more blocks (e.g. for a prime number of
    elements).
    """
    outer, size, inner = view_shape
    blocks = num_blocks(view_shape, block_dim)
    if blocks == 0 or blocks >= num_sms:
        return 1
    best, best_blocks = 1, blocks
    for parts in _divisors(size, 2, size // _chunk(tile_shape(view_shape, block_dim), block_dim)):
        # (the parts may share thread blocks: e.g. the rows that fit in a tile)
        parts_blocks = num_blocks((outer * parts, size // parts, inner), block_dim)
        if parts_blocks > best_blocks:
            best, best_blocks = parts, parts_blocks
            if parts_blocks >= num_sms:
                break
    return best


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Layout:
    """3D view of the input array of a reduction module (see the module's documentation)."""

    perm: tuple[int, ...] | None  # moves the (non-adjacent) reduced dimensions last (None: they stay in place)
    view_shape: tuple[int, int, int]  # (outer * parts, size / parts, inner): the middle dimension is reduced
    parts: int  # the parts of the reduced elements, reduced separately and then together (1: in a single pass)
    output_shape: tuple[int, ...]

    @property
    def count(self) -> int:
        """The number of elements of each reduction."""
        return self.view_shape[1] * self.parts

    @property
    def parts_shape(self) -> tuple[int, int, int]:
        """The ``(outer, parts, inner)`` view of the reductions of the parts."""
        outer, _, inner = self.view_shape
        return outer // self.parts, self.parts, inner


class ReduceModule(Module):
    def __init__(
        self,
        *,
        axes: Sequence[int] | None,
        keepdims: bool,
        combine: Callable[[type], wp.Function],
        finish: Callable[[type], wp.Function] | None = None,
        dtypes: Sequence[type],
    ) -> None:
        """Base of the reductions over some dimensions of the input (not differentiable).

        Subclasses pass the Warp functions of their reduction to the constructor, and call :py:meth:`_forward` in their
        forward pass. ``tile_reduce`` cannot call generic (``Any``) functions: the functions have concrete argument
        types (one function per data type).

        :param axes: The reduced dimensions. Negative values count from the last dimension. If None, all the
            dimensions are reduced.
        :param keepdims: Whether the reduced dimensions are kept with size 1.
        :param combine: A callable returning, for a data type, the Warp function combining two values,
            ``(a: T, b: T) -> T``, where ``T`` is the type in which the values are accumulated (e.g. float32 for
            float16 sums).
        :param finish: A callable returning, for a data type, the Warp function finishing the reduction from its value
            and the number of reduced elements, ``(value: T, size: int) -> T`` (e.g. the mean of a sum). If None, the
            reduction is its value. The result is converted to the data type.
        :param dtypes: The supported data types.

        :raises ValueError: If ``axes`` contains duplicated values.
        """
        super().__init__(requires_grad=False)
        self._axes = None if axes is None else tuple(int(axis) for axis in axes)
        if self._axes is not None and len(set(self._axes)) != len(self._axes):
            raise ValueError(f"The axes {self._axes} contain duplicated values")
        self._keepdims = bool(keepdims)
        self._combine = combine
        self.kernels.factory = functools.partial(create_reduce_kernels, combine=combine, finish=finish, dtypes=dtypes)
        # runtime variables
        self._output_cache = self.cache.group("output")
        self._input_cache = self.cache.group("input")
        self._layout_cache = self.cache.group("layout")
        self._launch_cache = self.cache.group("launch")
        self._view_cache = self.cache.group("view")
        self._parts_cache = self.cache.group("parts")

    @property
    def axes(self) -> tuple[int, ...] | None:
        """The reduced dimensions (``None`` if all the dimensions are reduced)."""
        return self._axes

    @property
    def keepdims(self) -> bool:
        """Whether the reduced dimensions are kept with size 1."""
        return self._keepdims

    def _layout(self, shape: tuple[int, ...]) -> Layout:
        """The layout of the view of an input array with the given shape.

        It is called once per input shape (unless the cache is disabled).

        :raises ValueError: If an axis is out of range, if axes refer to the same dimension, or if a reduced dimension
            is empty.
        :raises NotImplementedError: If all the dimensions are reduced without ``keepdims`` (scalar outputs).
        """
        ndim = len(shape)
        axes = tuple(range(ndim)) if self._axes is None else self._axes
        if any(not -ndim <= axis < ndim for axis in axes):
            raise ValueError(f"The axes {axes} are out of range for {ndim}D arrays")
        reduced = sorted({axis % ndim for axis in axes})
        if len(reduced) != len(axes):
            raise ValueError(f"The axes {axes} contain duplicated dimensions of {ndim}D arrays")
        size = math.prod(shape[dim] for dim in reduced)
        if size == 0:
            raise ValueError(f"Cannot reduce the empty dimensions {tuple(reduced)} of shape {shape}")
        if self._keepdims:
            output_shape = tuple(1 if dim in reduced else shape[dim] for dim in range(ndim))
        else:
            output_shape = tuple(shape[dim] for dim in range(ndim) if dim not in reduced)
        if not output_shape:
            raise NotImplementedError("Scalar (0D) outputs are not supported: keep the reduced dimensions instead")
        if not reduced:
            return Layout(perm=None, view_shape=(math.prod(shape), 1, 1), parts=1, output_shape=output_shape)
        first, last = reduced[0], reduced[-1]
        if last - first + 1 == len(reduced):
            # adjacent reduced dimensions, between the outer and inner dimensions
            perm = None
            outer, inner = math.prod(shape[:first]), math.prod(shape[last + 1 :])
        else:
            kept = [dim for dim in range(ndim) if dim not in reduced]
            perm = (*kept, *reduced)
            outer, inner = math.prod(shape[dim] for dim in kept), 1
        # the reduced elements split into parts (reduced in two passes) to keep the device busy
        num_sms = self.device.sm_count if self.device.is_cuda else 0
        parts = split_parts((outer, size, inner), self.config.block_dim, num_sms)
        view_shape = (outer * parts, size // parts, inner)
        return Layout(perm=perm, view_shape=view_shape, parts=parts, output_shape=output_shape)

    def _launchers(self, layout: Layout, dtype: type) -> tuple[KernelLauncher, KernelLauncher | None]:
        """The launchers reducing the input arrays with the given layout and data type: the reduction (of the parts, if
        any), and the reduction of the parts (None if in a single pass).

        :raises TypeError: If the data type is not supported.
        """
        if layout.parts == 1:
            return self._launcher(layout.view_shape, dtype, "full"), None
        return self._launcher(layout.view_shape, dtype, "partial"), self._launcher(layout.parts_shape, dtype, "final")

    def _launcher(self, view_shape: tuple[int, int, int], dtype: type, kind: str) -> KernelLauncher:
        """The launcher of a kind of kernel (see :py:func:`create_reduce_kernels`) reducing an ``(outer, size, inner)``
        view of a data type: the module's configuration with the regions reduced by each thread block selects it."""
        outer, _, inner = view_shape
        tile = tile_shape(view_shape, self.config.block_dim)
        config = dataclasses.replace(self.config, tile_3d=tile)
        return KernelLauncher(
            self.kernels.select(config=config, key=(dtype, kind)),
            dim=(math.ceil(outer / tile[0]), math.ceil(inner / tile[2])),
            device=self.device,
            block_dim=config.block_dim,
            tiled=True,
        )

    def _allocate_parts(self, layout: Layout, dtype: type) -> tuple[wp.array, wp.array]:
        """Allocate the reductions of the parts (in the accumulated data type), and their 3D view."""
        outer, _, inner = layout.view_shape
        parts = wp.empty((outer, inner), dtype=_accumulator(self._combine(dtype)), device=self.device)
        return parts, parts.reshape(layout.parts_shape)

    def _allocate_buffer(self, shape: tuple[int, ...], layout: Layout, dtype: type) -> tuple[wp.array, wp.array]:
        """Allocate the contiguous copy of the (permuted) input array, with the given shape, and its 3D view."""
        buffer = wp.empty(shape, dtype=dtype, device=self.device)
        return buffer, buffer.reshape(layout.view_shape)

    def _allocate_output(self, layout: Layout, dtype: type) -> tuple[wp.array, wp.array]:
        """Allocate the output array and its ``(outer, inner)`` view, for the given layout."""
        outer, _, inner = layout.parts_shape
        output = wp.empty(layout.output_shape, dtype=dtype, device=self.device)
        return output, output.reshape((outer, inner))

    def _view(self, input: wp.array, layout: Layout) -> wp.array:
        """Get the 3D view of the input array, copying it into a contiguous buffer if needed.

        The view of a contiguous input array is reused while the same array is passed (creating it costs host time).
        """
        last = self._view_cache.get("last", dict)
        if last.get("input") is input:
            return last["view"]
        array = input.transpose(layout.perm) if layout.perm is not None else input
        if array.is_contiguous:
            view = array.reshape(layout.view_shape)
            last.update(input=input, view=view)
            return view
        buffer, view = self._input_cache.get(
            (array.shape, array.dtype), lambda: self._allocate_buffer(array.shape, layout, array.dtype)
        )
        copy(array, buffer)
        return view

    def _forward(self, input: wp.array) -> wp.array:
        """Reduce the input array.

        :param input: The input array, with up to 4 dimensions. It can be non-contiguous.

        :return: The (cached) output array, with the reduced dimensions removed (or kept with size 1 if ``keepdims``).

        :raises ValueError: If the input array is not on the module's device, if an axis is out of range, or if a
            reduced dimension is empty.
        :raises TypeError: If the input array's data type is not supported.
        :raises NotImplementedError: If all the dimensions are reduced without ``keepdims`` (scalar outputs).
        """
        if input.device is not self.device and input.device != self.device:
            raise ValueError(f"The input array is on device {input.device}, expected {self.device}")
        shape, dtype = input.shape, input.dtype
        # cache layout (laying out the input validates its shape), launchers and output
        layout = self._layout_cache.get(shape, lambda: self._layout(shape))
        launcher, parts_launcher = self._launch_cache.get((shape, dtype), lambda: self._launchers(layout, dtype))
        output, output_view = self._output_cache.get((shape, dtype), lambda: self._allocate_output(layout, dtype))
        # launch kernels (the reduction of the parts, if any, then of their results)
        view = self._view(input, layout)
        if parts_launcher is None:
            launcher(inputs=(view, layout.count), outputs=(output_view,), record_tape=False)
        else:
            parts, parts_view = self._parts_cache.get((shape, dtype), lambda: self._allocate_parts(layout, dtype))
            launcher(inputs=(view, layout.count), outputs=(parts,), record_tape=False)
            parts_launcher(inputs=(parts_view, layout.count), outputs=(output_view,), record_tape=False)
        return output
