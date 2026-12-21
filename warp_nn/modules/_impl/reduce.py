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

"""Reductions of arrays over some of their dimensions, as reductions of the rows of a 2D array.

The rows are reduced by tiles covering whole rows (several rows per thread block, reduced along the tile rows), read
four elements at a time (as 4-vectors) when they can be. Rows too long for a tile are reduced with one thread block per
row.
"""

from typing import Any, Sequence

import dataclasses
import functools
import math

import warp as wp

from warp_nn.modules._impl.kernel_factory import FLOAT_DTYPES
from warp_nn.modules.module import Module
from warp_nn.utils import KernelConfig, copy


_WARP_SIZE = 32
_ELEMENTS_PER_THREAD = 4  # elements of a row that each thread of the block combines (at least), before the block
_LANES = 4  # elements read together from the rows that can be read four elements at a time


def _lanes_dtype(dtype: type) -> type:
    # the 4-vector holding the elements read together
    return wp.types.vector(length=_LANES, dtype=dtype)


REDUCTIONS = ("sum", "max", "min")


@wp.func
def _max(a: Any, b: Any):
    # maximum propagating NaN (as torch.amax and the ONNX reference implementation), unlike wp.max, which returns the
    # other operand. Only NaN differs from itself (integers never do)
    return wp.where(a != a or a > b, a, b)


@wp.func
def _min(a: Any, b: Any):
    # minimum propagating NaN (see _max)
    return wp.where(a != a or a < b, a, b)


@wp.func
def _sum_lanes(x: Any):
    return (x[0] + x[1]) + (x[2] + x[3])


@wp.func
def _max_lanes(x: Any):
    return _max(_max(x[0], x[1]), _max(x[2], x[3]))


@wp.func
def _min_lanes(x: Any):
    return _min(_min(x[0], x[1]), _min(x[2], x[3]))


@wp.func
def _sum_lanes_float32(x: Any):
    return (wp.float32(x[0]) + wp.float32(x[1])) + (wp.float32(x[2]) + wp.float32(x[3]))


@wp.func
def _to_float32(x: Any):
    return wp.float32(x)


_COMBINE_LANES = {"sum": _sum_lanes, "max": _max_lanes, "min": _min_lanes}


@functools.cache
def _combine_function(reduction: str, dtype: type) -> wp.Function:
    # the NaN-propagating maximum or minimum of two floating-point values of a data type, with concrete argument types
    # (captured by closure): tile_reduce cannot call a generic (Any) function
    combine = _max if reduction == "max" else _min

    @wp.func
    def function(a: dtype, b: dtype):
        return wp.static(combine)(a, b)

    return function


def _sums_in_float32(reduction: str, dtype: type) -> bool:
    # float16 sums are accumulated in float32 (as torch does): partial sums can exceed the float16 range (65504) even
    # when the row's sum does not
    return reduction == "sum" and dtype is wp.float16


def _define_tile_kernel(
    *,
    config: KernelConfig,
    reduction: str,
    finish: wp.Function,
    combine: wp.Function | None,
    lanes: bool,
    bounds_check: bool,
    float32: bool,
):
    # reduces each row of the tiles (config.tile_2d, covering whole rows) of a 2D array of rows (of 4-vectors if lanes),
    # accumulating float16 sums in float32 if float32. The maximum and minimum combine the values with combine (see
    # _combine_function)
    tile_rows, tile_cols = config.tile_2d
    size = tile_cols * _LANES if lanes else tile_cols  # elements per row
    if lanes:
        prepare = _sum_lanes_float32 if float32 else _COMBINE_LANES[reduction]
    else:
        prepare = _to_float32 if float32 else None

    if float32:

        @wp.func
        def finish_row(value: Any):
            return wp.float16(wp.static(finish)(value, wp.static(size)))

    else:

        @wp.func
        def finish_row(value: Any):
            return wp.static(finish)(value, wp.static(size))

    @wp.kernel(grid_stride=False, enable_backward=False, module="unique")
    def kernel(input: wp.array2d[Any], output: wp.array1d[Any]):
        i = wp.tid()
        shape = (wp.static(tile_rows), wp.static(tile_cols))
        offset = (i * wp.static(tile_rows), 0)
        tile = wp.tile_load(input, shape=shape, offset=offset, bounds_check=wp.static(bounds_check))
        # the values reduced: the lanes combined (4-vectors), or the elements (in float32 for float16 sums)
        if wp.static(prepare is not None):
            values = wp.tile_map(wp.static(prepare), tile)
        else:
            values = tile
        if wp.static(reduction == "sum"):
            totals = wp.tile_sum(values, axis=1)
        else:
            totals = wp.tile_reduce(wp.static(combine), values, axis=1)
        wp.tile_store(
            output,
            wp.tile_map(wp.static(finish_row), totals),
            offset=(i * wp.static(tile_rows),),
            bounds_check=wp.static(bounds_check),
        )

    return kernel


def _define_block_kernel(*, reduction: str, finish: wp.Function, combine: wp.Function | None, float32: bool):
    # reduces each row of a 2D array with a thread block: every thread reduces a strided slice of the row, then the
    # block reduces the threads' values (float16 sums accumulated in float32 if float32). The maximum and minimum
    # combine the values with combine (see _combine_function)
    @wp.kernel(grid_stride=False, enable_backward=False, module="unique")
    def kernel(input: wp.array2d[Any], output: wp.array1d[Any]):
        i, lane = wp.tid()
        size = input.shape[1]
        # the maximum and minimum start from the row's first element (combining it twice does not change them)
        if wp.static(float32):
            value = wp.float32(0.0)
        elif wp.static(reduction == "sum"):
            value = input.dtype(0)
        else:
            value = input[i, 0]
        for k in range(lane, size, wp.block_dim()):
            if wp.static(float32):
                value += wp.float32(input[i, k])
            elif wp.static(reduction == "sum"):
                value += input[i, k]
            else:
                value = wp.static(combine)(value, input[i, k])
        values = wp.tile(value)
        if wp.static(reduction == "sum"):
            total = wp.tile_sum(values)
        else:
            total = wp.tile_reduce(wp.static(combine), values)
        if lane == 0:
            if wp.static(float32):
                output[i] = wp.float16(wp.static(finish)(total[0], size))
            else:
                output[i] = wp.static(finish)(total[0], size)

    return kernel


def create_reduce_kernels(
    *, config: KernelConfig, reduction: str, finish: wp.Function, dtypes: Sequence[type]
) -> dict[tuple, wp.Kernel]:
    """Create the kernels that reduce each row of a 2D array: ``output[i] = finish(reduction(row), row size)``.

    :param config: The kernel configuration. The tile kernels reduce the rows of tiles of shape ``config.tile_2d``,
        which cover whole rows (of 4-vectors, for the rows read four elements at a time).
    :param reduction: The reduction (``"sum"``, ``"max"`` or ``"min"``).
    :param finish: The Warp function finishing the reduction from its value and the row size, ``(a, n) -> b``.
    :param dtypes: The supported data types.

    :return: The kernels (with signature ``(input: array2d, output: array1d)``), indexed by
        ``("tile", data type, lanes, exact)`` for the tile kernels (launched over the tiles of rows, where ``lanes``
        tells whether the rows are read four elements at a time, and ``exact`` whether the number of rows is a
        multiple of the tile rows: the exact kernels skip the bounds checks), and by ``("block", data type)`` for the
        kernels launched with one thread block per row.
    """
    if reduction not in REDUCTIONS:
        raise ValueError(f"Unsupported reduction: {reduction} (supported: {', '.join(REDUCTIONS)})")
    # kernels sharing a definition (overloaded per data type): the sums, apart from the float16 sums (accumulated in
    # float32), and the integer maximums or minimums (with wp.max or wp.min). The floating-point maximums and minimums
    # propagate NaN with functions of concrete types, so they are defined per data type
    if reduction == "sum":
        groups = [
            (None, float32, [dtype for dtype in dtypes if _sums_in_float32(reduction, dtype) == float32])
            for float32 in sorted({_sums_in_float32(reduction, dtype) for dtype in dtypes})
        ]
    else:
        integers = [dtype for dtype in dtypes if dtype not in FLOAT_DTYPES]
        groups = [(wp.max if reduction == "max" else wp.min, False, integers)] if integers else []
        groups += [(_combine_function(reduction, dtype), False, [dtype]) for dtype in dtypes if dtype not in integers]
    kernels = {}
    for combine, float32, kernel_dtypes in groups:
        for lanes in (False, True):
            for exact in (False, True):
                kernel = _define_tile_kernel(
                    config=config,
                    reduction=reduction,
                    finish=finish,
                    combine=combine,
                    lanes=lanes,
                    bounds_check=not exact,
                    float32=float32,
                )
                for dtype in kernel_dtypes:
                    row_dtype = _lanes_dtype(dtype) if lanes else dtype
                    kernels[("tile", dtype, lanes, exact)] = wp.overload(
                        kernel, [wp.array2d(dtype=row_dtype), wp.array1d(dtype=dtype)]
                    )
        kernel = _define_block_kernel(reduction=reduction, finish=finish, combine=combine, float32=float32)
        for dtype in kernel_dtypes:
            kernels[("block", dtype)] = wp.overload(kernel, [wp.array2d(dtype=dtype), wp.array1d(dtype=dtype)])
    return kernels


def reduce_block_dim(size: int, max_block_dim: int) -> int:
    """The block dimension reducing rows of a size: a warp multiple giving each thread at least a few elements."""
    threads = -(-size // _ELEMENTS_PER_THREAD)
    block_dim = _WARP_SIZE * 2 ** max(0, math.ceil(math.log2(-(-threads // _WARP_SIZE))))
    return max(_WARP_SIZE, min(block_dim, max_block_dim if max_block_dim > 0 else 256))


def _aligned(array: wp.array) -> bool:
    # whether the array's data is aligned to four elements (empty arrays have no data, hence no pointer)
    return array.ptr is not None and array.ptr % (_LANES * wp.types.type_size_in_bytes(array.dtype)) == 0


def _rows_view(array: wp.array, rows: int, cols: int, lanes: bool) -> wp.array:
    # a contiguous array as a 2D array of rows (of 4-vectors if lanes)
    if lanes:
        return wp.array(
            ptr=array.ptr, dtype=_lanes_dtype(array.dtype), shape=(rows, cols), device=array.device, copy=False
        )
    return array.reshape((rows, cols))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _Plan:
    """Launch of a reduction for an input layout (shape, strides, data type and alignment)."""

    kernel: wp.Kernel
    dim: tuple[int, ...]
    block_dim: int
    rows: int
    cols: int  # elements (or 4-vectors, if lanes) per row
    lanes: bool  # whether the rows are read four elements at a time
    perm: tuple[int, ...] | None  # moves the reduced dimensions last (None: they are already last)
    buffer: wp.array | None  # contiguous copy of the input (None: the input or its transposed view is contiguous)
    buffer_rows: wp.array | None  # the buffer as a 2D array of rows
    view: bool  # whether the input is viewed as a 2D array of rows (otherwise it is passed as is)
    output: wp.array  # the reductions, as a 1D array
    result: wp.array  # the reductions, with the output shape


class ReduceModule(Module):
    def __init__(
        self,
        *,
        axes: Sequence[int] | None,
        keepdims: bool,
        reduction: str,
        finish: wp.Function,
        dtypes: Sequence[type],
    ) -> None:
        """Base of the reductions over some dimensions of an array (not differentiable).

        :param axes: The reduced dimensions. Negative values count from the last dimension. If None, all the
            dimensions are reduced.
        :param keepdims: Whether the reduced dimensions are kept with size 1.
        :param reduction: The reduction (``"sum"``, ``"max"`` or ``"min"``).
        :param finish: The Warp function finishing the reduction from its value and the number of reduced elements,
            ``(a, n) -> b``.
        :param dtypes: The supported data types.

        :raises ValueError: If ``axes`` contains duplicated values.
        """
        super().__init__(requires_grad=False)
        self._axes = None if axes is None else tuple(int(axis) for axis in axes)
        if self._axes is not None and len(set(self._axes)) != len(self._axes):
            raise ValueError(f"The axes {self._axes} contain duplicated values")
        self._keepdims = bool(keepdims)
        self._dtypes = tuple(dtypes)
        self.kernels.factory = functools.partial(
            create_reduce_kernels, reduction=reduction, finish=finish, dtypes=self._dtypes
        )
        # runtime variables
        self._output_cache = self.cache.group("output")
        self._input_cache = self.cache.group("input")
        self._plan_cache = self.cache.group("plan")
        self._view_cache = self.cache.group("view")

    @property
    def axes(self) -> tuple[int, ...] | None:
        """The reduced dimensions (``None`` if all the dimensions are reduced)."""
        return self._axes

    @property
    def keepdims(self) -> bool:
        """Whether the reduced dimensions are kept with size 1."""
        return self._keepdims

    def __call__(self, input: wp.array) -> wp.array:
        """Forward pass of the reduction.

        :param input: The input array, with any number of dimensions. It can be non-contiguous.

        :return: The output array, with the reduced dimensions removed (or kept with size 1 if ``keepdims``).

        :raises ValueError: If the input array is not on the module's device, if an axis is out of range, or if a
            reduced dimension is empty.
        :raises TypeError: If the input array's data type is not supported.
        :raises NotImplementedError: If all the dimensions are reduced without ``keepdims`` (scalar outputs).
        """
        if input.device != self.device:
            raise ValueError(f"The input array is on device {input.device}, expected {self.device}")
        # the launch is planned once per input layout: planning costs several kernel launches of host time
        aligned = _aligned(input)
        plan = self._plan_cache.get(
            (input.shape, input.strides, input.dtype, aligned), lambda: self._plan(input, aligned)
        )
        if plan.buffer is not None:
            copy(input.transpose(plan.perm) if plan.perm is not None else input, plan.buffer)
            rows = plan.buffer_rows
        elif plan.view:
            # the last 2D view of the input rows is reused while the same array is passed (creating it costs host time),
            # kept in the module cache (cleared with it, and not reused while it is disabled)
            last = self._view_cache.get("rows", dict)
            key = (input.ptr, input.shape, input.strides, input.dtype)
            if last.get("key") != key:
                view = input.transpose(plan.perm) if plan.perm is not None else input
                last.update(key=key, rows=_rows_view(view, plan.rows, plan.cols, plan.lanes))
            rows = last["rows"]
        else:
            rows = input
        wp.launch_tiled(
            plan.kernel,
            dim=plan.dim,
            inputs=[rows],
            outputs=[plan.output],
            device=self.device,
            block_dim=plan.block_dim,
            record_tape=False,
        )
        return plan.result

    def _plan(self, input: wp.array, aligned: bool) -> _Plan:
        if input.dtype not in self._dtypes:
            names = ", ".join(dtype.__name__ for dtype in self._dtypes)
            raise TypeError(f"Unsupported input: {input.dtype.__name__} arrays (supported: {names})")
        shape = tuple(input.shape)
        ndim = len(shape)
        axes = tuple(range(ndim)) if self._axes is None else self._axes
        if any(not -ndim <= axis < ndim for axis in axes):
            raise ValueError(f"The axes {axes} are out of range for {ndim}D arrays")
        reduced = sorted({axis % ndim for axis in axes})
        if len(reduced) != len(axes):
            raise ValueError(f"The axes {axes} contain duplicated dimensions of {ndim}D arrays")
        kept = [dim for dim in range(ndim) if dim not in reduced]
        rows, size = math.prod(shape[dim] for dim in kept), math.prod(shape[dim] for dim in reduced)
        if size == 0:
            raise ValueError(f"Cannot reduce the empty dimensions {tuple(reduced)} of shape {shape}")
        if self._keepdims:
            output_shape = tuple(1 if dim in reduced else shape[dim] for dim in range(ndim))
        else:
            output_shape = tuple(shape[dim] for dim in kept)
        if not output_shape:
            raise NotImplementedError("Scalar (0D) outputs are not supported: keep the reduced dimensions instead")
        # move the reduced dimensions last, as contiguous rows (copying non-contiguous views)
        perm = (*kept, *reduced)
        perm = perm if perm != tuple(range(ndim)) else None
        view = input.transpose(perm) if perm is not None else input
        buffer = None
        if not view.is_contiguous:
            buffer = self._input_cache.get(
                (tuple(view.shape), input.dtype),
                lambda: wp.empty(view.shape, dtype=input.dtype, device=self.device),
            )
            aligned = _aligned(buffer)
        # rows read four elements at a time if they are aligned to four elements
        lanes = size % _LANES == 0 and aligned
        cols = size // _LANES if lanes else size
        config = self.config.adapt((rows, cols), self.device)
        tile_rows, tile_cols = config.tile_2d
        # tiles of whole warps only: the axis reductions of Warp 1.18 skip elements with a partial warp (block_dim 16)
        if tile_cols >= cols and config.block_dim % _WARP_SIZE == 0:
            # tiles covering whole rows (exactly: the tile columns are the row's)
            config = dataclasses.replace(config, tile_2d=(tile_rows, cols))
            kernel = self.kernels.select(config=config, key=("tile", input.dtype, lanes, rows % tile_rows == 0))
            dim, block_dim = (-(-rows // tile_rows),), config.block_dim
        else:
            # rows too long for a tile: one thread block per row
            lanes, cols = False, size
            kernel = self.kernels.select(config=self.config, key=("block", input.dtype))
            dim, block_dim = (rows,), reduce_block_dim(size, self.config.block_dim)
        buffer_rows = None if buffer is None else _rows_view(buffer, rows, cols, lanes)
        output = self._output_cache.get(
            (rows, input.dtype), lambda: wp.empty(rows, dtype=input.dtype, device=self.device)
        )
        return _Plan(
            kernel=kernel,
            dim=dim,
            block_dim=block_dim,
            rows=rows,
            cols=cols,
            lanes=lanes,
            perm=perm,
            buffer=buffer,
            buffer_rows=buffer_rows,
            # passed as is only if it already is the 2D array of rows (e.g. not a 2D array reduced over both dimensions)
            view=buffer is None and (perm is not None or shape != (rows, size) or lanes),
            output=output,
            result=output.reshape(output_shape),
        )
