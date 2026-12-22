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

"""Tests of the common implementation of the reduction modules (``ReduceModule``): the layout of the input view, the
regions reduced by the tiled kernels, the reductions defined by the subclasses, and the launches recorded per input
shape."""

import pytest

import functools

import numpy as np
import warp as wp

import warp_nn.nn as nn
from warp_nn.modules._impl.reduce_module import (
    Layout,
    ReduceModule,
    create_reduce_kernels,
    num_blocks,
    split_parts,
    tile_shape,
)
from warp_nn.utils import cache, kernel_config

from .. import utilities


@functools.cache
def _create_product_function(dtype):
    @wp.func
    def function(a: dtype, b: dtype) -> dtype:
        return a * b

    return function


@functools.cache
def _create_root_function(dtype):
    # the geometric mean of a product
    @wp.func
    def function(value: dtype, size: int) -> dtype:
        return wp.pow(value, dtype(1.0) / dtype(size))

    return function


class _Product(ReduceModule):
    # a reduction defined by its subclass alone, whose elements past the reduced ones (read as zero) would be absorbing
    def __init__(self, axes=None, *, keepdims=True, geometric_mean=False):
        super().__init__(
            axes=axes,
            keepdims=keepdims,
            combine=_create_product_function,
            finish=_create_root_function if geometric_mean else None,
            dtypes=(wp.float32, wp.float64),
        )

    def __call__(self, input):
        return self._forward(input)


def _product(x, axis, keepdims):
    return np.prod(x, axis=axis, keepdims=keepdims)


# reductions, and their NumPy reference
_REDUCTIONS = [
    (nn.ReduceSum, np.sum),
    (nn.ReduceMean, np.mean),
    (nn.ReduceMax, np.max),
    (nn.ReduceMin, np.min),
    (_Product, _product),
]
_REDUCTION_IDS = ["sum", "mean", "max", "min", "product"]

# input shapes and reduced axes, with the expected layout on CPU devices (where the reductions are never split)
_CASES = [
    ((6, 40), (-1,), Layout(perm=None, view_shape=(6, 40, 1), parts=1, output_shape=(6, 1))),
    ((3, 3001), (-1,), Layout(perm=None, view_shape=(3, 3001, 1), parts=1, output_shape=(3, 1))),
    ((100, 70), (0,), Layout(perm=None, view_shape=(1, 100, 70), parts=1, output_shape=(1, 70))),
    ((3000, 5), (0,), Layout(perm=None, view_shape=(1, 3000, 5), parts=1, output_shape=(1, 5))),
    ((4, 70, 6), (1,), Layout(perm=None, view_shape=(4, 70, 6), parts=1, output_shape=(4, 1, 6))),
    ((5, 7), None, Layout(perm=None, view_shape=(1, 35, 1), parts=1, output_shape=(1, 1))),
    ((5, 7), (), Layout(perm=None, view_shape=(35, 1, 1), parts=1, output_shape=(5, 7))),
    ((4, 5, 6), (0, 2), Layout(perm=(1, 0, 2), view_shape=(5, 24, 1), parts=1, output_shape=(1, 5, 1))),
    ((40, 3, 50), (2, 0), Layout(perm=(1, 0, 2), view_shape=(3, 2000, 1), parts=1, output_shape=(1, 3, 1))),
    ((2, 3, 4, 5), (1, 3), Layout(perm=(0, 2, 1, 3), view_shape=(8, 15, 1), parts=1, output_shape=(2, 1, 4, 1))),
    ((7,), None, Layout(perm=None, view_shape=(1, 7, 1), parts=1, output_shape=(1,))),
]
_CASE_IDS = [
    "rows",
    "long-rows",
    "columns",
    "long-columns",
    "middle",
    "all",
    "none",
    "non-adjacent",
    "long-non-adjacent",
    "4D-non-adjacent",
    "1D",
]


def _sample(shape, reference=None):
    # few distinct values (exact sums), so that the maximum and minimum also hit equal elements. Products of values
    # close to one (finite, and not absorbed by zeros)
    rng = np.random.default_rng(20261221)
    if reference is _product:
        return rng.uniform(0.99, 1.01, size=shape).astype(np.float32)
    return rng.integers(-4, 5, size=shape).astype(np.float32) / 2


@pytest.mark.parametrize("shape, axes, expected", _CASES, ids=_CASE_IDS)
def test_layout(capsys, shape, axes, expected):
    assert nn.ReduceSum(axes).to("cpu")._layout(shape) == expected


@pytest.mark.parametrize(
    "view_shape, num_sms, expected",
    [
        ((1, 1 << 20, 1), 0, 1),  # no SMs to keep busy (CPU)
        ((128, 4096, 1), 128, 1),  # enough blocks (one per output element)
        ((1, 1 << 20, 1), 128, 128),  # the fewest parts keeping every SM busy
        ((2, 1 << 20, 1), 128, 64),
        ((1, 65536, 64), 76, 64),  # 2 blocks (of 32 columns): 2 * 64 >= 76
        ((1, 3000, 1), 128, 2),  # the most parts of at least a chunk (1024 elements)
        ((1, 100003, 1), 128, 1),  # a prime number of elements
        ((1, 1024, 1), 128, 1),  # a single chunk
        ((1, 8192, 1), 40, 4),  # 8 parts (of a tile of 1024 elements) would share a single block
        ((0, 1 << 20, 1), 128, 1),  # no outputs
        ((1, 99999989, 64), 128, 1),  # a large prime number of elements (of columns)
        ((1, 2 * 50000017, 64), 128, 2),
    ],
)
def test_split_parts(capsys, view_shape, num_sms, expected):
    parts = split_parts(view_shape, 256, num_sms)
    assert parts == expected and view_shape[1] % parts == 0
    outer, size, inner = view_shape
    if parts > 1:
        assert num_blocks((outer * parts, size // parts, inner), 256) > num_blocks(view_shape, 256)


@pytest.mark.parametrize(
    "view_shape, expected",
    [((6, 40, 1), 1), ((65536, 256, 1), 8192), ((1, 3001, 1), 1), ((1, 100, 70), 3), ((0, 4, 1), 0)],
)
def test_num_blocks(capsys, view_shape, expected):
    assert num_blocks(view_shape, 256) == expected


@pytest.mark.parametrize("cls, reference", _REDUCTIONS, ids=_REDUCTION_IDS)
@pytest.mark.parametrize("shape, axes", [((4096, 1024), None), ((65536, 64), (0,)), ((8, 40, 3000), (1, 2))])
def test_parts(capsys, shape, axes, cls, reference):
    # the reductions in parts (two passes), on CUDA devices with SMs to keep busy
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    module = cls(axes).to("cuda")
    layout = module._layout(shape)
    assert layout.parts > 1 and layout.count == np.prod([shape[axis] for axis in (axes or range(len(shape)))])
    x = _sample(shape, reference)
    output = module(wp.array(x, device="cuda"))
    assert output.shape == layout.output_shape
    np.testing.assert_allclose(output.numpy(), reference(x.astype(np.float64), axis=axes, keepdims=True), rtol=1e-4)
    assert len(module.cache.group("parts")) == 1


def test_layout_keepdims(capsys):
    assert nn.ReduceSum((1,), keepdims=False)._layout((4, 5, 6)).output_shape == (4, 6)
    assert nn.ReduceSum((0, 2), keepdims=False)._layout((4, 5, 6)).output_shape == (5,)


@pytest.mark.parametrize(
    "view_shape, expected",
    [
        ((6, 40, 1), (8, 40, 1)),  # the rows fitting in a tile
        ((65536, 256, 1), (8, 256, 1)),  # a row per warp
        ((3, 3001, 1), (1, 3001, 1)),  # rows longer than a tile (loaded by chunks)
        ((1, 100, 70), (1, 100, 32)),  # columns read by a warp
        ((1, 3000, 5), (1, 3000, 8)),
        ((1000, 4, 3), (64, 4, 4)),
        ((35, 1, 1), (64, 1, 1)),  # the outer elements, up to their next power of two
    ],
)
def test_tile_shape(capsys, view_shape, expected):
    assert tile_shape(view_shape, 256) == expected


@pytest.mark.parametrize("cls, reference", _REDUCTIONS, ids=_REDUCTION_IDS)
@pytest.mark.parametrize("shape, axes, expected", _CASES, ids=_CASE_IDS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_forward(capsys, device, shape, axes, expected, cls, reference):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    x = _sample(shape, reference)
    output = cls(axes).to(device)(wp.array(x, device=device))
    assert output.shape == expected.output_shape and output.dtype == wp.float32
    np.testing.assert_allclose(output.numpy(), reference(x, axis=axes, keepdims=True), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("block_dim", [32, 64, 256])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_chunks(capsys, device, block_dim):
    # the reduced elements loaded by chunks of a few elements per thread, and the remaining ones (if any). Beyond 16
    # chunks, Warp does not unroll the loop over the chunks
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    for size in (127, 128, 129, 1000, 3000):
        x = _sample((3, size), _product)
        with kernel_config(block_dim=block_dim):
            module = _Product((-1,)).to(device)
        np.testing.assert_allclose(module(wp.array(x, device=device)).numpy(), _product(x, -1, True), rtol=1e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_finish(capsys, device):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    x = _sample((4, 300), _product).astype(np.float64)
    output = _Product((-1,), geometric_mean=True).to(device)(wp.array(x, dtype=wp.float64, device=device))
    assert output.dtype == wp.float64
    np.testing.assert_allclose(output.numpy(), np.prod(x, axis=-1, keepdims=True) ** (1 / 300), rtol=1e-12)


@pytest.mark.parametrize("shape, axes, expected", _CASES, ids=_CASE_IDS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_inputs_replayed(capsys, device, shape, axes, expected):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    module = nn.ReduceSum(axes).to(device)
    # other input arrays (and a strided view, copied) of the same shape, passed after the launches were recorded
    first, second = _sample(shape), _sample(shape) + 1
    wide = np.concatenate([second, second], axis=-1)
    strided = (slice(None),) * (len(shape) - 1) + (slice(None, None, 2),)  # Warp arrays do not support Ellipsis
    inputs = [
        (first, wp.array(first, device=device)),
        (second, wp.array(second, device=device)),
        (wide[strided], wp.array(wide, device=device)[strided]),
    ]
    for x, input in inputs:
        np.testing.assert_allclose(module(input).numpy(), np.sum(x, axis=axes, keepdims=True), rtol=1e-5)
    # the same launch is replayed for every input of the same shape (with the same output)
    assert len(module.cache.group("launch")) == 1
    assert len(module.cache.group("output")) == 1
    # the reused view of the same array reads its current values
    x, input = inputs[1]
    input.assign(x + 1)
    np.testing.assert_allclose(module(input).numpy(), np.sum(x + 1, axis=axes, keepdims=True), rtol=1e-5)


def test_view_reused(capsys):
    module = nn.ReduceSum((-1,)).to("cpu")
    first, second = wp.zeros((4, 6), device="cpu"), wp.zeros((4, 6), device="cpu")
    layout = module._layout((4, 6))  # rows: read in place
    # the view of the last contiguous input array is reused while the same array is passed
    view = module._view(first, layout)
    assert view.shape == (4, 6, 1) and view.ptr == first.ptr
    assert module._view(first, layout) is view
    assert module._view(second, layout).ptr == second.ptr
    # non-contiguous input arrays are copied at every call, into the same buffer
    strided = wp.zeros((4, 12), device="cpu")[:, ::2]
    buffer_view = module._view(strided, layout)
    assert buffer_view.is_contiguous and buffer_view.ptr != strided.ptr
    assert module._view(strided, layout) is buffer_view
    assert len(module.cache.group("input")) == 1


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_float16_accumulation(capsys, device):
    # float16 sums are accumulated in float32 (the type of the subclass' combine function), within and across the
    # chunks: the partial sums (240000) exceed the float16 range (65504), the results do not
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    for size in (8, 4097, 1 << 16):  # a tile, chunks, and parts (on CUDA devices)
        x = np.zeros((2, size), dtype=np.float16)
        x[:, :4], x[:, -4:] = 60000, -60000
        array = wp.array(x, dtype=wp.float16, device=device)
        for cls in (nn.ReduceSum, nn.ReduceMean):
            output = cls((-1,)).to(device)(array)
            assert output.dtype == wp.float16
            np.testing.assert_array_equal(output.numpy(), np.zeros((2, 1)))


@pytest.mark.parametrize("cls, reference", [_REDUCTIONS[2], _REDUCTIONS[3]], ids=["max", "min"])
@pytest.mark.parametrize("size", [8, 4097], ids=["tile", "chunks"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_nan_propagation(capsys, device, size, cls, reference):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    # NaN in the first, last (remaining elements) or middle chunk of the rows, and of the columns
    x = _sample((4, size))
    x[1, 0] = x[2, -1] = x[3, size // 2] = np.nan
    for axes, values in [((-1,), x), ((0,), np.ascontiguousarray(x.T))]:
        output = cls(axes).to(device)(wp.array(values, device=device))
        np.testing.assert_array_equal(output.numpy(), reference(values, axis=axes, keepdims=True))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_negative_values(capsys, device):
    # the maximum of negative values, and the minimum of positive ones, in tiles that are not full (padded with zeros
    # beyond the outer and inner extents, which are not stored)
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    x = -np.arange(1, 3 * 1001 + 1, dtype=np.float32).reshape(3, 1001)
    for axes in [(-1,), (0,)]:
        output = nn.ReduceMax(axes).to(device)(wp.array(x, device=device))
        np.testing.assert_array_equal(output.numpy(), np.max(x, axis=axes, keepdims=True))
        output = nn.ReduceMin(axes).to(device)(wp.array(-x, device=device))
        np.testing.assert_array_equal(output.numpy(), np.min(-x, axis=axes, keepdims=True))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_integer_reductions(capsys, device):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    x = np.random.default_rng(20261221).integers(-50, 50, size=(3, 3001)).astype(np.int64)
    for cls, reference in [_REDUCTIONS[0], _REDUCTIONS[2], _REDUCTIONS[3]]:
        for axes in [(-1,), (0,)]:
            output = cls(axes).to(device)(wp.array(x, dtype=wp.int64, device=device))
            assert output.dtype == wp.int64
            np.testing.assert_array_equal(output.numpy(), reference(x, axis=axes, keepdims=True))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_empty_outputs(capsys, device):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    for shape, axes in [((0, 4), (-1,)), ((4, 0), (0,)), ((4, 0, 6), (0, 2))]:
        output = nn.ReduceSum(axes).to(device)(wp.empty(shape, device=device))
        assert output.shape == np.sum(np.empty(shape), axis=axes, keepdims=True).shape


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cache_disabled(capsys, device):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    module = nn.ReduceSum((0, 2)).to(device)
    x = _sample((4, 5, 6))
    input = wp.array(x, device=device)
    cache.set_enabled(False)
    try:
        outputs = [module(input) for _ in range(2)]
    finally:
        cache.set_enabled(True)
    assert outputs[0] is not outputs[1] and len(module.cache) == 0
    for output in outputs:
        np.testing.assert_allclose(output.numpy(), np.sum(x, axis=(0, 2), keepdims=True), rtol=1e-5)


@pytest.mark.parametrize(
    "shape, axes", [((4, 5, 6), (-1,)), ((4, 5, 6), (0, 2)), ((64, 128, 128), None)], ids=["view", "copy", "parts"]
)
@pytest.mark.parametrize("recorded", ["before", "during"])
def test_cuda_graph(capsys, recorded, shape, axes):
    if not utilities.is_device_available("cuda"):
        pytest.skip("Device 'cuda' is not available")
    module = nn.ReduceSum(axes).to("cuda")
    x = _sample(shape)
    input = wp.array(x, device="cuda")
    # the launches recorded before the capture are replayed in it, or recorded in it
    if recorded == "before":
        module(input).zero_()
    with wp.ScopedCapture(device="cuda") as capture:
        output = module(input)
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(output.numpy(), np.sum(x, axis=axes, keepdims=True), rtol=1e-5)
    # with other input values, copied into the captured input array
    input.assign(x + 1)
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(output.numpy(), np.sum(x + 1, axis=axes, keepdims=True), rtol=1e-5)


def test_create_reduce_kernels(capsys):
    config = nn.ReduceSum().config
    kernels = create_reduce_kernels(
        config=config, combine=_create_product_function, finish=None, dtypes=(wp.float32, wp.float64)
    )
    # the full reduction and the two passes of the reductions in parts, for the arrays of each data type
    assert set(kernels) == {
        (dtype, kind) for dtype in (wp.float32, wp.float64) for kind in ("full", "partial", "final")
    }
    for (dtype, _), kernel in kernels.items():
        assert [arg.type.dtype for arg in kernel.adj.args if hasattr(arg.type, "dtype")] == [dtype, dtype]
    # (the elements are accumulated in their data type: the final reduction is the full one)
    assert kernels[wp.float32, "final"] is kernels[wp.float32, "full"]
    with pytest.raises(TypeError, match=r"Unsupported input: int32 arrays \(supported: float32, float64\)"):
        kernels[wp.int32, "full"]
    # float16 sums: the parts are reduced into float32
    kernels = create_reduce_kernels(config=config, combine=nn.ReduceSum()._combine, finish=None, dtypes=(wp.float16,))
    partial, final = kernels[wp.float16, "partial"], kernels[wp.float16, "final"]
    assert [arg.type.dtype for arg in partial.adj.args if hasattr(arg.type, "dtype")] == [wp.float16, wp.float32]
    assert [arg.type.dtype for arg in final.adj.args if hasattr(arg.type, "dtype")] == [wp.float32, wp.float16]


def test_invalid_inputs(capsys):
    with pytest.raises(TypeError, match="Unsupported input"):
        nn.ReduceMean((-1,)).to("cpu")(wp.zeros((2, 2), dtype=wp.int32, device="cpu"))
    if wp.is_cuda_available():
        with pytest.raises(ValueError, match="device"):
            nn.ReduceSum((-1,)).to("cpu")(wp.zeros((2, 2), device="cuda"))
