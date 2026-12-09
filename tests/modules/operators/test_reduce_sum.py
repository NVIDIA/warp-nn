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

import pytest

import numpy as np
import warp as wp

import warp_nn.nn as nn

from ...utilities import is_device_available
from .common import check_mismatched_inputs, check_unsupported_input


_RNG = np.random.default_rng(20261201)


def _sample(dtype, shape):
    if dtype == wp.bool:
        return _RNG.integers(0, 2, size=shape).astype(np.bool_)
    np_dtype = np.dtype(wp.dtype_to_numpy(dtype))
    if np.issubdtype(np_dtype, np.integer):
        low = 0 if np.issubdtype(np_dtype, np.unsignedinteger) else -50
        return _RNG.integers(low, 50, size=shape).astype(np_dtype)
    # few distinct values, so that comparisons also hit equal elements
    return _RNG.integers(-4, 5, size=shape).astype(np_dtype) / np_dtype.type(2)


@pytest.mark.parametrize("axes", [None, (0,), (-1,), (0, 2)], ids=str)
@pytest.mark.parametrize("keepdims", [True, False])
@pytest.mark.parametrize("dtype", [wp.float32, wp.float64, wp.int32], ids=lambda dtype: dtype.__name__)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_forward(capsys, device, dtype, keepdims, axes):
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    if axes is None and not keepdims:
        pytest.skip("scalar outputs are not supported")
    x = _sample(dtype, [3, 4, 5])
    output = nn.ReduceSum(axes, keepdims=keepdims).to(device)(wp.array(x, dtype=dtype, device=device))
    expected = np.sum(x, axis=axes, keepdims=keepdims)
    assert output.dtype == dtype
    np.testing.assert_allclose(output.numpy(), expected, rtol=1e-2 if dtype == wp.float16 else 1e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_long_rows(capsys, device):
    # rows too long for a tile, reduced with one thread block per row
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    x = _sample(wp.float32, [2, 3001])
    output = nn.ReduceSum((-1,)).to(device)(wp.array(x, device=device))
    np.testing.assert_allclose(output.numpy(), np.sum(x, axis=-1, keepdims=True), rtol=1e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_2d_input_rows(capsys, device):
    # a 2D input reduced over both dimensions (one row) or over none (one element per row) is viewed as its rows
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    for shape, axes in [((2, 3001), None), ((2, 3), None), ((2, 2), ())]:
        x = _sample(wp.float32, shape)
        output = nn.ReduceSum(axes).to(device)(wp.array(x, device=device))
        np.testing.assert_allclose(output.numpy(), np.sum(x, axis=axes, keepdims=True), rtol=1e-5)


def test_empty_input(capsys):
    # an empty kept dimension gives an empty output, an empty reduced dimension cannot be reduced
    assert nn.ReduceSum((-1,)).to("cpu")(wp.empty((0, 4), device="cpu")).shape == (0, 1)
    with pytest.raises(ValueError, match="empty"):
        nn.ReduceSum((0,)).to("cpu")(wp.empty((0, 4), device="cpu"))


def test_reinterpreted_input(capsys):
    # the same memory, shape and strides with another data type (the rows view of the first call is not reused)
    module = nn.ReduceSum((-1,)).to("cpu")
    x = np.array([[0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.float32)
    array = wp.array(x, device="cpu")
    np.testing.assert_allclose(module(array).numpy(), np.sum(x, axis=-1, keepdims=True))
    expected = np.sum(x.view(np.int32), axis=-1, keepdims=True)
    np.testing.assert_array_equal(module(array.view(wp.int32)).numpy(), expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_float16_sums(capsys, device):
    # float16 sums are accumulated in float32: partial sums beyond the float16 range (65504) do not overflow
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    # rows longer than a tile are reduced by blocks of 256 threads: one thread adds the four 60000 (and another the
    # four -60000), whose sum overflows float16
    long_row = np.zeros(3001)
    long_row[[0, 256, 512, 768]], long_row[[1, 257, 513, 769]] = 60000, -60000
    # rows read as 4-vectors, rows of elements, and rows longer than a tile (one thread block per row)
    for row in ([-60000, 0, 60000, 60000], [60000, 60000, -60000], long_row):
        x = np.array([row], dtype=np.float16)
        output = nn.ReduceSum((-1,)).to(device)(wp.array(x, dtype=wp.float16, device=device))
        assert output.dtype == wp.float16
        np.testing.assert_array_equal(output.numpy(), np.sum(x.astype(np.float32), axis=-1, keepdims=True))


def test_non_contiguous_input(capsys):
    x = _sample(wp.float32, [4, 6])
    view = wp.array(x, device="cpu")[:, ::2]
    output = nn.ReduceSum((0,)).to("cpu")(view)
    np.testing.assert_allclose(output.numpy(), np.sum(x[:, ::2], axis=(0,), keepdims=True), rtol=1e-5)


def test_invalid(capsys):
    with pytest.raises(ValueError, match="duplicated"):
        nn.ReduceSum((1, 1))
    with pytest.raises(ValueError, match="duplicated"):
        nn.ReduceSum((0, -2)).to("cpu")(wp.zeros((2, 2), device="cpu"))
    module = nn.ReduceSum((3,)).to("cpu")
    with pytest.raises(ValueError, match="out of range"):
        module(wp.zeros((2, 2), device="cpu"))
    with pytest.raises(NotImplementedError, match="Scalar"):
        nn.ReduceSum(keepdims=False).to("cpu")(wp.zeros((2, 2), device="cpu"))
