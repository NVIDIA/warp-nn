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
@pytest.mark.parametrize("dtype", [wp.float32, wp.int32], ids=lambda dtype: dtype.__name__)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_forward(capsys, device, dtype, keepdims, axes):
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    if axes is None and not keepdims:
        pytest.skip("scalar outputs are not supported")
    x = _sample(dtype, [3, 4, 5])
    output = nn.ReduceMin(axes, keepdims=keepdims).to(device)(wp.array(x, dtype=dtype, device=device))
    expected = np.min(x, axis=axes, keepdims=keepdims)
    assert output.dtype == dtype
    np.testing.assert_allclose(output.numpy(), expected, rtol=1e-2 if dtype == wp.float16 else 1e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_long_rows(capsys, device):
    # rows too long for a tile, reduced with one thread block per row
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    x = _sample(wp.float32, [2, 3001])
    output = nn.ReduceMin((-1,)).to(device)(wp.array(x, device=device))
    np.testing.assert_allclose(output.numpy(), np.min(x, axis=-1, keepdims=True), rtol=1e-5)


@pytest.mark.parametrize("size", [8, 7, 3001], ids=["lanes", "tiles", "blocks"])
@pytest.mark.parametrize("dtype", [wp.float32, wp.float16], ids=lambda dtype: dtype.__name__)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_nan_propagation(capsys, device, dtype, size):
    # rows with NaN (first, last or middle element) reduce to NaN, as in torch.amin and the ONNX reference: rows read
    # four elements at a time, tiles of whole rows, and rows too long for a tile (one thread block per row)
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    x = _sample(dtype, [4, size])
    x[1, 0] = x[2, -1] = x[3, size // 2] = np.nan
    output = nn.ReduceMin((-1,), keepdims=False).to(device)(wp.array(x, dtype=dtype, device=device))
    np.testing.assert_array_equal(output.numpy(), np.min(x, axis=-1))


def test_non_contiguous_input(capsys):
    x = _sample(wp.float32, [4, 6])
    view = wp.array(x, device="cpu")[:, ::2]
    output = nn.ReduceMin((0,)).to("cpu")(view)
    np.testing.assert_allclose(output.numpy(), np.min(x[:, ::2], axis=(0,), keepdims=True), rtol=1e-5)


def test_invalid(capsys):
    with pytest.raises(ValueError, match="duplicated"):
        nn.ReduceMin((1, 1))
    with pytest.raises(ValueError, match="duplicated"):
        nn.ReduceMin((0, -2)).to("cpu")(wp.zeros((2, 2), device="cpu"))
    module = nn.ReduceMin((3,)).to("cpu")
    with pytest.raises(ValueError, match="out of range"):
        module(wp.zeros((2, 2), device="cpu"))
    with pytest.raises(NotImplementedError, match="Scalar"):
        nn.ReduceMin(keepdims=False).to("cpu")(wp.zeros((2, 2), device="cpu"))
