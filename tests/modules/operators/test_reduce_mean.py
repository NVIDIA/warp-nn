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
@pytest.mark.parametrize("dtype", [wp.float16, wp.float32, wp.float64], ids=lambda dtype: dtype.__name__)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_forward(capsys, device, dtype, keepdims, axes):
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    if axes is None and not keepdims:
        pytest.skip("scalar outputs are not supported")
    x = _sample(dtype, [3, 4, 5])
    output = nn.ReduceMean(axes, keepdims=keepdims).to(device)(wp.array(x, dtype=dtype, device=device))
    expected = np.mean(x, axis=axes, keepdims=keepdims)
    assert output.dtype == dtype
    np.testing.assert_allclose(output.numpy(), expected, rtol=1e-2 if dtype == wp.float16 else 1e-5)


def test_float16_sums(capsys):
    # the float16 sum of the mean is accumulated and divided in float32: the sum (240000) exceeds float16, the mean does not
    x = np.array([[60000, 60000, 60000, 60000]], dtype=np.float16)
    output = nn.ReduceMean((-1,)).to("cpu")(wp.array(x, dtype=wp.float16, device="cpu"))
    np.testing.assert_array_equal(output.numpy(), np.array([[60000]], dtype=np.float16))


def test_non_contiguous_input(capsys):
    x = _sample(wp.float32, [4, 6])
    view = wp.array(x, device="cpu")[:, ::2]
    output = nn.ReduceMean((0,)).to("cpu")(view)
    np.testing.assert_allclose(output.numpy(), np.mean(x[:, ::2], axis=(0,), keepdims=True), rtol=1e-5)


def test_invalid(capsys):
    with pytest.raises(ValueError, match="duplicated"):
        nn.ReduceMean((1, 1))
    with pytest.raises(ValueError, match="duplicated"):
        nn.ReduceMean((0, -2)).to("cpu")(wp.zeros((2, 2), device="cpu"))
    module = nn.ReduceMean((3,)).to("cpu")
    with pytest.raises(ValueError, match="out of range"):
        module(wp.zeros((2, 2), device="cpu"))
    with pytest.raises(NotImplementedError, match="Scalar"):
        nn.ReduceMean(keepdims=False).to("cpu")(wp.zeros((2, 2), device="cpu"))
