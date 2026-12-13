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


@pytest.mark.parametrize("ndim", [1, 2, 3])
# 7 elements per dimension: partial tiles, elements processed one by one; 8: four elements at a time
# sizes per dimension that are not (7) and are (8) multiples of 4
@pytest.mark.parametrize("size", [7, 8])
@pytest.mark.parametrize("dtype", [wp.float16, wp.float32, wp.int32, wp.bool], ids=lambda dtype: dtype.__name__)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_forward(capsys, device, dtype, size, ndim):
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    condition, a, b = _sample(wp.bool, [size] * ndim), _sample(dtype, [size] * ndim), _sample(dtype, [size] * ndim)
    arrays = [
        wp.array(condition, device=device),
        wp.array(a, dtype=dtype, device=device),
        wp.array(b, dtype=dtype, device=device),
    ]
    output = nn.Where().to(device)(*arrays)
    assert output.dtype == dtype
    np.testing.assert_array_equal(output.numpy(), np.where(condition, a, b))


def test_invalid_inputs(capsys):
    module = nn.Where().to("cpu")
    condition, values = wp.zeros((2, 2), dtype=wp.bool, device="cpu"), wp.zeros((2, 2), device="cpu")
    with pytest.raises(TypeError, match="Unsupported input"):
        module(values, values, values)  # non-Boolean condition
    with pytest.raises(TypeError, match="as condition"):
        module(values, condition, condition)  # non-Boolean condition, Boolean arrays to select from
    with pytest.raises(TypeError, match="same data type"):
        module(condition, values, wp.zeros((2, 2), dtype=wp.int32, device="cpu"))
    with pytest.raises(ValueError, match="same shape"):
        module(condition, values, wp.zeros((2, 1), device="cpu"))
