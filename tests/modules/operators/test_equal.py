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
from .common import check_mismatched_inputs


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
@pytest.mark.parametrize("dtype", [wp.float32, wp.int32, wp.bool], ids=lambda dtype: dtype.__name__)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_forward(capsys, device, dtype, size, ndim):
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    a, b = _sample(dtype, [size] * ndim), _sample(dtype, [size] * ndim)
    output = nn.Equal().to(device)(wp.array(a, dtype=dtype, device=device), wp.array(b, dtype=dtype, device=device))
    assert output.dtype == wp.bool
    np.testing.assert_array_equal(output.numpy(), np.equal(a, b))


def test_unsupported_input(capsys):
    module = nn.Equal().to("cpu")
    # data type not supported by the operation, and unsupported number of dimensions
    for shape, dtype in [((2, 2), wp.vec3), ((2,) * 4, wp.float32)]:
        with pytest.raises(TypeError, match="Unsupported input"):
            module(wp.zeros(shape, dtype=dtype, device="cpu"), wp.zeros(shape, dtype=dtype, device="cpu"))
    # the supported data types (e.g. uint32) are listed in the error message
    with pytest.raises(TypeError, match="uint32"):
        module(wp.zeros((2, 2), dtype=wp.vec3, device="cpu"), wp.zeros((2, 2), dtype=wp.vec3, device="cpu"))


def test_mismatched_inputs(capsys):
    check_mismatched_inputs(module=nn.Equal(), dtype=wp.float32)
