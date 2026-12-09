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


_DTYPES = [wp.float16, wp.float32, wp.float64, wp.int8, wp.int32, wp.uint8, wp.int64, wp.bool]


def _reference(x, dtype):
    if dtype == wp.bool:
        return x != 0
    return x.astype(wp.dtype_to_numpy(dtype))


@pytest.mark.parametrize("target", _DTYPES, ids=lambda dtype: dtype.__name__)
@pytest.mark.parametrize("source", _DTYPES, ids=lambda dtype: dtype.__name__)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_forward(capsys, device, source, target):
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    x = _sample(source, [4, 8])  # whole tiles (the partial tiles of the map kernels are tested by the comparisons)
    if target == wp.uint8 and source != wp.bool:
        x = np.abs(x)  # converting negative values to unsigned integers is undefined
    output = nn.Cast(target).to(device)(wp.array(x, dtype=source, device=device))
    assert output.dtype == target
    np.testing.assert_array_equal(output.numpy(), _reference(x, target))


def test_unsupported(capsys):
    with pytest.raises(TypeError, match="Unsupported data type"):
        nn.Cast(wp.vec3)
    with pytest.raises(TypeError, match="Unsupported input"):
        nn.Cast(wp.float32).to("cpu")(wp.zeros((2,) * 4, device="cpu"))
