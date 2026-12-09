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
# 7 elements per dimension: Booleans processed as bytes; 8: as words packing four Booleans
@pytest.mark.parametrize("size", [7, 8], ids=["bytes", "words"])
@pytest.mark.parametrize("dtype", [wp.bool], ids=lambda dtype: dtype.__name__)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_forward(capsys, device, dtype, size, ndim):
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    a, b = _sample(dtype, [size] * ndim), _sample(dtype, [size] * ndim)
    output = nn.LogicalAnd().to(device)(
        wp.array(a, dtype=dtype, device=device), wp.array(b, dtype=dtype, device=device)
    )
    assert output.dtype == wp.bool
    np.testing.assert_array_equal(output.numpy(), np.logical_and(a, b))


def test_unsupported_input(capsys):
    check_unsupported_input(module=nn.LogicalAnd(), dtype=wp.bool, num_inputs=2)
    # the words packing four Booleans are internal: not listed as supported
    with pytest.raises(TypeError, match=r"arrays of bool\)$"):
        nn.LogicalAnd().to("cpu")(wp.zeros(4, dtype=wp.int32, device="cpu"), wp.zeros(4, dtype=wp.int32, device="cpu"))


def test_mismatched_inputs(capsys):
    check_mismatched_inputs(module=nn.LogicalAnd(), dtype=wp.bool)
