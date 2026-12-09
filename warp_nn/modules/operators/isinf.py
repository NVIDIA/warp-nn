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

from typing import Any

import functools

import warp as wp

from warp_nn.modules._impl.elementwise_map import MapModule
from warp_nn.modules._impl.kernel_factory import FLOAT_DTYPES


@functools.cache  # one function per detection setting: the kernels are cached by function
def _create_function(detect_positive: bool, detect_negative: bool):
    @wp.func
    def function(x: Any):
        detected = wp.isinf(x) and (
            (x > x.dtype(0.0) and wp.static(detect_positive)) or (x < x.dtype(0.0) and wp.static(detect_negative))
        )
        return wp.where(detected, wp.uint8(1), wp.uint8(0))

    return function


class IsInf(MapModule):
    def __init__(self, *, detect_positive: bool = True, detect_negative: bool = True) -> None:
        r"""Infinity test (IsInf) operation.

        This class tests element-wise whether a floating-point array holds infinite values, into a Boolean array:

        .. math::

            \text{IsInf}(x) = (x = +\infty \land \text{detect\_positive}) \lor (x = -\infty \land \text{detect\_negative})

        The operation is not differentiable, so the output arrays never require gradients.

        :param detect_positive: Whether positive infinity is detected.
        :param detect_negative: Whether negative infinity is detected.
        """
        super().__init__()
        self._detect_positive = bool(detect_positive)
        self._detect_negative = bool(detect_negative)
        self._set_function(
            _create_function(self._detect_positive, self._detect_negative),
            signatures={dtype: (dtype, wp.bool) for dtype in FLOAT_DTYPES},
        )

    @property
    def detect_positive(self) -> bool:
        """Whether positive infinity is detected."""
        return self._detect_positive

    @property
    def detect_negative(self) -> bool:
        """Whether negative infinity is detected."""
        return self._detect_negative

    def __call__(self, input: wp.array) -> wp.array:
        """Forward pass of the operation.

        :param input: The input array, with up to 3 dimensions (floating-point).

        :return: The Boolean output array, with the same shape as the input array.

        :raises ValueError: If the input array is not on the module's device.
        :raises TypeError: If the input array's data type or number of dimensions is not supported.
        """
        return self._map(input, output_dtype=wp.bool, key=input.dtype)
