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

import warp as wp

from warp_nn.modules._impl.elementwise_map import MapModule
from warp_nn.modules._impl.kernel_factory import FLOAT_DTYPES, INT_DTYPES


_SUPPORTED = (*FLOAT_DTYPES, *INT_DTYPES)


@wp.func
def _function(a: Any, b: Any):
    return wp.where(a >= b, wp.uint8(1), wp.uint8(0))


class GreaterOrEqual(MapModule):
    def __init__(self) -> None:
        r"""Greater-than-or-equal comparison (GreaterOrEqual) operation.

        This class computes the element-wise greater-than-or-equal comparison of two arrays into a Boolean array:

        .. math::

            \text{GreaterOrEqual}(a, b) = (a \ge b)

        The operation is not differentiable, so the output arrays never require gradients.
        """
        super().__init__()
        self._set_function(_function, signatures={dtype: (dtype, dtype, wp.bool) for dtype in _SUPPORTED})

    def __call__(self, a: wp.array, b: wp.array) -> wp.array:
        """Forward pass of the operation.

        :param a: The first input array, with up to 3 dimensions (floating-point or integer).
        :param b: The second input array, with the same shape and data type as ``a``.

        :return: The Boolean output array, with the same shape as the input arrays.

        :raises ValueError: If the input arrays' shapes differ, or if they are not on the module's device.
        :raises TypeError: If the input arrays' data types differ, or if their data type or number of dimensions
            is not supported.
        """
        if b.dtype != a.dtype:
            raise TypeError(
                f"The input arrays must have the same data type (got {a.dtype.__name__} and {b.dtype.__name__})"
            )
        return self._map(a, b, output_dtype=wp.bool, key=a.dtype)
