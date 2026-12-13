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

from warp_nn.modules._impl.elementwise_module import UnaryModule
from warp_nn.modules._impl.kernel_factory import ALL_DTYPES


@functools.cache  # the same function for each number of dimensions: the generic kernels are defined by function
def _create_function(source_dtype: type, target_dtype: type):
    if source_dtype is wp.bool and target_dtype is wp.bool:

        @wp.func
        def function(x: Any):
            return wp.uint8(x)

    elif target_dtype is wp.bool:

        @wp.func
        def function(x: Any):
            return wp.uint8(x != source_dtype(0))

    else:  # including from Booleans: target_dtype(x) with x a bool

        @wp.func
        def function(x: Any):
            return target_dtype(x)

    return function


class Cast(UnaryModule):
    def __init__(self, dtype: type) -> None:
        r"""Data type conversion (Cast) operation.

        This class converts element-wise an array to another data type. Floating-point values are truncated toward
        zero when converted to integers, non-zero values are true when converted to Booleans, and Booleans are
        converted to 1 (true) or 0 (false):

        .. math::

            \text{Cast}(x) = \text{dtype}(x)

        The operation is not differentiable, so the output arrays never require gradients.

        :param dtype: The output data type (floating-point, integer or Boolean).

        :raises TypeError: If the output data type is not supported.
        """
        if dtype not in ALL_DTYPES:
            names = ", ".join(t.__name__ for t in ALL_DTYPES)
            raise TypeError(f"Unsupported data type {getattr(dtype, '__name__', dtype)} (supported: {names})")
        self._dtype = dtype
        super().__init__(functools.partial(_create_function, target_dtype=dtype), dtypes=ALL_DTYPES, output_dtype=dtype)

    @property
    def dtype(self) -> type:
        """The output data type."""
        return self._dtype

    def __call__(self, input: wp.array) -> wp.array:
        """Forward pass of the operation.

        :param input: The input array, with up to 3 dimensions (floating-point, integer or Boolean).

        :return: The output array, with the same shape as the input array and the module's data type.

        :raises ValueError: If the input array is not on the module's device.
        :raises TypeError: If the input array's data type or number of dimensions is not supported.
        """
        return self._forward(input)
