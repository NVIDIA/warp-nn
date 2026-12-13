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

import functools

import warp as wp

from warp_nn.modules._impl.elementwise_module import TernaryModule
from warp_nn.modules._impl.kernel_factory import ALL_DTYPES


@functools.cache  # the same function for each number of dimensions: the generic kernels are defined by function
def _create_function(dtype: type):
    if dtype is wp.bool:

        @wp.func
        def function(condition: wp.bool, a: dtype, b: dtype):
            return wp.uint8(wp.where(condition, a, b))  # tile_map cannot return Booleans

    else:

        @wp.func
        def function(condition: wp.bool, a: dtype, b: dtype):
            return wp.where(condition, a, b)

    return function


class Where(TernaryModule):
    def __init__(self) -> None:
        r"""Element selection (Where) operation.

        This class selects element-wise the elements of one of two arrays according to a Boolean condition array:

        .. math::

            \text{Where}(c, a, b) = \begin{cases} a & \text{if } c \\ b & \text{otherwise} \end{cases}

        The operation is not differentiable, so the output arrays never require gradients.
        """
        super().__init__(_create_function, dtypes=ALL_DTYPES)

    def _signature(self, dtype: type) -> tuple[type, ...]:
        # a Boolean condition, and the arrays to select from (and the output) of the data type
        return (wp.bool, dtype, dtype, dtype)

    def __call__(self, condition: wp.array, a: wp.array, b: wp.array) -> wp.array:
        """Forward pass of the operation.

        :param condition: The Boolean condition array, with up to 3 dimensions.
        :param a: The array whose elements are selected where the condition holds (floating-point, integer or
            Boolean), with the same shape as ``condition``.
        :param b: The array whose elements are selected elsewhere, with the same shape and data type as ``a``.

        :return: The output array, with the same shape and data type as ``a``.

        :raises ValueError: If the input arrays' shapes differ, or if they are not on the module's device.
        :raises TypeError: If the data types of ``a`` and ``b`` differ, or if a data type or the number of dimensions
            is not supported.
        """
        if condition.dtype is not wp.bool:
            raise TypeError(f"Unsupported input: {condition.dtype.__name__} arrays as condition (supported: bool)")
        return self._forward(condition, a, b, dtype=a.dtype)
