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
from functools import partial

import warp as wp

from warp_nn.modules._impl.elementwise_map import LazyMapKernels, MapModule, tile_dtype
from warp_nn.modules._impl.kernel_factory import FLOAT_DTYPES, INT_DTYPES


_SUPPORTED = (*FLOAT_DTYPES, *INT_DTYPES, wp.bool)


@functools.cache
def _create_function(dtype: type):
    # concrete argument types (captured by closure), since tile_map with three tiles cannot call a generic function.
    # Booleans are processed as uint8 (0 or 1), see warp_nn.modules._impl.elementwise_map
    value_type = tile_dtype(dtype)

    @wp.func
    def function(condition: wp.uint8, a: value_type, b: value_type):
        return wp.where(condition != wp.uint8(0), a, b)

    return function


def _signature(dtype: type) -> tuple[type, ...] | None:
    return (wp.bool, dtype, dtype, dtype) if dtype in _SUPPORTED else None


def _lanes(dtype: type) -> tuple[wp.Function, tuple[type, ...]] | None:
    # the function and data types processing contiguous arrays four elements at a time (see MapModule._set_lanes)
    signature = _signature(dtype)
    return None if signature is None else (_create_function(dtype), signature)


class Where(MapModule):
    def __init__(self) -> None:
        r"""Element selection (Where) operation.

        This class selects element-wise the elements of one of two arrays according to a Boolean condition array:

        .. math::

            \text{Where}(c, a, b) = \begin{cases} a & \text{if } c \\ b & \text{otherwise} \end{cases}

        The operation is not differentiable, so the output arrays never require gradients.
        """
        super().__init__()
        self.kernels.factory = partial(LazyMapKernels, function=_create_function, signature=_signature)
        self._set_lanes(_lanes)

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
        if b.dtype != a.dtype:
            raise TypeError(
                f"The arrays to select from must have the same data type (got {a.dtype.__name__} and {b.dtype.__name__})"
            )
        if condition.dtype is not wp.bool:
            raise TypeError(f"Unsupported input: {condition.dtype.__name__} arrays as condition (supported: bool)")
        return self._map(condition, a, b, output_dtype=a.dtype, key=a.dtype)
