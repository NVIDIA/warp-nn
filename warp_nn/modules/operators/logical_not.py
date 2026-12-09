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

import warp as wp

from warp_nn.modules._impl.elementwise_map import MapModule


_SUPPORTED = (wp.bool,)


# Booleans are processed as uint8 (0 or 1), or as uint32 words packing four of them (see MapModule): one overload each
@wp.func
def _function(x: wp.uint8):
    return x ^ wp.uint8(1)


@wp.func
def _function(x: wp.uint32):  # noqa: F811
    return x ^ wp.uint32(0x01010101)


class LogicalNot(MapModule):
    def __init__(self) -> None:
        r"""Logical NOT (LogicalNot) operation.

        This class computes the element-wise logical NOT of an array into a Boolean array:

        .. math::

            \text{LogicalNot}(x) = \lnot x

        The operation is not differentiable, so the output arrays never require gradients.
        """
        super().__init__()
        self._set_function(_function, signatures={dtype: (dtype, wp.bool) for dtype in _SUPPORTED}, packed=True)

    def __call__(self, input: wp.array) -> wp.array:
        """Forward pass of the operation.

        :param input: The input array, with up to 3 dimensions (Boolean).

        :return: The Boolean output array, with the same shape as the input array.

        :raises ValueError: If the input array is not on the module's device.
        :raises TypeError: If the input array's data type or number of dimensions is not supported.
        """
        return self._map(input, output_dtype=wp.bool, key=input.dtype)
