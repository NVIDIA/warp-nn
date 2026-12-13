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

from warp_nn.modules._impl.elementwise_module import UnaryModule
from warp_nn.modules._impl.kernel_factory import FLOAT_DTYPES


def _create_function():
    @wp.func
    def function(x: Any):
        return wp.uint8(wp.isnan(x))

    return function


class IsNaN(UnaryModule):
    def __init__(self) -> None:
        r"""Not-a-number test (IsNaN) operation.

        This class computes the element-wise not-a-number test of an array into a Boolean array:

        .. math::

            \text{IsNaN}(x) = (x \text{ is NaN})

        The operation is not differentiable, so the output arrays never require gradients.
        """
        super().__init__(_create_function(), dtypes=FLOAT_DTYPES, output_dtype=wp.bool)

    def __call__(self, input: wp.array) -> wp.array:
        """Forward pass of the operation.

        :param input: The input array, with up to 3 dimensions (floating-point).

        :return: The Boolean output array, with the same shape as the input array.

        :raises ValueError: If the input array is not on the module's device.
        :raises TypeError: If the input array's data type or number of dimensions is not supported.
        """
        return self._forward(input)
