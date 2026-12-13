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
from warp_nn.modules._impl.kernel_factory import log1p


def _create_function():
    @wp.func
    def softplus(x: Any):
        # log1p(exp(x)), rewritten for positive x to avoid overflowing exp()
        if x > x.dtype(0.0):
            return x + log1p(wp.exp(-x))
        return log1p(wp.exp(x))

    @wp.func
    def function(x: Any):
        return x * wp.tanh(softplus(x))

    return function


class Mish(UnaryModule):
    def __init__(self, *, requires_grad: bool = True) -> None:
        r"""Mish activation function.

        This class computes the element-wise Mish activation function:

        .. math::

            \text{Mish}(x) = x \tanh(\text{softplus}(x)) = x \tanh\left(\ln\left(1 + e^x\right)\right)

        :param requires_grad: Whether the cached output arrays of the module require gradients.
        """
        super().__init__(_create_function(), requires_grad=requires_grad)

    def __call__(self, input: wp.array) -> wp.array:
        """Forward pass of the activation function.

        :param input: The input array, with up to 3 dimensions.

        :return: The output array, with same shape as the input array.

        :raises TypeError: If the input array's data type or number of dimensions is not supported.
        """
        return self._forward(input)
