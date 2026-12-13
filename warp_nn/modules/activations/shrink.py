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


def _create_function(*, lambd: float, bias: float):
    @wp.func
    def function(x: Any):
        if x < x.dtype(wp.static(-lambd)):
            return x + x.dtype(wp.static(bias))
        if x > x.dtype(wp.static(lambd)):
            return x - x.dtype(wp.static(bias))
        return x * x.dtype(0.0)  # zero, or NaN for NaN inputs

    return function


class Shrink(UnaryModule):
    def __init__(self, *, lambd: float = 0.5, bias: float = 0.0, requires_grad: bool = True) -> None:
        r"""Shrink activation function.

        This class computes the element-wise Shrink activation function:

        .. math::

            \text{Shrink}(x) = \begin{cases}
                x + \text{bias}, & \text{ if } x < -\lambda\\
                x - \text{bias}, & \text{ if } x > \lambda\\
                0, & \text{ otherwise}
            \end{cases}

        where

        .. math::

            \lambda = \text{lambd}

        PyTorch's ``Hardshrink(lambd)`` and ``Softshrink(lambd)`` are equivalent to
        ``Shrink(lambd=lambd, bias=0)`` and ``Shrink(lambd=lambd, bias=lambd)``, respectively.

        :param lambd: The lambda value (threshold) for the Shrink function.
        :param bias: The bias value subtracted from (added to) the values above (below) the threshold.
        :param requires_grad: Whether the cached output arrays of the module require gradients.
        """
        self._lambd = float(lambd)
        self._bias = float(bias)
        super().__init__(_create_function(lambd=self._lambd, bias=self._bias), requires_grad=requires_grad)

    @property
    def lambd(self) -> float:
        """The lambda value (threshold) for the Shrink function."""
        return self._lambd

    @property
    def bias(self) -> float:
        """The bias value subtracted from (added to) the values above (below) the threshold."""
        return self._bias

    def __call__(self, input: wp.array) -> wp.array:
        """Forward pass of the activation function.

        :param input: The input array, with up to 3 dimensions.

        :return: The output array, with same shape as the input array.

        :raises TypeError: If the input array's data type or number of dimensions is not supported.
        """
        return self._forward(input)
