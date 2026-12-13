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


def _create_function(*, alpha: float, beta: float):
    @wp.func
    def function(x: Any):
        y = x.dtype(wp.static(alpha)) * x + x.dtype(wp.static(beta))
        if y <= x.dtype(0.0):
            return x.dtype(0.0)
        if y >= x.dtype(1.0):
            return x.dtype(1.0)
        return y

    return function


class HardSigmoid(UnaryModule):
    def __init__(self, *, alpha: float = 1.0 / 6.0, beta: float = 0.5, requires_grad: bool = True) -> None:
        r"""Hard Sigmoid activation function.

        This class computes the element-wise Hard Sigmoid activation function:

        .. math::

            \text{HardSigmoid}(x) = \max(0, \min(1, \alpha \, x + \beta))

        .. note::

            The default values match PyTorch's ``Hardsigmoid``
            (the default ``alpha`` value of the ONNX ``HardSigmoid`` operator is 0.2).

        :param alpha: The slope of the linear region.
        :param beta: The offset of the linear region.
        :param requires_grad: Whether the cached output arrays of the module require gradients.
        """
        self._alpha = float(alpha)
        self._beta = float(beta)
        super().__init__(_create_function(alpha=self._alpha, beta=self._beta), requires_grad=requires_grad)

    @property
    def alpha(self) -> float:
        """The slope of the linear region."""
        return self._alpha

    @property
    def beta(self) -> float:
        """The offset of the linear region."""
        return self._beta

    def __call__(self, input: wp.array) -> wp.array:
        """Forward pass of the activation function.

        :param input: The input array, with up to 3 dimensions.

        :return: The output array, with same shape as the input array.

        :raises TypeError: If the input array's data type or number of dimensions is not supported.
        """
        return self._forward(input)
