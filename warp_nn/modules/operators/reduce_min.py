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

from typing import Sequence

import functools

import warp as wp

from warp_nn.modules._impl.kernel_factory import FLOAT_DTYPES, INT_DTYPES
from warp_nn.modules._impl.reduce_module import ReduceModule


@functools.cache
def _create_function(dtype: type) -> wp.Function:
    if dtype in FLOAT_DTYPES:

        @wp.func
        def function(a: dtype, b: dtype) -> dtype:
            # NaN propagates (unlike wp.min, which returns the other operand): only NaN differs from itself
            return wp.where(a != a or a < b, a, b)

    else:

        @wp.func
        def function(a: dtype, b: dtype) -> dtype:
            return wp.min(a, b)

    return function


class ReduceMin(ReduceModule):
    def __init__(self, axes: Sequence[int] | None = None, *, keepdims: bool = True) -> None:
        r"""Minimum reduction (ReduceMin) operation.

        This class computes the minimum of an array (floating-point or integer) over some of its dimensions:

        .. math::

            \text{ReduceMin}(x) = \min_{i} x_i

        where :math:`i` runs over the reduced dimensions. NaN values propagate: the result is NaN if any reduced element
        is NaN (as in PyTorch). The reduced dimensions are read in place (by tiles) if they are adjacent (and the input
        array is contiguous), otherwise they are moved last into a contiguous copy of the input array. The operation is
        not differentiable, so the output arrays never require gradients.

        :param axes: The reduced dimensions. Negative values count from the last dimension. If not given, all the
            dimensions are reduced.
        :param keepdims: Whether the reduced dimensions are kept with size 1.

        :raises ValueError: If ``axes`` contains duplicated values.
        """
        super().__init__(axes=axes, keepdims=keepdims, combine=_create_function, dtypes=(*FLOAT_DTYPES, *INT_DTYPES))

    def __call__(self, input: wp.array) -> wp.array:
        """Forward pass of the reduction.

        :param input: The input array, with up to 4 dimensions. It can be non-contiguous.

        :return: The output array, with the reduced dimensions removed (or kept with size 1 if ``keepdims``).

        :raises ValueError: If the input array is not on the module's device, if an axis is out of range, or if a
            reduced dimension is empty.
        :raises TypeError: If the input array's data type is not supported.
        :raises NotImplementedError: If all the dimensions are reduced without ``keepdims`` (scalar outputs).
        """
        return self._forward(input)
