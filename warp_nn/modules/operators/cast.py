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

from functools import partial

import warp as wp

from warp_nn.modules._impl.elementwise_map import LazyMapKernels, MapModule
from warp_nn.modules._impl.kernel_factory import FLOAT_DTYPES, INT_DTYPES
from warp_nn.utils import KernelConfig


_SUPPORTED = (*FLOAT_DTYPES, *INT_DTYPES, wp.bool)


def _create_function(source: type, target: type):
    # the data types are captured by closure: Warp resolves them when generating the code.
    # Booleans are processed as uint8 (0 or 1), see warp_nn.modules._impl.elementwise_map
    source_type, target_type = source, target
    if source is wp.bool and target is wp.bool:

        @wp.func
        def function(x: Any):
            return x

    elif source is wp.bool:

        @wp.func
        def function(x: Any):
            return target_type(x)

    elif target is wp.bool:

        @wp.func
        def function(x: Any):
            return wp.where(x != source_type(0), wp.uint8(1), wp.uint8(0))

    else:

        @wp.func
        def function(x: Any):
            return target_type(x)

    return function


def _create_kernels(*, config: KernelConfig, target: type) -> LazyMapKernels:
    # kernels for the source data types that are cast, created on first use
    return LazyMapKernels(
        config=config,
        function=lambda source: _create_function(source, target),
        signature=lambda source: (source, target) if source in _SUPPORTED else None,
    )


class Cast(MapModule):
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
        super().__init__()
        if dtype not in _SUPPORTED:
            names = ", ".join(t.__name__ for t in _SUPPORTED)
            raise TypeError(f"Unsupported data type {getattr(dtype, '__name__', dtype)} (supported: {names})")
        self._dtype = dtype
        self.kernels.factory = partial(_create_kernels, target=dtype)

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
        if input.ndim not in (1, 2, 3):
            raise TypeError(f"Unsupported input: {input.ndim}D arrays (supported: 1D to 3D arrays)")
        return self._map(input, output_dtype=self._dtype, key=input.dtype)
