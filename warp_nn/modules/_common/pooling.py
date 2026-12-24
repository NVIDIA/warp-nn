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


def to_vec2i(values: tuple[int, ...], *, fill: int) -> wp.vec2i:
    """Convert the (1D or 2D) arguments of a pooling operation to 2D, since 1D pooling uses a height of 1."""
    return wp.vec2i(*((fill,) * (2 - len(values)) + tuple(values)))


def output_size(size: int, *, kernel_size: int, stride: int, padding: int, dilation: int, ceil_mode: bool) -> int:
    """Compute the output size of a pooling operation along one dimension.

    :raises ValueError: If the output size is smaller than 1.
    """
    numerator = size + 2 * padding - dilation * (kernel_size - 1) - 1
    if ceil_mode:
        result = (numerator + stride - 1) // stride + 1
        # the last window must start inside the input or its left padding
        if (result - 1) * stride >= size + padding:
            result -= 1
    else:
        result = numerator // stride + 1
    if result < 1:
        raise ValueError(
            f"The output size ({result}) of the pooling operation is too small for an input of size {size}, "
            f"kernel size {kernel_size}, stride {stride}, padding {padding} and dilation {dilation}"
        )
    return result


def validate_arguments(
    *, kernel_size: tuple[int, ...], stride: tuple[int, ...], padding: tuple[int, ...], dilation: tuple[int, ...]
) -> None:
    """Validate the arguments of a pooling operation.

    :raises ValueError: If any of the arguments is not valid.
    """
    if any(k <= 0 for k in kernel_size):
        raise ValueError(f"The kernel size must be positive, got {kernel_size}")
    if any(s <= 0 for s in stride):
        raise ValueError(f"The stride must be positive, got {stride}")
    if any(d <= 0 for d in dilation):
        raise ValueError(f"The dilation must be positive, got {dilation}")
    if any(p < 0 or p > k // 2 for p, k in zip(padding, kernel_size)):
        raise ValueError(
            f"The padding {padding} must be non-negative and at most half of the kernel size {kernel_size}"
        )
