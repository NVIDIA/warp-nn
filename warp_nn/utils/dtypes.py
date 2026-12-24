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

"""Groups of Warp scalar data types, e.g. to define the data types supported by a module or to overload generic kernels.

They are not exposed in ``warp_nn.utils``: import them from ``warp_nn.utils.dtypes``.
"""

import warp as wp


BOOL_DTYPES = (wp.bool,)
"""Boolean data type: ``bool``."""

FLOAT_DTYPES = (wp.float16, wp.float32, wp.float64)
"""Floating-point data types: ``float16``, ``float32`` and ``float64``."""

INT_DTYPES = (wp.int8, wp.int16, wp.int32, wp.int64, wp.uint8, wp.uint16, wp.uint32, wp.uint64)
"""Signed and unsigned integer data types: ``int8``, ``int16``, ``int32``, ``int64``, ``uint8``, ``uint16``, ``uint32``
and ``uint64``."""

ALL_DTYPES = (*BOOL_DTYPES, *FLOAT_DTYPES, *INT_DTYPES)
"""All the data types: Boolean, floating-point and integer."""
