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


def expand_tuple(value: int | tuple[int, ...], *, length: int) -> tuple[int, ...]:
    if isinstance(value, (list, tuple)):
        if len(value) != length:
            raise ValueError(f"Expected a tuple of length {length}, got length {len(value)}")
        return tuple(value)
    elif isinstance(value, int):
        return (value,) * length
    raise TypeError(f"Expected a tuple or int, got {type(value)}")
