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

"""Implementations compared by the Warp-NN benchmarks (current and baseline Warp-NN, PyTorch) and their platform.

- :py:mod:`perf.implementations.platform`: the platform and session of the Warp-NN benchmarks (Warp and PyTorch on a
  device), the base of their specifications, and the capture of CUDA graphs.
- :py:mod:`perf.implementations.baseline`: export and import of the baseline Warp-NN implementation from a git
  reference.
"""

from .platform import (
    BASELINE,
    CURRENT,
    PLATFORM,
    REPOSITORY,
    TORCH,
    Replay,
    WarpTorchPlatform,
    WarpTorchSession,
    WarpTorchSpec,
    capture_torch,
    capture_warp,
    describe_device,
    describe_host,
)


__all__ = [
    "BASELINE",
    "CURRENT",
    "PLATFORM",
    "REPOSITORY",
    "TORCH",
    "Replay",
    "WarpTorchPlatform",
    "WarpTorchSession",
    "WarpTorchSpec",
    "capture_torch",
    "capture_warp",
    "describe_device",
    "describe_host",
]
