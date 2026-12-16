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

"""Specifications of the benchmarked modules, models and optimizers (inputs, Warp-NN and PyTorch factories, call), and
display names (labels) of the benchmarks' passes and size axis."""

from __future__ import annotations

from typing import Any, Callable

import dataclasses
from collections.abc import Mapping
from types import ModuleType

import numpy as np


PASSES = ("forward", "backward")  # internal names of the passes, in their order (the attributes of the runners)


@dataclasses.dataclass(frozen=True)
class InputSpec:
    """Specification of a module input, with shape ``(batch_size, *shape)``."""

    shape: tuple[int, ...]
    """Shape of the input, excluding the (leading) batch dimension."""

    low: float = -1.0
    """Lower bound of the (uniformly sampled) input values."""

    high: float = 1.0
    """Upper bound of the (uniformly sampled) input values."""

    integer: bool = False
    """Whether the input is a 32-bit integer array (rather than a 32-bit floating point array)."""

    boolean: bool = False
    """Whether the input is a Boolean array (rather than a 32-bit floating point array)."""

    def sample(self, batch_size: int, rng: np.random.Generator) -> np.ndarray:
        """Sample the input values.

        :param batch_size: The batch size.
        :param rng: The random number generator.

        :return: The sampled input array.
        """
        shape = (batch_size, *self.shape)
        if self.boolean:
            return rng.integers(0, 2, size=shape).astype(np.bool_)
        if self.integer:
            return rng.integers(-1000, 1000, size=shape, dtype=np.int32)
        return rng.uniform(self.low, self.high, size=shape).astype(np.float32)


@dataclasses.dataclass(frozen=True)
class Labels:
    """Display names of what a benchmark measures, in its reports, profiling ranges, logs and command line.

    The internal names of the passes (``forward`` and ``backward``, the attributes of the runners) are kept in the
    timings and comparisons (e.g. the JSON reports), so that the benchmark loop does not depend on the entry point.
    """

    passes: Mapping[str, str] = dataclasses.field(default_factory=lambda: {pass_: pass_ for pass_ in PASSES})
    """Display name of each reported pass, by internal pass name (``forward`` and/or ``backward``), in order. The passes
    that are not listed are neither reported nor profiled."""

    size: str | None = "batch size"
    """Display name of the size axis (the batch size of the inputs), or None if the benchmark has a single size
    (not selectable nor reported)."""

    item: str = "module"
    """Display name of a benchmarked item (e.g. the header of the first column of the report tables)."""

    def __post_init__(self) -> None:
        if not self.passes or not set(self.passes) <= set(PASSES):
            raise ValueError(f"The passes must be some of {', '.join(PASSES)} (got {', '.join(self.passes) or 'none'})")


def _call(module: Any, *inputs: Any) -> Any:
    return module(*inputs)


@dataclasses.dataclass(frozen=True)
class ModuleSpec:
    """Specification of a benchmarked module and its PyTorch counterpart."""

    name: str
    """Name of the benchmark (e.g. the module name)."""

    category: str
    """Category of the module (e.g. ``layers``), used to select and group the benchmarks."""

    warp: Callable[[ModuleType], Any]
    """Factory of the warp-nn module, given the ``nn`` namespace of the implementation (current or baseline)."""

    torch: Callable[[], Any]
    """Factory of the PyTorch counterpart (a ``torch.nn.Module`` or a function)."""

    inputs: tuple[InputSpec, ...]
    """Specifications of the inputs."""

    call: Callable[..., Any] = _call
    """Function that calls the module (warp-nn or PyTorch) with the inputs, and returns its output(s)."""

    differentiable: bool = True
    """Whether the module is differentiable (i.e. whether its backward pass is benchmarked)."""

    graph_aware: bool = False
    """Whether the factories (:py:attr:`warp` and :py:attr:`torch`) take a ``cuda_graph`` keyword argument: whether the
    passes are replayed from CUDA graphs captured by the benchmark (``--cuda-graph``), rather than run eagerly. E.g. an
    implementation that captures its own CUDA graph by default (such as the Warp-NN optimizers) must not capture it
    within the benchmark's capture, where it cannot be launched."""

    def sample_inputs(self, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
        """Sample the inputs.

        :param batch_size: The batch size.
        :param rng: The random number generator.

        :return: The sampled input arrays.
        """
        return [spec.sample(batch_size, rng) for spec in self.inputs]
