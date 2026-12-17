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

"""
Benchmark the optimization step of the Warp-NN optimizers against their PyTorch counterparts (fused implementations)
and against a baseline Warp-NN implementation (by default, the ``develop`` branch).

Each optimizer configuration (e.g. Adam with gradient clipping) updates the parameters of representative models (from
a small policy to a large MLP), whose gradients are fixed: only the optimization step is measured (including the
gradient clipping, if any). The reports have a single ``Step`` pass and no batch size (the cost of a step depends on
the parameters, which the benchmark names state).

Usage from the repository root::

    python -m perf.optimizers benchmark --format markdown html --output-dir benchmark-results
    python perf/optimizers.py benchmark --cuda-graph --select "Adam*" "AdamW*"
    python -m perf.optimizers profile --select "Adam*large*"  # profile instead of benchmarking

This module defines how an optimizer is benchmarked (:py:class:`OptimizerSpec`): an optimizer bound to a set of
parameters (a :py:class:`Layout`) with fixed, random gradients, whose ``step`` pass runs one optimization step. Both
implementations sample the same parameter and gradient values (from NumPy's global random number generator, which the
benchmark seeds before building each implementation). The benchmarked configurations and parameter layouts are
defined in the :py:mod:`perf.specifications.optimizers` package.
"""

from __future__ import annotations

from typing import Any

import dataclasses
import importlib
import inspect
import math
import pathlib
import sys
from collections.abc import Mapping
from types import ModuleType


if __package__ in (None, ""):  # run as a script (python perf/optimizers.py)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    __package__ = "perf"
if __name__ == "__main__":  # (as a script or with python -m) the specs import this very module, not a second copy
    sys.modules.setdefault(f"{__package__}.optimizers", sys.modules[__name__])

import torch

import numpy as np
import warp as wp

from ._impl import _main
from ._impl._specs import Benchmark, Context, Runner
from .implementations import PLATFORM, WarpTorchSession, WarpTorchSpec, capture_torch, capture_warp


STEP = "step"  # the single pass of the optimizers benchmark


@dataclasses.dataclass(frozen=True)
class OptimizerConfig:
    """Configuration of a benchmarked optimizer, shared by its Warp-NN and PyTorch implementations."""

    name: str
    """Name of the configuration (e.g. ``Adam (clipped)``)."""

    optimizer: str
    """Name of the optimizer class, in ``warp_nn.optimizers`` and ``torch.optim``."""

    kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)
    """Keyword arguments of both optimizers (e.g. ``lr``), and ``max_norm`` to clip the gradients by their total
    norm."""


@dataclasses.dataclass(frozen=True)
class Layout:
    """Shapes of the parameters of a model, which an optimizer updates."""

    name: str
    """Name of the model."""

    shapes: tuple[tuple[int, ...], ...]
    """Shapes of the parameters (in PyTorch's layout, e.g. ``(out_features, in_features)`` for a linear weight)."""

    def __post_init__(self) -> None:
        if not self.shapes or any(not shape or min(shape) < 1 for shape in self.shapes):
            raise ValueError(f"The parameter shapes of {self.name} must be non-empty and positive (got {self.shapes})")

    @property
    def size(self) -> int:
        """Total number of parameters (elements)."""
        return sum(math.prod(shape) for shape in self.shapes)


def sample_values(layout: Layout) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Sample the parameter and gradient values of a layout, uniformly in [-1, 1), from NumPy's global generator.

    :param layout: The parameter layout.

    :return: The parameter values and the gradient values (32-bit floating point arrays), in the order of the shapes.
    """
    parameters = [np.random.uniform(-1.0, 1.0, size=shape).astype(np.float32) for shape in layout.shapes]
    gradients = [np.random.uniform(-1.0, 1.0, size=shape).astype(np.float32) for shape in layout.shapes]
    return parameters, gradients


def optimizers_namespace(package: ModuleType) -> ModuleType:
    """Get the ``optimizers`` namespace of a Warp-NN implementation.

    :param package: The Warp-NN package of the implementation (e.g. ``warp_nn``, or the baseline's).

    :return: The ``optimizers`` namespace of the package (e.g. ``warp_nn.optimizers``).
    """
    return importlib.import_module(f"{package.__name__}.optimizers")


class WarpOptimizerStep:
    """Optimization step of a Warp-NN optimizer on the parameters of a layout, with fixed gradients.

    Eagerly, the optimizer is used as by default: on CUDA devices, its steps replay the CUDA graph that it captures on
    its first step. When the benchmark replays its own CUDA graph (``cuda_graph``), the optimizer is created with
    ``disable_graph=True``, so that its kernels are captured in the benchmark's graph (an optimizer's own graph cannot
    be launched while another capture is in progress).
    """

    def __init__(
        self,
        optimizers: ModuleType,
        name: str,
        layout: Layout,
        kwargs: Mapping[str, Any],
        *,
        device: str,
        cuda_graph: bool = False,
    ):
        """
        :param optimizers: The ``optimizers`` namespace of the Warp-NN implementation (current or baseline).
        :param name: The name of the optimizer class (e.g. ``Adam``).
        :param layout: The parameter layout, whose values are sampled (see :py:func:`sample_values`).
        :param kwargs: The keyword arguments of the optimizer (e.g. ``lr`` or ``max_norm``).
        :param device: The device of the parameters and of the optimizer.
        :param cuda_graph: Whether the steps are captured in an external CUDA graph (which disables the optimizer's
            own).
        """
        values, gradients = sample_values(layout)
        self.parameters: list[wp.array] = []
        for value, gradient in zip(values, gradients):
            parameter = wp.array(value, dtype=wp.float32, device=device, requires_grad=True)
            parameter.grad.assign(gradient)
            self.parameters.append(parameter)
        cls = getattr(optimizers, name)
        self.optimizer = cls(self.parameters, device=device, disable_graph=cuda_graph, **kwargs)

    def step(self) -> None:
        """Run an optimization step."""
        self.optimizer.step()


class TorchOptimizerStep:
    """Optimization step of a PyTorch optimizer on the parameters of a layout, with fixed gradients.

    The optimizer is PyTorch's fastest implementation: the fused one (``fused=True``) on CUDA devices, or the default
    one otherwise. When the steps are captured in a CUDA graph (``cuda_graph``), the optimizers that have the option
    are made capturable (``capturable=True``). The gradients are clipped by their total norm
    (``torch.nn.utils.clip_grad_norm_``) before each step if ``max_norm`` is given, as the Warp-NN optimizers do.
    """

    def __init__(self, name: str, layout: Layout, kwargs: Mapping[str, Any], *, device: str, cuda_graph: bool = False):
        """
        :param name: The name of the optimizer class in ``torch.optim`` (e.g. ``Adam``).
        :param layout: The parameter layout, whose values are sampled (see :py:func:`sample_values`).
        :param kwargs: The keyword arguments of the optimizer (e.g. ``lr``), and ``max_norm`` to clip the gradients.
        :param device: The device of the parameters and of the optimizer.
        :param cuda_graph: Whether the steps are captured in a CUDA graph.
        """
        options = dict(kwargs)
        self._max_norm = options.pop("max_norm", None)
        values, gradients = sample_values(layout)
        self.params = [torch.nn.Parameter(torch.from_numpy(value).to(device)) for value in values]
        for parameter, gradient in zip(self.params, gradients):
            parameter.grad = torch.from_numpy(gradient).to(device)
        cls = getattr(torch.optim, name)
        if torch.device(device).type == "cuda":
            options["fused"] = True
            if cuda_graph and "capturable" in inspect.signature(cls).parameters:
                options["capturable"] = True
        self.optimizer = cls(self.params, **options)

    def step(self) -> None:
        """Run an optimization step."""
        if self._max_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.params, self._max_norm, foreach=True)
        self.optimizer.step()


def spec_name(config: OptimizerConfig, layout: Layout) -> str:
    """Name of the spec of an optimizer configuration on a layout, e.g. ``Adam, small MLP (8.0k parameters)``.

    :param config: The optimizer configuration.
    :param layout: The parameter layout.

    :return: The name.
    """
    size = layout.size
    # thresholds of the rounded counts (e.g. 999,960 parameters are 1.0M, not 1000.0k)
    count = f"{size / 1e6:.1f}M" if size >= 999.95e3 else f"{size / 1e3:.1f}k" if size >= 999.5 else str(size)
    return f"{config.name}, {layout.name} ({count} parameters)"


@dataclasses.dataclass(frozen=True)
class OptimizerSpec(WarpTorchSpec):
    """Specification of an optimizer configuration on a parameter layout (see :py:class:`_specs.Spec`), whose single
    pass is the optimization step."""

    config: OptimizerConfig
    """The optimizer configuration."""

    layout: Layout
    """The parameter layout."""

    passes = (STEP,)

    @property
    def name(self) -> str:
        """Name of the spec (see :py:func:`spec_name`)."""
        return spec_name(self.config, self.layout)

    @property
    def parameters(self) -> dict[str, Any]:
        """No parameters: the layout (in the name) determines the workload."""
        return {}

    def build_warp(self, package: ModuleType, context: Context[WarpTorchSession]) -> Runner:
        """Build the optimization step of the Warp-NN optimizer.

        :param package: The Warp-NN package of the implementation (current or baseline).
        :param context: The parameters of the instance.

        :return: The runner.
        """
        step = WarpOptimizerStep(
            optimizers_namespace(package),
            self.config.optimizer,
            self.layout,
            self.config.kwargs,
            device=context.session.device,
            cuda_graph=context.session.cuda_graph,
        ).step
        step()  # warmup execution (e.g. compiling/loading the kernels, or capturing the optimizer's own graph)
        return {STEP: capture_warp(step, context.session.device) if context.session.cuda_graph else step}

    def build_torch(self, context: Context[WarpTorchSession]) -> Runner:
        """Build the optimization step of the PyTorch optimizer.

        :param context: The parameters of the instance.

        :return: The runner.
        """
        step = TorchOptimizerStep(
            self.config.optimizer,
            self.layout,
            self.config.kwargs,
            device=context.session.device,
            cuda_graph=context.session.cuda_graph,
        ).step
        if context.session.cuda_graph:
            return {STEP: capture_torch(lambda: step, context.session.device)}
        step()  # warmup execution
        return {STEP: step}


def benchmark() -> Benchmark[WarpTorchSession]:
    """Declare the optimizers benchmark (its configurations and layouts are defined in
    :py:mod:`perf.specifications.optimizers`).

    :return: The benchmark.
    """
    from .specifications.optimizers import SPECS  # (the specifications use the definitions of this module)

    return Benchmark(
        name="optimizers",
        specs=SPECS,
        platform=PLATFORM,
        description="the optimization steps of the Warp-NN optimizers on the parameters of representative models, "
        "their PyTorch counterparts and a baseline Warp-NN implementation.",
        passes=(STEP,),
        item="optimizer",
        example="Adam*",
        fail_on_errors=True,
    )


def main(argv: list[str] | None = None) -> int:
    """Benchmark the optimizers and write the reports, or profile them (``profile`` command); return a failure status
    if any optimizer cannot be measured.

    :param argv: The command line arguments (without the program name), or None to use ``sys.argv``.

    :return: The exit status.
    """
    return _main.main(argv, benchmark())


if __name__ == "__main__":
    sys.exit(main())
