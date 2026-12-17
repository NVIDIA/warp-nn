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

"""Benchmark the performance of the warp-nn modules (activations, layers and operators).

The forward and backward passes of the current warp-nn implementation (the working tree) are compared against
their PyTorch counterparts and against a baseline warp-nn implementation (by default, the ``develop`` branch),
for the batch sizes (number of environments) most commonly used in Isaac Lab tasks.

Usage (from the repository root)::

    python -m perf.modules benchmark [--cuda-graph] [--select Linear "Conv*"] [--format markdown html] ...
    python -m perf.modules profile --select Linear  # profile instead of benchmarking (under nsys profile)

Run with ``<command> --help`` (e.g. ``benchmark --help``) for all the options of a command.

This module also defines how a module (or a model, see :py:mod:`perf.models`) is benchmarked: its specification
(:py:class:`ModuleSpec`) and its passes:

- Forward pass: inference, i.e. without recording the operations for differentiation
  (no ``wp.Tape`` for warp-nn, ``torch.no_grad()`` for PyTorch), as in the rollouts of reinforcement learning.
- Backward pass: backpropagation of the gradients of all the outputs (seeded with ones) to the inputs and parameters,
  through the operations recorded by a single forward pass (``wp.Tape.backward(grads=...)`` for warp-nn,
  ``torch.autograd.backward(..., retain_graph=True)`` for PyTorch). Gradients are accumulated (not zeroed).
  The warp-nn backward pass includes copying the incoming gradients into the outputs' gradients, as required by
  ``wp.Tape.backward`` (whose adjoint kernels zero them), while PyTorch uses the incoming gradients directly.

Both passes can be run eagerly (including the host overhead) or by replaying a captured CUDA graph.
"""

from __future__ import annotations

from typing import Any, Callable

import argparse
import dataclasses
import importlib
import pathlib
import sys
from types import ModuleType


if __package__ in (None, ""):  # run as a script (python perf/modules.py)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    __package__ = "perf"
if __name__ == "__main__":  # (as a script or with python -m) the specs import this very module, not a second copy
    sys.modules.setdefault(f"{__package__}.modules", sys.modules[__name__])

from collections.abc import Sequence
import torch

import numpy as np
import warp as wp

from ._impl import _main
from ._impl._specs import Benchmark, Context, Runner, Spec
from .implementations import WarpTorchPlatform, WarpTorchSession, WarpTorchSpec, capture_torch, capture_warp


FORWARD = "forward"
BACKWARD = "backward"
PASSES = (FORWARD, BACKWARD)
# single environment, Isaac Lab's play, training and large training defaults, and PPO mini-batch (4096 envs x 16 / 2)
BATCH_SIZES = (1, 50, 4096, 8192, 32768)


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


def flatten(data: Any) -> list[Any]:
    """Flatten (possibly nested) tuples or lists of arrays/tensors, such as the outputs of a LSTM module.

    :param data: The (possibly nested) data.

    :return: The flattened data.
    """
    if isinstance(data, (tuple, list)):
        return [item for element in data for item in flatten(element)]
    return [data]


def _call(module: Any, *inputs: Any) -> Any:
    return module(*inputs)


def nn_namespace(package: ModuleType) -> ModuleType:
    """Get the ``nn`` namespace of a Warp-NN implementation.

    :param package: The Warp-NN package of the implementation (e.g. ``warp_nn``, or the baseline's).

    :return: The ``nn`` namespace of the package (e.g. ``warp_nn.nn``).
    """
    return importlib.import_module(f"{package.__name__}.nn")


@dataclasses.dataclass(frozen=True)
class ModuleSpec(WarpTorchSpec):
    """Specification of a benchmarked module (or model) and its PyTorch counterpart (see :py:class:`_specs.Spec`)."""

    name: str
    """Name of the benchmark (e.g. the module name)."""

    warp: Callable[[ModuleType], Any]
    """Factory of the warp-nn module, given the ``nn`` namespace of the implementation (current or baseline)."""

    torch: Callable[[], Any]
    """Factory of the PyTorch counterpart (a ``torch.nn.Module`` or a function)."""

    inputs: tuple[InputSpec, ...]
    """Specifications of the inputs."""

    call: Callable[..., Any] = _call
    """Function that calls the module (warp-nn or PyTorch) with the inputs, and returns its output(s)."""

    differentiable: bool = True
    """Whether the module is differentiable (i.e. whether it has a backward pass)."""

    batch_size: int = 1
    """Batch size of the inputs (see :py:class:`BatchSizePlatform`, which runs a module for several batch sizes)."""

    @property
    def passes(self) -> tuple[str, ...]:
        """Passes of the module: forward, and backward if differentiable."""
        return PASSES if self.differentiable else (FORWARD,)

    @property
    def parameters(self) -> dict[str, Any]:
        """The batch size of the inputs."""
        return {"batch size": self.batch_size}

    def sample_inputs(self, rng: np.random.Generator) -> list[np.ndarray]:
        """Sample the inputs, for the batch size of the spec.

        :param rng: The random number generator.

        :return: The sampled input arrays.
        """
        return [spec.sample(self.batch_size, rng) for spec in self.inputs]

    def build_torch(self, context: Context[WarpTorchSession]) -> Runner:
        """Build the forward and backward passes of the PyTorch counterpart, for the batch size of the spec.

        :param context: The parameters of the instance.

        :return: The runner.
        """
        device = context.session.device
        module = self.torch()
        if isinstance(module, torch.nn.Module):
            module = module.to(device)
        arrays = self.sample_inputs(np.random.default_rng(context.seed))
        inputs = [torch.tensor(array, device=device, requires_grad=self.differentiable) for array in arrays]

        def make_forward():
            def forward():
                with torch.no_grad():
                    return self.call(module, *inputs)

            return forward

        def make_backward():
            outputs = [output for output in flatten(self.call(module, *inputs)) if output.requires_grad]
            grads = [torch.ones_like(output) for output in outputs]
            return lambda: torch.autograd.backward(outputs, grads, retain_graph=True)

        makers = {FORWARD: make_forward, BACKWARD: make_backward}
        runner = {}
        for pass_ in self.passes:
            if context.session.cuda_graph:
                runner[pass_] = capture_torch(makers[pass_], device)
            else:
                runner[pass_] = makers[pass_]()
                runner[pass_]()  # warmup execution
        return runner

    def build_warp(self, package: ModuleType, context: Context[WarpTorchSession]) -> Runner:
        """Build the forward and backward passes of the warp-nn module, for the batch size of the spec.

        :param package: The Warp-NN package of the implementation (current or baseline).
        :param context: The parameters of the instance.

        :return: The runner.
        """
        device = context.session.device
        module = self.warp(nn_namespace(package)).to(device)
        arrays = self.sample_inputs(np.random.default_rng(context.seed))
        inputs = [wp.array(array, device=device, requires_grad=self.differentiable) for array in arrays]

        def forward():
            return self.call(module, *inputs)

        # warmup execution (always): the first calls compile/load the kernels and allocate the cached arrays,
        # which must not be timed nor happen during a CUDA graph capture
        forward()
        runner = {FORWARD: forward}
        if self.differentiable:
            tape = wp.Tape()
            with tape:
                outputs = [output for output in flatten(self.call(module, *inputs)) if output.requires_grad]
            # the incoming gradients are copied into the outputs' gradients on every call,
            # since the backward pass may consume (zero) them
            # (the outputs must own gradient arrays, otherwise the incoming gradients would be adopted and then zeroed)
            if any(output.grad is None for output in outputs):
                raise RuntimeError("The outputs must have gradient arrays")
            grads = {output: wp.ones_like(output, requires_grad=False) for output in outputs}

            def backward():
                tape.backward(grads=grads)

            backward()
            runner[BACKWARD] = backward
        if context.session.cuda_graph:
            runner = {pass_: capture_warp(fn, device) for pass_, fn in runner.items()}
        return runner


class BatchSizePlatform(WarpTorchPlatform):
    """Platform of the modules (and models) benchmarks: the Warp-NN platform, running each module for several batch
    sizes (``--batch-sizes``)."""

    def __init__(self, batch_sizes: Sequence[int] = BATCH_SIZES):
        """
        :param batch_sizes: The default batch sizes.

        :raises ValueError: If there is no batch size or a batch size is not positive.
        """
        if not batch_sizes or min(batch_sizes) < 1:
            raise ValueError(f"The batch sizes must be non-empty and positive (got {list(batch_sizes)})")
        self._batch_sizes = list(batch_sizes)

    def add_arguments(self, parser: argparse.ArgumentParser, command: str) -> None:
        group = parser.add_argument_group("batch sizes")
        group.add_argument("--batch-sizes", nargs="+", type=int, default=self._batch_sizes, help="batch sizes")
        super().add_arguments(parser, command)

    def validate(self, parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
        if any(batch_size < 1 for batch_size in args.batch_sizes):
            parser.error("--batch-sizes must be positive")
        super().validate(parser, args)

    def expand(self, specs: Sequence[Spec[WarpTorchSession]], args: argparse.Namespace) -> list[Spec[WarpTorchSession]]:
        """Run each module for each batch size (``--batch-sizes``).

        :param specs: The selected module specifications (:py:class:`ModuleSpec`).
        :param args: The parsed arguments.

        :return: The specifications of each module for each batch size, module by module.
        """
        return [dataclasses.replace(spec, batch_size=size) for spec in specs for size in args.batch_sizes]


def benchmark() -> Benchmark[WarpTorchSession]:
    """Declare the modules benchmark (its specifications are defined in :py:mod:`perf.specifications.modules`).

    :return: The benchmark.
    """
    from .specifications.modules import SPECS  # (the specifications use the definitions of this module)

    return Benchmark(
        name="modules",
        specs=SPECS,
        platform=BatchSizePlatform(),
        description="the forward and backward passes of the Warp-NN modules (activations, layers and operators), "
        "their PyTorch counterparts and a baseline Warp-NN implementation.",
        passes=PASSES,
        item="module",
        example="Conv*",
    )


def main(argv: list[str] | None = None) -> int:
    """Benchmark the modules and write the reports, or profile them (``profile`` command).

    :param argv: The command line arguments (without the program name), or None to use ``sys.argv``.

    :return: The exit status.
    """
    return _main.main(argv, benchmark())


if __name__ == "__main__":
    sys.exit(main())
