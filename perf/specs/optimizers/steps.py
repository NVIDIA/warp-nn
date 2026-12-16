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

"""Optimization steps of the Warp-NN optimizers and of their PyTorch counterparts, on the parameters of a model.

The benchmarked "modules" of :py:mod:`perf.optimizers` are optimizers bound to a set of parameters (a
:py:class:`Layout`) with fixed, random gradients: calling their :py:meth:`step` runs one optimization step. Both
implementations sample the same parameter and gradient values (from NumPy's global random number generator, which
the benchmark seeds before building each implementation).
"""

from __future__ import annotations

from typing import Any

import dataclasses
import importlib
import inspect
import math
from collections.abc import Mapping
from types import ModuleType
import torch

import numpy as np
import warp as wp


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


def mlp_shapes(input_size: int, hidden_sizes: tuple[int, ...], output_size: int) -> tuple[tuple[int, ...], ...]:
    """Shapes of the parameters (weight and bias of each linear layer) of a multilayer perceptron.

    :param input_size: The number of input features.
    :param hidden_sizes: The number of features of each hidden layer.
    :param output_size: The number of output features.

    :return: The shapes, layer by layer: ``(out_features, in_features)`` for the weights, ``(out_features,)`` for the
        biases.
    """
    sizes = (input_size, *hidden_sizes, output_size)
    return tuple(shape for fan_in, fan_out in zip(sizes, sizes[1:]) for shape in ((fan_out, fan_in), (fan_out,)))


def sample_values(layout: Layout) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Sample the parameter and gradient values of a layout, uniformly in [-1, 1), from NumPy's global generator.

    :param layout: The parameter layout.

    :return: The parameter values and the gradient values (32-bit floating point arrays), in the order of the shapes.
    """
    parameters = [np.random.uniform(-1.0, 1.0, size=shape).astype(np.float32) for shape in layout.shapes]
    gradients = [np.random.uniform(-1.0, 1.0, size=shape).astype(np.float32) for shape in layout.shapes]
    return parameters, gradients


class WarpOptimizerStep:
    """Optimization step of a Warp-NN optimizer on the parameters of a layout, with fixed gradients.

    Eagerly, the optimizer is used as by default: on CUDA devices, its steps replay the CUDA graph that it captures on
    its first step. When the benchmark replays its own CUDA graph (``cuda_graph``), the optimizer is created with
    ``disable_graph=True``, so that its kernels are captured in the benchmark's graph (an optimizer's own graph cannot
    be launched while another capture is in progress).
    """

    def __init__(
        self, optimizers: ModuleType, name: str, layout: Layout, kwargs: Mapping[str, Any], *, cuda_graph: bool = False
    ):
        """
        :param optimizers: The ``optimizers`` namespace of the Warp-NN implementation (current or baseline).
        :param name: The name of the optimizer class (e.g. ``Adam``).
        :param layout: The parameter layout.
        :param kwargs: The keyword arguments of the optimizer (e.g. ``lr`` or ``max_norm``).
        :param cuda_graph: Whether the steps are captured in an external CUDA graph (which disables the optimizer's own).
        """
        self._cls = getattr(optimizers, name)
        self._layout = layout
        self._kwargs = dict(kwargs)
        self._disable_graph = cuda_graph
        self.parameters: list[wp.array] = []
        self.optimizer: Any = None

    def to(self, device: str) -> WarpOptimizerStep:
        """Create the parameters (with their gradients) and the optimizer on a device.

        :param device: The device.

        :return: This object.
        """
        values, gradients = sample_values(self._layout)
        self.parameters = []
        for value, gradient in zip(values, gradients):
            parameter = wp.array(value, dtype=wp.float32, device=device, requires_grad=True)
            parameter.grad.assign(gradient)
            self.parameters.append(parameter)
        self.optimizer = self._cls(self.parameters, device=device, disable_graph=self._disable_graph, **self._kwargs)
        return self

    def step(self) -> None:
        """Run an optimization step."""
        if self.optimizer is None:
            raise RuntimeError("The optimizer is created when moving the parameters to their device (see `to`)")
        self.optimizer.step()


class TorchOptimizerStep(torch.nn.Module):
    """Optimization step of a PyTorch optimizer on the parameters of a layout, with fixed gradients.

    The optimizer is PyTorch's fastest implementation: the fused one (``fused=True``) on CUDA devices, or the default
    one otherwise. When the steps are captured in a CUDA graph (``cuda_graph``), the optimizers that have the option
    are made capturable (``capturable=True``). The gradients are clipped by their total norm
    (``torch.nn.utils.clip_grad_norm_``) before each step if ``max_norm`` is given, as the Warp-NN optimizers do.
    """

    def __init__(self, name: str, layout: Layout, kwargs: Mapping[str, Any], *, cuda_graph: bool = False):
        """
        :param name: The name of the optimizer class in ``torch.optim`` (e.g. ``Adam``).
        :param layout: The parameter layout.
        :param kwargs: The keyword arguments of the optimizer (e.g. ``lr``), and ``max_norm`` to clip the gradients.
        :param cuda_graph: Whether the steps are captured in a CUDA graph.
        """
        super().__init__()
        self._cls = getattr(torch.optim, name)
        self._kwargs = dict(kwargs)
        self._cuda_graph = cuda_graph
        self._max_norm = self._kwargs.pop("max_norm", None)
        values, gradients = sample_values(layout)
        self.params = torch.nn.ParameterList(torch.nn.Parameter(torch.from_numpy(value)) for value in values)
        for parameter, gradient in zip(self.params, gradients):
            parameter.grad = torch.from_numpy(gradient)
        self.optimizer: torch.optim.Optimizer | None = None

    def to(self, *args: Any, **kwargs: Any) -> TorchOptimizerStep:
        """Move the parameters (and their gradients) and create the optimizer for their device.

        :return: This module.
        """
        super().to(*args, **kwargs)
        options = dict(self._kwargs)
        if self.params[0].device.type == "cuda":
            options["fused"] = True
            if self._cuda_graph and "capturable" in inspect.signature(self._cls).parameters:
                options["capturable"] = True
        self.optimizer = self._cls(self.params, **options)
        return self

    def step(self) -> None:
        """Run an optimization step."""
        if self.optimizer is None:
            raise RuntimeError("The optimizer is created when moving the module to its device (see `to`)")
        if self._max_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.params, self._max_norm, foreach=True)
        self.optimizer.step()


def optimizers_namespace(nn: ModuleType) -> ModuleType:
    """Get the ``optimizers`` namespace of a Warp-NN implementation, given its ``nn`` namespace.

    :param nn: The ``nn`` namespace of the implementation (e.g. ``warp_nn.nn``, or the baseline's).

    :return: The ``optimizers`` namespace of the same package (e.g. ``warp_nn.optimizers``).
    """
    package = nn.__name__.rpartition(".")[0]
    return importlib.import_module(f"{package}.optimizers")
