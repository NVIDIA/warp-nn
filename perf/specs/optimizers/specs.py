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

"""Specifications of the optimizers benchmarked by :py:mod:`perf.optimizers`.

Each optimizer configuration (:py:data:`CONFIGS`) is benchmarked on the parameters of each representative model
(:py:data:`LAYOUTS`), against its PyTorch counterpart. The cost of a step depends on the number of parameters (memory
bound kernels) and on the number of parameter tensors (one kernel launch per tensor for Warp-NN, a few multi-tensor
launches for PyTorch's fused optimizers), not on a batch size. To benchmark another configuration or model, append it
to :py:data:`CONFIGS` or :py:data:`LAYOUTS`.
"""

from __future__ import annotations

from typing import Any

import dataclasses

from ..._impl._specs import Labels, ModuleSpec
from .steps import Layout, TorchOptimizerStep, WarpOptimizerStep, mlp_shapes, optimizers_namespace


# labels of the optimizers benchmark: a single (optimization) step pass, without a size axis
LABELS = Labels(passes={"forward": "step"}, size=None, item="optimizer")


@dataclasses.dataclass(frozen=True)
class OptimizerConfig:
    """Configuration of a benchmarked optimizer, shared by its Warp-NN and PyTorch implementations."""

    name: str
    """Name of the configuration (e.g. ``Adam (clipped)``)."""

    optimizer: str
    """Name of the optimizer class, in ``warp_nn.optimizers`` and ``torch.optim`` (also the spec category)."""

    kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)
    """Keyword arguments of both optimizers (e.g. ``lr``), and ``max_norm`` to clip the gradients by their total norm."""


LR = 1e-3

CONFIGS = (
    OptimizerConfig("SGD", "SGD", {"lr": LR}),
    OptimizerConfig("SGD (momentum)", "SGD", {"lr": LR, "momentum": 0.9}),
    OptimizerConfig("Adam", "Adam", {"lr": LR}),
    # gradient clipping by the total norm, as in RL algorithms (e.g. PPO)
    OptimizerConfig("Adam (clipped)", "Adam", {"lr": LR, "max_norm": 1.0}),
    OptimizerConfig("AdamW", "AdamW", {"lr": LR, "weight_decay": 1e-2}),
)

LAYOUTS = (
    # small policy (e.g. a locomotion policy deployed on a robot)
    Layout("small MLP", mlp_shapes(48, (64, 64), 12)),
    # Isaac Lab's default actor-critic for locomotion (RSL-RL): actor and critic MLPs, and the actions' log-std
    Layout("actor-critic MLP", mlp_shapes(48, (512, 256, 128), 12) + mlp_shapes(48, (512, 256, 128), 1) + ((12,),)),
    # large model (memory bound)
    Layout("large MLP", mlp_shapes(512, (1024,) * 4, 64)),
    # many small tensors (launch bound)
    Layout("64 small tensors", ((64, 64),) * 64),
)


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


def _call(module: WarpOptimizerStep | TorchOptimizerStep) -> None:
    module.step()


def optimizer_spec(config: OptimizerConfig, layout: Layout) -> ModuleSpec:
    """Specification of an optimizer configuration on a layout.

    :param config: The optimizer configuration.
    :param layout: The parameter layout.

    :return: The specification (category: the optimizer class name), without inputs nor backward pass. Its factories
        take the execution mode (``cuda_graph``), see :py:class:`WarpOptimizerStep` and :py:class:`TorchOptimizerStep`.
    """
    return ModuleSpec(
        name=spec_name(config, layout),
        category=config.optimizer,
        warp=lambda nn, *, cuda_graph: WarpOptimizerStep(
            optimizers_namespace(nn), config.optimizer, layout, config.kwargs, cuda_graph=cuda_graph
        ),
        torch=lambda *, cuda_graph: TorchOptimizerStep(config.optimizer, layout, config.kwargs, cuda_graph=cuda_graph),
        inputs=(),
        call=_call,
        differentiable=False,
        graph_aware=True,
    )


SPECS = tuple(optimizer_spec(config, layout) for config in CONFIGS for layout in LAYOUTS)
