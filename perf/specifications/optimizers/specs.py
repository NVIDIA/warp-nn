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

from ...optimizers import Layout, OptimizerConfig, OptimizerSpec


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

SPECS = tuple(OptimizerSpec(config, layout) for config in CONFIGS for layout in LAYOUTS)
