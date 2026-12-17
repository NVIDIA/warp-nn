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

"""Multilayer perceptron (MLP) shared by the benchmarked models, with its PyTorch counterpart."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from types import ModuleType
import torch

import warp as wp

import warp_nn.nn


def mlp_model_class(nn: ModuleType) -> type[warp_nn.nn.Module]:
    """Build the :py:class:`MlpModel` class (multilayer perceptron) on the modules of a Warp-NN implementation.

    The class is built on the given ``nn`` namespace (e.g. of the current or of a baseline implementation),
    so that the model can be benchmarked with each implementation.

    :param nn: The ``nn`` namespace of the Warp-NN implementation.

    :return: The model class.
    """

    class MlpModel(nn.Module):
        def __init__(
            self,
            input_size: int,
            hidden_sizes: Sequence[int],
            output_size: int,
            *,
            activation: Callable[[], nn.Module] = nn.ELU,
        ):
            """Multilayer perceptron (MLP):
            ``(batch_size, input_size) -> Linear -> activation -> ... -> Linear -> (batch_size, output_size)``.

            :param input_size: The number of input features.
            :param hidden_sizes: The number of features of each hidden layer. If empty, the network is a single
                linear layer.
            :param output_size: The number of output features.
            :param activation: Factory of the activation module applied after each hidden layer.

            :raises ValueError: If the input or output size is not positive.
            """
            super().__init__()
            if input_size < 1 or output_size < 1:
                raise ValueError(f"The input and output sizes must be positive, got {input_size} and {output_size}")
            layers = []
            in_features = input_size
            for out_features in hidden_sizes:
                layers += [nn.Linear(in_features, out_features), activation()]
                in_features = out_features
            layers.append(nn.Linear(in_features, output_size))
            self.mlp = nn.Sequential(*layers)

            # register sub-modules and parameters
            super().__post_init__()

        def __call__(self, input: wp.array) -> wp.array:
            """Forward pass of the network.

            :param input: The input array, with shape ``(batch_size, input_size)``.

            :return: The output array, with shape ``(batch_size, output_size)``.
            """
            return self.mlp(input)

    return MlpModel


# multilayer perceptron built on the current Warp-NN implementation
MlpModel = mlp_model_class(warp_nn.nn)


class TorchMlpModel(torch.nn.Module):
    """PyTorch counterpart of :py:class:`MlpModel` (with the same state dictionary keys)."""

    def __init__(
        self,
        input_size: int,
        hidden_sizes: Sequence[int],
        output_size: int,
        *,
        activation: Callable[[], torch.nn.Module] = torch.nn.ELU,
    ):
        super().__init__()
        if input_size < 1 or output_size < 1:
            raise ValueError(f"The input and output sizes must be positive, got {input_size} and {output_size}")
        layers = []
        in_features = input_size
        for out_features in hidden_sizes:
            layers += [torch.nn.Linear(in_features, out_features), activation()]
            in_features = out_features
        layers.append(torch.nn.Linear(in_features, output_size))
        self.mlp = torch.nn.Sequential(*layers)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.mlp(input)
