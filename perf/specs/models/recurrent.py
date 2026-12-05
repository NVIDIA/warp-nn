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

"""Recurrent models (with a linear output head) benchmarked as custom models, with their PyTorch counterparts."""

from __future__ import annotations

from types import ModuleType
import torch

import warp as wp

import warp_nn.nn


def lstm_model_class(nn: ModuleType) -> type[warp_nn.nn.Module]:
    """Build the :py:class:`LstmModel` class (LSTM with a linear decoder) on the modules of a Warp-NN implementation.

    The class is built on the given ``nn`` namespace (e.g. of the current or of a baseline implementation),
    so that the model can be benchmarked with each implementation.

    :param nn: The ``nn`` namespace of the Warp-NN implementation.

    :return: The model class.
    """

    class LstmModel(nn.Module):
        def __init__(self, input_size: int, hidden_size: int, output_size: int = 1, *, num_layers: int = 1):
            """Long Short-Term Memory (LSTM) followed by a linear decoder of the last time step:
            ``(batch_size, sequence_length, input_size) -> LSTM -> last time step -> Linear ->
            (batch_size, output_size)``.

            :param input_size: The number of input features.
            :param hidden_size: The number of hidden features.
            :param output_size: The number of output features.
            :param num_layers: The number of stacked recurrent layers.
            """
            super().__init__()
            self.hidden_size = hidden_size
            self.num_layers = num_layers
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers)
            self.decoder = nn.Linear(hidden_size, output_size)

            # register sub-modules and parameters
            super().__post_init__()

        def __call__(
            self, input: wp.array, hidden: tuple[wp.array, wp.array] | None = None
        ) -> tuple[wp.array, tuple[wp.array, wp.array]]:
            """Forward pass of the network.

            .. note::

                The returned arrays are cached by the modules and overwritten by the next forward pass with the same
                input shape. They can be passed back as ``hidden`` to step the network, but must be copied if their
                values are needed after the next forward pass.

            :param input: The input sequence array, with shape ``(batch_size, sequence_length, input_size)``.
            :param hidden: A tuple of the initial hidden state and cell state arrays, both with shapes
                ``(num_layers, batch_size, hidden_size)``. If not given, they default to zeros.

            :return: A tuple of the output array, with shape ``(batch_size, output_size)``, and a tuple of the final
                hidden state and cell state arrays, both with shapes ``(num_layers, batch_size, hidden_size)``.
            """
            output, hidden = self.lstm(input, hidden)
            return self.decoder(output[:, -1]), hidden

    return LstmModel


# LSTM with a linear decoder built on the current Warp-NN implementation
LstmModel = lstm_model_class(warp_nn.nn)


class TorchLstmModel(torch.nn.Module):
    """PyTorch counterpart of :py:class:`LstmModel`."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int = 1, *, num_layers: int = 1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = torch.nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.decoder = torch.nn.Linear(hidden_size, output_size)

    def forward(self, input, hidden=None):
        output, hidden = self.lstm(input, hidden)
        return self.decoder(output[:, -1, :]), hidden


def gru_cell_model_class(nn: ModuleType) -> type[warp_nn.nn.Module]:
    """Build the :py:class:`GruCellModel` class (stacked GRU cells with a linear head) on the modules of a Warp-NN
    implementation.

    The class is built on the given ``nn`` namespace (e.g. of the current or of a baseline implementation),
    so that the model can be benchmarked with each implementation.

    :param nn: The ``nn`` namespace of the Warp-NN implementation.

    :return: The model class.
    """

    class GruCellModel(nn.Module):
        def __init__(
            self,
            input_size: int,
            hidden_size: int,
            output_size: int = 1,
            *,
            num_layers: int = 1,
            apply_tanh: bool = False,
        ):
            """Stacked single-step GRU cells followed by a linear head and an optional Tanh:
            ``(batch_size, input_size) -> GRUCell(s) -> Linear -> optional Tanh -> (batch_size, output_size)``.

            :param input_size: The number of input features.
            :param hidden_size: The number of hidden features of each cell.
            :param output_size: The number of output features.
            :param num_layers: The number of stacked cells.
            :param apply_tanh: Whether to apply a Tanh to the output of the head.

            :raises ValueError: If the number of layers is not positive.
            """
            super().__init__()
            if num_layers < 1:
                raise ValueError("num_layers must be positive")
            self.num_layers = num_layers
            self.layers = []
            for index in range(num_layers):
                layer = nn.GRUCell(input_size if index == 0 else hidden_size, hidden_size)
                self.register_module(f"layer_{index}", layer)
                self.layers.append(layer)
            self.decoder = nn.Linear(hidden_size, output_size)
            self.activation = nn.Tanh() if apply_tanh else nn.Identity()

            # register sub-modules and parameters
            super().__post_init__()

        def __call__(self, input: wp.array, hidden: tuple[wp.array, ...]) -> tuple[wp.array, tuple[wp.array, ...]]:
            """Forward pass of the network (one time step).

            :param input: The input array, with shape ``(batch_size, input_size)``.
            :param hidden: The hidden state array of each cell, with shape ``(batch_size, hidden_size)``.

            :return: A tuple of the output array, with shape ``(batch_size, output_size)``, and the new hidden states.

            :raises ValueError: If the number of hidden states is not the number of layers.
            """
            if len(hidden) != self.num_layers:
                raise ValueError("Expected one hidden state per GRU layer")
            states = []
            for layer, state in zip(self.layers, hidden):
                input = layer(input, state)
                states.append(input)
            return self.activation(self.decoder(input)), tuple(states)

    return GruCellModel


# stacked GRU cells with a linear head built on the current Warp-NN implementation
GruCellModel = gru_cell_model_class(warp_nn.nn)


class TorchGruCellModel(torch.nn.Module):
    """PyTorch counterpart of :py:class:`GruCellModel`."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int = 1,
        *,
        num_layers: int = 1,
        apply_tanh: bool = False,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        self.num_layers = num_layers
        self.layers = torch.nn.ModuleList(
            torch.nn.GRUCell(input_size if index == 0 else hidden_size, hidden_size) for index in range(num_layers)
        )
        self.decoder = torch.nn.Linear(hidden_size, output_size)
        self.activation = torch.nn.Tanh() if apply_tanh else torch.nn.Identity()

    def forward(self, input, hidden):
        if len(hidden) != self.num_layers:
            raise ValueError("Expected one hidden state per GRU layer")
        states = []
        for layer, state in zip(self.layers, hidden):
            input = layer(input, state)
            states.append(input)
        return self.activation(self.decoder(input)), tuple(states)
