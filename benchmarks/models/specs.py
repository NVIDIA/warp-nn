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

"""Specifications of the custom models benchmarked by :py:mod:`benchmarks.benchmark_models`.

Each model is benchmarked end to end (inference only) against a PyTorch counterpart. The model architectures are
defined in the other sub-modules of this package. To benchmark another model, append a :py:class:`ModuleSpec`
(Warp-NN model, PyTorch counterpart and input specifications) to :py:data:`SPECS`.
"""

from __future__ import annotations

from .._specs import InputSpec, ModuleSpec
from .mlp import TorchMlpModel, mlp_model_class
from .recurrent import TorchGruCellModel, TorchLstmModel, gru_cell_model_class, lstm_model_class


CATEGORY = "models"


def _call_lstm(module, input, hidden, cell):
    # InputSpec stores the batch dimension first; the LSTM states have the layers first. With a single layer, prepending
    # the layer dimension is a plain reshape (more layers would need a transposition, so _lstm only builds one layer)
    assert module.num_layers == 1, "the LSTM states of the specs are only laid out for a single layer"
    shape = (1, input.shape[0], module.hidden_size)
    return module(input, (hidden.reshape(shape), cell.reshape(shape)))


def _call_gru_cells(module, input, hidden):
    return module(input, tuple(hidden[:, index] for index in range(module.num_layers)))


def _mlp(name: str, input_size: int, hidden_sizes: tuple[int, ...], output_size: int) -> ModuleSpec:
    return ModuleSpec(
        name=name,
        category=CATEGORY,
        warp=lambda nn: mlp_model_class(nn)(input_size, hidden_sizes, output_size),
        torch=lambda: TorchMlpModel(input_size, hidden_sizes, output_size),
        inputs=(InputSpec((input_size,)),),
        differentiable=False,
    )


def _lstm(name: str, input_size: int, hidden_size: int) -> ModuleSpec:
    # one time step from zero states (single layer, see _call_lstm)
    state = InputSpec((hidden_size,), low=0.0, high=0.0)
    return ModuleSpec(
        name=name,
        category=CATEGORY,
        warp=lambda nn: lstm_model_class(nn)(input_size, hidden_size),
        torch=lambda: TorchLstmModel(input_size, hidden_size),
        inputs=(InputSpec((1, input_size)), state, state),
        call=_call_lstm,
        differentiable=False,
    )


def _gru_cells(name: str, input_size: int, hidden_size: int, *, num_layers: int, apply_tanh: bool) -> ModuleSpec:
    # one time step from zero states
    return ModuleSpec(
        name=name,
        category=CATEGORY,
        warp=lambda nn: gru_cell_model_class(nn)(input_size, hidden_size, num_layers=num_layers, apply_tanh=apply_tanh),
        torch=lambda: TorchGruCellModel(input_size, hidden_size, num_layers=num_layers, apply_tanh=apply_tanh),
        inputs=(InputSpec((input_size,)), InputSpec((num_layers, hidden_size), low=0.0, high=0.0)),
        call=_call_gru_cells,
        differentiable=False,
    )


SPECS = (
    # Newton actuator networks (DriveNeuralMLP/LSTM/GRU checkpoints; the batch size counts actuators).
    # MLP: scaled position error and joint velocity (2 features, or 6 history-stacked) to the effort. The 3x32 ELU
    # hidden layers are a representative checkpoint; the single linear layer matches Newton's ``_build_mlp_onnx``
    _mlp("Newton MLP", 2, (32, 32, 32), 1),
    _mlp("Newton MLP (history)", 6, (32, 32, 32), 1),
    _mlp("Newton MLP (linear reference)", 2, (), 1),
    # LSTM: one 8-unit layer and a linear effort decoder (Newton's ``_LSTMNet``), one time step from zero states
    _lstm("Newton LSTM", 2, 8),
    # GRU: four normalized features and four-unit cells (``TestDriveNeuralGRU``), stacked as in ``DriveNeuralGRU``
    _gru_cells("Newton GRU", 4, 4, num_layers=1, apply_tanh=False),
    _gru_cells("Newton GRU (stacked, Tanh head)", 4, 4, num_layers=2, apply_tanh=True),
    # Isaac Sim's H1 locomotion policy (``physx_policy.pt``, exported to the ``policy.onnx`` of Isaac Sim's
    # ``benchmarks.robot_motion.policy.h1`` benchmark): 69 observations to 19 joint actions (batch size counts robots)
    _mlp("H1 policy MLP", 69, (128, 128, 128), 19),
)
