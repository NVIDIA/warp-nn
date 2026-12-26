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

"""Custom models benchmarked by :py:mod:`perf.models`: their architectures (Warp-NN and PyTorch
counterparts) and their specifications (``SPECS``, and ``ONNX_SPECS`` run through the ONNX runtime)."""

from .isaac_lab import ONNX_SPECS, OnnxInput, OnnxModelSpec
from .mlp import MlpModel, TorchMlpModel, mlp_model_class
from .recurrent import (
    GruCellModel,
    LstmModel,
    TorchGruCellModel,
    TorchLstmModel,
    gru_cell_model_class,
    lstm_model_class,
)
from .specs import SPECS


__all__ = [
    "MlpModel",
    "TorchMlpModel",
    "mlp_model_class",
    "LstmModel",
    "TorchLstmModel",
    "lstm_model_class",
    "GruCellModel",
    "TorchGruCellModel",
    "gru_cell_model_class",
    "SPECS",
    "ONNX_SPECS",
    "OnnxInput",
    "OnnxModelSpec",
]
