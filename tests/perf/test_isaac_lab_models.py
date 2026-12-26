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

import pytest

import argparse
import dataclasses
import torch

import numpy as np
import warp as wp

import warp_nn
from perf._impl._specs import Context, Implementation
from perf.implementations import CURRENT, TORCH, Replay, WarpTorchSession
from perf.modules import FORWARD, BatchSizePlatform, InputSpec
from perf.specifications.models import ONNX_SPECS, SPECS, OnnxInput, OnnxModelSpec, TorchMlpModel
from perf.specifications.models.isaac_lab import (
    TorchActuatorLstm,
    actuator_lstm_graph,
    actuator_mlp_graph,
    torch_actuator_mlp,
)


DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
requires_cuda = pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
_SPECS = {spec.name: spec for spec in ONNX_SPECS}
_LSTM = "Isaac Lab ANYdrive LSTM (ONNX)"
_MLP = "Isaac Lab Go1 MLP (ONNX)"
_CURRENT = Implementation(CURRENT, "warp-nn", handle=warp_nn)
_TORCH = Implementation(TORCH, "PyTorch")

# node types of Isaac Lab's checkpoints
# (ActuatorNets/ANYbotics/anydrive_3_lstm.onnx and ActuatorNets/Unitree/unitree_go1.onnx)
_ANYDRIVE_LAYER_OPS = ["Constant"] * 3 + ["Slice"] + ["Constant"] * 3 + ["Slice", "LSTM", "Constant", "Squeeze"]
_ANYDRIVE_OPS = [
    "Mul",
    *_ANYDRIVE_LAYER_OPS,
    *_ANYDRIVE_LAYER_OPS,
    "Concat",
    "Concat",
    "Constant",
    "Squeeze",
    "Gemm",
    "Mul",
]
_GO1_OPS = ["Gemm", "Abs", "Constant", "Add", "Div"] * 2 + ["Gemm"]


def _context(*, cuda_graph: bool = False) -> Context:
    return Context(seed=0, session=WarpTorchSession([_CURRENT, _TORCH], device=DEVICE, cuda_graph=cuda_graph))


def _spec(name: str, batch_size: int = 3) -> OnnxModelSpec:
    return dataclasses.replace(_SPECS[name], batch_size=batch_size)


def _flatten(outputs) -> list[np.ndarray]:
    if isinstance(outputs, dict):
        outputs = tuple(outputs.values())
    if not isinstance(outputs, tuple):
        outputs = (outputs,)
    return [output.numpy() if isinstance(output, wp.array) else output.cpu().numpy() for output in outputs]


def test_specs_are_unique_isaac_lab_models():
    assert set(_SPECS) == {_LSTM, _MLP} and len(ONNX_SPECS) == 2
    # the models benchmark runs both spec tuples
    assert not _SPECS.keys() & {spec.name for spec in SPECS}
    assert all(spec.passes == (FORWARD,) for spec in ONNX_SPECS)


def test_platform_expands_batch_sizes():
    specs = BatchSizePlatform().expand(ONNX_SPECS, argparse.Namespace(batch_sizes=[12, 49152]))
    assert [(spec.name, spec.parameters) for spec in specs] == [
        (name, {"batch size": size}) for name in (_LSTM, _MLP) for size in (12, 49152)
    ]


@pytest.mark.parametrize(
    "name, graph, expected_ops",
    [(_LSTM, actuator_lstm_graph, _ANYDRIVE_OPS), (_MLP, actuator_mlp_graph, _GO1_OPS)],
)
def test_graphs_mirror_isaac_lab_checkpoints(name, graph, expected_ops):
    model = graph(_SPECS[name].torch_model())
    assert [node.op_type for node in model.graph.node] == expected_ops
    assert [entry.version for entry in model.opset_import] == [20] and model.ir_version == 9
    # the graph inputs are those of the spec, and are batched along the symbolic dimension
    assert [value.name for value in model.graph.input] == [spec.name for spec in _SPECS[name].inputs]
    for value, spec in zip(model.graph.input, _SPECS[name].inputs):
        assert value.type.tensor_type.shape.dim[spec.batch_axis].dim_param == "batch"


def test_sampled_inputs_have_the_batch_axis_in_place():
    shapes = [array.shape for array in _spec(_LSTM, batch_size=5).sample_inputs(np.random.default_rng(0))]
    assert shapes == [(1, 5, 2), (2, 5, 8), (2, 5, 8)]
    assert [array.shape for array in _spec(_MLP, batch_size=5).sample_inputs(np.random.default_rng(0))] == [(5, 6)]


def test_sample_inputs_moves_the_batch_axis_without_reordering_rows():
    spec = OnnxModelSpec("test", torch.nn.Identity, actuator_mlp_graph, (OnnxInput("x", InputSpec((2, 3)), 1),), 4)
    (array,) = spec.sample_inputs(np.random.default_rng(0))
    (batch_first,) = dataclasses.replace(spec, inputs=(OnnxInput("x", InputSpec((2, 3))),)).sample_inputs(
        np.random.default_rng(0)
    )
    assert array.flags.c_contiguous
    np.testing.assert_array_equal(array, batch_first.transpose(1, 0, 2))


@pytest.mark.parametrize("name", [_LSTM, _MLP])
def test_warp_runtime_matches_torch(name):
    # the ONNX graph holds the weights of the PyTorch counterpart: both runners (seeded alike by build) compute the
    # same outputs, which checks the graph (e.g. the LSTM gate order and the state slices), not only its node types
    spec = _spec(name)
    outputs = _flatten(spec.build(_CURRENT, _context())[FORWARD]())
    # (cuDNN's LSTM uses TF32 by default, about 1e-4 off)
    with torch.backends.cudnn.flags(allow_tf32=False):
        expected = _flatten(spec.build(_TORCH, _context())[FORWARD]())
    assert len(outputs) == len(expected)
    for output, expected_output in zip(outputs, expected):
        np.testing.assert_allclose(output, expected_output, rtol=1e-5, atol=1e-5)


@requires_cuda
@pytest.mark.parametrize("name", [_LSTM, _MLP])
@pytest.mark.parametrize("implementation", [_CURRENT, _TORCH])
def test_runners_replay_cuda_graphs(name, implementation):
    runner = _spec(name).build(implementation, _context(cuda_graph=True))
    assert isinstance(runner[FORWARD], Replay)
    runner[FORWARD]()
    wp.synchronize_device(DEVICE)


def test_lstm_rejects_mismatched_input_scales():
    with pytest.raises(ValueError, match="Expected 2 input scales, got 1"):
        TorchActuatorLstm(input_scale=(1.0,))


def test_mlp_graph_rejects_other_activations():
    with pytest.raises(ValueError, match="only supports Softsign"):
        actuator_mlp_graph(TorchMlpModel(6, (32,), 1, activation=torch.nn.ELU))


def test_go1_mlp_architecture():
    shapes = [tuple(tensor.shape) for tensor in torch_actuator_mlp().state_dict().values()]
    assert shapes == [(32, 6), (32,), (32, 32), (32,), (1, 32), (1,)]
