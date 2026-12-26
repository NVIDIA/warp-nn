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

"""Isaac Lab's neural actuator networks, run from ONNX files by :py:class:`~warp_nn.runtime.OnnxRuntime` as Isaac Lab's
``ActuatorNetLSTM`` and ``ActuatorNetMLP`` run them (one row per environment and actuated joint).

The ONNX graphs are built node for node like Isaac Lab's checkpoints (``ActuatorNets/ANYbotics/anydrive_3_lstm.onnx``
and ``ActuatorNets/Unitree/unitree_go1.onnx``, exported by PyTorch 2.11), with the weights of a PyTorch counterpart,
which is also the PyTorch reference of the benchmark. Unlike :py:class:`~perf.modules.ModuleSpec`, the Warp-NN
implementations are measured through the ONNX runtime, so that its graph execution (not only its modules) is covered.
"""

from __future__ import annotations

from typing import Callable

import dataclasses
import importlib
import pathlib
import tempfile
from types import ModuleType
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

import numpy as np
import warp as wp

from ..._impl._specs import Context, Runner
from ...implementations import WarpTorchSession, WarpTorchSpec, capture_torch, capture_warp
from ...modules import FORWARD, InputSpec
from .mlp import TorchMlpModel


# opset and IR version of Isaac Lab's checkpoints
OPSET = 20
IR_VERSION = 9
BATCH = "batch"  # symbolic batch dimension of the graph inputs and outputs
# ANYdrive 3 LSTM checkpoint: layers, hidden size, and scales of the (position error, velocity) input and of the torque
ANYDRIVE_NUM_LAYERS = 2
ANYDRIVE_HIDDEN_SIZE = 8
ANYDRIVE_INPUT_SCALE = (2.0, 0.25)
ANYDRIVE_OUTPUT_SCALE = 20.0
# PyTorch stores the LSTM gates as (input, forget, cell, output), ONNX as (input, output, forget, cell)
_ONNX_GATE_ORDER = (0, 3, 1, 2)


class TorchActuatorLstm(torch.nn.Module):
    """Actuator LSTM of Isaac Lab's ANYdrive checkpoint, in PyTorch."""

    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = ANYDRIVE_HIDDEN_SIZE,
        num_layers: int = ANYDRIVE_NUM_LAYERS,
        input_scale: tuple[float, ...] = ANYDRIVE_INPUT_SCALE,
        output_scale: float = ANYDRIVE_OUTPUT_SCALE,
    ):
        """Stacked LSTM with scaled inputs and a scaled linear torque head, one time step at a time (time major), as
        in Isaac Lab's ANYdrive checkpoint: ``(input (1, batch, input_size), h0, c0) -> (torque (batch, 1), h1, c1)``,
        with states of shape ``(num_layers, batch, hidden_size)``.

        :param input_size: The number of input features.
        :param hidden_size: The number of hidden features.
        :param num_layers: The number of stacked LSTM layers.
        :param input_scale: The scale of each input feature.
        :param output_scale: The scale of the torque.
        """
        super().__init__()
        if len(input_scale) != input_size:
            raise ValueError(f"Expected {input_size} input scales, got {len(input_scale)}")
        self.lstm = torch.nn.LSTM(input_size, hidden_size, num_layers)
        self.head = torch.nn.Linear(hidden_size, 1)
        self.register_buffer("input_scale", torch.tensor(input_scale, dtype=torch.float32).reshape(1, 1, -1))
        self.register_buffer("output_scale", torch.tensor([output_scale], dtype=torch.float32))

    def forward(
        self, input: torch.Tensor, h0: torch.Tensor, c0: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        output, (h1, c1) = self.lstm(input * self.input_scale, (h0, c0))
        return self.head(output[0]) * self.output_scale, h1, c1


def torch_actuator_mlp() -> TorchMlpModel:
    """Build the PyTorch counterpart of Isaac Lab's Go1 checkpoint: an MLP from 6 inputs (position errors and
    velocities of 3 history steps) through two 32-unit Softsign layers to the torque.

    :return: The model.
    """
    return TorchMlpModel(6, (32, 32), 1, activation=torch.nn.Softsign)


def _numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.float32)


def _value_info(name: str, shape: tuple[int | str, ...]) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, list(shape))


def _model(
    nodes: list[onnx.NodeProto],
    initializers: dict[str, np.ndarray],
    inputs: list[onnx.ValueInfoProto],
    outputs: list[onnx.ValueInfoProto],
    name: str,
) -> onnx.ModelProto:
    graph = helper.make_graph(
        nodes, name, inputs, outputs, [numpy_helper.from_array(value, name) for name, value in initializers.items()]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=IR_VERSION)
    onnx.checker.check_model(model)
    return model


class _Nodes(list):
    """Nodes of a graph, with ``Constant`` nodes for the constant operands (as PyTorch exports them)."""

    def constant(self, value: np.ndarray) -> str:
        name = f"constant_{len(self)}"
        self.append(helper.make_node("Constant", [], [name], value=numpy_helper.from_array(value)))
        return name

    def add(self, op_type: str, inputs: list[str], **attributes) -> str:
        name = f"{op_type.lower()}_{len(self)}"
        self.append(helper.make_node(op_type, inputs, [name], **attributes))
        return name


def actuator_lstm_graph(module: TorchActuatorLstm) -> onnx.ModelProto:
    """Build the ONNX graph of an actuator LSTM, node for node as Isaac Lab's ANYdrive checkpoint: one ``LSTM`` node
    per layer, fed by ``Slice`` nodes of the stacked states, whose outputs are concatenated, and a ``Gemm`` head.

    :param module: The model whose weights the graph holds.

    :return: The ONNX model, with inputs ``input``, ``h0`` and ``c0`` and outputs ``torque``, ``h1`` and ``c1``.
    """
    lstm = module.lstm
    hidden_size, num_layers = lstm.hidden_size, lstm.num_layers

    def gates(tensor: torch.Tensor) -> np.ndarray:  # (4 * hidden, ...) from PyTorch to ONNX gate order
        blocks = np.split(_numpy(tensor), 4)
        return np.concatenate([blocks[index] for index in _ONNX_GATE_ORDER])

    initializers = {"in_scale": _numpy(module.input_scale), "out_scale": _numpy(module.output_scale)}
    nodes = _Nodes()
    x = nodes.add("Mul", ["in_scale", "input"])
    hidden_outputs, cell_outputs = [], []
    for layer in range(num_layers):
        weights = [f"W_{layer}", f"R_{layer}", f"B_{layer}"]
        initializers[weights[0]] = gates(getattr(lstm, f"weight_ih_l{layer}"))[None]
        initializers[weights[1]] = gates(getattr(lstm, f"weight_hh_l{layer}"))[None]
        initializers[weights[2]] = np.concatenate(
            [gates(getattr(lstm, f"bias_ih_l{layer}")), gates(getattr(lstm, f"bias_hh_l{layer}"))]
        )[None]
        states = []
        for state in ("h0", "c0"):
            bounds = [nodes.constant(np.array([value], dtype=np.int64)) for value in (0, layer, layer + 1)]
            states.append(nodes.add("Slice", [state, bounds[1], bounds[2], bounds[0]]))
        y, y_h, y_c = f"Y_{layer}", f"Y_h_{layer}", f"Y_c_{layer}"
        nodes.append(helper.make_node("LSTM", [x, *weights, "", *states], [y, y_h, y_c], hidden_size=hidden_size))
        x = nodes.add("Squeeze", [y, nodes.constant(np.array([1], dtype=np.int64))])
        hidden_outputs.append(y_h)
        cell_outputs.append(y_c)
    nodes.append(helper.make_node("Concat", hidden_outputs, ["h1"], axis=0))
    nodes.append(helper.make_node("Concat", cell_outputs, ["c1"], axis=0))
    x = nodes.add("Squeeze", [x, nodes.constant(np.array([0], dtype=np.int64))])
    initializers["head.weight"], initializers["head.bias"] = _numpy(module.head.weight), _numpy(module.head.bias)
    x = nodes.add("Gemm", [x, "head.weight", "head.bias"], alpha=1.0, beta=1.0, transB=1)
    nodes.append(helper.make_node("Mul", ["out_scale", x], ["torque"]))

    state_shape = (num_layers, BATCH, hidden_size)
    inputs = [_value_info("input", (1, BATCH, lstm.input_size))]
    inputs += [_value_info(name, state_shape) for name in ("h0", "c0")]
    outputs = [_value_info("torque", (BATCH, 1))] + [_value_info(name, state_shape) for name in ("h1", "c1")]
    return _model(nodes, initializers, inputs, outputs, "actuator_lstm")


def actuator_mlp_graph(module: TorchMlpModel) -> onnx.ModelProto:
    """Build the ONNX graph of an actuator MLP, node for node as Isaac Lab's Go1 checkpoint: ``Gemm`` layers with
    Softsign activations decomposed into ``Abs``, ``Add`` and ``Div`` nodes.

    :param module: The model whose weights the graph holds (Softsign activations).

    :return: The ONNX model, with input ``input`` and output ``effort``.
    """
    layers = list(module.mlp)
    linears = [layer for layer in layers if isinstance(layer, torch.nn.Linear)]
    if any(not isinstance(layer, torch.nn.Softsign) for layer in layers if not isinstance(layer, torch.nn.Linear)):
        raise ValueError("The actuator MLP graph only supports Softsign activations")
    initializers = {}
    nodes = _Nodes()
    x = "input"
    for index, linear in enumerate(linears):
        weight, bias = f"{index}.weight", f"{index}.bias"
        initializers[weight], initializers[bias] = _numpy(linear.weight), _numpy(linear.bias)
        if index == len(linears) - 1:
            nodes.append(helper.make_node("Gemm", [x, weight, bias], ["effort"], alpha=1.0, beta=1.0, transB=1))
            break
        y = nodes.add("Gemm", [x, weight, bias], alpha=1.0, beta=1.0, transB=1)
        denominator = nodes.add("Add", [nodes.add("Abs", [y]), nodes.constant(np.array(1.0, dtype=np.float32))])
        x = nodes.add("Div", [y, denominator])
    inputs = [_value_info("input", (BATCH, linears[0].in_features))]
    outputs = [_value_info("effort", (BATCH, linears[-1].out_features))]
    return _model(nodes, initializers, inputs, outputs, "actuator_mlp")


@dataclasses.dataclass(frozen=True)
class OnnxInput:
    """Specification of an ONNX graph input."""

    name: str
    """Name of the graph input."""

    values: InputSpec
    """Specification of the values, sampled with the batch dimension first."""

    batch_axis: int = 0
    """Axis of the batch dimension in the graph input (e.g. 1 for time-major sequences and stacked states)."""


@dataclasses.dataclass(frozen=True)
class OnnxModelSpec(WarpTorchSpec):
    """Specification of a model benchmarked through Warp-NN's ONNX runtime (forward pass only), against its PyTorch
    counterpart (see :py:class:`_specs.Spec`).

    Recurrent models receive the sampled states and process one time step; their output states are not fed back.
    """

    name: str
    """Name of the benchmark."""

    torch_model: Callable[[], torch.nn.Module]
    """Factory of the PyTorch model (whose forward pass takes the inputs in the order of :py:attr:`inputs`)."""

    graph: Callable[[torch.nn.Module], onnx.ModelProto]
    """Builder of the ONNX graph, from the PyTorch model whose weights it holds."""

    inputs: tuple[OnnxInput, ...]
    """Specifications of the graph inputs."""

    batch_size: int = 1
    """Batch size of the inputs (see :py:class:`~perf.modules.BatchSizePlatform`)."""

    @property
    def passes(self) -> tuple[str, ...]:
        return (FORWARD,)

    @property
    def parameters(self) -> dict[str, int]:
        return {"batch size": self.batch_size}

    def sample_inputs(self, rng: np.random.Generator) -> list[np.ndarray]:
        """Sample the graph inputs, for the batch size of the spec, with their batch dimension in place.

        :param rng: The random number generator.

        :return: The sampled input arrays, in the order of :py:attr:`inputs`.
        """
        return [
            np.ascontiguousarray(np.moveaxis(spec.values.sample(self.batch_size, rng), 0, spec.batch_axis))
            for spec in self.inputs
        ]

    def build_torch(self, context: Context[WarpTorchSession]) -> Runner:
        device = context.session.device
        module = self.torch_model().to(device)
        inputs = [
            torch.tensor(array, device=device) for array in self.sample_inputs(np.random.default_rng(context.seed))
        ]

        def make_forward() -> Callable[[], object]:
            def forward():
                with torch.no_grad():
                    return module(*inputs)

            return forward

        if context.session.cuda_graph:
            return {FORWARD: capture_torch(make_forward, device)}
        forward = make_forward()
        forward()  # warmup execution
        return {FORWARD: forward}

    def build_warp(self, package: ModuleType, context: Context[WarpTorchSession]) -> Runner:
        device = context.session.device
        runtime_class = importlib.import_module(f"{package.__name__}.runtime").OnnxRuntime
        # the runtime reads the file when it is created
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory, "model.onnx")
            onnx.save(self.graph(self.torch_model()), path)
            runtime = runtime_class(str(path), device=device)
        arrays = self.sample_inputs(np.random.default_rng(context.seed))
        feeds = {spec.name: wp.array(array, device=device) for spec, array in zip(self.inputs, arrays)}

        def forward():
            return runtime(feeds)

        # warmup execution (always): the first call compiles/loads the kernels and allocates the cached arrays, which
        # must not be timed nor happen during a CUDA graph capture
        forward()
        if context.session.cuda_graph:
            return {FORWARD: capture_warp(forward, device)}
        return {FORWARD: forward}


_ANYDRIVE_STATE = InputSpec((ANYDRIVE_NUM_LAYERS, ANYDRIVE_HIDDEN_SIZE))

ONNX_SPECS = (
    # the batch size counts the actuated joints of all the environments (e.g. 4096 ANYmal envs x 12 joints = 49152)
    OnnxModelSpec(
        name="Isaac Lab ANYdrive LSTM (ONNX)",
        torch_model=TorchActuatorLstm,
        graph=actuator_lstm_graph,
        inputs=(
            OnnxInput("input", InputSpec((1, len(ANYDRIVE_INPUT_SCALE))), batch_axis=1),
            OnnxInput("h0", _ANYDRIVE_STATE, batch_axis=1),
            OnnxInput("c0", _ANYDRIVE_STATE, batch_axis=1),
        ),
    ),
    OnnxModelSpec(
        name="Isaac Lab Go1 MLP (ONNX)",
        torch_model=torch_actuator_mlp,
        graph=actuator_mlp_graph,
        inputs=(OnnxInput("input", InputSpec((6,))),),
    ),
)
