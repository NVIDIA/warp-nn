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
import json
import re
import types
import torch

import numpy as np
import warp as wp

import warp_nn.nn as nn
from perf import models
from perf._impl import _cli, _main
from perf.specs.models import (
    SPECS,
    GruCellModel,
    LstmModel,
    MlpModel,
    TorchGruCellModel,
    TorchLstmModel,
    TorchMlpModel,
    gru_cell_model_class,
    lstm_model_class,
    mlp_model_class,
)


DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
_SPECS = {spec.name: spec for spec in SPECS}


def _copy_torch_weights(warp_module: nn.Module, torch_module: torch.nn.Module) -> None:
    # the Warp-NN GRU cells are registered as ``layer_<index>``, the Torch ones as ``layers.<index>``
    state_dict = {
        re.sub(r"^layers\.(\d+)\.", r"layer_\1.", name): tensor.detach().cpu().numpy()
        for name, tensor in torch_module.state_dict().items()
    }
    assert set(state_dict) == set(warp_module.state_dict())
    warp_module.load_state_dict(state_dict)


def test_specs_are_unique_inference_only_models():
    assert len(_SPECS) == len(SPECS)
    assert {spec.category for spec in SPECS} == {"models"}
    assert all(not spec.differentiable for spec in SPECS)


def _flatten(outputs) -> list:
    return [array for output in outputs for array in _flatten(output)] if isinstance(outputs, tuple) else [outputs]


@pytest.mark.parametrize("name", [spec.name for spec in SPECS])
def test_specs_match_torch(name):
    spec = _SPECS[name]
    warp_module, torch_module = spec.warp(nn).to(DEVICE), spec.torch()
    _copy_torch_weights(warp_module, torch_module)
    # random values for all the inputs (including the recurrent states, which the specs sample as zeros) so that the
    # call adapters' state layouts are checked too
    rng = np.random.default_rng(0)
    arrays = [rng.standard_normal(array.shape).astype(np.float32) for array in spec.sample_inputs(3, rng)]

    outputs = _flatten(spec.call(warp_module, *(wp.array(array, device=DEVICE) for array in arrays)))
    with torch.no_grad():
        expected = _flatten(spec.call(torch_module, *map(torch.from_numpy, arrays)))
    assert len(outputs) == len(expected)
    for output, expected_output in zip(outputs, expected):
        np.testing.assert_allclose(output.numpy(), expected_output.numpy(), rtol=1e-5, atol=1e-5)


class _Recorder:
    """Stand-in module that returns the arguments that a spec's call adapter passes to it."""

    def __init__(self, **attributes):
        self.__dict__.update(attributes)

    def __call__(self, *args):
        return args


def test_lstm_call_passes_layer_first_states():
    batch, hidden_size = 3, 5
    input, hidden, cell = (torch.randn(batch, *shape) for shape in [(1, 2), (hidden_size,), (hidden_size,)])
    module = _Recorder(num_layers=1, hidden_size=hidden_size)
    passed_input, (passed_hidden, passed_cell) = _SPECS["Newton LSTM"].call(module, input, hidden, cell)
    assert passed_input is input
    torch.testing.assert_close(passed_hidden, hidden.unsqueeze(0))
    torch.testing.assert_close(passed_cell, cell.unsqueeze(0))
    with pytest.raises(AssertionError, match="single layer"):
        _SPECS["Newton LSTM"].call(_Recorder(num_layers=2, hidden_size=hidden_size), input, hidden, cell)


def test_gru_cells_call_passes_one_state_per_layer():
    hidden = torch.randn(3, 2, 4)  # (batch_size, num_layers, hidden_size), as sampled by the spec
    _, states = _SPECS["Newton GRU (stacked, Tanh head)"].call(_Recorder(num_layers=2), torch.randn(3, 4), hidden)
    assert len(states) == 2
    for index, state in enumerate(states):
        torch.testing.assert_close(state, hidden[:, index])


def test_h1_policy_architecture():
    spec = _SPECS["H1 policy MLP"]
    torch_shapes = {name: tuple(tensor.shape) for name, tensor in spec.torch().state_dict().items()}
    # Warp-NN stores the biases as column vectors, so compare the number of elements of each parameter
    warp_sizes = {name: array.size for name, array in spec.warp(nn).state_dict().items()}
    assert warp_sizes == {name: int(np.prod(shape)) for name, shape in torch_shapes.items()}
    assert [shape for name, shape in torch_shapes.items() if name.endswith("weight")] == [
        (128, 69),
        (128, 128),
        (128, 128),
        (19, 128),
    ]
    assert sum(np.prod(shape) for shape in torch_shapes.values()) == 44435


@pytest.mark.parametrize("model", [MlpModel, TorchMlpModel])
@pytest.mark.parametrize("sizes", [(0, 19), (69, 0)])
def test_mlp_model_rejects_non_positive_sizes(model, sizes):
    with pytest.raises(ValueError, match="must be positive"):
        model(sizes[0], (128,), sizes[1])


def test_mlp_models_share_the_activation_and_state_dict_keys():
    warp_module = MlpModel(3, (4,), 2, activation=nn.Tanh).to(DEVICE)
    torch_module = TorchMlpModel(3, (4,), 2, activation=torch.nn.Tanh)
    _copy_torch_weights(warp_module, torch_module)
    input = np.linspace(-1.0, 1.0, 6, dtype=np.float32).reshape(2, 3)
    with torch.no_grad():
        expected = torch_module(torch.from_numpy(input)).numpy()
    np.testing.assert_allclose(warp_module(wp.array(input, device=DEVICE)).numpy(), expected, rtol=1e-5, atol=1e-5)


def test_gru_cell_model_matches_torch():
    warp_module = GruCellModel(4, 4, 3, num_layers=2, apply_tanh=True).to(DEVICE)
    torch_module = TorchGruCellModel(4, 4, 3, num_layers=2, apply_tanh=True)
    _copy_torch_weights(warp_module, torch_module)
    rng = np.random.default_rng(0)
    input, *hidden = (rng.standard_normal((5, 4)).astype(np.float32) for _ in range(3))

    output, states = warp_module(wp.array(input, device=DEVICE), tuple(wp.array(h, device=DEVICE) for h in hidden))
    with torch.no_grad():
        expected, expected_states = torch_module(torch.from_numpy(input), tuple(map(torch.from_numpy, hidden)))
    np.testing.assert_allclose(output.numpy(), expected.numpy(), rtol=1e-5, atol=1e-5)
    for state, expected_state in zip(states, expected_states):
        np.testing.assert_allclose(state.numpy(), expected_state.numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("model", [GruCellModel, TorchGruCellModel])
def test_gru_cell_model_validates_layers(model):
    with pytest.raises(ValueError, match="num_layers must be positive"):
        model(4, 4, num_layers=0)


@pytest.mark.parametrize("model", [GruCellModel, TorchGruCellModel])
def test_gru_cell_model_requires_one_state_per_layer(model):
    module = model(4, 4, num_layers=2)
    if model is GruCellModel:
        module, input, state = module.to(DEVICE), wp.zeros((1, 4), device=DEVICE), wp.zeros((1, 4), device=DEVICE)
    else:
        input, state = torch.zeros(1, 4), torch.zeros(1, 4)
    with pytest.raises(ValueError, match="one hidden state per GRU layer"):
        module(input, (state,))


@pytest.mark.parametrize("initial_state", [True, False])
def test_lstm_model_matches_torch(initial_state):
    warp_module = LstmModel(3, 5, 2, num_layers=2).to(DEVICE)
    torch_module = TorchLstmModel(3, 5, 2, num_layers=2)
    _copy_torch_weights(warp_module, torch_module)
    rng = np.random.default_rng(0)
    input = rng.standard_normal((4, 6, 3)).astype(np.float32)
    hidden = tuple(rng.standard_normal((2, 4, 5)).astype(np.float32) for _ in range(2)) if initial_state else None

    output, states = warp_module(
        wp.array(input, device=DEVICE), None if hidden is None else tuple(wp.array(h, device=DEVICE) for h in hidden)
    )
    with torch.no_grad():
        expected, expected_states = torch_module(
            torch.from_numpy(input), None if hidden is None else tuple(map(torch.from_numpy, hidden))
        )
    assert output.shape == (4, 2)
    np.testing.assert_allclose(output.numpy(), expected.numpy(), rtol=1e-5, atol=1e-5)
    for state, expected_state in zip(states, expected_states):
        np.testing.assert_allclose(state.numpy(), expected_state.numpy(), rtol=1e-5, atol=1e-5)


FAST_ARGS = ["--batch-sizes", "1", "--samples", "2", "--min-samples", "1", "--min-sample-time", "0.0001"]
FAST_ARGS += ["--warmup-time", "0", "--device-warmup", "0", "--device", DEVICE]


def test_model_classes_are_built_on_the_given_implementation():
    # e.g. the baseline implementation: here, a namespace with a recording Linear module
    created = []

    class Linear(nn.Linear):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

    namespace = types.SimpleNamespace(**{**{name: getattr(nn, name) for name in dir(nn)}, "Linear": Linear})
    model = mlp_model_class(namespace)(3, (4,), 2)
    assert isinstance(model, nn.Module) and type(model) is not MlpModel and len(created) == 2
    assert mlp_model_class(nn) is not MlpModel and type(MlpModel(3, (4,), 2)) is MlpModel
    for factory in (lstm_model_class, gru_cell_model_class):
        assert issubclass(factory(namespace), nn.Module)


def test_main_against_baseline(tmp_path):
    # the baseline (here, the committed version of the repository) builds the models with its own modules
    argv = ["--models", "H1*", "Newton GRU", "Newton LSTM", "--baseline-ref", "HEAD", "--no-pytorch", *FAST_ARGS]
    assert models.main(["benchmark", *argv, "--format", "json", "--output-dir", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "models.json").read_text())
    assert len(data["results"]) == 3
    assert (data["metadata"]["baseline_ref"], data["metadata"]["pytorch"]) == ("HEAD", False)
    for result in data["results"]:
        assert not result["errors"]
        assert set(result["comparisons"]["forward"]) == {"baseline"}


def test_main_fails_when_a_model_cannot_be_measured(monkeypatch, tmp_path, capsys):
    def fail(*args, **kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(_main, "run_benchmark", fail)
    argv = ["--models", "H1*", "--no-baseline", *FAST_ARGS, "--format", "json"]
    # the report is written before returning the failure status
    assert models.main(["benchmark", *argv, "--output-dir", str(tmp_path)]) == 1
    assert "RuntimeError: out of memory" in (tmp_path / "models.json").read_text()
    assert "RuntimeError: out of memory" in capsys.readouterr().err


@pytest.mark.parametrize(
    "key, status", [("baseline", 0), ("baseline (other instance)", 0), ("current", 1), ("forward", 1)]
)
def test_main_ignores_baseline_only_errors(monkeypatch, tmp_path, key, status):
    run_benchmark = _main.run_benchmark

    def run(*args, **kwargs):
        result = run_benchmark(*args, **kwargs)
        result.errors[key] = "RuntimeError: failure"
        return result

    monkeypatch.setattr(_main, "run_benchmark", run)
    argv = ["--models", "H1*", "--no-baseline", *FAST_ARGS, "--format", "json", "--output-dir", str(tmp_path)]
    assert models.main(["benchmark", *argv]) == status


@pytest.mark.parametrize("key", ["baseline", "baseline (other instance)", "baseline-like", "current", "forward"])
@pytest.mark.parametrize("pytorch", [True, False])
def test_is_failure(key, pytorch):
    # the baseline errors only fail when the baseline is the only reference (without PyTorch)
    expected = key not in ("baseline", "baseline (other instance)") or not pytorch
    assert _main._is_failure(key, pytorch=pytorch) is expected


@pytest.mark.parametrize("command", [["benchmark"], ["profile"], ["profile", "--profiler", "tracy"]])
def test_main_lists_models(capsys, command):
    assert models.main([*command, "--list", "--models", "H1*", "newton gru*"]) == 0
    # names only (the models have a single category)
    assert capsys.readouterr().out.splitlines() == ["Newton GRU", "Newton GRU (stacked, Tanh head)", "H1 policy MLP"]


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse the command line arguments of the models benchmark (``benchmark`` command)."""
    return _cli.parse_models_args(["benchmark", *argv], output_name="models", specs=SPECS)


def test_parse_models_args():
    args = parse_args(["--models", "H1*", "--device", DEVICE])
    assert args.patterns == ["H1*"] and args.categories is None
    # the same comparisons as the modules benchmark: baseline and PyTorch by default
    assert (args.baseline_ref, args.no_baseline, args.no_pytorch) == ("develop", False, False)
    assert args.output_name == "models"
    args = parse_args(["--baseline-ref", "HEAD", "--no-pytorch", "--device", DEVICE])
    assert (args.baseline_ref, args.no_pytorch) == ("HEAD", True)
    assert parse_args(["--no-baseline", "--device", DEVICE]).no_baseline is True


@pytest.mark.parametrize("option", [["--modules", "H1*"], ["--categories", "models"]])
def test_parse_models_args_rejects_module_selection(option, capsys):
    with pytest.raises(SystemExit):
        parse_args([*option, "--device", DEVICE])
    assert f"unrecognized arguments: {option[0]}" in capsys.readouterr().err


def test_parse_models_args_requires_a_reference(capsys):
    with pytest.raises(SystemExit):
        parse_args(["--no-baseline", "--no-pytorch", "--device", DEVICE])
    assert "--no-pytorch requires the baseline" in capsys.readouterr().err


@pytest.mark.parametrize(
    "command, lead", [("benchmark", "Benchmark the inference"), ("profile", "Profile the inference")]
)
def test_models_help(capsys, command, lead):
    with pytest.raises(SystemExit):
        models.main([command, "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--models PATTERN" in help_text and f"{lead} of custom models" in help_text
    assert "--baseline-ref" in help_text and "--no-pytorch" in help_text
    assert "--modules" not in help_text and "--categories" not in help_text
    # the available models
    assert f"models: {', '.join(spec.name for spec in SPECS)}" in help_text


def test_models_commands_help(capsys):
    with pytest.raises(SystemExit):
        models.main(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "{benchmark,profile}" in help_text and "Benchmark or profile the inference of custom models" in help_text
    assert f"models: {', '.join(spec.name for spec in SPECS)}" in help_text
