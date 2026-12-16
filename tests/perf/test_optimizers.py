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
import torch

import numpy as np
import warp as wp

import warp_nn.nn as nn
import warp_nn.optimizers
from perf import optimizers
from perf._impl import _cli, _profiling
from perf._impl._benchmark import CURRENT, TORCH
from perf._impl._runners import build_torch_runner, build_warp_runner
from perf.specs.optimizers import (
    CONFIGS,
    LABELS,
    LAYOUTS,
    SPECS,
    Layout,
    TorchOptimizerStep,
    WarpOptimizerStep,
    mlp_shapes,
    optimizer_spec,
    optimizers_namespace,
    sample_values,
    spec_name,
)

from .test_profiling import RecordingProfiler


DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
TINY = Layout("tiny MLP", mlp_shapes(3, (4,), 2))
FAST_ARGS = ["--samples", "2", "--min-samples", "1", "--min-sample-time", "0.0001"]
FAST_ARGS += ["--warmup-time", "0", "--device-warmup", "0", "--device", DEVICE]
requires_cuda = pytest.mark.skipif(not wp.is_cuda_available(), reason="requires a CUDA device")


def _parameters(module) -> list[np.ndarray]:
    if isinstance(module, TorchOptimizerStep):
        return [parameter.detach().cpu().numpy() for parameter in module.params]
    return [parameter.numpy() for parameter in module.parameters]


# --- specifications


def test_specs():
    names = [spec.name for spec in SPECS]
    assert len(names) == len(set(names)) == len(CONFIGS) * len(LAYOUTS)
    # the categories are the optimizer classes, in order (the order of the report sections)
    assert _cli.spec_categories(SPECS) == ("SGD", "Adam", "AdamW")
    for spec in SPECS:
        assert spec.inputs == () and not spec.differentiable and spec.graph_aware


def test_labels():
    # a single (optimization step) pass, without a size axis
    assert dict(LABELS.passes) == {"forward": "step"}
    assert (LABELS.size, LABELS.item) == (None, "optimizer")


def test_mlp_shapes():
    assert mlp_shapes(3, (4,), 2) == ((4, 3), (4,), (2, 4), (2,))
    assert mlp_shapes(3, (), 2) == ((2, 3), (2,))
    assert TINY.size == 4 * 3 + 4 + 2 * 4 + 2


@pytest.mark.parametrize("shapes", [(), ((3, 0),), ((),)])
def test_layout_rejects_invalid_shapes(shapes):
    with pytest.raises(ValueError, match="must be non-empty and positive"):
        Layout("invalid", shapes)


@pytest.mark.parametrize(
    "shapes, count",
    [(((10,),), "10"), (((999,),), "999"), (((8, 125),), "1.0k"), (((999_960,),), "1.0M"), (((1000, 1500),), "1.5M")],
)
def test_spec_name(shapes, count):
    assert spec_name(CONFIGS[0], Layout("model", shapes)) == f"SGD, model ({count} parameters)"


def test_sample_values():
    np.random.seed(0)
    parameters, gradients = sample_values(TINY)
    assert [array.shape for array in parameters] == [array.shape for array in gradients] == list(TINY.shapes)
    assert all(array.dtype == np.float32 and -1.0 <= array.min() <= array.max() < 1.0 for array in parameters)
    # reproducible from NumPy's global generator (seeded by the benchmark before building each implementation)
    np.random.seed(0)
    again, _ = sample_values(TINY)
    assert all(np.array_equal(a, b) for a, b in zip(parameters, again))


def test_optimizers_namespace():
    assert optimizers_namespace(nn) is warp_nn.optimizers


# --- implementations


@pytest.mark.parametrize("config", CONFIGS, ids=lambda config: config.name)
def test_specs_match_torch(config):
    # both implementations start from the same parameters and gradients, and their steps update them alike
    spec = optimizer_spec(config, TINY)
    np.random.seed(0)
    torch_runner = build_torch_runner(spec, [], device=DEVICE, cuda_graph=False)
    np.random.seed(0)
    warp_runner = build_warp_runner(spec, nn, [], device=DEVICE, cuda_graph=False)
    assert torch_runner.backward is None and warp_runner.backward is None
    # building the runners runs a (warmup) step: run more of them
    for _ in range(3):
        torch_runner.forward()
        warp_runner.forward()
    np.random.seed(0)
    initial, _ = sample_values(TINY)
    expected = _parameters(torch_runner.module)
    for parameter, expected_parameter, initial_parameter in zip(_parameters(warp_runner.module), expected, initial):
        assert not np.allclose(parameter, initial_parameter)
        np.testing.assert_allclose(parameter, expected_parameter, rtol=1e-4, atol=1e-5)


@requires_cuda
@pytest.mark.parametrize("config", CONFIGS, ids=lambda config: config.name)
def test_specs_replay_captured_steps(config):
    # the steps of both implementations are captured in the benchmark's CUDA graphs, whose replays update the
    # parameters (the implementations run different numbers of warmup steps before capturing them)
    spec = optimizer_spec(config, TINY)
    runners = [
        build_torch_runner(spec, [], device=DEVICE, cuda_graph=True),
        build_warp_runner(spec, nn, [], device=DEVICE, cuda_graph=True),
    ]
    for runner in runners:
        before = _parameters(runner.module)
        runner.forward()
        wp.synchronize_device(DEVICE)
        for parameter, previous in zip(_parameters(runner.module), before):
            assert np.isfinite(parameter).all() and not np.allclose(parameter, previous)


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_warp_step_disables_its_graph_in_external_captures(cuda_graph):
    module = WarpOptimizerStep(warp_nn.optimizers, "Adam", TINY, {"lr": 0.1}, cuda_graph=cuda_graph).to(DEVICE)
    assert len(module.parameters) == len(TINY.shapes) and isinstance(module.optimizer, warp_nn.optimizers.Adam)
    module.step()
    # the optimizer captures its own graph (eagerly, on CUDA devices) unless the benchmark captures the steps
    assert (module.optimizer._graph_step is not None) == (wp.get_device(DEVICE).is_cuda and not cuda_graph)


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_torch_step_options(cuda_graph):
    module = TorchOptimizerStep("Adam", TINY, {"lr": 0.1, "max_norm": 1.0}, cuda_graph=cuda_graph).to(DEVICE)
    defaults = module.optimizer.defaults
    cuda = DEVICE.startswith("cuda")
    assert bool(defaults.get("fused")) == cuda and bool(defaults.get("capturable")) == (cuda and cuda_graph)
    assert "max_norm" not in defaults  # clipping is not an optimizer option
    assert all(parameter.grad.device == parameter.device for parameter in module.params)
    module.step()
    # the gradients are clipped (in-place) by their total norm
    norm = torch.linalg.vector_norm(torch.cat([parameter.grad.flatten() for parameter in module.params]))
    assert norm.item() == pytest.approx(1.0, rel=1e-4)


def test_steps_require_a_device():
    with pytest.raises(RuntimeError, match="when moving the module to its device"):
        TorchOptimizerStep("SGD", TINY, {"lr": 0.1}).step()
    with pytest.raises(RuntimeError, match="when moving the parameters to their device"):
        WarpOptimizerStep(warp_nn.optimizers, "SGD", TINY, {"lr": 0.1}).step()


# --- entry point


def parse_args(argv: list[str], command: str = "benchmark") -> argparse.Namespace:
    """Parse the command line arguments of the optimizers benchmark."""
    return _cli.parse_optimizers_args([command, *argv], output_name="optimizers", specs=SPECS, labels=LABELS)


def test_parse_optimizers_args():
    args = parse_args(["--categories", "Adam", "AdamW", "--optimizers", "Adam*", "--device", DEVICE])
    assert (args.categories, args.patterns) == (["Adam", "AdamW"], ["Adam*"])
    # a single size and a single pass, without layers to annotate
    assert args.batch_sizes == [1]
    args = parse_args(["--device", DEVICE], command="profile")
    assert (args.batch_sizes, args.passes, args.no_layer_ranges) == ([1], ["forward"], True)


@pytest.mark.parametrize(
    "command, option",
    [
        ("benchmark", ["--batch-sizes", "1"]),
        ("benchmark", ["--modules", "Adam"]),
        ("profile", ["--passes", "forward"]),
        ("profile", ["--no-layer-ranges"]),
    ],
)
def test_parse_optimizers_args_rejects_options_that_do_not_apply(command, option, capsys):
    with pytest.raises(SystemExit):
        parse_args([*option, "--device", DEVICE], command=command)
    assert f"unrecognized arguments: {option[0]}" in capsys.readouterr().err


def test_parse_optimizers_args_rejects_unknown_categories(capsys):
    with pytest.raises(SystemExit):
        parse_args(["--categories", "RMSprop", "--device", DEVICE])
    assert "invalid choice: 'RMSprop'" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["benchmark", "profile"])
def test_optimizers_help(capsys, command):
    with pytest.raises(SystemExit):
        optimizers.main([command, "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--optimizers PATTERN" in help_text and "--categories" in help_text
    assert "the optimization steps of the Warp-NN optimizers" in help_text
    assert "--batch-sizes" not in help_text and "--passes" not in help_text and "--no-layer-ranges" not in help_text


def test_main_lists_optimizers(capsys):
    assert optimizers.main(["benchmark", "--list", "--categories", "AdamW"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"{'AdamW':<12} {spec.name}" for spec in SPECS if spec.category == "AdamW"
    ]


def test_main(tmp_path):
    argv = ["--optimizers", "SGD, small*", "Adam (clipped), small*", "--no-baseline", *FAST_ARGS]
    argv += ["--format", "json", "markdown", "csv", "--output-dir", str(tmp_path)]
    assert optimizers.main(["benchmark", *argv]) == 0
    data = json.loads((tmp_path / "optimizers.json").read_text())
    metadata = data["metadata"]
    assert metadata["title"] == "warp-nn optimizers benchmark"
    assert (metadata["pass_labels"], metadata["size_label"], metadata["item_label"]) == (
        {"forward": "step"},
        None,
        "optimizer",
    )
    assert [result["module"] for result in data["results"]] == [
        "SGD, small MLP (8.1k parameters)",
        "Adam (clipped), small MLP (8.1k parameters)",
    ]
    for result in data["results"]:
        assert not result["errors"]
        # only the step (forward) pass is timed
        assert set(result["timings"]) == {"forward"} and set(result["timings"]["forward"]) == {CURRENT, TORCH}
    lines = (tmp_path / "optimizers.md").read_text().splitlines()
    assert "## SGD" in lines and "## Adam" in lines
    assert "| Optimizer | Step vs PyTorch |" in lines
    assert (tmp_path / "optimizers.csv").read_text().splitlines()[0].startswith("category,module,pass,")


def test_main_against_baseline(tmp_path):
    # the baseline (here, the committed version of the repository) has its own optimizers
    argv = ["--optimizers", "SGD, small*", "--baseline-ref", "HEAD", "--no-pytorch", *FAST_ARGS]
    assert optimizers.main(["benchmark", *argv, "--format", "json", "--output-dir", str(tmp_path)]) == 0
    (result,) = json.loads((tmp_path / "optimizers.json").read_text())["results"]
    assert not result["errors"] and set(result["comparisons"]["forward"]) == {"baseline"}


def test_main_profiles_steps(monkeypatch):
    recording = RecordingProfiler()
    monkeypatch.setitem(_profiling.PROFILERS, "nsys", lambda: recording)
    argv = ["profile", "--optimizers", "SGD, small*", "--no-baseline", "--profile-iterations", "2"]
    assert optimizers.main([*argv, "--device-warmup", "0", "--device", DEVICE]) == 0
    # named after the step pass, without a batch size
    name = "SGD, small MLP (8.1k parameters)"
    assert recording.tree() == [
        (0, name),
        *[(1, f"{name} / {impl} / step") for impl in (TORCH, CURRENT) for _ in range(2)],
    ]
