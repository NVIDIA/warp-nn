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

import warp_nn
import warp_nn.optimizers
from perf import optimizers
from perf._impl import _cli, _main
from perf._impl._specs import Context, Implementation
from perf.implementations import CURRENT, TORCH, WarpTorchSession
from perf.optimizers import (
    STEP,
    Layout,
    OptimizerSpec,
    TorchOptimizerStep,
    WarpOptimizerStep,
    optimizers_namespace,
    sample_values,
    spec_name,
)
from perf.specifications.optimizers import CONFIGS, LAYOUTS, SPECS, mlp_shapes

from .test_profiling import RecordingProfiler


DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
TINY = Layout("tiny MLP", mlp_shapes(3, (4,), 2))
FAST_ARGS = ["--samples", "2", "--min-samples", "1", "--min-sample-time", "0.0001"]
FAST_ARGS += ["--warmup-time", "0", "--device-warmup", "0", "--device", DEVICE]
WARP_NN = Implementation(CURRENT, "warp-nn", handle=warp_nn)
PYTORCH = Implementation(TORCH, "PyTorch")
requires_cuda = pytest.mark.skipif(not wp.is_cuda_available(), reason="requires a CUDA device")


def _build(spec: OptimizerSpec, implementation: Implementation, *, cuda_graph: bool = False):
    session = WarpTorchSession([WARP_NN, PYTORCH], device=DEVICE, cuda_graph=cuda_graph)
    return spec.build(implementation, Context(seed=0, session=session))


def _step_object(fn) -> WarpOptimizerStep | TorchOptimizerStep:
    # the optimizer step of a runner's pass (a bound method, possibly captured in a CUDA graph's replay)
    return getattr(fn, "_captured", fn).__self__


def _parameters(step) -> list[np.ndarray]:
    if isinstance(step, TorchOptimizerStep):
        return [parameter.detach().cpu().numpy() for parameter in step.params]
    return [parameter.numpy() for parameter in step.parameters]


# --- specifications


def test_specs():
    names = [spec.name for spec in SPECS]
    assert len(names) == len(set(names)) == len(CONFIGS) * len(LAYOUTS)
    assert [spec.config.optimizer for spec in SPECS[:: len(LAYOUTS)]] == ["SGD", "SGD", "Adam", "Adam", "AdamW"]
    for spec in SPECS:
        # a single (optimization step) pass, without parameters (the name states the layout)
        assert isinstance(spec, OptimizerSpec) and spec.passes == (STEP,) == ("step",)
        assert spec.name == spec_name(spec.config, spec.layout) and spec.parameters == {}


def test_benchmark():
    benchmark = optimizers.benchmark()
    # a single pass
    assert (benchmark.name, benchmark.passes, benchmark.item) == ("optimizers", ("step",), "optimizer")
    assert benchmark.fail_on_errors and tuple(benchmark.specs) == SPECS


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
    # reproducible from NumPy's global generator (seeded before building each implementation)
    np.random.seed(0)
    again, _ = sample_values(TINY)
    assert all(np.array_equal(a, b) for a, b in zip(parameters, again))


def test_optimizers_namespace():
    assert optimizers_namespace(warp_nn) is warp_nn.optimizers


# --- implementations


@pytest.mark.parametrize("config", CONFIGS, ids=lambda config: config.name)
def test_specs_match_torch(config):
    # both implementations start from the same parameters and gradients (the spec seeds NumPy's global generator
    # before building each of them), and their steps update them alike
    spec = OptimizerSpec(config, TINY)
    np.random.seed(1)  # (reseeded by the build)
    torch_runner = _build(spec, PYTORCH)
    warp_runner = _build(spec, WARP_NN)
    assert set(torch_runner) == set(warp_runner) == {STEP}
    # building the runners runs a (warmup) step: run more of them
    for _ in range(3):
        torch_runner[STEP]()
        warp_runner[STEP]()
    np.random.seed(0)
    initial, _ = sample_values(TINY)
    expected = _parameters(_step_object(torch_runner[STEP]))
    for parameter, expected_parameter, initial_parameter in zip(
        _parameters(_step_object(warp_runner[STEP])), expected, initial
    ):
        assert not np.allclose(parameter, initial_parameter)
        np.testing.assert_allclose(parameter, expected_parameter, rtol=1e-4, atol=1e-5)


@requires_cuda
@pytest.mark.parametrize("config", CONFIGS, ids=lambda config: config.name)
def test_specs_replay_captured_steps(config):
    # the steps of both implementations are captured in the benchmark's CUDA graphs, whose replays update the
    # parameters (the implementations run different numbers of warmup steps before capturing them)
    spec = OptimizerSpec(config, TINY)
    for implementation in (PYTORCH, WARP_NN):
        fn = _build(spec, implementation, cuda_graph=True)[STEP]
        step = _step_object(fn)
        before = _parameters(step)
        fn()
        wp.synchronize_device(DEVICE)
        for parameter, previous in zip(_parameters(step), before):
            assert np.isfinite(parameter).all() and not np.allclose(parameter, previous)


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_warp_step_disables_its_graph_in_external_captures(cuda_graph):
    step = WarpOptimizerStep(warp_nn.optimizers, "Adam", TINY, {"lr": 0.1}, device=DEVICE, cuda_graph=cuda_graph)
    assert len(step.parameters) == len(TINY.shapes) and isinstance(step.optimizer, warp_nn.optimizers.Adam)
    step.step()
    # the optimizer captures its own graph (eagerly, on CUDA devices) unless the benchmark captures the steps
    assert (step.optimizer._graph_step is not None) == (wp.get_device(DEVICE).is_cuda and not cuda_graph)


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_torch_step_options(cuda_graph):
    step = TorchOptimizerStep("Adam", TINY, {"lr": 0.1, "max_norm": 1.0}, device=DEVICE, cuda_graph=cuda_graph)
    defaults = step.optimizer.defaults
    cuda = DEVICE.startswith("cuda")
    assert bool(defaults.get("fused")) == cuda and bool(defaults.get("capturable")) == (cuda and cuda_graph)
    assert "max_norm" not in defaults  # clipping is not an optimizer option
    assert all(parameter.device == torch.device(DEVICE) for parameter in step.params)
    assert all(parameter.grad.device == parameter.device for parameter in step.params)
    step.step()
    # the gradients are clipped (in-place) by their total norm
    norm = torch.linalg.vector_norm(torch.cat([parameter.grad.flatten() for parameter in step.params]))
    assert norm.item() == pytest.approx(1.0, rel=1e-4)


def test_warp_step_clips_gradients():
    step = WarpOptimizerStep(warp_nn.optimizers, "SGD", TINY, {"lr": 0.1, "max_norm": 1.0}, device=DEVICE)
    step.step()
    norm = np.linalg.norm(np.concatenate([parameter.grad.numpy().ravel() for parameter in step.parameters]))
    assert norm == pytest.approx(1.0, rel=1e-4)


# --- entry point


def parse_args(argv: list[str], command: str = "benchmark") -> argparse.Namespace:
    """Parse the command line arguments of the optimizers benchmark."""
    return _cli.parse_args([command, *argv], optimizers.benchmark())


def test_optimizers_arguments():
    args = parse_args(["--select", "Adam*", "--device", DEVICE])
    assert args.patterns == ["Adam*"]
    # no batch sizes, and a single pass
    assert not hasattr(args, "batch_sizes")
    args = parse_args(["--device", DEVICE], command="profile")
    assert args.passes == ["step"] and not hasattr(args, "batch_sizes")


@pytest.mark.parametrize(
    "command, option",
    [
        ("benchmark", ["--batch-sizes", "1"]),
        ("profile", ["--batch-sizes", "1"]),
        ("profile", ["--passes", "step"]),
        # the candidate is profiled alone
        ("profile", ["--no-pytorch"]),
        ("profile", ["--baseline-ref", "HEAD"]),
    ],
)
def test_optimizers_arguments_reject_options_that_do_not_apply(command, option, capsys):
    with pytest.raises(SystemExit):
        parse_args([*option, "--device", DEVICE], command=command)
    assert f"unrecognized arguments: {option[0]}" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["benchmark", "profile"])
def test_optimizers_help(capsys, command):
    with pytest.raises(SystemExit):
        optimizers.main([command, "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--select PATTERN" in help_text
    assert "the optimization steps of the Warp-NN optimizers" in help_text
    for option in ("--batch-sizes", "--passes"):
        assert option not in help_text


def test_main_lists_optimizers(capsys):
    assert optimizers.main(["benchmark", "--list", "--select", "AdamW*"]) == 0
    # the names only
    assert capsys.readouterr().out.splitlines() == [spec.name for spec in SPECS if spec.config.optimizer == "AdamW"]


def test_main(tmp_path):
    argv = ["--select", "SGD, small*", "Adam (clipped), small*", "--no-baseline", *FAST_ARGS]
    argv += ["--format", "json", "markdown", "csv", "--output-dir", str(tmp_path)]
    assert optimizers.main(["benchmark", *argv]) == 0
    data = json.loads((tmp_path / "optimizers.json").read_text())
    metadata = data["metadata"]
    assert metadata["title"] == "warp-nn optimizers benchmark"
    assert (metadata["passes"], metadata["item_label"]) == (["step"], "optimizer")
    assert [result["name"] for result in data["results"]] == [
        "SGD, small MLP (8.1k parameters)",
        "Adam (clipped), small MLP (8.1k parameters)",
    ]
    for result in data["results"]:
        assert not result["errors"] and result["parameters"] == {} and result["passes"] == ["step"]
        # only the step pass is timed
        assert set(result["timings"]) == {"step"} and set(result["timings"]["step"]) == {CURRENT, TORCH}
    lines = (tmp_path / "optimizers.md").read_text().splitlines()
    # a single table, without parameter columns
    assert "| Optimizer | Step vs PyTorch |" in lines
    assert (tmp_path / "optimizers.csv").read_text().splitlines()[0].startswith("name,pass,")


@requires_cuda
def test_main_cuda_graph(tmp_path):
    argv = ["--select", "Adam, small*", "--no-baseline", "--cuda-graph", *FAST_ARGS]
    assert optimizers.main(["benchmark", *argv, "--format", "json", "--output-dir", str(tmp_path)]) == 0
    (result,) = json.loads((tmp_path / "optimizers.json").read_text())["results"]
    assert not result["errors"] and set(result["comparisons"]["step"]) == {TORCH}


def test_main_against_baseline(tmp_path):
    # the baseline (here, the committed version of the repository) has its own optimizers
    argv = ["--select", "SGD, small*", "--baseline-ref", "HEAD", "--no-pytorch", *FAST_ARGS]
    assert optimizers.main(["benchmark", *argv, "--format", "json", "--output-dir", str(tmp_path)]) == 0
    (result,) = json.loads((tmp_path / "optimizers.json").read_text())["results"]
    assert not result["errors"] and set(result["comparisons"]["step"]) == {"baseline"}


def test_main_profiles_steps(monkeypatch):
    recording = RecordingProfiler()
    factory = type("NsysProfiler", (), {"name": "nsys", "__new__": lambda cls, **kwargs: recording})
    monkeypatch.setattr(_main, "NsysProfiler", factory)
    argv = ["profile", "--select", "SGD, small*", "--profile-iterations", "2"]
    assert optimizers.main([*argv, "--device-warmup", "0", "--device", DEVICE]) == 0
    # named after the step pass, without a size; the candidate alone
    name = "SGD, small MLP (8.1k parameters)"
    assert recording.tree() == [(0, name), *[(1, f"{name} / current / step")] * 2]
