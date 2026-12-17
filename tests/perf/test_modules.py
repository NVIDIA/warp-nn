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
import json
import pathlib
import subprocess
import sys
import types
import torch

import numpy as np
import warp as wp

import warp_nn
import warp_nn.nn as nn
from perf import modules
from perf._impl import _benchmark, _cli, _main, _timing
from perf._impl._benchmark import StatisticsConfig, describe_error, run_benchmark
from perf._impl._specs import Implementation
from perf._impl._timing import TimingConfig
from perf.implementations import BASELINE, CURRENT, TORCH, WarpTorchSession
from perf.specifications.modules import SPECS


DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
FAST_TIMING = TimingConfig(samples=2, min_samples=1, min_sample_time=1e-4, warmup_time=0.0)
FAST_ARGS = ["--samples", "2", "--min-samples", "1", "--min-sample-time", "0.0001"]
FAST_ARGS += ["--warmup-time", "0", "--device-warmup", "0", "--device", DEVICE]
_SPECS = {spec.name: spec for spec in SPECS}
BENCHMARK = modules.benchmark()
PASSES = ("forward", "backward")


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse the command line arguments of the modules benchmark (``benchmark`` command)."""
    return _cli.parse_args(["benchmark", *argv], BENCHMARK)


def _session(*names: str, baseline=warp_nn, cuda_graph: bool = False) -> WarpTorchSession:
    # the implementations (by default, all of them, the current one first), the baseline built from a given package
    implementations = {
        CURRENT: Implementation(CURRENT, "warp-nn", handle=warp_nn),
        TORCH: Implementation(TORCH, "PyTorch"),
        BASELINE: Implementation(BASELINE, "baseline", handle=baseline, optional=True),
    }
    names = names or (CURRENT, TORCH, BASELINE)
    return WarpTorchSession([implementations[name] for name in names], device=DEVICE, cuda_graph=cuda_graph)


def _run(spec, batch_size: int = 2, *, session=None, timing: TimingConfig = FAST_TIMING, **kwargs):
    spec, session = dataclasses.replace(spec, batch_size=batch_size), session or _session()
    return run_benchmark(spec, session=session, timing=timing, statistics=StatisticsConfig(), **kwargs)


@pytest.fixture
def fake_baseline(monkeypatch):
    """Create a baseline package whose ``nn`` namespace has the given modules."""

    def create(**namespace):
        package, nn_ = types.ModuleType("fake_baseline"), types.SimpleNamespace(**namespace)
        monkeypatch.setitem(sys.modules, "fake_baseline", package)
        monkeypatch.setitem(sys.modules, "fake_baseline.nn", nn_)
        return package, nn_

    return create


def _recording_spec(builds: list, baseline_nn=None):
    # the ReLU spec, recording the implementation of each build (the baseline is built from its own namespace)
    relu = _SPECS["ReLU"]

    def warp_factory(namespace):
        builds.append(BASELINE if namespace is baseline_nn else CURRENT)
        return relu.warp(namespace)

    def torch_factory():
        builds.append(TORCH)
        return relu.torch()

    return dataclasses.replace(relu, warp=warp_factory, torch=torch_factory)


def test_benchmark():
    assert (BENCHMARK.name, BENCHMARK.passes, BENCHMARK.item) == ("modules", ("forward", "backward"), "module")
    assert list(BENCHMARK.specs) == list(SPECS) and not BENCHMARK.fail_on_errors
    # each module is run for each batch size
    assert isinstance(BENCHMARK.platform, modules.BatchSizePlatform)
    assert modules.BATCH_SIZES == (1, 50, 4096, 8192, 32768)


def test_describe_error():
    assert describe_error(ValueError("first line\nsecond line")) == "ValueError: first line"
    assert describe_error(KeyError()) == "KeyError"
    assert len(describe_error(RuntimeError("x" * 1000), max_length=50)) == 50


def test_run_benchmark():
    result = _run(_SPECS["ReLU"])
    assert (result.name, result.passes, result.parameters) == ("ReLU", PASSES, {"batch size": 2})
    assert not result.errors
    for pass_ in PASSES:
        assert set(result.timings[pass_]) == {TORCH, CURRENT, BASELINE}
        assert set(result.comparisons[pass_]) == {TORCH, BASELINE}


def test_run_benchmark_selected_passes():
    result = _run(_SPECS["ReLU"], session=_session(CURRENT, TORCH), passes=["forward"])
    assert not result.errors
    assert set(result.timings) == set(result.comparisons) == {"forward"}


def test_run_benchmark_requires_a_reference():
    with pytest.raises(ValueError, match="at least one reference"):
        _run(_SPECS["ReLU"], session=_session(CURRENT))


def test_run_benchmark_without_pytorch():
    result = _run(_SPECS["ReLU"], session=_session(CURRENT, BASELINE))
    assert not result.errors
    for pass_ in PASSES:
        assert set(result.timings[pass_]) == {CURRENT, BASELINE}
        assert set(result.comparisons[pass_]) == {BASELINE}


def test_run_benchmark_unavailable_baseline(fake_baseline):
    # e.g. a module that does not exist in the baseline implementation
    package, _ = fake_baseline()
    result = _run(_SPECS["ReLU"], session=_session(baseline=package))
    assert set(result.errors) == {BASELINE}
    assert result.errors[BASELINE].startswith("AttributeError")
    assert set(result.comparisons["forward"]) == {TORCH}


def test_run_benchmark_non_differentiable():
    result = _run(_SPECS["BitwiseAnd"], session=_session(CURRENT, TORCH))
    assert result.passes == ("forward",)
    assert set(result.timings) == {"forward"}


def test_specs_cover_all_modules():
    # every module of the nn namespace must be benchmarked (and its spec must build that module)
    modules_ = {
        obj
        for obj in vars(nn).values()
        if isinstance(obj, type) and issubclass(obj, nn.Module) and obj is not nn.Module
    }
    benchmarked = {type(spec.warp(nn)) for spec in SPECS}
    assert (
        not modules_ - benchmarked
    ), f"Modules without benchmark: {sorted(m.__name__ for m in modules_ - benchmarked)}"
    names = [spec.name for spec in SPECS]
    assert len(names) == len(set(names)), "Duplicated benchmark names"


def test_select_specs():
    select = _cli.select_specs
    assert len(select(SPECS, patterns=None)) == len(SPECS)
    assert [spec.name for spec in select(SPECS, patterns=["conv*", "LINEAR"])] == ["Conv1D", "Conv2D", "Linear"]
    assert not select(SPECS, patterns=["NotAModule"])


def test_parse_args():
    args = parse_args([])
    assert args.device == DEVICE
    assert args.batch_sizes == [1, 50, 4096, 8192, 32768]
    assert args.patterns is None
    assert (args.baseline_ref, args.no_baseline, args.no_pytorch) == ("develop", False, False)
    assert args.format == ["markdown"]
    args = parse_args(["--select", "Lin*", "--batch-sizes", "2", "8", "--no-baseline", "--device", DEVICE])
    assert (args.patterns, args.batch_sizes, args.no_baseline) == (["Lin*"], [2, 8], True)
    assert parse_args(["--no-pytorch", "--device", DEVICE]).no_pytorch is True


def test_parse_args_tf32():
    assert parse_args(["--device", DEVICE]).disable_tf32 is False
    assert parse_args(["--disable-tf32", "--device", DEVICE]).disable_tf32 is True


@pytest.mark.parametrize("disable", [False, True])
def test_main_tf32(monkeypatch, tmp_path, disable):
    flags = []
    run_benchmark_ = _main.run_benchmark

    def spy(*args, **kwargs):
        flags.append((torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32))
        return run_benchmark_(*args, **kwargs)

    monkeypatch.setattr(_main, "run_benchmark", spy)
    previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    argv = ["--select", "Abs", "--batch-sizes", "2", "--no-baseline", *FAST_ARGS, "--format", "json"]
    argv += ["--output-dir", str(tmp_path), *(["--disable-tf32"] if disable else [])]
    assert modules.main(["benchmark", *argv]) == 0
    # the flags are set while benchmarking, reported, and restored afterwards
    assert flags == [(not disable, not disable)]
    environment = json.loads((tmp_path / "modules.json").read_text())["metadata"]["environment"]
    assert environment["TF32 (PyTorch)"] == ("disabled" if disable else "allowed")
    assert (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) == previous


def test_main_list(capsys):
    # the names of the modules (not one per batch size)
    assert modules.main(["benchmark", "--list", "--select", "Lin*", "Abs", "--batch-sizes", "1", "2"]) == 0
    assert capsys.readouterr().out.splitlines() == ["Linear", "Abs"]  # in the order of the specs


@pytest.mark.parametrize("list_", [False, True])
def test_main_no_match(capsys, list_):
    assert modules.main(["benchmark", "--select", "NotAModule", *(["--list"] if list_ else [])]) == 1
    assert "No module matches the selection" in capsys.readouterr().err


def test_main_stdout(capsys):
    argv = ["--select", "ReLU", "--batch-sizes", "2", "--no-baseline", "--format", "markdown", *FAST_ARGS]
    assert modules.main(["benchmark", *argv]) == 0
    output = capsys.readouterr().out
    assert "# warp-nn modules benchmark" in output
    assert "| **ReLU** | 2 |" in output
    assert "Forward vs PyTorch" in output and "Backward vs PyTorch" in output and "vs develop" not in output


def test_main_output_files(tmp_path):
    argv = ["--select", "Abs", "BitwiseNot", "--batch-sizes", "1", "3", "--no-baseline", *FAST_ARGS]
    argv += ["--format", "markdown", "json", "csv", "html", "--output-dir", str(tmp_path), "--output-name", "report"]
    assert modules.main(["benchmark", *argv]) == 0
    assert sorted(path.name for path in tmp_path.iterdir()) == ["report.csv", "report.html", "report.json", "report.md"]
    data = json.loads((tmp_path / "report.json").read_text())
    assert [(result["name"], result["parameters"], result["passes"]) for result in data["results"]] == [
        ("Abs", {"batch size": 1}, ["forward", "backward"]),
        ("Abs", {"batch size": 3}, ["forward", "backward"]),
        ("BitwiseNot", {"batch size": 1}, ["forward"]),
        ("BitwiseNot", {"batch size": 3}, ["forward"]),
    ]
    metadata = data["metadata"]
    assert metadata["implementations"] == [{"name": CURRENT, "label": "warp-nn"}, {"name": TORCH, "label": "PyTorch"}]
    assert metadata["environment"]["warp-nn (baseline)"] == "not benchmarked"
    assert metadata["environment"]["Device"].startswith(str(wp.get_device(DEVICE)))
    assert (metadata["passes"], metadata["item_label"]) == (["forward", "backward"], "module")
    # a single table, with a column per parameter
    markdown = (tmp_path / "report.md").read_text()
    assert "| Module | Batch size | Forward vs PyTorch | Backward vs PyTorch |" in markdown
    assert markdown.count("| Module |") == 1 and "| **BitwiseNot** | 1 |" in markdown and "|  | 3 |" in markdown
    assert (tmp_path / "report.csv").read_text().startswith("name,batch size,pass,")


def test_main_missing_baseline(capsys):
    path = list(sys.path)
    argv = ["--select", "ReLU", "--baseline-ref", "this-ref-does-not-exist", *FAST_ARGS]
    assert modules.main(["benchmark", *argv]) == 1
    assert "--no-baseline" in capsys.readouterr().err
    assert sys.path == path
    assert "warp_nn_baseline" not in sys.modules


def test_main_baseline_twice(tmp_path):
    # the baseline (here, the committed version of the repository) is imported and unloaded on every run
    argv = ["--select", "Abs", "--batch-sizes", "2", "--baseline-ref", "HEAD", *FAST_ARGS, "--format", "json"]
    for i in range(2):
        assert modules.main(["benchmark", *argv, "--output-dir", str(tmp_path), "--output-name", f"run{i}"]) == 0
        data = json.loads((tmp_path / f"run{i}.json").read_text())
        assert data["metadata"]["environment"]["warp-nn (baseline)"].startswith("HEAD (")
        assert set(data["results"][0]["comparisons"]["forward"]) == {TORCH, BASELINE}
        assert "warp_nn_baseline" not in sys.modules
        assert not any("warp_nn_baseline_" in path for path in sys.path)


def test_main_no_pytorch(tmp_path):
    # the baseline (here, the committed version of the repository) is the only reference
    argv = ["--select", "Abs", "--batch-sizes", "2", "--baseline-ref", "HEAD", "--no-pytorch", *FAST_ARGS]
    assert modules.main(["benchmark", *argv, "--format", "json", "markdown", "--output-dir", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "modules.json").read_text())
    assert data["metadata"]["environment"]["PyTorch"] == "not benchmarked"
    assert set(data["results"][0]["timings"]["forward"]) == {CURRENT, BASELINE}
    assert set(data["results"][0]["comparisons"]["forward"]) == {BASELINE}
    report = (tmp_path / "modules.md").read_text()
    assert "Forward vs HEAD" in report and "vs PyTorch" not in report


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--min-sample-time", "0"], "must be positive"),
        (["--max-time", "-1"], "must be positive"),
        (["--warmup-time", "-1"], "must be non-negative"),
        (["--device-warmup", "-1"], "must be non-negative"),
        (["--min-effect", "-0.1"], "must be non-negative"),
        (["--device", "not-a-device"], "invalid --device"),
        (["--batch-sizes", "0"], "--batch-sizes must be positive"),
        (["--confidence", "1.5"], "must be in"),
        (["--samples", "5", "--min-samples", "10"], "min-samples <= samples"),
        (["--output-name", "a/b"], "must be a file name"),
        (["--instance-sets", "0"], "--instance-sets must be positive"),
        (["--robust", "--instance-sets", "1"], "--robust requires at least 2 instance sets"),
        (["--no-pytorch", "--no-baseline"], "--no-pytorch requires the baseline"),
    ],
)
def test_parse_args_invalid_values(capsys, argv, message):
    with pytest.raises(SystemExit):
        parse_args([*argv, "--device", DEVICE] if "--device" not in argv else argv)
    assert message in capsys.readouterr().err


def test_parse_args_output_dir_is_file(capsys, tmp_path):
    (tmp_path / "file").write_text("")
    with pytest.raises(SystemExit):
        parse_args(["--output-dir", str(tmp_path / "file"), "--device", DEVICE])
    assert "is not a directory" in capsys.readouterr().err


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA is not available")
def test_parse_args_cuda_graph_on_cpu(capsys):
    with pytest.raises(SystemExit):
        parse_args(["--cuda-graph", "--device", "cpu"])
    assert "requires a CUDA device" in capsys.readouterr().err


def test_main_report_write_failure(capsys, tmp_path):
    # the report cannot be written (a directory exists with its name): it is printed instead
    (tmp_path / "report.md").mkdir()
    argv = ["--select", "Abs", "--batch-sizes", "2", "--no-baseline", *FAST_ARGS]
    argv += ["--output-dir", str(tmp_path), "--output-name", "report"]
    assert modules.main(["benchmark", *argv]) == 0
    captured = capsys.readouterr()
    assert "Unable to write the report" in captured.err
    assert "| **Abs** | 2 |" in captured.out


def test_main_unexpected_failure(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(_main, "run_benchmark", fail)
    argv = ["--select", "Abs", "--batch-sizes", "2", "--no-baseline", *FAST_ARGS]
    # the modules benchmark does not fail on errors (e.g. a module that a backend does not support yet)
    assert modules.main(["benchmark", *argv]) == 0
    output = capsys.readouterr().out
    assert "| **Abs** | 2 | n/a | n/a |" in output
    assert "Abs (batch size 2), benchmark: `RuntimeError: unexpected`" in output


def test_run_benchmark_measurement_failure(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("measurement")

    monkeypatch.setattr(_benchmark, "measure", fail)
    result = _run(_SPECS["ReLU"], session=_session(CURRENT, TORCH))
    assert result.errors == {"forward": "RuntimeError: measurement", "backward": "RuntimeError: measurement"}
    assert not result.timings and not result.comparisons


def test_run_benchmark_other_instance_failure(fake_baseline):
    # the other instance of the baseline cannot be built (e.g. out of memory): only the first set is benchmarked
    package, baseline_nn = fake_baseline(ReLU=nn.ReLU)
    relu, builds = _SPECS["ReLU"], []

    def warp_factory(namespace):
        if namespace is baseline_nn:
            builds.append(BASELINE)
            if len(builds) == 2:
                raise MemoryError("out of memory")
        return relu.warp(namespace)

    spec = dataclasses.replace(relu, warp=warp_factory)
    timing = TimingConfig(samples=6, min_samples=1, min_sample_time=1e-4, warmup_time=0.0)
    result = _run(spec, session=_session(baseline=package), timing=timing)
    assert result.errors == {f"{BASELINE} (other instance)": "MemoryError: out of memory"}
    assert set(result.comparisons["forward"]) == {TORCH, BASELINE}
    # all the samples from the first instance set
    assert all(summary.samples == 6 for summary in result.timings["forward"].values())


GiB = 1 << 30


def _run_memory_limited(monkeypatch, readings, *, spec=None, instance_sets=3):
    # memory readings (in GiB, of 128 GiB) before the first set and after each set: a resource name and its free memory
    readings = iter(readings)

    def memory_info(session):
        return {resource: (free * GiB, 128 * GiB) for resource, free in next(readings).items()}

    monkeypatch.setattr(_benchmark, "memory_info", memory_info)
    timing = TimingConfig(samples=6, min_samples=1, min_sample_time=1e-4, warmup_time=0.0)
    return _run(spec or _SPECS["ReLU"], session=_session(CURRENT, TORCH), timing=timing, instance_sets=instance_sets)


def _instance_sets(result):
    # one stratum of samples per benchmarked instance set
    return len(result.comparisons["forward"][TORCH].strata)


@pytest.mark.parametrize("resource", ["device", "container"])
def test_run_benchmark_memory_limited_instance_sets(monkeypatch, resource):
    # an instance set takes 22 GiB: another one needs 22 * 1.1 GiB plus the reserve (5% of 128 GiB, 6.4 GiB)
    readings = [{"device": 100, "container": 100}, {"device": 100, "container": 100}]
    readings[1][resource] = 78
    result = _run_memory_limited(monkeypatch, [*readings, *[{"device": 100, "container": 100}] * 2])
    assert (_instance_sets(result), result.notes, result.errors) == (3, [], {})
    readings = [{"device": 100, "container": 100}, {"device": 100, "container": 100}]
    readings[0][resource], readings[1][resource] = 52, 30
    result = _run_memory_limited(monkeypatch, readings)
    assert (_instance_sets(result), result.errors) == (1, {})
    assert result.notes == [
        f"built 1 of 3 instance sets: another one needs 30.6 GiB of free {resource} memory (including a 6.4 GiB "
        "reserve), 30.0 GiB free"
    ]


def test_run_benchmark_memory_largest_footprint(monkeypatch):
    # the first set takes 10 GiB and the second one 40 GiB: a third one needs 40 * 1.1 + 6.4 GiB (50.4 GiB)
    result = _run_memory_limited(monkeypatch, [{"device": 100}, {"device": 90}, {"device": 50}])
    assert _instance_sets(result) == 2
    assert result.notes == [
        "built 2 of 3 instance sets: another one needs 50.4 GiB of free device memory (including a 6.4 GiB "
        "reserve), 50.0 GiB free"
    ]


@pytest.mark.parametrize("readings", [[{}] * 4, [{"device": 10}, {"device": 20}, {"device": 30}, {"device": 40}]])
def test_run_benchmark_memory_unlimited_instance_sets(monkeypatch, readings):
    # without measurable memory, or when the free memory increases (e.g. freed by another process), all the sets
    # are built (as long as the reserve is free)
    result = _run_memory_limited(monkeypatch, readings)
    assert (_instance_sets(result), result.notes) == (3, [])


def test_run_benchmark_memory_limited_and_failing_instance_sets(monkeypatch):
    # the memory limits the sets to 2, and the second one cannot be built: the note reports the benchmarked sets
    relu, builds = _SPECS["ReLU"], []

    def warp_factory(namespace):
        builds.append(namespace)
        if len(builds) == 2:
            raise MemoryError("out of memory")
        return relu.warp(namespace)

    spec = dataclasses.replace(relu, warp=warp_factory)
    result = _run_memory_limited(monkeypatch, [{"device": 100}, {"device": 90}, {"device": 50}], spec=spec)
    assert _instance_sets(result) == 1
    assert result.errors == {f"{CURRENT} (other instance)": "MemoryError: out of memory"}
    assert result.notes[0].startswith("built 1 of 3 instance sets: another one needs")


def test_memory_info():
    info = _benchmark.memory_info(_session(CURRENT))
    assert set(info) <= {"device", "container"} and ("device" in info) == wp.get_device(DEVICE).is_cuda
    assert all(0 <= free <= total for free, total in info.values())


@pytest.mark.parametrize(
    "files, expected",
    [
        # cgroup v2: the inactive file cache is not used memory
        (
            {"memory.max": "1000\n", "memory.current": "700\n", "memory.stat": "file 300\ninactive_file 200\n"},
            (500, 1000),
        ),
        ({"memory.max": "max\n", "memory.current": "700\n", "memory.stat": "inactive_file 0\n"}, None),
        # cgroup v1 (with its huge "unlimited" limit)
        (
            {
                "memory/memory.limit_in_bytes": "1000\n",
                "memory/memory.usage_in_bytes": "1100\n",
                "memory/memory.stat": "total_inactive_file 50\n",
            },
            (0, 1000),
        ),
        (
            {
                "memory/memory.limit_in_bytes": f"{(1 << 63) - 4096}\n",
                "memory/memory.usage_in_bytes": "1\n",
                "memory/memory.stat": "total_inactive_file 0\n",
            },
            None,
        ),
        # no memory controller
        ({}, None),
    ],
)
def test_container_memory(tmp_path, files, expected):
    for name, content in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(content)
    assert _benchmark.container_memory(tmp_path) == expected


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA is not available")
def test_run_benchmark_cuda_graph():
    result = _run(_SPECS["Linear"], 4, session=_session(cuda_graph=True))
    assert not result.errors
    assert set(result.comparisons["backward"]) == {TORCH, BASELINE}


def test_run_benchmark_rotated_instances(fake_baseline):
    # two instances of each implementation are built in rotated orders, and their samples are pooled
    package, baseline_nn = fake_baseline(ReLU=nn.ReLU)
    builds = []
    timing = TimingConfig(samples=6, min_samples=1, min_sample_time=1e-4, warmup_time=0.0)
    result = _run(_recording_spec(builds, baseline_nn), session=_session(baseline=package), timing=timing)
    assert builds == [CURRENT, TORCH, BASELINE, TORCH, BASELINE, CURRENT]
    # 3 samples per instance set, rounded up to a complete cycle of the 6 orderings of the 3 implementations
    assert all(summary.samples == 12 for summary in result.timings["forward"].values())


def test_run_benchmark_instance_sets(fake_baseline):
    # every instance set rotates the order of the implementations, so that each one takes every position
    package, baseline_nn = fake_baseline(ReLU=nn.ReLU)
    builds = []
    spec = _recording_spec(builds, baseline_nn)
    timing = TimingConfig(samples=12, min_samples=1, min_sample_time=1e-4, warmup_time=0.0)
    result = _run(spec, session=_session(baseline=package), timing=timing, instance_sets=3)
    assert builds == [CURRENT, TORCH, BASELINE, TORCH, BASELINE, CURRENT, BASELINE, CURRENT, TORCH]
    assert len(result.comparisons["forward"][BASELINE].strata) == 3
    # 4 samples per instance set, rounded up to a complete cycle of the 6 orderings of the 3 implementations
    assert all(summary.samples == 18 for summary in result.timings["forward"].values())
    with pytest.raises(ValueError, match="instance sets"):
        _run(spec, session=_session(CURRENT, TORCH), timing=timing, instance_sets=0)


def test_run_benchmark_randomize_placement(monkeypatch):
    session = _session()
    paddings = []

    def record(implementation, size):
        paddings.append((implementation.name, size))
        return WarpTorchSession.allocate_padding(session, implementation, size)

    monkeypatch.setattr(session, "allocate_padding", record)
    result = _run(_SPECS["ReLU"], session=session, instance_sets=3)
    assert not paddings and not result.errors
    result = _run(_SPECS["ReLU"], session=session, instance_sets=3, randomize_placement=True)
    # a randomly sized padding block before building each instance
    assert [name for name, _ in paddings] == [
        CURRENT,
        TORCH,
        BASELINE,
        TORCH,
        BASELINE,
        CURRENT,
        BASELINE,
        CURRENT,
        TORCH,
    ]
    assert all(0 < size <= 1 << 22 and size % 256 == 0 for _, size in paddings)
    assert len({size for _, size in paddings}) > 1
    assert not result.errors and len(result.comparisons["forward"][BASELINE].strata) == 3


def test_parse_args_robust():
    args = parse_args(["--device", DEVICE])
    assert (args.robust, args.instance_sets) == (False, 2)
    args = parse_args(["--robust", "--device", DEVICE])
    assert (args.robust, args.instance_sets) == (True, _cli.ROBUST_INSTANCE_SETS)
    args = parse_args(["--robust", "--instance-sets", "4", "--device", DEVICE])
    assert (args.robust, args.instance_sets) == (True, 4)


def test_main_robust(tmp_path):
    argv = ["--select", "Abs", "--batch-sizes", "2", "--no-baseline", "--robust", "--instance-sets", "2", *FAST_ARGS]
    argv += ["--format", "json", "--output-dir", str(tmp_path)]
    assert modules.main(["benchmark", *argv]) == 0
    metadata = json.loads((tmp_path / "modules.json").read_text())["metadata"]
    assert metadata["robust"] is True
    assert "randomized memory placement" in metadata["timing"]


def test_run_benchmark_unequal_rounds(monkeypatch):
    # the instance sets measured different numbers of rounds (e.g. within the time budget): they are truncated to the
    # same number of rounds, so that they are equally weighted
    calls = []

    def fake_measure(fns, *, synchronize, config):
        calls.append(None)
        rounds = 12 if len(calls) % 2 else 6
        return {name: _timing.Measurement(times=np.full(rounds, 1e-3), iterations=1) for name in fns}

    monkeypatch.setattr(_benchmark, "measure", fake_measure)
    result = _run(_SPECS["ReLU"])
    for pass_ in PASSES:
        assert all(summary.samples == 12 for summary in result.timings[pass_].values())
        assert len(result.comparisons[pass_][BASELINE].strata) == 2


def test_run_benchmark_keeps_leading_instance_sets(fake_baseline):
    # the third instance of the baseline cannot be built: the first two instance sets are benchmarked
    package, baseline_nn = fake_baseline(ReLU=nn.ReLU)
    relu, builds = _SPECS["ReLU"], []

    def warp_factory(namespace):
        if namespace is baseline_nn:
            builds.append(BASELINE)
            if len(builds) == 3:
                raise MemoryError("out of memory")
        return relu.warp(namespace)

    spec = dataclasses.replace(relu, warp=warp_factory)
    result = _run(spec, session=_session(baseline=package), instance_sets=4)
    assert result.errors == {f"{BASELINE} (other instance)": "MemoryError: out of memory"}
    assert len(result.comparisons["forward"][BASELINE].strata) == 2


def test_help_instance_sets(capsys):
    with pytest.raises(SystemExit):
        parse_args(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    # the help of --instance-sets (without the automatic default, since it depends on --robust)
    entry = help_text[help_text.index("--instance-sets INSTANCE_SETS instance sets") : help_text.index("--robust ")]
    assert entry.endswith(f"(default: 2, or {_cli.ROBUST_INSTANCE_SETS} with --robust) ")
    assert "==SUPPRESS==" not in help_text


# classes of the specifications and the platform of each entry point (module: class names)
_ENTRY_POINT_CLASSES = {
    "modules": {"modules": ("ModuleSpec", "BatchSizePlatform")},
    "models": {"modules": ("ModuleSpec", "BatchSizePlatform")},
    "optimizers": {"optimizers": ("OptimizerSpec",), "implementations": ("WarpTorchPlatform",)},
}


@pytest.mark.parametrize("mode", ["script", "module"])
@pytest.mark.parametrize("name", list(_ENTRY_POINT_CLASSES))
def test_entry_point_run_as_main_is_a_single_module(name, mode):
    # run as the main program (python perf/<name>.py or python -m perf.<name>), the entry point is also the module that
    # its specifications import: its specifications and platform are instances of the classes of the loaded modules
    run = f"runpy.run_path('perf/{name}.py', run_name='__main__')"
    if mode == "module":
        run = f"runpy.run_module('perf.{name}', run_name='__main__', alter_sys=True)"
    code = f"""
import runpy, sys
from perf._impl import _main
captured = []
_main.main = lambda argv, benchmark: captured.append(benchmark) or 0
sys.argv = ["{name}", "benchmark", "--list"]
try:
    {run}
except SystemExit:
    pass
benchmark, = captured
print(sys.modules["perf.{name}"].__name__)
for module, classes in {_ENTRY_POINT_CLASSES[name]!r}.items():
    module = sys.modules["perf." + module]
    for cls in classes:
        print(isinstance(benchmark.specs[0], getattr(module, cls)) or isinstance(benchmark.platform, getattr(module, cls)))
"""
    root = pathlib.Path(__file__).resolve().parents[2]
    output = subprocess.run([sys.executable, "-c", code], cwd=root, check=True, capture_output=True, text=True).stdout
    lines = output.split()
    # the running module (named __main__) is registered under its package name, rather than imported a second time
    assert lines[0] == "__main__"
    assert lines[1:] and all(line == "True" for line in lines[1:])
