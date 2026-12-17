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
import functools
import io
import re
import sys
import types

import warp as wp

import warp_nn
from perf import models, modules
from perf._impl import _cli, _main, _profiling
from perf._impl._specs import Implementation
from perf.implementations import CURRENT, TORCH, WarpTorchSession
from perf.modules import InputSpec, ModuleSpec
from perf.optimizers import OptimizerSpec
from perf.specifications.models import SPECS as MODEL_SPECS
from perf.specifications.models import TorchMlpModel, mlp_model_class
from perf.specifications.modules import SPECS as MODULE_SPECS
from perf.specifications.optimizers import SPECS as OPTIMIZER_SPECS


DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
# small differentiable model
TINY_MLP = ModuleSpec(
    name="Tiny MLP",
    warp=lambda nn: mlp_model_class(nn)(3, (4,), 2),
    torch=lambda: TorchMlpModel(3, (4,), 2),
    inputs=(InputSpec((3,)),),
    batch_size=2,
)
WARP_NN = Implementation(CURRENT, "warp-nn", handle=warp_nn)
PYTORCH = Implementation(TORCH, "PyTorch")


class RecordingProfiler(_profiling.Profiler):
    """Profiler that records its events: ``("push", name)``, ``("pop",)``, ``("start",)`` and ``("stop",)``."""

    name = "recording"

    def __init__(self):
        self.events = []
        self.sessions = []

    def __enter__(self):
        self.sessions.append("enter")
        return self

    def __exit__(self, *exc_info):
        self.sessions.append("exit")

    def push(self, name):
        self.events.append(("push", name))

    def pop(self):
        self.events.append(("pop",))

    def start_capture(self):
        self.events.append(("start",))

    def stop_capture(self):
        self.events.append(("stop",))

    def ranges(self) -> list[str]:
        """Names of the opened ranges, in order."""
        return [event[1] for event in self.events if event[0] == "push"]

    def tree(self) -> list[tuple[int, str]]:
        """Depth and name of the opened ranges, in order, checking that the ranges are balanced."""
        depth, tree = 0, []
        for event in self.events:
            if event[0] == "push":
                tree.append((depth, event[1]))
                depth += 1
            elif event[0] == "pop":
                depth -= 1
                assert depth >= 0, "a range is closed without being opened"
        assert depth == 0, "a range is not closed"
        return tree


def _session(*, pytorch: bool = True, cuda_graph: bool = False) -> WarpTorchSession:
    implementations = [WARP_NN, *([PYTORCH] if pytorch else [])]
    return WarpTorchSession(implementations, device=DEVICE, cuda_graph=cuda_graph)


def _profile(spec=TINY_MLP, *, pytorch: bool = True, cuda_graph: bool = False, **kwargs):
    profiler = RecordingProfiler()
    session = _session(pytorch=pytorch, cuda_graph=cuda_graph)
    result = _profiling.run_profile(spec, session=session, profiler=profiler, **{"iterations": 2, **kwargs})
    return result, profiler


@dataclasses.dataclass(frozen=True)
class FailingPass:
    """Specification wrapping another one, whose candidate forward pass fails after a number of calls."""

    spec: ModuleSpec
    calls: int

    @property
    def name(self):
        return self.spec.name

    @property
    def parameters(self):
        return self.spec.parameters

    @property
    def passes(self):
        return self.spec.passes

    def build(self, implementation, context):
        runner = dict(self.spec.build(implementation, context))
        if implementation.name != CURRENT:
            return runner
        forward, calls = runner["forward"], []

        def failing():
            calls.append(None)
            if len(calls) > self.calls:
                raise RuntimeError("out of memory")
            return forward()

        return {**runner, "forward": failing}


def _spec(specs, name: str, batch_size: int = 2) -> ModuleSpec:
    # a module (or model) specification, for a batch size
    return dataclasses.replace(next(spec for spec in specs if spec.name == name), batch_size=batch_size)


# --- profilers


def test_range_and_capture_are_closed_on_errors():
    profiler = RecordingProfiler()
    with pytest.raises(RuntimeError, match="failure"):
        with profiler.capture(), profiler.range("outer"), profiler.range("inner"):
            raise RuntimeError("failure")
    assert profiler.events == [("start",), ("push", "outer"), ("push", "inner"), ("pop",), ("pop",), ("stop",)]


def test_base_profiler_captures_continuously():
    class Minimal(_profiling.Profiler):
        name = "minimal"
        push = pop = lambda *args: None

    # no capture hooks and no session by default
    with Minimal() as profiler, profiler.capture():
        pass


def test_profilers_are_registered_by_name():
    assert _profiling.PROFILERS == {"nsys": _profiling.NsysProfiler, "tracy": _profiling.TracyProfiler}


def _fake_nvtx(monkeypatch) -> list:
    # record the NVTX calls (``nvtx`` package), independently of the installed packages
    calls = []
    fake_nvtx = types.ModuleType("nvtx")
    fake_nvtx.push_range = lambda name: calls.append(("push", name))
    fake_nvtx.pop_range = lambda: calls.append(("pop",))
    monkeypatch.setitem(sys.modules, "nvtx", fake_nvtx)
    return calls


def _set_nsys_session(monkeypatch, session):
    if session is None:
        monkeypatch.delenv("NSYS_PROFILING_SESSION_ID", raising=False)
    else:
        monkeypatch.setenv("NSYS_PROFILING_SESSION_ID", session)


@pytest.mark.parametrize("session", [None, "1234"])
def test_nsys_profiler(monkeypatch, capsys, session):
    calls = _fake_nvtx(monkeypatch)
    _set_nsys_session(monkeypatch, session)
    capture = (lambda: calls.append(("start",)), lambda: calls.append(("stop",)))
    with _profiling.NsysProfiler(capture=capture) as profiler, profiler.capture(), profiler.range("range"):
        pass
    # the capture range is started and stopped with the given functions (e.g. the session's CUDA profiler API)
    assert calls == [("start",), ("push", "range"), ("pop",), ("stop",)]
    # warn that the ranges are not recorded outside of Nsight Systems (suggesting to trace CUDA too)
    err = capsys.readouterr().err
    assert ("not running under Nsight Systems" in err) is (session is None)
    assert ("`nsys profile --trace=cuda,nvtx,osrt`" in err) is (session is None)
    assert "capture ranges" not in err


@pytest.mark.parametrize("session", [None, "1234"])
def test_nsys_profiler_without_capture_ranges(monkeypatch, capsys, session):
    calls = _fake_nvtx(monkeypatch)
    _set_nsys_session(monkeypatch, session)
    with _profiling.NsysProfiler() as profiler, profiler.capture(), profiler.range("range"):
        pass
    # the NVTX ranges are emitted, but not the capture ranges
    assert calls == [("push", "range"), ("pop",)]
    err = capsys.readouterr().err
    assert "there are no capture ranges" in err and "--capture-range=cudaProfilerApi" in err
    # outside of Nsight Systems, the suggested command does not trace CUDA
    assert ("`nsys profile --trace=nvtx,osrt`" in err) is (session is None)


def test_session_capture_range(monkeypatch):
    # the capture ranges of the Warp/PyTorch session are the CUDA profiler API, through Warp, on the CUDA device
    calls = []
    monkeypatch.setattr(wp, "is_cuda_available", lambda: True)
    monkeypatch.setattr(wp, "get_cuda_device", lambda: "cuda:0")
    monkeypatch.setattr(wp, "cuda_profiler_start", lambda device: calls.append(("start", device)))
    monkeypatch.setattr(wp, "cuda_profiler_stop", lambda device: calls.append(("stop", device)))
    start, stop = _session().capture_range()
    start()
    stop()
    assert calls == [("start", "cuda:0"), ("stop", "cuda:0")]
    monkeypatch.setattr(wp, "is_cuda_available", lambda: False)
    assert _session().capture_range() is None


def test_nsys_profiler_requires_nvtx(monkeypatch):
    monkeypatch.setitem(sys.modules, "nvtx", None)  # (``import nvtx`` raises ImportError)
    with pytest.raises(RuntimeError, match="Unable to import the `nvtx` package"):
        with _profiling.NsysProfiler():
            pass


@pytest.mark.parametrize("emit", [lambda p: p.push("range"), lambda p: p.pop(), lambda p: p.start_capture()])
def test_nsys_profiler_requires_session(emit):
    with pytest.raises(RuntimeError, match="The Nsight Systems profiling session is not started"):
        emit(_profiling.NsysProfiler())


class _FakeKit:
    """Fake Omniverse Kit (``omni.kit_app`` and ``carb.profiler`` modules) recording the calls."""

    def __init__(self, monkeypatch, *, interface: bool = True):
        self.calls = []
        kit = self

        class KitApp:
            def startup(self, argv):
                kit.calls.append(("startup", argv))
                # Kit replaces the standard streams with its own interceptors
                sys.stdout, sys.stderr = io.StringIO(), io.StringIO()

            def update(self):
                kit.calls.append(("update",))

            def shutdown(self):
                kit.calls.append(("shutdown",))

        class Interface:
            def ensure_thread(self):
                kit.calls.append(("ensure_thread",))

            def set_python_profiling_enabled(self, enable):
                kit.calls.append(("set_python_profiling_enabled", enable))

            def set_capture_mask(self, mask):
                kit.calls.append(("set_capture_mask", mask))

            def end(self, mask):
                kit.calls.append(("interface end", mask))

            def shutdown(self):
                kit.calls.append(("interface shutdown",))

        def acquire_profiler_interface(plugin_name=None):
            kit.calls.append(("acquire", plugin_name))
            return Interface() if interface else None

        carb_profiler = types.ModuleType("carb.profiler")

        def begin_with_location(mask, name, function="", filepath="", lineno=0):
            kit.calls.append(("begin", mask, name, function))

        carb_profiler.begin_with_location = begin_with_location
        carb_profiler.end = lambda mask: kit.calls.append(("end", mask))
        carb_profiler.acquire_profiler_interface = acquire_profiler_interface
        carb = types.ModuleType("carb")
        carb.profiler = carb_profiler
        omni, kit_app = types.ModuleType("omni"), types.ModuleType("omni.kit_app")
        kit_app.KitApp = KitApp
        omni.kit_app = kit_app
        for name, module in [
            ("omni", omni),
            ("omni.kit_app", kit_app),
            ("carb", carb),
            ("carb.profiler", carb_profiler),
        ]:
            monkeypatch.setitem(sys.modules, name, module)


_STARTUP = [("startup", list(_profiling.TRACY_KIT_SETTINGS)), ("acquire", "carb.profiler-tracy.plugin")]
_STOP = [("update",), ("sleep", 1.5), ("set_capture_mask", 0), ("interface end", 0), ("interface shutdown",)]


def test_tracy_profiler(monkeypatch):
    kit = _FakeKit(monkeypatch)
    monkeypatch.setattr(_profiling.time, "sleep", lambda seconds: kit.calls.append(("sleep", seconds)))
    streams = sys.stdout, sys.stderr
    profiler = _profiling.TracyProfiler(mask=2, flush_time=1.5)
    with profiler:
        # the standard streams replaced by Kit are restored
        assert (sys.stdout, sys.stderr) == streams
        # the profiler does not capture from Kit's startup: the capture starts with the session, with the zones' mask
        # as the capture mask (otherwise the zones would not be recorded)
        assert kit.calls == [*_STARTUP, ("set_capture_mask", 2)]
        assert "--/app/profileFromStart=false" in _profiling.TRACY_KIT_SETTINGS
        assert not any("profilerMask" in setting for setting in _profiling.TRACY_KIT_SETTINGS)
        del kit.calls[:]
        with profiler.capture(), profiler.range("outer"), profiler.range("inner"):
            pass
        # the zones are named after their function (Tracy shows the function name of the zones' source location)
        assert kit.calls == [("begin", 2, "outer", "outer"), ("begin", 2, "inner", "inner"), ("end", 2), ("end", 2)]
        del kit.calls[:]
    # the connected client completes the capture (if any), then the Tracy profiler is stopped, but the application is
    # not shut down (which would terminate the process)
    expected = _STOP
    assert kit.calls == expected
    # ending the session again does nothing
    profiler.__exit__(None, None, None)
    assert kit.calls == expected


def test_tracy_profiler_records_python_calls_in_capture_ranges(monkeypatch):
    kit = _FakeKit(monkeypatch)
    monkeypatch.setattr(_profiling.time, "sleep", lambda seconds: kit.calls.append(("sleep", seconds)))
    profiler = _profiling.TracyProfiler(mask=2, flush_time=1.5, python=True)
    with profiler:
        assert kit.calls == [*_STARTUP, ("ensure_thread",), ("set_capture_mask", 2)]
        del kit.calls[:]
        # the Python function calls are only recorded in the capture ranges, and no zone is begun (carb would drop it)
        with profiler.range("outside"), profiler.capture(), profiler.range("inside"):
            assert kit.calls == [("set_python_profiling_enabled", True)]
        assert kit.calls == [("set_python_profiling_enabled", True), ("set_python_profiling_enabled", False)]
        del kit.calls[:]
        profiler.start_capture()  # (ending the session in a capture range)
    assert kit.calls == [
        ("set_python_profiling_enabled", True),
        ("set_python_profiling_enabled", False),
        *_STOP,
    ]


@pytest.mark.parametrize("python", [False, True])
def test_tracy_profiler_requires_the_tracy_profiler(monkeypatch, python):
    _FakeKit(monkeypatch, interface=False)
    profiler = _profiling.TracyProfiler(python=python)
    with pytest.raises(RuntimeError, match="The Tracy profiler is not available"):
        profiler.__enter__()


def test_tracy_profiler_flush_time():
    assert _profiling.TracyProfiler()._flush_time == 2.0
    with pytest.raises(ValueError, match="The flush time must be non-negative"):
        _profiling.TracyProfiler(flush_time=-1.0)


def test_tracy_profiler_requires_a_session(monkeypatch):
    _FakeKit(monkeypatch)
    profiler = _profiling.TracyProfiler(flush_time=0.0)
    for method in (functools.partial(profiler.push, "range"), profiler.pop):
        with pytest.raises(RuntimeError, match="session is not started"):
            method()
    with profiler:
        with pytest.raises(RuntimeError, match="already started"):
            profiler.__enter__()
    with pytest.raises(RuntimeError, match="session is not started"):
        profiler.push("range")


def test_tracy_profiler_without_kit(monkeypatch):
    # e.g. not installed (a None entry makes the import fail)
    monkeypatch.setitem(sys.modules, "omni.kit_app", None)
    streams = sys.stdout, sys.stderr
    with pytest.raises(RuntimeError, match="Unable to import Omniverse Kit .*pip install omniverse-kit"):
        _profiling.TracyProfiler().__enter__()
    assert (sys.stdout, sys.stderr) == streams


# --- run_profile


def test_run_profile_ranges():
    # the candidate (the session's first implementation) is profiled alone: the references are not even built
    built = []
    spec = dataclasses.replace(TINY_MLP, torch=lambda: built.append("torch"))
    result, profiler = _profile(spec)
    assert not result.errors and not result.timings and not built
    assert profiler.events[0] == ("start",) and profiler.events[-1] == ("stop",)
    # each iteration of each pass in its range
    label = "Tiny MLP [2]"
    expected = [(0, label)]
    for pass_ in ("forward", "backward"):
        expected += [(1, f"{label} / current / {pass_}")] * 2
    assert profiler.tree() == expected


def test_run_profile_inference_only_models():
    spec = _spec(MODEL_SPECS, "Newton GRU")
    result, profiler = _profile(spec, pytorch=False, iterations=1)
    assert not result.errors and result.passes == ("forward",)
    # a single range per iteration, and no backward pass
    assert profiler.tree() == [(0, "Newton GRU [2]"), (1, "Newton GRU [2] / current / forward")]


def test_run_profile_modules():
    result, profiler = _profile(_spec(MODULE_SPECS, "Linear"), iterations=1)
    assert not result.errors
    assert profiler.tree() == [
        (0, "Linear [2]"),
        (1, "Linear [2] / current / forward"),
        (1, "Linear [2] / current / backward"),
    ]


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA graphs require a CUDA device")
def test_run_profile_cuda_graph_replays():
    result, profiler = _profile(cuda_graph=True, iterations=1)
    assert not result.errors
    assert profiler.ranges() == [
        "Tiny MLP [2]",
        "Tiny MLP [2] / current / forward",
        "Tiny MLP [2] / current / backward",
    ]


def test_run_profile_reports_build_errors():
    def fail(nn):
        raise RuntimeError("cannot build")

    result, profiler = _profile(dataclasses.replace(TINY_MLP, name="Failing", warp=fail))
    assert result.errors == {CURRENT: "RuntimeError: cannot build"}
    # nothing is profiled, and the capture and range are closed
    assert profiler.tree() == [(0, "Failing [2]")]
    assert profiler.events[0] == ("start",) and profiler.events[-1] == ("stop",)


def test_run_profile_reports_pass_errors():
    # the profiling runs the forward pass once (warmup), then for the iterations: the second iteration fails
    result, profiler = _profile(FailingPass(TINY_MLP, calls=2), iterations=3)
    assert result.errors == {"current (forward)": "RuntimeError: out of memory"}
    # the other passes are still profiled, and the ranges closed
    ranges = profiler.ranges()
    assert ranges.count("Tiny MLP [2] / current / forward") == 2
    assert ranges.count("Tiny MLP [2] / current / backward") == 3
    profiler.tree()


def test_run_profile_without_parameters():
    # the range names of a spec without parameters (e.g. an optimizer) have no parameter values
    spec = OPTIMIZER_SPECS[0]
    result, profiler = _profile(spec, iterations=1)
    assert not result.errors and result.parameters == {}
    assert profiler.tree() == [(0, spec.name), (1, f"{spec.name} / current / step")]


def test_spec_label():
    # the parameter values of the spec (here, the batch size of a module)
    assert _profiling.spec_label(dataclasses.replace(TINY_MLP, batch_size=4)) == "Tiny MLP [4]"
    assert isinstance(OPTIMIZER_SPECS[0], OptimizerSpec)
    assert _profiling.spec_label(OPTIMIZER_SPECS[0]) == OPTIMIZER_SPECS[0].name


def test_run_profile_rejects_non_positive_iterations():
    with pytest.raises(ValueError, match="must be positive"):
        _profile(iterations=0)


def test_run_profile_rejects_no_passes():
    with pytest.raises(ValueError, match="There must be at least one profiled pass"):
        _profile(passes=[])


@pytest.mark.parametrize("pass_", ["forward", "backward"])
def test_run_profile_selected_passes(pass_):
    result, profiler = _profile(passes=[pass_], iterations=1)
    assert not result.errors
    ranges = profiler.ranges()
    assert ranges[0] == "Tiny MLP [2]"
    assert {name.split(" / ")[-1] for name in ranges[1:]} == {pass_}
    profiler.tree()


def test_run_profile_passes_keep_their_given_order():
    # the passes are profiled in the given order, once each (the command line orders them as the benchmark does)
    _, profiler = _profile(passes=["backward", "forward", "backward"], pytorch=False, iterations=1)
    assert profiler.ranges() == [
        "Tiny MLP [2]",
        "Tiny MLP [2] / current / backward",
        "Tiny MLP [2] / current / forward",
    ]


def test_run_profile_ignores_passes_that_the_spec_does_not_have():
    _, profiler = _profile(passes=["forward", "step"], pytorch=False, iterations=1)
    assert profiler.ranges() == ["Tiny MLP [2]", "Tiny MLP [2] / current / forward"]


def test_run_profile_backward_of_inference_only_models():
    result, profiler = _profile(_spec(MODEL_SPECS, "Newton GRU"), passes=["backward"])
    assert not result.errors and result.notes == ["no pass to profile (the passes of the spec are: forward)"]
    assert profiler.events == []  # nothing built nor captured


# --- command line


def parse_args(argv: list[str], benchmark=None) -> argparse.Namespace:
    """Parse the command line arguments of an entry point (by default, the models')."""
    return _cli.parse_args(argv, benchmark or models.benchmark())


def parse_profile_args(argv: list[str]) -> argparse.Namespace:
    """Parse the command line arguments of the models entry point (``profile`` command)."""
    return parse_args(["profile", *argv])


def test_parse_profiling_args():
    args = parse_profile_args(["--profiler", "tracy", "--device", DEVICE])
    assert (args.command, args.profiler, args.profile_iterations) == ("profile", "tracy", 10)
    # the models have a single (forward) pass, always profiled
    assert args.passes == ["forward"] and not args.tracy_python
    args = parse_profile_args(["--profiler", "tracy", "--device", DEVICE, "--profile-iterations", "3"])
    assert (args.profiler, args.profile_iterations) == ("tracy", 3)
    assert parse_profile_args(["--profiler", "tracy", "--device", DEVICE, "--tracy-python"]).tracy_python
    # Nsight Systems also profiles the CPU device
    assert parse_profile_args(["--profiler", "nsys", "--device", "cpu"]).profiler == "nsys"
    # Nsight Systems by default, and the profiler can follow the options with several values
    assert parse_profile_args(["--device", DEVICE]).profiler == "nsys"
    args = parse_profile_args(["--select", "H1*", "--batch-sizes", "2", "--profiler", "tracy", "--device", DEVICE])
    assert (args.patterns, args.batch_sizes, args.profiler) == (["H1*"], [2], "tracy")
    # the current implementation is profiled alone (nothing is compared)
    args = parse_profile_args(["--device", DEVICE])
    assert (args.no_pytorch, args.no_baseline, args.baseline_ref, args.disable_tf32) == (True, True, None, False)
    # the shared execution options
    args = parse_profile_args(["--profiler", "nsys", "--device-warmup", "0", "--seed", "3", "--device", DEVICE])
    assert (args.device_warmup, args.seed) == (0.0, 3)


def test_parse_profiling_args_passes():
    benchmark = modules.benchmark()
    assert parse_args(["profile", "--device", DEVICE], benchmark).passes == ["forward", "backward"]
    assert parse_args(["profile", "--passes", "backward", "--device", DEVICE], benchmark).passes == ["backward"]
    # in the benchmark's order, once each
    args = parse_args(["profile", "--passes", "backward", "forward", "backward", "--device", DEVICE], benchmark)
    assert args.passes == ["forward", "backward"]


@pytest.mark.parametrize(
    "argv, message",
    [
        (["profile", "--profiler", "tracy", "--profile-iterations", "0"], "--profile-iterations must be positive"),
        (["profile", "--profiler", "other"], "invalid choice: 'other'"),
        (["profile", "--tracy-python"], "--tracy-python requires --profiler tracy"),
        (["profile", "--profiler", "nsys", "--tracy-python"], "--tracy-python requires --profiler tracy"),
        (["profile", "--profiler", "tracy", "--passes", "other"], "invalid choice: 'other'"),
        (["profile", "--profiler", "tracy", "--passes"], "expected at least one argument"),
        (["profile", "--profiler", "nsys", "--device-warmup", "-1"], "--device-warmup must be non-negative"),
        (["profile", "--profiler", "nsys", "--batch-sizes", "0"], "--batch-sizes must be positive"),
        # the profiling options are not benchmark options
        (["benchmark", "--passes", "forward"], "unrecognized arguments: --passes"),
        (["benchmark", "--tracy-python"], "unrecognized arguments: --tracy-python"),
        (["benchmark", "--profile-iterations", "2"], "unrecognized arguments: --profile-iterations"),
        # a command is required
        ([], "the following arguments are required: {benchmark,profile}"),
        (["--select", "Linear"], "invalid choice:"),
    ],
)
def test_parse_profiling_args_errors(argv, message, capsys):
    with pytest.raises(SystemExit):
        parse_args(argv, modules.benchmark())
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "option",
    [
        ["--output-dir", "reports"],
        ["--output-name", "a/b"],
        ["--format", "json"],
        ["--samples", "0"],
        ["--confidence", "2"],
        ["--min-sample-time", "0"],
        ["--robust"],
        # a single pass: not selectable
        ["--passes", "forward"],
        # the candidate is profiled alone: there are no references to select (nor PyTorch settings)
        ["--no-pytorch"],
        ["--no-baseline"],
        ["--baseline-ref", "HEAD"],
        ["--disable-tf32"],
    ],
)
def test_parse_profiling_args_rejects_benchmark_options(option, capsys):
    # the timing, statistics and output options are not used when profiling: they are not accepted (nor validated)
    with pytest.raises(SystemExit):
        parse_profile_args(["--profiler", "nsys", *option, "--device", DEVICE])
    assert f"unrecognized arguments: {option[0]}" in capsys.readouterr().err


def test_help_describes_commands(capsys):
    with pytest.raises(SystemExit):
        modules.main(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "{benchmark,profile}" in help_text and "Benchmark or profile the forward and backward passes" in help_text
    assert "time the implementations and report their speedups" in help_text
    assert "run the candidate implementation under a profiler" in help_text


def test_help_describes_profiling(capsys):
    with pytest.raises(SystemExit):
        modules.main(["profile", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--profiler {nsys,tracy}" in help_text and "--profile-iterations" in help_text
    assert "--passes {forward,backward} [{forward,backward} ...]" in help_text
    assert "profiled passes (default: forward backward)" in help_text and "==SUPPRESS==" not in help_text
    assert "--tracy-python" in help_text
    assert "--device-warmup" in help_text and "--seed" in help_text
    # no benchmark options
    for option in ("--samples", "--confidence", "--robust", "--format", "--output-dir"):
        assert option not in help_text


PROFILE_ARGS = ["--batch-sizes", "2", "--profile-iterations", "1", "--device-warmup", "0", "--device", DEVICE]


_PROFILER_CLASSES = {"nsys": "NsysProfiler", "tracy": "TracyProfiler"}


def _replace_profiler(monkeypatch, profiler: str, make):
    # replace the profiler class of the entry points with a factory (named as the profiler)
    factory = type(_PROFILER_CLASSES[profiler], (), {"name": profiler, "__new__": lambda cls, **kwargs: make(**kwargs)})
    monkeypatch.setattr(_main, _PROFILER_CLASSES[profiler], factory)


def _record(monkeypatch, profiler: str) -> RecordingProfiler:
    # replace a profiler of the entry points with a recording one
    recording = RecordingProfiler()
    _replace_profiler(monkeypatch, profiler, lambda **kwargs: recording)
    return recording


@pytest.mark.parametrize("profiler", ["nsys", "tracy"])
def test_main_profiles_instead_of_benchmarking(monkeypatch, tmp_path, capsys, profiler):
    recording = _record(monkeypatch, profiler)
    monkeypatch.setattr(_main, "run_benchmark", None)  # not benchmarked
    monkeypatch.chdir(tmp_path)
    argv = ["profile", "--profiler", profiler, "--select", "H1*", "Newton LSTM", *PROFILE_ARGS]
    assert models.main(argv) == 0
    # no report, and the profiling session is ended
    assert not any(tmp_path.iterdir()) and capsys.readouterr().out == ""
    assert recording.sessions == ["enter", "exit"]
    spec_ranges = [name for depth, name in recording.tree() if depth == 0]
    assert spec_ranges == ["Newton LSTM [2]", "H1 policy MLP [2]"]
    assert recording.ranges() == ["Newton LSTM [2]", "Newton LSTM [2] / current / forward"] + [
        "H1 policy MLP [2]",
        "H1 policy MLP [2] / current / forward",
    ]


def test_main_gives_the_session_capture_range_to_nsys(monkeypatch):
    options = []

    def make_profiler(**kwargs):
        options.append(kwargs)
        return RecordingProfiler()

    _replace_profiler(monkeypatch, "nsys", make_profiler)
    argv = ["profile", "--profiler", "nsys", "--select", "H1*", *PROFILE_ARGS]
    assert models.main(argv) == 0
    ((option,),) = [list(kwargs) for kwargs in options]
    assert option == "capture" and (options[0]["capture"] is None) == (not wp.is_cuda_available())


def test_main_profiles_the_current_implementation_alone(monkeypatch):
    recording = _record(monkeypatch, "tracy")
    assert modules.main(["profile", "--profiler", "tracy", "--select", "Linear", *PROFILE_ARGS]) == 0
    assert recording.ranges() == ["Linear [2]", "Linear [2] / current / forward", "Linear [2] / current / backward"]


@pytest.mark.parametrize("python", [False, True])
def test_main_profiles_python_calls_with_tracy(monkeypatch, python):
    options = []

    def make_profiler(**kwargs):
        options.append(kwargs)
        return RecordingProfiler()

    _replace_profiler(monkeypatch, "tracy", make_profiler)
    argv = ["profile", "--profiler", "tracy", "--select", "Linear", *PROFILE_ARGS]
    assert modules.main(argv + (["--tracy-python"] if python else [])) == 0
    assert options == [{"python": python}]


def test_main_profiles_selected_passes(monkeypatch):
    recording = _record(monkeypatch, "tracy")
    argv = ["profile", "--profiler", "tracy", "--select", "Linear", "--passes", "forward"]
    assert modules.main([*argv, *PROFILE_ARGS]) == 0
    assert recording.ranges() == ["Linear [2]", "Linear [2] / current / forward"]


@pytest.mark.parametrize(
    "entry_point, key, status",
    [
        # the errors of the candidate fail the entry points that fail on errors (e.g. the models)
        (models, "current (forward)", 1),
        (models, "current", 1),
        (modules, "current (forward)", 0),
    ],
)
def test_main_profiling_errors_status(monkeypatch, entry_point, key, status, capsys):
    run_profile = _main.run_profile

    def run(*args, **kwargs):
        result = run_profile(*args, **kwargs)
        result.errors[key] = "RuntimeError: failure"
        return result

    _record(monkeypatch, "tracy")
    monkeypatch.setattr(_main, "run_profile", run)
    pattern = ["--select", "H1*"] if entry_point is models else ["--select", "Linear"]
    assert entry_point.main(["profile", "--profiler", "tracy", *pattern, *PROFILE_ARGS]) == status
    assert f"{key}: RuntimeError: failure" in capsys.readouterr().err


def test_main_reports_profiling_session_errors(monkeypatch, capsys):
    # e.g. Omniverse Kit not installed: the error is reported without a traceback, and nothing is profiled
    monkeypatch.setitem(sys.modules, "omni.kit_app", None)
    monkeypatch.setattr(_main, "run_profile", None)
    argv = ["profile", "--profiler", "tracy", "--select", "H1*", *PROFILE_ARGS]
    assert models.main(argv) == 1
    assert "Unable to start the tracy profiling session: Unable to import Omniverse Kit" in capsys.readouterr().err


def test_main_reports_missing_nvtx(monkeypatch, capsys):
    # the error is reported without a traceback, and nothing is profiled
    monkeypatch.setitem(sys.modules, "nvtx", None)  # (``import nvtx`` raises ImportError)
    monkeypatch.setattr(_main, "run_profile", None)
    argv = ["profile", "--profiler", "nsys", "--select", "Linear", *PROFILE_ARGS]
    assert modules.main(argv) == 1
    assert "Unable to start the nsys profiling session: Unable to import the `nvtx` package" in capsys.readouterr().err


def test_help_formatter():
    parser = argparse.ArgumentParser(formatter_class=_cli.HelpFormatter)
    parser.add_argument("--stated", default=None, help="stated (default: all)")
    parser.add_argument("--unset", help="unset")
    parser.add_argument("--number", type=int, default=3, help="number")
    parser.add_argument("--template", default=4, help="template %(default)s%%")
    parser.add_argument("--suppressed", default=argparse.SUPPRESS, help="suppressed")
    parser.add_argument("--flag", action="store_true", help="flag")
    parser.add_argument("--no-flag", action="store_false", help="no flag")
    parser.add_argument("--const", action="store_const", const=1, default=2, help="const")
    parser.add_argument("--count", action="count", default=0, help="count")
    parser.add_argument("--values", nargs="*", default=[], help="values")
    parser.add_argument("--no-help", default=5)
    help_text = " ".join(parser.format_help().split())
    # stated, None and flag defaults are not appended (nor those already in a template), the others are
    assert "stated (default: all) --unset" in help_text and "unset (default: None)" not in help_text
    assert "number (default: 3)" in help_text and "template 4% --suppressed" in help_text
    assert "suppressed --flag flag --no-flag no flag --const const --count count --values" in help_text
    assert "values (default: []) --no-help" in help_text
    assert help_text.endswith("--no-help NO_HELP")


@pytest.mark.parametrize("entry_point", [modules, models])
@pytest.mark.parametrize("command", ["benchmark", "profile"])
def test_help_does_not_repeat_defaults(capsys, entry_point, command):
    with pytest.raises(SystemExit):
        parse_args([command, "--help"], entry_point.benchmark())
    help_text = " ".join(capsys.readouterr().out.split())
    # the defaults stated by the help are not appended again, and the other defaults are appended
    assert re.search(r"\(default: [^)]*\) \(default:", help_text) is None
    assert "(default: None)" not in help_text and "(default: False)" not in help_text
    assert "name patterns, e.g." in help_text and "(default: all)" in help_text
    assert f"batch sizes (default: {list(modules.BATCH_SIZES)})" in help_text
