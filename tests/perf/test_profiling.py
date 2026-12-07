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
import functools
import io
import re
import sys
import types
import torch

import numpy as np
import warp as wp

import warp_nn.nn as nn
from perf import models, modules
from perf._impl import _cli, _main, _profiling
from perf._impl._benchmark import CURRENT, TORCH
from perf._impl._runners import Runner, build_torch_runner, build_warp_runner
from perf._impl._specs import InputSpec, ModuleSpec
from perf.specs.models import SPECS as MODEL_SPECS
from perf.specs.models import MlpModel, TorchMlpModel, mlp_model_class
from perf.specs.modules import SPECS as MODULE_SPECS


DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
# small differentiable model with nested submodules: mlp (Sequential) -> mlp.0 (Linear), mlp.1 (ELU), mlp.2 (Linear)
TINY_MLP = ModuleSpec(
    name="Tiny MLP",
    category="models",
    warp=lambda nn: mlp_model_class(nn)(3, (4,), 2),
    torch=lambda: TorchMlpModel(3, (4,), 2),
    inputs=(InputSpec((3,)),),
)
TINY_MLP_LAYERS = ["mlp (Sequential)", "mlp.0 (Linear)", "mlp.1 (ELU)", "mlp.2 (Linear)"]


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


def _profile(spec=TINY_MLP, **kwargs):
    profiler = RecordingProfiler()
    options = dict(implementations={CURRENT: nn}, device=DEVICE, cuda_graph=False, iterations=2, seed=0)
    result = _profiling.run_profile(spec, 2, profiler=profiler, **{**options, **kwargs})
    return result, profiler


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


def _fake_nsys(monkeypatch, *, cuda: bool, warp_profiler_api: bool = True, torch_cuda: bool | None = None) -> list:
    # record the NVTX (``nvtx`` package) and CUDA profiler API (Warp's, or PyTorch's for Warp versions before 1.17)
    # calls, independently of the installed packages and of the devices. PyTorch's CUDA availability defaults to
    # Warp's (``cuda``): a CPU-only PyTorch build on a machine with CUDA has ``torch_cuda=False``
    calls = []
    fake_nvtx = types.ModuleType("nvtx")
    fake_nvtx.push_range = lambda name: calls.append(("push", name))
    fake_nvtx.pop_range = lambda: calls.append(("pop",))
    monkeypatch.setitem(sys.modules, "nvtx", fake_nvtx)
    monkeypatch.setattr(wp, "is_cuda_available", lambda: cuda)
    monkeypatch.setattr(wp, "get_cuda_device", lambda: "cuda:0")
    if warp_profiler_api:
        monkeypatch.setattr(wp, "cuda_profiler_start", lambda device: calls.append(("start", device)), raising=False)
        monkeypatch.setattr(wp, "cuda_profiler_stop", lambda device: calls.append(("stop", device)), raising=False)
    else:
        monkeypatch.delattr(wp, "cuda_profiler_start", raising=False)
        monkeypatch.delattr(wp, "cuda_profiler_stop", raising=False)
    monkeypatch.setattr(torch.cuda.profiler, "start", lambda: calls.append(("start", "torch")))
    monkeypatch.setattr(torch.cuda.profiler, "stop", lambda: calls.append(("stop", "torch")))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda if torch_cuda is None else torch_cuda)
    return calls


@pytest.mark.parametrize("session", [None, "1234"])
def test_nsys_profiler(monkeypatch, capsys, session):
    calls = _fake_nsys(monkeypatch, cuda=True)
    if session is None:
        monkeypatch.delenv("NSYS_PROFILING_SESSION_ID", raising=False)
    else:
        monkeypatch.setenv("NSYS_PROFILING_SESSION_ID", session)
    with _profiling.NsysProfiler() as profiler, profiler.capture(), profiler.range("range"):
        pass
    # the capture range is started and stopped with Warp's CUDA profiler API (not PyTorch's), on the CUDA device
    assert calls == [("start", "cuda:0"), ("push", "range"), ("pop",), ("stop", "cuda:0")]
    # warn that the ranges are not recorded outside of Nsight Systems
    err = capsys.readouterr().err
    assert ("not running under Nsight Systems" in err) is (session is None)
    assert "capture ranges" not in err


@pytest.mark.parametrize("warp_profiler_api", [True, False])
def test_nsys_profiler_without_cuda(monkeypatch, capsys, warp_profiler_api):
    calls = _fake_nsys(monkeypatch, cuda=False, warp_profiler_api=warp_profiler_api)
    monkeypatch.setenv("NSYS_PROFILING_SESSION_ID", "1234")
    with _profiling.NsysProfiler() as profiler, profiler.capture(), profiler.range("range"):
        pass
    # the NVTX ranges are emitted, but not the capture ranges (CUDA profiler API)
    assert calls == [("push", "range"), ("pop",)]
    assert "CUDA is not available: there are no CUDA profiler API capture ranges" in capsys.readouterr().err


def test_nsys_profiler_falls_back_to_torch_profiler_api(monkeypatch):
    # Warp versions before 1.17 do not have the CUDA profiler API
    calls = _fake_nsys(monkeypatch, cuda=True, warp_profiler_api=False)
    monkeypatch.setenv("NSYS_PROFILING_SESSION_ID", "1234")
    with _profiling.NsysProfiler() as profiler, profiler.capture(), profiler.range("range"):
        pass
    assert calls == [("start", "torch"), ("push", "range"), ("pop",), ("stop", "torch")]


def test_nsys_profiler_fallback_with_cpu_only_torch(monkeypatch, capsys):
    # with Warp versions before 1.17, the capture ranges require a CUDA build of PyTorch, even if CUDA is available
    calls = _fake_nsys(monkeypatch, cuda=True, warp_profiler_api=False, torch_cuda=False)
    monkeypatch.setenv("NSYS_PROFILING_SESSION_ID", "1234")
    with _profiling.NsysProfiler() as profiler, profiler.capture(), profiler.range("range"):
        pass
    assert calls == [("push", "range"), ("pop",)]
    err = capsys.readouterr().err
    assert "PyTorch is built without CUDA support" in err
    assert "CUDA is not available" not in err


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


# --- layer annotations


def test_annotate_warp_layers():
    profiler, model, other = RecordingProfiler(), MlpModel(3, (4,), 2), MlpModel(3, (4,), 2)
    classes = {type(module) for module in [model.mlp, *model.mlp.modules()]}
    originals = {cls: cls.__dict__.get("__call__") for cls in classes}
    input = wp.ones((2, 3), dtype=wp.float32)
    expected = model(input).numpy()
    with _profiling.annotate_layers(model, profiler, prefix="model / "):
        np.testing.assert_array_equal(model(input).numpy(), expected)
        assert profiler.tree() == [
            (0, "model / mlp (Sequential)"),
            (1, "model / mlp.0 (Linear)"),
            (1, "model / mlp.1 (ELU)"),
            (1, "model / mlp.2 (Linear)"),
        ]
        # other instances of the same classes are not annotated
        del profiler.events[:]
        other(input)
        assert profiler.events == []
    # the classes are restored
    assert {cls: cls.__dict__.get("__call__") for cls in classes} == originals
    model(input)
    assert profiler.events == []


def test_annotate_warp_layers_of_subclasses():
    # a subclass inheriting its call (B) or extending it with super() (C) opens a single range per call
    class A(nn.Module):
        def __call__(self, input):
            return input

    class B(A):
        pass

    class C(A):
        def __call__(self, input):
            return super().__call__(input)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b, self.c = A(), B(), C()
            super().__post_init__()

        def __call__(self, input):
            return self.c(self.b(self.a(input)))

    profiler, model = RecordingProfiler(), Model()
    with _profiling.annotate_layers(model, profiler):
        assert model(1) == 1
    assert profiler.tree() == [(0, "a (A)"), (0, "b (B)"), (0, "c (C)")]
    # the inherited call is not left on the subclass
    assert "__call__" not in B.__dict__ and B.__call__ is A.__call__


def test_annotate_warp_layers_closes_ranges_and_restores_on_errors():
    class Failing(nn.Module):
        def __call__(self, input):
            raise ValueError("failure")

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.failing = Failing()
            super().__post_init__()

        def __call__(self, input):
            return self.failing(input)

    profiler, model = RecordingProfiler(), Model()
    with pytest.raises(ValueError, match="failure"):
        with _profiling.annotate_layers(model, profiler):
            model(1)
    assert profiler.tree() == [(0, "failing (Failing)")]
    assert getattr(Failing.__call__, "__wrapped__", None) is None


def test_annotate_torch_layers():
    profiler, model = RecordingProfiler(), TorchMlpModel(3, (4,), 2)
    with _profiling.annotate_layers(model, profiler, prefix="model / "), torch.no_grad():
        model(torch.ones(2, 3))
    assert profiler.tree() == [
        (0, "model / mlp (Sequential)"),
        (1, "model / mlp.0 (Linear)"),
        (1, "model / mlp.1 (ELU)"),
        (1, "model / mlp.2 (Linear)"),
    ]
    # the hooks are removed
    assert all(not module._forward_pre_hooks and not module._forward_hooks for module in model.modules())


def test_annotate_torch_layers_closes_ranges_on_errors():
    model = torch.nn.Sequential(torch.nn.Linear(3, 2))
    profiler = RecordingProfiler()
    with _profiling.annotate_layers(model, profiler):
        with pytest.raises(RuntimeError):
            model(torch.ones(2, 5))  # wrong number of features
    assert profiler.tree() == [(0, "0 (Linear)")]


@pytest.mark.parametrize("module", [torch.add, len, None])
def test_annotate_layers_ignores_functions(module):
    profiler = RecordingProfiler()
    with _profiling.annotate_layers(module, profiler):
        pass
    assert profiler.events == []


# --- profiling a spec


def test_runners_keep_their_module():
    arrays = TINY_MLP.sample_inputs(2, np.random.default_rng(0))
    runner = build_warp_runner(TINY_MLP, nn, arrays, device=DEVICE, cuda_graph=False)
    assert type(runner.module).__name__ == "MlpModel"
    runner = build_torch_runner(TINY_MLP, arrays, device=DEVICE, cuda_graph=False)
    assert isinstance(runner.module, TorchMlpModel)


def test_run_profile_ranges():
    result, profiler = _profile(pytorch=True)
    assert not result.errors and not result.timings
    assert profiler.events[0] == ("start",) and profiler.events[-1] == ("stop",)
    # passes, then implementations (PyTorch first); each iteration in its range, with the layers in the forward pass
    label = "Tiny MLP [2]"
    expected = [(0, label)]
    for name in (TORCH, CURRENT):
        for _ in range(2):
            expected.append((1, f"{label} / {name} / forward"))
            expected += [
                (depth + 2, f"{label} / {name} / {layer}") for depth, layer in zip([0, 1, 1, 1], TINY_MLP_LAYERS)
            ]
    for name in (TORCH, CURRENT):
        expected += [(1, f"{label} / {name} / backward")] * 2
    assert profiler.tree() == expected


def test_run_profile_without_layer_ranges():
    _, profiler = _profile(layers=False, pytorch=False, iterations=3)
    label = "Tiny MLP [2]"
    expected = [(0, label), *[(1, f"{label} / current / {pass_}") for pass_ in ("forward", "backward") for _ in "abc"]]
    assert profiler.tree() == expected


def test_run_profile_inference_only_models():
    spec = next(spec for spec in MODEL_SPECS if spec.name == "Newton GRU")
    result, profiler = _profile(spec, pytorch=False, iterations=1)
    assert not result.errors
    ranges = profiler.ranges()
    assert ranges[:2] == ["Newton GRU [2]", "Newton GRU [2] / current / forward"]
    assert not any(name.endswith("backward") for name in ranges)
    assert any(name.startswith("Newton GRU [2] / current / layer_0 (") for name in ranges)


def test_run_profile_single_modules_have_no_layer_ranges():
    spec = next(spec for spec in MODULE_SPECS if spec.name == "Linear")
    result, profiler = _profile(spec, iterations=1)
    assert not result.errors
    assert profiler.tree() == [
        (0, "Linear [2]"),
        *[(1, f"Linear [2] / {name} / {pass_}") for pass_ in ("forward", "backward") for name in (TORCH, CURRENT)],
    ]


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA graphs require a CUDA device")
def test_run_profile_cuda_graph_replays_have_no_layer_ranges():
    _, profiler = _profile(cuda_graph=True, iterations=1)
    assert profiler.ranges() == ["Tiny MLP [2]"] + [
        f"Tiny MLP [2] / {name} / {pass_}" for pass_ in ("forward", "backward") for name in (TORCH, CURRENT)
    ]


def test_run_profile_reports_build_errors():
    def fail(nn):
        raise RuntimeError("cannot build")

    spec = ModuleSpec("Failing", "models", warp=fail, torch=TINY_MLP.torch, inputs=TINY_MLP.inputs)
    result, profiler = _profile(spec)
    assert result.errors == {CURRENT: "RuntimeError: cannot build"}
    # the other implementations are still profiled, and the captures and ranges closed
    assert "Failing [2] / torch / forward" in profiler.ranges()
    assert not any("/ current /" in name for name in profiler.ranges())
    assert profiler.events[-1] == ("stop",)
    profiler.tree()


def test_run_profile_reports_pass_errors(monkeypatch):
    calls = []

    def build(*args, **kwargs):
        runner = build_torch_runner(*args, **kwargs)

        def forward():
            calls.append(None)
            if len(calls) > 2:  # warmup, then first iteration
                raise RuntimeError("out of memory")
            return runner.forward()

        return Runner(forward=forward, backward=runner.backward, inputs=runner.inputs, module=runner.module)

    monkeypatch.setattr(_profiling, "build_torch_runner", build)
    result, profiler = _profile(iterations=3)
    assert result.errors == {"torch (forward)": "RuntimeError: out of memory"}
    # the other passes and implementations are still profiled, and the ranges (and layer annotations) closed
    ranges = profiler.ranges()
    assert ranges.count("Tiny MLP [2] / torch / forward") == 2
    assert ranges.count("Tiny MLP [2] / current / forward") == 3
    assert ranges.count("Tiny MLP [2] / torch / backward") == 3
    profiler.tree()


def test_run_profile_rejects_non_positive_iterations():
    with pytest.raises(ValueError, match="must be positive"):
        _profile(iterations=0)


@pytest.mark.parametrize("pass_", ["forward", "backward"])
def test_run_profile_selected_passes(pass_):
    result, profiler = _profile(passes=[pass_], iterations=1)
    assert not result.errors
    ranges = profiler.ranges()
    assert ranges[0] == "Tiny MLP [2]"
    assert {name.split(" / ")[-1] for name in ranges[1:] if "(" not in name} == {pass_}
    # the layers are only annotated in the forward passes
    assert any("(" in name for name in ranges) == (pass_ == "forward")
    profiler.tree()


def test_run_profile_passes_keep_their_order():
    _, profiler = _profile(passes=["backward", "forward", "backward"], layers=False, pytorch=False, iterations=1)
    assert profiler.ranges() == [
        "Tiny MLP [2]",
        "Tiny MLP [2] / current / forward",
        "Tiny MLP [2] / current / backward",
    ]


def test_run_profile_backward_of_inference_only_models():
    spec = next(spec for spec in MODEL_SPECS if spec.name == "Newton GRU")
    result, profiler = _profile(spec, passes=["backward"])
    assert not result.errors and result.notes == ["not differentiable: there is no backward pass to profile"]
    assert profiler.events == []  # nothing built nor captured


@pytest.mark.parametrize("passes, got", [([], "none"), (["forward", "other"], "forward, other")])
def test_run_profile_rejects_invalid_passes(passes, got):
    with pytest.raises(ValueError, match=rf"The profiled passes must be some of forward, backward \(got {got}\)"):
        _profile(passes=passes)


# --- command line


def parse_profile_args(argv: list[str]) -> argparse.Namespace:
    """Parse the command line arguments of the models entry point (``profile`` command)."""
    return _cli.parse_models_args(["profile", *argv], output_name="models", specs=MODEL_SPECS)


def test_parse_profiling_args():
    args = parse_profile_args(["--profiler", "tracy", "--device", DEVICE])
    assert (args.command, args.profiler) == ("profile", "tracy")
    assert (args.profile_iterations, args.no_layer_ranges) == (10, False)
    assert args.passes == ["forward", "backward"]
    args = parse_profile_args(
        ["--profiler", "tracy", "--device", DEVICE, "--profile-iterations", "3", "--no-layer-ranges"]
    )
    assert (args.profiler, args.profile_iterations, args.no_layer_ranges) == ("tracy", 3, True)
    args = parse_profile_args(["--profiler", "tracy", "--device", DEVICE, "--passes", "backward"])
    assert args.passes == ["backward"] and not args.tracy_python
    assert parse_profile_args(["--profiler", "tracy", "--device", DEVICE, "--tracy-python"]).tracy_python
    # Nsight Systems also profiles the CPU device
    assert parse_profile_args(["--profiler", "nsys", "--device", "cpu"]).profiler == "nsys"
    # Nsight Systems by default, and the profiler can follow the options with several values
    assert parse_profile_args(["--device", DEVICE]).profiler == "nsys"
    args = parse_profile_args(["--models", "H1*", "--batch-sizes", "2", "--profiler", "tracy", "--device", DEVICE])
    assert (args.patterns, args.batch_sizes, args.profiler) == (["H1*"], [2], "tracy")
    # the current implementation can be profiled alone (nothing is compared)
    args = parse_profile_args(["--profiler", "nsys", "--no-pytorch", "--no-baseline", "--device", DEVICE])
    assert (args.no_pytorch, args.no_baseline) == (True, True)
    # the shared execution options
    args = parse_profile_args(
        ["--profiler", "nsys", "--device-warmup", "0", "--seed", "3", "--disable-tf32", "--device", DEVICE]
    )
    assert (args.device_warmup, args.seed, args.disable_tf32) == (0.0, 3, True)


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
        (["--modules", "Linear"], "invalid choice:"),
    ],
)
def test_parse_profiling_args_errors(argv, message, capsys):
    with pytest.raises(SystemExit):
        _cli.parse_modules_args(argv, output_name="modules", specs=MODULE_SPECS)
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
    assert "run the implementations under a profiler" in help_text


def test_help_describes_profiling(capsys):
    with pytest.raises(SystemExit):
        modules.main(["profile", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--profiler {nsys,tracy}" in help_text and "--profile-iterations" in help_text
    assert "--no-layer-ranges" in help_text
    assert "--passes {forward,backward} [{forward,backward} ...]" in help_text
    assert "profiled passes (default: forward backward)" in help_text and "==SUPPRESS==" not in help_text
    assert "--tracy-python" in help_text
    assert "--device-warmup" in help_text and "--seed" in help_text
    # no benchmark options
    for option in ("--samples", "--confidence", "--robust", "--format", "--output-dir"):
        assert option not in help_text


PROFILE_ARGS = ["--batch-sizes", "2", "--profile-iterations", "1", "--device-warmup", "0", "--device", DEVICE]


@pytest.mark.parametrize("profiler", ["nsys", "tracy"])
def test_main_profiles_instead_of_benchmarking(monkeypatch, tmp_path, capsys, profiler):
    recording = RecordingProfiler()
    monkeypatch.setitem(_profiling.PROFILERS, profiler, lambda: recording)
    monkeypatch.setattr(_main, "run_benchmark", None)  # not benchmarked
    monkeypatch.chdir(tmp_path)
    argv = ["profile", "--profiler", profiler, "--models", "H1*", "Newton LSTM", "--no-baseline", *PROFILE_ARGS]
    assert models.main(argv) == 0
    # no report, and the profiling session is ended
    assert not any(tmp_path.iterdir()) and capsys.readouterr().out == ""
    assert recording.sessions == ["enter", "exit"]
    spec_ranges = [name for depth, name in recording.tree() if depth == 0]
    assert spec_ranges == ["Newton LSTM [2]", "H1 policy MLP [2]"]
    assert "H1 policy MLP [2] / torch / mlp.0 (Linear)" in recording.ranges()


def test_main_profiles_against_baseline(monkeypatch):
    recording = RecordingProfiler()
    monkeypatch.setitem(_profiling.PROFILERS, "tracy", lambda: recording)
    argv = [
        "profile",
        "--profiler",
        "tracy",
        "--modules",
        "Linear",
        "--baseline-ref",
        "HEAD",
        "--no-pytorch",
        *PROFILE_ARGS,
    ]
    argv += ["--no-layer-ranges"]
    assert modules.main(argv) == 0
    assert recording.ranges() == ["Linear [2]"] + [
        f"Linear [2] / {name} / {pass_}" for pass_ in ("forward", "backward") for name in ("current", "baseline")
    ]


def test_main_profiles_the_current_implementation_alone(monkeypatch):
    recording = RecordingProfiler()
    monkeypatch.setitem(_profiling.PROFILERS, "tracy", lambda: recording)
    argv = ["profile", "--profiler", "tracy", "--modules", "Linear", "--no-pytorch", "--no-baseline", *PROFILE_ARGS]
    assert modules.main(argv) == 0
    assert recording.ranges() == ["Linear [2]", "Linear [2] / current / forward", "Linear [2] / current / backward"]


@pytest.mark.parametrize("python", [False, True])
def test_main_profiles_python_calls_with_tracy(monkeypatch, python):
    options, recording = [], RecordingProfiler()

    def make_profiler(**kwargs):
        options.append(kwargs)
        return recording

    monkeypatch.setitem(_profiling.PROFILERS, "tracy", make_profiler)
    monkeypatch.setattr(_main, "TracyProfiler", make_profiler)
    argv = ["profile", "--profiler", "tracy", "--modules", "Linear", "--no-baseline", *PROFILE_ARGS]
    assert modules.main(argv + (["--tracy-python"] if python else [])) == 0
    assert options == [{"python": True} if python else {}]


def test_main_profiles_selected_passes(monkeypatch):
    recording = RecordingProfiler()
    monkeypatch.setitem(_profiling.PROFILERS, "tracy", lambda: recording)
    argv = [
        "profile",
        "--profiler",
        "tracy",
        "--modules",
        "Linear",
        "--no-baseline",
        "--passes",
        "forward",
        *PROFILE_ARGS,
    ]
    assert modules.main(argv) == 0
    assert recording.ranges() == ["Linear [2]", "Linear [2] / torch / forward", "Linear [2] / current / forward"]


@pytest.mark.parametrize("key, status", [("baseline (forward)", 0), ("current (forward)", 1), ("torch (backward)", 1)])
def test_main_profiling_errors_status(monkeypatch, key, status, capsys):
    run_profile = _main.run_profile

    def run(*args, **kwargs):
        result = run_profile(*args, **kwargs)
        result.errors[key] = "RuntimeError: failure"
        return result

    monkeypatch.setitem(_profiling.PROFILERS, "tracy", RecordingProfiler)
    monkeypatch.setattr(_main, "run_profile", run)
    argv = ["profile", "--profiler", "tracy", "--models", "H1*", "--no-baseline", *PROFILE_ARGS]
    assert models.main(argv) == status
    assert f"{key}: RuntimeError: failure" in capsys.readouterr().err


def test_main_reports_profiling_session_errors(monkeypatch, capsys):
    # e.g. Omniverse Kit not installed: the error is reported without a traceback, and nothing is profiled
    monkeypatch.setitem(sys.modules, "omni.kit_app", None)
    monkeypatch.setattr(_main, "run_profile", None)
    argv = ["profile", "--profiler", "tracy", "--models", "H1*", "--no-baseline", *PROFILE_ARGS]
    assert models.main(argv) == 1
    assert "Unable to start the tracy profiling session: Unable to import Omniverse Kit" in capsys.readouterr().err


def test_main_reports_missing_nvtx(monkeypatch, capsys):
    # the error is reported without a traceback, and nothing is profiled
    monkeypatch.setitem(sys.modules, "nvtx", None)  # (``import nvtx`` raises ImportError)
    monkeypatch.setattr(_main, "run_profile", None)
    argv = ["profile", "--profiler", "nsys", "--modules", "Linear", "--no-baseline", *PROFILE_ARGS]
    assert modules.main(argv) == 1
    assert "Unable to start the nsys profiling session: Unable to import the `nvtx` package" in capsys.readouterr().err


def test_annotate_torch_layers_hooks_do_not_replace_inputs_or_outputs():
    class ReturningProfiler(RecordingProfiler):
        # e.g. NVTX's range_push/range_pop return the range depth
        def push(self, name):
            super().push(name)
            return 1

        def pop(self):
            super().pop()
            return 0

    model = torch.nn.Sequential(torch.nn.Identity())
    input = torch.ones(2, 3)
    with _profiling.annotate_layers(model, ReturningProfiler()):
        assert model(input) is input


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


@pytest.mark.parametrize("parse", [_cli.parse_modules_args, _cli.parse_models_args])
@pytest.mark.parametrize("command", ["benchmark", "profile"])
def test_help_does_not_repeat_defaults(capsys, parse, command):
    specs = MODULE_SPECS if parse is _cli.parse_modules_args else MODEL_SPECS
    with pytest.raises(SystemExit):
        parse([command, "--help"], output_name="name", specs=specs)
    help_text = " ".join(capsys.readouterr().out.split())
    # the defaults stated by the help are not appended again, and the other defaults are appended
    assert re.search(r"\(default: [^)]*\) \(default:", help_text) is None
    assert "(default: None)" not in help_text and "(default: False)" not in help_text
    assert "name patterns, e.g." in help_text and "(default: all)" in help_text
    assert f"batch sizes (default: {list(_cli.BATCH_SIZES)})" in help_text
