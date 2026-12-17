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
import gc
import pathlib
import weakref
import torch

import numpy as np
import warp as wp

import warp_nn
import warp_nn.nn as nn
from perf import implementations
from perf._impl._cli import BENCHMARK, PROFILE
from perf._impl._specs import Context, Implementation
from perf.implementations import (
    BASELINE,
    CURRENT,
    PLATFORM,
    TORCH,
    Replay,
    WarpTorchSession,
    WarpTorchSpec,
    capture_torch,
    capture_warp,
    describe_device,
    describe_host,
)
from perf.modules import BACKWARD, BATCH_SIZES, FORWARD, BatchSizePlatform, InputSpec, ModuleSpec, flatten, nn_namespace
from perf.specifications.modules import SPECS


DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
requires_cuda = pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
_SPECS = {spec.name: spec for spec in SPECS}
_CURRENT = Implementation(CURRENT, "warp-nn", handle=warp_nn)
_TORCH = Implementation(TORCH, "PyTorch")


def _context(*, cuda_graph: bool = False) -> Context:
    session = WarpTorchSession([_CURRENT, _TORCH], device=DEVICE, cuda_graph=cuda_graph)
    return Context(seed=0, session=session)


def _spec(name: str, batch_size: int = 3) -> ModuleSpec:
    return dataclasses.replace(_SPECS[name], batch_size=batch_size)


def _to_numpy(data) -> np.ndarray:
    return data.numpy() if isinstance(data, wp.array) else data.detach().cpu().numpy()


def _recording(spec: ModuleSpec) -> tuple[ModuleSpec, list]:
    # the spec, whose call records the inputs that it is given (the runners do not expose them)
    calls = []

    def call(module, *inputs):
        calls.append(inputs)
        return spec.call(module, *inputs)

    return dataclasses.replace(spec, call=call), calls


# --- modules: inputs and specifications


def test_flatten():
    assert flatten(1) == [1]
    assert flatten((1, (2, 3), [4])) == [1, 2, 3, 4]


def test_input_spec_sample():
    rng = np.random.default_rng(0)
    array = InputSpec((3, 4), low=0.5, high=2.0).sample(5, rng)
    assert array.shape == (5, 3, 4) and array.dtype == np.float32
    assert array.min() >= 0.5 and array.max() <= 2.0
    array = InputSpec((3,), integer=True).sample(2, rng)
    assert array.shape == (2, 3) and array.dtype == np.int32
    array = InputSpec((3,), boolean=True).sample(2, rng)
    assert array.shape == (2, 3) and array.dtype == np.bool_


def test_nn_namespace():
    assert nn_namespace(warp_nn) is nn


def test_module_spec_passes():
    assert _SPECS["ReLU"].passes == (FORWARD, BACKWARD)
    assert _SPECS["BitwiseAnd"].passes == (FORWARD,)


def test_module_spec_batch_size_and_parameters():
    # a single batch size (by default, 1), reported as the parameters of the spec
    assert all(spec.batch_size == 1 for spec in SPECS)
    assert _SPECS["ReLU"].parameters == {"batch size": 1}
    assert _spec("ReLU", 8).parameters == {"batch size": 8}


def test_specs():
    names = [spec.name for spec in SPECS]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.name)
def test_specs_match_torch(spec):
    # the warp-nn modules and their PyTorch counterparts take the same inputs and produce outputs with the same
    # shapes (and values, for the modules without parameters/randomness), and the passes run
    spec = dataclasses.replace(spec, batch_size=3)
    context = _context()
    torch_runner = spec.build_torch(context)
    warp_runner = spec.build_warp(warp_nn, context)
    assert set(torch_runner) == set(warp_runner) == set(spec.passes)
    torch_outputs = [_to_numpy(output) for output in flatten(torch_runner[FORWARD]())]
    warp_outputs = [_to_numpy(output) for output in flatten(warp_runner[FORWARD]())]
    assert [output.shape for output in warp_outputs] == [output.shape for output in torch_outputs]
    torch_module = spec.torch()
    stateless = not isinstance(torch_module, torch.nn.Module) or not list(torch_module.parameters())
    if stateless and spec.name != "Dropout":
        for warp_output, torch_output in zip(warp_outputs, torch_outputs):
            np.testing.assert_allclose(warp_output, torch_output, rtol=1e-2, atol=1e-3)
    if spec.differentiable:
        torch_runner[BACKWARD]()
        warp_runner[BACKWARD]()


def test_runners_share_the_inputs():
    # both implementations are given the same (seeded) input values, with the batch size of the context
    spec, calls = _recording(_spec("Add", 4))
    context = _context()
    spec.build_torch(context)
    spec.build_warp(warp_nn, context)
    torch_inputs, warp_inputs = calls[0], calls[-1]
    for torch_input, warp_input in zip(torch_inputs, warp_inputs):
        np.testing.assert_array_equal(_to_numpy(torch_input), _to_numpy(warp_input))
    assert tuple(torch_inputs[0].shape) == (4, *spec.inputs[0].shape)


@requires_cuda
@pytest.mark.parametrize("framework", ["torch", "warp"])
@pytest.mark.parametrize("name", ["ReLU", "Add", "LSTM", "Sequential (MLP)"])
def test_cuda_graph_runners(name, framework):
    # replaying the captured graphs runs the passes: the backward pass accumulates the gradients of the inputs
    spec, calls = _recording(_spec(name, 4))
    context = _context(cuda_graph=True)
    runner = spec.build_torch(context) if framework == "torch" else spec.build_warp(warp_nn, context)
    assert all(isinstance(fn, Replay) for fn in runner.values())
    inputs = calls[-1]
    runner[FORWARD]()
    before = [_to_numpy(input.grad).copy() for input in inputs]
    runner[BACKWARD]()
    torch.cuda.synchronize()
    wp.synchronize()
    after = [_to_numpy(input.grad).copy() for input in inputs]
    assert any(not np.array_equal(a, b) for a, b in zip(before, after))


def test_non_differentiable_runners():
    spec = _spec("BitwiseAnd", 2)
    context = _context()
    arrays = spec.sample_inputs(np.random.default_rng(context.seed))
    for runner in (spec.build_torch(context), spec.build_warp(warp_nn, context)):
        assert set(runner) == {FORWARD}
        np.testing.assert_array_equal(_to_numpy(runner[FORWARD]()), np.bitwise_and(*arrays))


@requires_cuda
def test_cuda_graph_runners_keep_captured_objects_alive():
    # the memory referenced by the captured graphs (e.g. the modules' parameters and cached arrays) must not be freed
    # (and reused) while the graphs can be replayed
    spec = _spec("Linear", 4)
    modules = []

    def record(factory):
        def create(*args):
            module = factory(*args)
            modules.append(weakref.ref(module))
            return module

        return create

    spec = dataclasses.replace(spec, warp=record(spec.warp), torch=record(spec.torch))
    context = _context(cuda_graph=True)
    runners = [spec.build_torch(context), spec.build_warp(warp_nn, context)]
    gc.collect()
    assert len(modules) == 2
    assert all(module() is not None for module in modules)
    del runners
    gc.collect()
    assert all(module() is None for module in modules)


# --- CUDA graph capture


@wp.kernel
def _increment(array: wp.array(dtype=wp.float32)):
    i = wp.tid()
    array[i] = array[i] + 1.0


class _Increment:
    """Callable that increments an array (and counts its calls)."""

    def __init__(self, array: wp.array):
        self.array = array
        self.calls = 0

    def __call__(self) -> None:
        self.calls += 1
        wp.launch(_increment, dim=self.array.shape[0], inputs=[self.array], device=self.array.device)


@requires_cuda
def test_capture_warp_replays_and_keeps_the_callable_alive():
    increment = _Increment(wp.zeros(4, dtype=wp.float32, device=DEVICE))
    increment()  # warmup: loads the kernel before the capture
    array, reference = increment.array, weakref.ref(increment)
    replay = capture_warp(increment, DEVICE)
    del increment
    gc.collect()
    assert reference() is not None
    # the capture records the call, and the graph is launched once after the capture
    wp.synchronize_device(DEVICE)
    assert array.numpy().tolist() == [2.0] * 4 and reference().calls == 2
    replay()
    replay()
    wp.synchronize_device(DEVICE)
    assert array.numpy().tolist() == [4.0] * 4 and reference().calls == 2
    del replay
    gc.collect()
    assert reference() is None


@requires_cuda
def test_capture_torch_replays():
    tensor = torch.zeros(4, device=DEVICE)
    made = []

    def make():
        made.append(None)
        return lambda: tensor.add_(1.0)

    replay = capture_torch(make, DEVICE)
    torch.cuda.synchronize()
    # created once, warmed up (3 iterations), captured (not run) and launched once after the capture
    assert len(made) == 1 and tensor.tolist() == [4.0] * 4
    replay()
    torch.cuda.synchronize()
    assert tensor.tolist() == [5.0] * 4


# --- specifications of both frameworks


class _Spec(WarpTorchSpec):
    """Spec that records the implementation it builds and the first values of the global generators."""

    def __init__(self):
        self.calls = []

    def build_warp(self, package, context):
        self.calls.append(("warp", package, np.random.random(), torch.rand(1).item()))
        return {}

    def build_torch(self, context):
        self.calls.append(("torch", None, np.random.random(), torch.rand(1).item()))
        return {}


def test_warp_torch_spec_dispatches_and_seeds():
    spec = _Spec()
    context = _context()
    baseline = Implementation(BASELINE, "develop", handle=implementations, optional=True)
    for implementation in (_TORCH, _CURRENT, baseline):
        # advance the global generators: they are seeded again before building each implementation
        np.random.random(10)
        torch.rand(10)
        spec.build(implementation, context)
    assert [call[:2] for call in spec.calls] == [("torch", None), ("warp", warp_nn), ("warp", implementations)]
    assert len({call[2:] for call in spec.calls}) == 1


# --- session


def test_session_implementations_and_mode():
    session = WarpTorchSession([_CURRENT, _TORCH], device=DEVICE, cuda_graph=True)
    assert list(session.implementations) == [_CURRENT, _TORCH]
    assert (session.device, session.cuda_graph) == (DEVICE, True)


@pytest.mark.parametrize("device", sorted({DEVICE, "cpu"}))
def test_session_synchronize_warm_up_and_release(device):
    session = WarpTorchSession([_CURRENT], device=device)
    session.synchronize()
    session.warm_up(0.01)
    session.warm_up(0.0)
    session.release()


def test_session_memory():
    info = WarpTorchSession([_CURRENT], device=DEVICE).memory()
    assert set(info) == ({"device"} if wp.get_device(DEVICE).is_cuda else set())
    assert all(0 <= free <= total for free, total in info.values())
    assert WarpTorchSession([_CURRENT], device="cpu").memory() == {}


def test_session_allocate_padding():
    # in the memory pool of the implementation's framework
    session = WarpTorchSession([_CURRENT, _TORCH], device=DEVICE)
    padding = session.allocate_padding(_TORCH, 512)
    assert isinstance(padding, torch.Tensor) and padding.numel() == 512 and padding.dtype == torch.uint8
    padding = session.allocate_padding(_CURRENT, 256)
    assert isinstance(padding, wp.array) and padding.size == 256 and padding.dtype == wp.uint8


def test_session_capture_range(monkeypatch):
    session = WarpTorchSession([_CURRENT], device="cpu")
    if wp.is_cuda_available():
        start, stop = session.capture_range()
        assert callable(start) and callable(stop)
    monkeypatch.setattr(wp, "is_cuda_available", lambda: False)
    assert session.capture_range() is None


@pytest.mark.parametrize("pytorch", [True, False])
def test_session_environment(pytorch):
    implementations_ = [_CURRENT, *([_TORCH] if pytorch else [])]
    session = WarpTorchSession(implementations_, device=DEVICE, allow_tf32=False, baseline="HEAD (abc)")
    environment = session.environment()
    assert {"CPU", "Mode", "Device", "warp-nn (current)", "warp-nn (baseline)", "Versions"} <= set(environment)
    assert ("GPU" in environment) == wp.get_device(DEVICE).is_cuda
    assert (environment["Mode"], environment["warp-nn (baseline)"]) == ("eager", "HEAD (abc)")
    assert environment["Device"].startswith(str(wp.get_device(DEVICE)))
    if pytorch:
        assert environment["TF32 (PyTorch)"] == "disabled" and "PyTorch" not in environment
    else:
        assert environment["PyTorch"] == "not benchmarked" and "TF32 (PyTorch)" not in environment
    environment = WarpTorchSession([_CURRENT], device=DEVICE, cuda_graph=True).environment()
    assert (environment["Mode"], environment["warp-nn (baseline)"]) == ("CUDA graph", "not benchmarked")


def test_describe_device():
    device = wp.get_device(DEVICE)
    description = describe_device(device)
    if device.is_cuda:
        assert description.startswith(device.name)
        assert f"sm_{device.arch}" in description
        assert "CUDA driver" in description
    assert describe_device(wp.get_device("cpu")) == describe_host()
    assert "logical cores" in describe_host()


def test_repository_is_the_root_of_the_working_tree():
    # the repository of the benchmarked warp-nn, whose git metadata are reported and whose baseline is exported
    assert implementations.REPOSITORY == pathlib.Path(__file__).resolve().parents[2]
    assert (implementations.REPOSITORY / "pyproject.toml").is_file()
    assert (implementations.REPOSITORY / "warp_nn").is_dir()


# --- platform


def _validate(argv: list[str], command: str = BENCHMARK) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    PLATFORM.add_arguments(parser, command)
    args = parser.parse_args(argv)
    args.command = command
    PLATFORM.validate(parser, args)
    return args


def test_platform_arguments():
    args = _validate([])
    assert (args.baseline_ref, args.no_baseline, args.no_pytorch) == ("develop", False, False)
    assert (args.device, args.cuda_graph, args.disable_tf32) == (DEVICE, False, False)


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--device", "not-a-device"], "invalid --device"),
        (["--cuda-graph", "--device", "cpu"], "requires a CUDA device"),
        (["--no-pytorch", "--no-baseline"], "--no-pytorch requires the baseline"),
    ],
)
def test_platform_validate(capsys, argv, message):
    with pytest.raises(SystemExit):
        _validate(argv)
    assert message in capsys.readouterr().err


def test_platform_profiles_the_current_implementation_alone(capsys):
    # unlike benchmarks, profiling runs the candidate (current) implementation alone: no reference options
    args = _validate([], command=PROFILE)
    assert (args.no_pytorch, args.no_baseline) == (True, True)
    with PLATFORM.configure(), PLATFORM.open(args) as session:
        assert [implementation.name for implementation in session.implementations] == [CURRENT]
    for option in ("--no-pytorch", "--no-baseline", "--baseline-ref"):
        with pytest.raises(SystemExit):
            _validate([option, *(["HEAD"] if option == "--baseline-ref" else [])], command=PROFILE)
        assert f"unrecognized arguments: {option}" in capsys.readouterr().err


@pytest.mark.parametrize("disable", [False, True])
def test_platform_session_sets_and_configure_restores_the_global_settings(disable):
    previous = (wp.config.log_level, torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    args = _validate(["--no-baseline", *(["--disable-tf32"] if disable else [])])
    with PLATFORM.configure():
        assert wp.config.log_level == wp.LOG_WARNING
        with PLATFORM.open(args) as session:
            assert [implementation.name for implementation in session.implementations] == [CURRENT, TORCH]
            assert session.implementations[0].handle is warp_nn
            assert (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) == (not disable,) * 2
    assert (wp.config.log_level, torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) == previous


def test_platform_session_without_pytorch_and_with_baseline():
    # the baseline (here, the committed version of the repository) is an optional reference, labeled by its reference
    args = _validate(["--no-pytorch", "--baseline-ref", "HEAD"])
    with PLATFORM.configure(), PLATFORM.open(args) as session:
        current, baseline = session.implementations
        assert (current.name, baseline.name, baseline.label, baseline.optional) == (CURRENT, BASELINE, "HEAD", True)
        assert baseline.handle.__name__ == "warp_nn_baseline"
        assert session.environment()["warp-nn (baseline)"].startswith("HEAD (")


def test_platform_session_missing_baseline():
    args = _validate(["--baseline-ref", "this-ref-does-not-exist"])
    with pytest.raises(RuntimeError, match="--no-baseline"), PLATFORM.configure(), PLATFORM.open(args):
        pass


# --- batch sizes


def _batch_size_args(argv: list[str], platform: BatchSizePlatform, command: str = BENCHMARK) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    platform.add_arguments(parser, command)
    args = parser.parse_args(argv)
    args.command = command
    platform.validate(parser, args)
    return args


@pytest.mark.parametrize("command", [BENCHMARK, PROFILE])
def test_batch_size_platform_defaults(command):
    assert _batch_size_args([], BatchSizePlatform(), command).batch_sizes == list(BATCH_SIZES)
    assert _batch_size_args([], BatchSizePlatform((2, 8)), command).batch_sizes == [2, 8]
    assert _batch_size_args(["--batch-sizes", "4"], BatchSizePlatform(), command).batch_sizes == [4]
    # the options of the Warp-NN platform
    assert _batch_size_args([], BatchSizePlatform(), command).device == DEVICE


@pytest.mark.parametrize("batch_sizes", [["0"], ["4", "-1"]])
def test_batch_size_platform_validates_the_batch_sizes(capsys, batch_sizes):
    with pytest.raises(SystemExit):
        _batch_size_args(["--batch-sizes", *batch_sizes], BatchSizePlatform())
    assert "--batch-sizes must be positive" in capsys.readouterr().err


@pytest.mark.parametrize("batch_sizes", [(), (4, 0)])
def test_batch_size_platform_rejects_invalid_defaults(batch_sizes):
    with pytest.raises(ValueError, match="batch sizes must be non-empty and positive"):
        BatchSizePlatform(batch_sizes)


def test_batch_size_platform_expands_the_specs():
    # each module for each batch size, module by module
    platform = BatchSizePlatform()
    args = _batch_size_args(["--batch-sizes", "8", "2"], platform)
    specs = platform.expand([_SPECS["ReLU"], _SPECS["Linear"]], args)
    assert [(spec.name, spec.batch_size) for spec in specs] == [("ReLU", 8), ("ReLU", 2), ("Linear", 8), ("Linear", 2)]
    assert all(isinstance(spec, ModuleSpec) for spec in specs)
