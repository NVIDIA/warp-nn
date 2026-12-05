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

"""Profiling of the benchmarked modules and models with Nsight Systems or Tracy (instead of timing them).

The passes of each implementation are run for a number of iterations, each one in a named range (NVTX range or Tracy
zone), so that their device and host activity can be inspected in the profiler:

.. code-block:: text

    <spec> [<batch size>]                           (all the implementations and passes of a spec and batch size)
        <spec> [<batch size>] / <impl> / <pass>     (an iteration, followed by a device synchronization)
            <spec> [<batch size>] / <impl> / <layer> (<class>)     (a submodule call, in eager forward passes)

The range names are fully qualified (rather than relative to their parent range), so that the profilers' summaries,
which aggregate the ranges by name (e.g. ``nsys stats --report nvtx_sum``), give the statistics of each spec, batch
size, implementation and pass (or layer).
"""

from __future__ import annotations

from typing import Any, ClassVar

import abc
import contextlib
import functools
import os
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from types import ModuleType
import torch

import numpy as np

from ._benchmark import PASSES, SLOW_BUILD_TIME, TORCH, Result, describe_error, make_synchronize, warm_up_device
from ._runners import Runner, build_torch_runner, build_warp_runner
from ._specs import ModuleSpec


class Profiler(abc.ABC):
    """Profiler backend: named (nested) ranges, capture ranges and profiling session.

    The profiling session is started and ended by using the profiler as a context manager.
    """

    name: ClassVar[str]
    """Name of the profiler (command line choice)."""

    def __enter__(self) -> Profiler:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        return None

    @abc.abstractmethod
    def push(self, name: str) -> None:
        """Open a (nested) named range.

        :param name: The name of the range.
        """

    @abc.abstractmethod
    def pop(self) -> None:
        """Close the innermost open range."""

    def start_capture(self) -> None:
        """Start capturing the profiled work (by default, the profiler captures continuously)."""

    def stop_capture(self) -> None:
        """Stop capturing the profiled work."""

    @contextlib.contextmanager
    def range(self, name: str) -> Iterator[None]:
        """Run the body of a ``with`` statement in a named range.

        :param name: The name of the range.
        """
        self.push(name)
        try:
            yield
        finally:
            self.pop()

    @contextlib.contextmanager
    def capture(self) -> Iterator[None]:
        """Capture the work of the body of a ``with`` statement."""
        self.start_capture()
        try:
            yield
        finally:
            self.stop_capture()


def _warn(message: str) -> None:
    print(f"Warning: {message}", file=sys.stderr, flush=True)


class NsysProfiler(Profiler):
    """NVIDIA Nsight Systems: NVTX ranges and CUDA profiler API capture ranges.

    The ranges are only recorded when the process runs under ``nsys profile``. The capture ranges
    (``cudaProfilerStart``/``cudaProfilerStop``) surround the profiled work of each spec and batch size, excluding
    building the implementations (e.g. compiling kernels), so that ``nsys profile --capture-range=cudaProfilerApi``
    only collects the profiled work.

    The profiled device can be a CPU: the NVTX ranges only require a PyTorch build with CUDA support, and the capture
    ranges require CUDA (they are skipped, with a warning, when it is not available).
    """

    name = "nsys"
    _capture: bool = True  # whether the capture ranges are emitted (CUDA is available), set when entering

    def __enter__(self) -> NsysProfiler:
        # PyTorch's CPU-only builds do not have the NVTX bindings (``torch.cuda.nvtx`` then falls back to a stub that
        # raises on every call)
        if not hasattr(torch._C, "_nvtx"):
            raise RuntimeError("PyTorch is built without CUDA support, which provides the NVTX bindings")
        self._capture = torch.cuda.is_available()
        # environment variable set by ``nsys profile`` in the profiled process
        if "NSYS_PROFILING_SESSION_ID" not in os.environ:
            trace = "cuda,nvtx,osrt" if self._capture else "nvtx,osrt"
            _warn(
                "not running under Nsight Systems: the NVTX ranges are not recorded "
                f"(run under e.g. `nsys profile --trace={trace}`)"
            )
        if not self._capture:
            _warn(
                "CUDA is not available: there are no CUDA profiler API capture ranges "
                "(do not use `nsys profile --capture-range=cudaProfilerApi`)"
            )
        return self

    def push(self, name: str) -> None:
        torch.cuda.nvtx.range_push(name)

    def pop(self) -> None:
        torch.cuda.nvtx.range_pop()

    def start_capture(self) -> None:
        if self._capture:
            torch.cuda.profiler.start()

    def stop_capture(self) -> None:
        if self._capture:
            torch.cuda.profiler.stop()


# Omniverse Kit settings of the Tracy profiler backend, besides the capture mask (``/app/profilerMask``, set from the
# zones' mask). carb's events and tasking channels are disabled. The GPU settings only annotate Kit's own (RTX
# renderer) GPU work: the CUDA kernels of the profiled passes are not shown
TRACY_KIT_SETTINGS = (
    "--/app/profileFromStart=true",
    "--/app/profilerBackend=tracy",
    "--/plugins/carb.profiler-tracy.plugin/fibersAsThreads=false",
    "--/profiler/channels/carb.events/enabled=false",
    "--/profiler/channels/carb.tasking/enabled=false",
    "--/profiler/enabled=true",
    "--/profiler/gpu=true",
    "--/profiler/gpu/tracyInject/enabled=true",
    "--/profiler/gpu/tracyInject/msBetweenClockCalibration=0",
    "--/rtx/addTileGpuAnnotations=true",
)
_TRACY_PLUGIN = "carb.profiler-tracy.plugin"
_KIT_INSTALL_HINT = (
    "install Omniverse Kit with `pip install omniverse-kit --extra-index-url https://pypi.nvidia.com` "
    "and accept its EULA (e.g. with OMNI_KIT_ACCEPT_EULA=yes)"
)


class TracyProfiler(Profiler):
    """Tracy, through the profiler of Omniverse Kit (``carb.profiler`` zones).

    The profiling session starts an Omniverse Kit application with the Tracy profiler backend: a Tracy client (GUI)
    must be connected to record the zones.

    The zones are host (CPU) zones: the device synchronization at the end of each iteration includes the device
    execution in the iteration zones.

    :param mask: The mask (category) of the zones, also used as the capture mask of the Kit application, so that the
        zones are recorded.
    :param flush_time: The time (s) to wait at the end of the session, before stopping the Tracy profiler, so that the
        connected client completes the capture (e.g. fetching the zone names).
    :param python: Whether to record the Python function calls of the main thread in the capture ranges, instead of the
        zones (carb's Python profiling, enabled by ``CARB_PROFILING_PYTHON=1`` in Kit applications, drops the zones
        begun from Python, so they are not begun). It adds a large host overhead.

    :raises ValueError: If the flush time is negative.
    """

    name = "tracy"

    def __init__(self, mask: int = 1, flush_time: float = 2.0, python: bool = False):
        if flush_time < 0.0:
            raise ValueError(f"The flush time must be non-negative (got {flush_time})")
        self._mask = mask
        self._flush_time = flush_time
        self._python = python
        self._app = None
        self._carb_profiler: ModuleType | None = None
        self._interface = None  # Tracy profiler interface (Python profiling)

    def __enter__(self) -> TracyProfiler:
        if self._app is not None:
            raise RuntimeError("The Tracy profiling session is already started")
        # Kit replaces the standard streams with interceptors that log the output as errors: restore them
        streams = sys.stdout, sys.stderr
        try:
            try:
                from omni.kit_app import KitApp
            except Exception as e:  # e.g. not installed, or EULA not accepted (non-interactive EULA prompt)
                raise RuntimeError(f"Unable to import Omniverse Kit ({describe_error(e)}): {_KIT_INSTALL_HINT}") from e
            app = KitApp()
            app.startup([*TRACY_KIT_SETTINGS, f"--/app/profilerMask={self._mask}"])
            import carb.profiler
        finally:
            sys.stdout, sys.stderr = streams
        if self._python:
            # the Python function calls are recorded through the profiler interface (CARB_PROFILING_PYTHON=1 has no
            # effect once Kit is imported, and the zones lose their names when it is set before), for this (main) thread
            interface = carb.profiler.acquire_profiler_interface(plugin_name=_TRACY_PLUGIN)
            if interface is None:
                raise RuntimeError("Unable to record the Python function calls: the Tracy profiler is not available")
            interface.ensure_thread()
            self._interface = interface
        self._app, self._carb_profiler = app, carb.profiler
        return self

    def __exit__(self, *exc_info: Any) -> None:
        app, carb_profiler, interface = self._app, self._carb_profiler, self._interface
        self._app = self._carb_profiler = self._interface = None
        if app is None:
            return
        if interface is not None:  # (e.g. if the session ends in a capture range)
            interface.set_python_profiling_enabled(False)
        # process the pending events, let the connected client complete the capture, then stop the Tracy profiler
        # (flushing the zones). The application is not shut down: ``KitApp.shutdown`` terminates the process (with a
        # zero exit status, losing the status of the benchmark), and the framework is released when the interpreter
        # exits anyway
        app.update()
        profiler = carb_profiler.acquire_profiler_interface(plugin_name=_TRACY_PLUGIN)
        if profiler is not None:
            time.sleep(self._flush_time)
            profiler.set_capture_mask(0)
            profiler.end(0)
            profiler.shutdown()

    def _check_session(self) -> None:
        if self._carb_profiler is None:
            raise RuntimeError("The Tracy profiling session is not started (use the profiler as a context manager)")

    def push(self, name: str) -> None:
        self._check_session()
        if self._python:  # (the zones would be dropped)
            return
        # carb's ``begin`` names the Tracy zone after the calling Python function (here, ``push``), not after the
        # given name: give the name as the function of the zone's source location instead. (``begin_with_location``
        # does not check that the profiler is active, but the Tracy profiler is, during the session)
        self._carb_profiler.begin_with_location(self._mask, name, name)

    def pop(self) -> None:
        self._check_session()
        if not self._python:
            self._carb_profiler.end(self._mask)

    def start_capture(self) -> None:
        if self._interface is not None:
            self._interface.set_python_profiling_enabled(True)

    def stop_capture(self) -> None:
        if self._interface is not None:
            self._interface.set_python_profiling_enabled(False)


# profiler backends, by name (command line choices)
PROFILERS: dict[str, type[Profiler]] = {NsysProfiler.name: NsysProfiler, TracyProfiler.name: TracyProfiler}


def layer_label(prefix: str, name: str, module: Any) -> str:
    """Name of the range of a submodule (layer) call.

    :param prefix: The prefix of the range name (e.g. the spec, batch size and implementation).
    :param name: The qualified name of the submodule (e.g. ``mlp.0``).
    :param module: The submodule.

    :return: The range name, e.g. ``<prefix>mlp.0 (Linear)``.
    """
    return f"{prefix}{name} ({type(module).__name__})"


def _warp_submodules(module: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    # qualified names of all the (nested) submodules: warp-nn's ``named_modules`` only lists the direct children
    for name, submodule in module.named_modules():
        qualified = f"{prefix}{name}"
        yield qualified, submodule
        yield from _warp_submodules(submodule, f"{qualified}.")


@contextlib.contextmanager
def _annotate_torch_layers(module: torch.nn.Module, profiler: Profiler, prefix: str) -> Iterator[None]:
    handles = []
    try:
        for name, submodule in module.named_modules():
            if not name:  # the module itself
                continue
            label = layer_label(prefix, name, submodule)

            # the hooks return None: PyTorch replaces the inputs (outputs) with a value returned by a pre-hook (hook)
            def open_range(*_, label: str = label) -> None:
                profiler.push(label)

            def close_range(*_) -> None:
                profiler.pop()

            handles.append(submodule.register_forward_pre_hook(open_range))
            # close the range even if the call raises, so that the ranges stay balanced
            handles.append(submodule.register_forward_hook(close_range, always_call=True))
        yield
    finally:
        for handle in handles:
            handle.remove()


_MISSING = object()


@contextlib.contextmanager
def _annotate_warp_layers(module: Any, profiler: Profiler, prefix: str) -> Iterator[None]:
    # warp-nn modules are called through their class's ``__call__`` (which an instance attribute cannot override), so
    # the ``__call__`` of the submodules' classes are temporarily wrapped: only the calls of the annotated instances
    # are in a range, other instances of the same classes are unaffected. Patching the class (rather than swapping the
    # class of the instances) keeps the type of the instances, e.g. for kernel caching
    submodules = list(_warp_submodules(module))
    labels: dict[int, str] = {}
    for name, submodule in submodules:
        labels.setdefault(id(submodule), layer_label(prefix, name, submodule))
    classes = list(dict.fromkeys(type(submodule) for _, submodule in submodules))
    # the calls are resolved before patching any class, so that a subclass wraps its own (inherited) call rather than
    # the wrapped call of its base class (which would open a second range)
    calls = {cls: cls.__call__ for cls in classes}
    originals = {cls: cls.__dict__.get("__call__", _MISSING) for cls in classes}
    # instances in a range: a call through ``super()`` of an annotated instance does not open another range
    active: set[int] = set()

    def annotate(call: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(call)
        def annotated(self, *args, **kwargs):
            key = id(self)
            label = labels.get(key)
            if label is None or key in active:
                return call(self, *args, **kwargs)
            active.add(key)
            try:
                with profiler.range(label):
                    return call(self, *args, **kwargs)
            finally:
                active.discard(key)

        return annotated

    try:
        for cls in classes:
            cls.__call__ = annotate(calls[cls])
        yield
    finally:
        for cls, original in originals.items():
            if original is _MISSING:
                with contextlib.suppress(AttributeError):  # not patched (e.g. a failure while patching)
                    delattr(cls, "__call__")
            else:
                cls.__call__ = original


def annotate_layers(module: Any, profiler: Profiler, *, prefix: str = "") -> contextlib.AbstractContextManager[None]:
    """Annotate the calls of the submodules (layers) of a module with named ranges, in the body of a ``with`` statement.

    The (nested) submodules of PyTorch modules are annotated with forward hooks, and those of warp-nn modules by
    wrapping their classes' ``__call__`` (restored afterwards). Only Python calls are annotated: the replays of CUDA
    graphs and the backward passes (``wp.Tape.backward``, ``torch.autograd.backward``) do not call the submodules.
    Functions and modules without submodules are not annotated.

    The annotations add host overhead (e.g. PyTorch's hooks disable the fast path of module calls), so they are not
    representative of the host overhead of the unannotated calls.

    :param module: The module (PyTorch or warp-nn), or a function.
    :param profiler: The profiler.
    :param prefix: The prefix of the range names (see :py:func:`layer_label`).

    :return: The context manager.
    """
    if isinstance(module, torch.nn.Module):
        return _annotate_torch_layers(module, profiler, prefix)
    if callable(getattr(module, "named_modules", None)):
        return _annotate_warp_layers(module, profiler, prefix)
    return contextlib.nullcontext()


def spec_label(spec: ModuleSpec, batch_size: int) -> str:
    """Name of the range of a spec and batch size (prefix of the names of its nested ranges).

    :param spec: The module specification.
    :param batch_size: The batch size.

    :return: The range name, e.g. ``Linear [4096]``.
    """
    return f"{spec.name} [{batch_size}]"


def run_profile(
    spec: ModuleSpec,
    batch_size: int,
    *,
    implementations: dict[str, ModuleType],
    device: str,
    cuda_graph: bool,
    profiler: Profiler,
    iterations: int,
    seed: int = 0,
    pytorch: bool = True,
    layers: bool = True,
    passes: Sequence[str] = PASSES,
) -> Result:
    """Profile the passes of a module (or model), for a batch size, and of its PyTorch counterpart (optional).

    One instance of each implementation is built (PyTorch first, as when benchmarking), which runs the passes once
    (compiling/loading the kernels, allocating the cached arrays and capturing the CUDA graphs). Then, in a capture
    range and a range of the spec and batch size, each pass of each implementation is run once more (warmup, outside
    the iteration ranges) and for the profiled iterations: each iteration, in its own range, is followed by a device
    synchronization, so that its range spans its whole execution. See the module documentation for the range names.

    :param spec: The module specification.
    :param batch_size: The batch size.
    :param implementations: The ``nn`` namespace of the warp-nn implementations, by implementation name.
    :param device: The device.
    :param cuda_graph: Whether to replay captured CUDA graphs (rather than running eagerly).
    :param profiler: The profiler (whose session is started).
    :param iterations: The number of profiled iterations of each pass of each implementation.
    :param seed: The seed of the random number generators (inputs and parameters).
    :param pytorch: Whether to profile the PyTorch counterpart.
    :param layers: Whether to annotate the submodule (layer) calls of the forward passes (see
        :py:func:`annotate_layers`).
    :param passes: The profiled passes (``forward`` and/or ``backward``), which are profiled in that order. The
        backward pass of a module that is not differentiable is not profiled: if it is the only selected pass,
        nothing is built nor profiled (the result only has a note).

    :return: The result, with the errors (by implementation, when building it, or by implementation and pass) but
        without timings.

    :raises ValueError: If the number of iterations is not positive, or if there is no pass or an unknown pass.
    """
    if iterations < 1:
        raise ValueError(f"The number of profiled iterations must be positive (got {iterations})")
    if not passes or not set(passes) <= set(PASSES):
        raise ValueError(f"The profiled passes must be some of {', '.join(PASSES)} (got {', '.join(passes) or 'none'})")
    result = Result(category=spec.category, module=spec.name, batch_size=batch_size, differentiable=spec.differentiable)
    selected = [pass_ for pass_ in PASSES if pass_ in passes]
    if not spec.differentiable and selected == ["backward"]:
        result.notes.append("not differentiable: there is no backward pass to profile")
        return result
    arrays = spec.sample_inputs(batch_size, np.random.default_rng(seed))
    builders: dict[str, Callable[[], Runner]] = {}
    if pytorch:
        builders[TORCH] = functools.partial(build_torch_runner, spec, arrays, device=device, cuda_graph=cuda_graph)
    for name, nn in implementations.items():
        builders[name] = functools.partial(build_warp_runner, spec, nn, arrays, device=device, cuda_graph=cuda_graph)
    runners: dict[str, Runner] = {}
    start = time.perf_counter()
    for name, build in builders.items():
        # the parameters are initialized from the global NumPy (warp-nn) and PyTorch random number generators
        np.random.seed(seed)
        torch.manual_seed(seed)
        try:
            runners[name] = build()
        except Exception as e:
            result.errors[name] = describe_error(e)
    # the device idles (and its clocks drop) during long builds (e.g. compiling kernels), so ramp them up again
    if time.perf_counter() - start > SLOW_BUILD_TIME:
        warm_up_device(device, SLOW_BUILD_TIME)
    synchronize = make_synchronize(device)
    label = spec_label(spec, batch_size)
    with profiler.capture(), profiler.range(label):
        # the implementations of a pass are profiled one after the other, so that they are next to each other
        for pass_ in selected:
            for name, runner in runners.items():
                fn = getattr(runner, pass_)
                if fn is None:  # not differentiable
                    continue
                annotations = contextlib.nullcontext()
                if layers and pass_ == "forward":
                    annotations = annotate_layers(runner.module, profiler, prefix=f"{label} / {name} / ")
                try:
                    fn()
                    synchronize()
                    with annotations:
                        for _ in range(iterations):
                            with profiler.range(f"{label} / {name} / {pass_}"):
                                fn()
                                synchronize()
                except Exception as e:
                    result.errors[f"{name} ({pass_})"] = describe_error(e)
    return result
