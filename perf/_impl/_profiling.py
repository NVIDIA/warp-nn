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

"""Profiling of the candidate implementation of the benchmarked specifications with Nsight Systems or Tracy (instead
of timing it against the references).

The passes of the candidate implementation are run for a number of iterations, each one in a named range (NVTX
range or Tracy zone), so that their device and host activity can be inspected in the profiler:

.. code-block:: text

    <spec> [<parameters>]                         (all the passes of a spec)
        <spec> [<parameters>] / <impl> / <pass>   (an iteration, followed by a device synchronization)

The range names are fully qualified (rather than relative to their parent range), so that the profilers' summaries,
which aggregate the ranges by name (e.g. ``nsys stats --report nvtx_sum``), give the statistics of each spec and pass.
The parameter values of the spec (see :py:attr:`_specs.Spec.parameters`, e.g. ``Linear [4096]``) are omitted if it
has none (e.g. ``<spec> / <impl> / step``).
"""

from __future__ import annotations

from typing import Any, ClassVar

import abc
import contextlib
import os
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from types import ModuleType

from ._benchmark import SLOW_BUILD_TIME, Result, describe_error, make_builders, make_result
from ._specs import Runner, SessionT, Spec, describe_parameters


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


def _no_op(*args: Any) -> None:
    pass


def _session_not_started(*args: Any) -> None:
    raise RuntimeError("The Nsight Systems profiling session is not started (use the profiler as a context manager)")


class NsysProfiler(Profiler):
    """NVIDIA Nsight Systems: NVTX ranges and capture ranges.

    The ranges are only recorded when the process runs under ``nsys profile``. The capture ranges (e.g. the CUDA
    profiler API's ``cudaProfilerStart``/``cudaProfilerStop``, given by the session, see
    :py:meth:`_specs.Session.capture_range`) surround the profiled work of each spec, excluding building the
    implementations (e.g. compiling code), so that ``nsys profile --capture-range=cudaProfilerApi`` only collects the
    profiled work. The NVTX ranges are emitted with the ``nvtx`` package.

    :param capture: The functions that start and stop the capture ranges, or None if there are none (they are then
        skipped, with a warning).

    :raises RuntimeError: When entering, if the ``nvtx`` package is not installed, or when emitting ranges without
        having entered the profiling session.
    """

    name = "nsys"
    # NVTX ranges and capture ranges, set when entering (the profiling session must be started before emitting)
    _push: Callable[[str], None] = staticmethod(_session_not_started)
    _pop: Callable[[], None] = staticmethod(_session_not_started)
    _start: Callable[[], None] = staticmethod(_session_not_started)
    _stop: Callable[[], None] = staticmethod(_session_not_started)

    def __init__(self, capture: tuple[Callable[[], None], Callable[[], None]] | None = None):
        self._capture = capture

    def __enter__(self) -> NsysProfiler:
        try:
            import nvtx
        except ImportError as e:
            raise RuntimeError(
                "Unable to import the `nvtx` package, which emits the NVTX ranges: install it with the `profile-nsys` "
                "extra or `pip install nvtx`"
            ) from e
        self._push, self._pop = nvtx.push_range, nvtx.pop_range
        self._start, self._stop = self._capture or (_no_op, _no_op)
        # environment variable set by ``nsys profile`` in the profiled process
        if "NSYS_PROFILING_SESSION_ID" not in os.environ:
            trace = "cuda,nvtx,osrt" if self._capture is not None else "nvtx,osrt"
            _warn(
                "not running under Nsight Systems: the NVTX ranges are not recorded "
                f"(run under e.g. `nsys profile --trace={trace}`)"
            )
        if self._capture is None:
            _warn(
                "there are no capture ranges (e.g. CUDA is not available): "
                "do not use `nsys profile --capture-range=cudaProfilerApi`"
            )
        return self

    def push(self, name: str) -> None:
        self._push(name)

    def pop(self) -> None:
        self._pop()

    def start_capture(self) -> None:
        self._start()

    def stop_capture(self) -> None:
        self._stop()


# Omniverse Kit settings of the Tracy profiler backend. The profiler does not capture from the start (excluding Kit's
# startup): the capture mask, ignoring ``/app/profilerMask``, is 0 until set from the zones' mask at the start of the
# session. carb's events and tasking channels are disabled. The GPU settings only annotate Kit's own (RTX
# renderer) GPU work: the CUDA kernels of the profiled passes are not shown
TRACY_KIT_SETTINGS = (
    "--/app/profileFromStart=false",
    "--/app/profilerBackend=tracy",
    "--/plugins/carb.profiler-tracy.plugin/fibersAsThreads=false",
    "--/profiler/channels/carb.events/enabled=false",
    "--/profiler/channels/carb.tasking/enabled=false",
    "--/profiler/enabled=true",
    "--/profiler/gpu=true",
    "--/profiler/gpu/tracyInject/enabled=true",
    "--/profiler/gpu/tracyInject/msBetweenClockCalibration=0",
)
_TRACY_PLUGIN = "carb.profiler-tracy.plugin"
_KIT_INSTALL_HINT = (
    "Omniverse Kit requires Python 3.12 on Linux or Windows: install it with the `profile-tracy` extra or "
    "`pip install omniverse-kit`, and accept its EULA (e.g. with OMNI_KIT_ACCEPT_EULA=yes)"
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
        self._interface = None  # Tracy profiler interface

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
            app.startup(list(TRACY_KIT_SETTINGS))
            import carb.profiler
        finally:
            sys.stdout, sys.stderr = streams
        interface = carb.profiler.acquire_profiler_interface(plugin_name=_TRACY_PLUGIN)
        if interface is None:
            raise RuntimeError(f"The Tracy profiler is not available (the `{_TRACY_PLUGIN}` plugin is not loaded)")
        if self._python:
            # the Python function calls are recorded through the profiler interface (CARB_PROFILING_PYTHON=1 has no
            # effect once Kit is imported, and the zones lose their names when it is set before), for this (main) thread
            interface.ensure_thread()
        # start capturing (otherwise the zones are not recorded)
        interface.set_capture_mask(self._mask)
        self._app, self._carb_profiler, self._interface = app, carb.profiler, interface
        return self

    def __exit__(self, *exc_info: Any) -> None:
        app, interface = self._app, self._interface
        self._app = self._carb_profiler = self._interface = None
        if app is None:
            return
        if self._python:  # (e.g. if the session ends in a capture range)
            interface.set_python_profiling_enabled(False)
        # process the pending events, let the connected client complete the capture, then stop the Tracy profiler
        # (flushing the zones). The application is not shut down: ``KitApp.shutdown`` terminates the process (with a
        # zero exit status, losing the status of the benchmark), and the framework is released when the interpreter
        # exits anyway
        app.update()
        time.sleep(self._flush_time)
        interface.set_capture_mask(0)
        interface.end(0)
        interface.shutdown()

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
        if self._python and self._interface is not None:
            self._interface.set_python_profiling_enabled(True)

    def stop_capture(self) -> None:
        if self._python and self._interface is not None:
            self._interface.set_python_profiling_enabled(False)


# profiler backends, by name (command line choices)
PROFILERS: dict[str, type[Profiler]] = {NsysProfiler.name: NsysProfiler, TracyProfiler.name: TracyProfiler}


def spec_label(spec: Spec[Any]) -> str:
    """Name of the range of a spec (prefix of the names of its nested ranges), with its parameter values.

    :param spec: The specification.

    :return: The range name, e.g. ``Linear [4096]``, or ``Linear`` without parameters.
    """
    values = describe_parameters(spec.parameters, names=False)
    return f"{spec.name} [{values}]" if values else spec.name


def run_profile(
    spec: Spec[SessionT],
    *,
    session: SessionT,
    profiler: Profiler,
    iterations: int,
    seed: int = 0,
    passes: Sequence[str] | None = None,
) -> Result:
    """Profile the passes of a specification for the candidate implementation of a session (alone: the
    references, which are only needed to compare timings, are neither built nor profiled).

    One instance of the candidate is built, which runs the passes at least once (e.g. compiling code, allocating cached
    memory or capturing graphs). Then, in a capture range and a range of the spec, each pass is run once more
    (warmup, outside the iteration ranges) and for the profiled iterations: each iteration, in its own range, is
    followed by a synchronization of the session, so that its range spans its whole execution. See the module
    documentation for the range names.

    :param spec: The specification.
    :param session: The session (implementations and device operations), whose first implementation is profiled.
    :param profiler: The profiler (whose session is started).
    :param iterations: The number of profiled iterations of each pass.
    :param seed: The seed of the random number generators (e.g. inputs and parameters).
    :param passes: The profiled passes, in order, or None for all the passes of the specification. The passes that
        the specification does not have are not profiled: if it has none of them, nothing is built nor profiled (the
        result only has a note).

    :return: The result, with the errors (by implementation, when building it, or by implementation and pass) but
        without timings.

    :raises ValueError: If the number of iterations is not positive, if there is no pass, or if the implementation
        names are invalid (see :py:func:`_benchmark.make_builders`).
    """
    if iterations < 1:
        raise ValueError(f"The number of profiled iterations must be positive (got {iterations})")
    if passes is not None and not passes:
        raise ValueError("There must be at least one profiled pass")
    result = make_result(spec)
    selected = list(spec.passes) if passes is None else list(dict.fromkeys(p for p in passes if p in spec.passes))
    if not selected:
        result.notes.append(f"no pass to profile (the passes of the spec are: {', '.join(spec.passes)})")
        return result
    candidate = session.implementations[0].name
    runners: dict[str, Runner] = {}
    builders = make_builders(spec, session=session, seed=seed)  # (invalid implementation names are not build errors)
    start = time.perf_counter()
    try:
        runners[candidate] = builders[candidate]()
    except Exception as e:
        result.errors[candidate] = describe_error(e)
    # the device idles (and its clocks drop) during long builds (e.g. compiling code), so ramp them up again
    if time.perf_counter() - start > SLOW_BUILD_TIME:
        session.warm_up(SLOW_BUILD_TIME)
    label = spec_label(spec)
    with profiler.capture(), profiler.range(label):
        for pass_ in selected:
            for name, runner in runners.items():
                fn = runner[pass_]
                try:
                    fn()
                    session.synchronize()
                    for _ in range(iterations):
                        with profiler.range(f"{label} / {name} / {pass_}"):
                            fn()
                            session.synchronize()
                except Exception as e:
                    result.errors[f"{name} ({pass_})"] = describe_error(e)
    return result
