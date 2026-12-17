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

"""Implementations compared by the Warp-NN benchmarks, and their platform (Warp and PyTorch on a device).

The candidate is the current Warp-NN implementation (the working tree), compared against PyTorch (``--no-pytorch``
excludes it) and against a baseline Warp-NN implementation exported from a git reference (``--baseline-ref``,
``--no-baseline``), see :py:mod:`perf.implementations.baseline`. The specifications of the Warp-NN benchmarks derive
from :py:class:`WarpTorchSpec`, which builds an instance of either framework. The platform also provides the device
operations of the engine (synchronization, memory, padding, warmup and the CUDA profiler API's capture ranges), the
execution options (``--device``, ``--cuda-graph`` and ``--disable-tf32``) and the description of the environment.
"""

from __future__ import annotations

from typing import Any, Callable

import abc
import argparse
import contextlib
import functools
import gc
import os
import pathlib
import platform as platform_
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Sequence
from types import ModuleType
import torch

import numpy as np
import warp as wp

import warp_nn

from .._impl._cli import BENCHMARK
from .._impl._specs import Context, Implementation, Platform, Runner, Session
from .baseline import import_baseline, unload_baseline


TORCH = "torch"  # name of the PyTorch implementation (reference)
CURRENT = "current"  # name of the benchmarked (current) Warp-NN implementation (candidate)
BASELINE = "baseline"  # name of the baseline Warp-NN implementation (reference)
REPOSITORY = pathlib.Path(__file__).resolve().parents[2]  # (perf/implementations/platform.py)
_TORCH_WARMUP_ITERATIONS = 3  # warmup iterations, on the capture stream, before capturing a PyTorch CUDA graph


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# --- CUDA graphs


class Replay:
    """Replay of a captured CUDA graph.

    It keeps the captured callable alive, and with it all the objects (e.g. modules, parameters, input/output arrays,
    tapes) whose memory is referenced by the graph, which would otherwise be freed (and reused) after the capture.
    """

    def __init__(self, replay: Callable[[], Any], captured: Callable[[], Any]):
        """
        :param replay: The function that launches the graph.
        :param captured: The captured callable.
        """
        self._replay = replay
        self._captured = captured

    def __call__(self) -> None:
        self._replay()


def capture_torch(make: Callable[[], Callable[[], Any]], device: str) -> Replay:
    """Capture a PyTorch callable in a CUDA graph.

    The callable is created (e.g. by running a forward pass, for a backward pass) and warmed up on the capture stream,
    since e.g. the backward operations run on the stream of their corresponding forward operations.

    :param make: The function that creates the callable to capture.
    :param device: The CUDA device.

    :return: The replay of the graph (launched once).
    """
    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        fn = make()
        for _ in range(_TORCH_WARMUP_ITERATIONS):
            fn()
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fn()
    graph.replay()
    return Replay(graph.replay, fn)


def capture_warp(fn: Callable[[], Any], device: str) -> Replay:
    """Capture a Warp callable in a CUDA graph.

    :param fn: The callable to capture, already warmed up: the capture does not load the registered Warp modules
        (e.g. of other benchmarks).
    :param device: The CUDA device.

    :return: The replay of the graph (launched once).
    """
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        fn()
    graph = capture.graph
    # launch the graph right after capturing it, since the capture only records the work
    wp.capture_launch(graph)
    return Replay(functools.partial(wp.capture_launch, graph), fn)


# --- specifications


class WarpTorchSpec(abc.ABC):
    """Base of the specifications implemented by Warp-NN and by PyTorch (see :py:class:`_specs.Spec`).

    Before building an instance, the global NumPy and PyTorch random number generators (from which e.g. the parameters
    are initialized) are seeded, so that all the implementations are initialized alike.
    """

    def build(self, implementation: Implementation, context: Context[WarpTorchSession]) -> Runner:
        """Build an instance of an implementation: PyTorch's, or a Warp-NN package's (the implementation's handle).

        :param implementation: The implementation.
        :param context: The parameters of the instance (whose session is a :py:class:`WarpTorchSession`).

        :return: The runner of the instance.
        """
        np.random.seed(context.seed)
        torch.manual_seed(context.seed)
        if implementation.name == TORCH:
            return self.build_torch(context)
        return self.build_warp(implementation.handle, context)

    @abc.abstractmethod
    def build_warp(self, package: ModuleType, context: Context[WarpTorchSession]) -> Runner:
        """Build an instance of a Warp-NN implementation.

        :param package: The Warp-NN package of the implementation (``warp_nn``, or the baseline's root package).
        :param context: The parameters of the instance.

        :return: The runner of the instance.
        """

    @abc.abstractmethod
    def build_torch(self, context: Context[WarpTorchSession]) -> Runner:
        """Build an instance of the PyTorch implementation.

        :param context: The parameters of the instance.

        :return: The runner of the instance.
        """


# --- environment


def _git_output(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPOSITORY, check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return ""


def describe_host() -> str:
    """Describe the host CPU (model and number of logical cores).

    :return: The description.
    """
    model = ""
    with contextlib.suppress(OSError):
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    return f"{model or platform_.processor() or platform_.machine()}, {os.cpu_count()} logical cores"


def describe_device(device: wp.Device) -> str:
    """Describe the specifications of a device (e.g. for a GPU: model, architecture, memory, driver).

    :param device: The device.

    :return: The description.
    """
    if not device.is_cuda:
        return describe_host()
    driver = ".".join(str(value) for value in wp.get_cuda_driver_version())
    toolkit = ".".join(str(value) for value in wp.get_cuda_toolkit_version())
    return (
        f"{device.name} (sm_{device.arch}, {device.sm_count} SMs, {device.total_memory / 1024**3:.0f} GiB), "
        f"CUDA driver {driver}, CUDA toolkit {toolkit} (Warp) / {torch.version.cuda or 'n/a'} (PyTorch)"
    )


# --- session and platform


class WarpTorchSession(Session):
    """Session of the Warp-NN benchmarks: the implementations and the operations of a Warp/PyTorch device."""

    def __init__(
        self,
        implementations: Sequence[Implementation],
        *,
        device: str,
        cuda_graph: bool = False,
        allow_tf32: bool = True,
        baseline: str | None = None,
    ):
        """
        :param implementations: The implementations (the candidate first, then the references).
        :param device: The device.
        :param cuda_graph: Whether the passes replay captured CUDA graphs (rather than running eagerly).
        :param allow_tf32: Whether PyTorch is allowed to use TF32 math (reported only).
        :param baseline: The description of the baseline implementation (e.g. git reference and commit), or None if it
            is not benchmarked (reported only).
        """
        self._implementations = tuple(implementations)
        self.device = device
        self.cuda_graph = cuda_graph
        self._allow_tf32 = allow_tf32
        self._baseline = baseline
        self._cuda = wp.get_device(device).is_cuda

    @property
    def implementations(self) -> Sequence[Implementation]:
        return self._implementations

    def synchronize(self) -> None:
        """Wait for the completion of the work queued on the device by any framework.

        On CUDA devices, ``torch.cuda.synchronize`` synchronizes the whole device (``cudaDeviceSynchronize``), not only
        the current PyTorch stream: it waits for all the streams of the (primary) CUDA context, which Warp and PyTorch
        share, including the Warp streams. It is then equivalent to ``wp.synchronize_device``.
        """
        if self._cuda:
            torch.cuda.synchronize(self.device)

    def warm_up(self, duration: float) -> None:
        if not self._cuda or duration <= 0.0:
            return
        a = torch.rand((2048, 2048), device=self.device)
        deadline = time.perf_counter() + duration
        while time.perf_counter() < deadline:
            for _ in range(10):
                a = torch.mm(a, a).clamp_(-1.0, 1.0)
            torch.cuda.synchronize(self.device)

    def memory(self) -> dict[str, tuple[int, int]]:
        """Free and total memory of a CUDA device, as reported by the CUDA driver: it accounts for all the processes
        and frameworks (e.g. the memory pools of Warp and PyTorch). On devices that share the host memory (e.g. NVIDIA
        GB10), it is the free memory of the whole system."""
        if not self._cuda:
            return {}
        torch.cuda.synchronize(self.device)
        return {"device": torch.cuda.mem_get_info(self.device)}

    def allocate_padding(self, implementation: Implementation, size: int) -> object:
        if implementation.name == TORCH:
            return torch.empty(size, dtype=torch.uint8, device=self.device)
        return wp.empty(size, dtype=wp.uint8, device=self.device)

    def release(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def capture_range(self) -> tuple[Callable[[], None], Callable[[], None]] | None:
        """The CUDA profiler API (``cudaProfilerStart``/``cudaProfilerStop``, through Warp, in the context of the
        current CUDA device), or None if CUDA is not available."""
        if not wp.is_cuda_available():
            return None
        device = wp.get_cuda_device()  # (the capture ranges are started and stopped in the same CUDA context)
        return functools.partial(wp.cuda_profiler_start, device), functools.partial(wp.cuda_profiler_stop, device)

    def environment(self) -> dict[str, str]:
        device = wp.get_device(self.device)
        current = _git_output("rev-parse", "HEAD").strip() or "unknown"
        if _git_output("status", "--porcelain", "--", "warp_nn").strip():
            current += " (with uncommitted changes)"
        names = {implementation.name for implementation in self._implementations}
        lines = {"GPU": describe_device(device)} if device.is_cuda else {}
        lines.update(
            {
                "CPU": describe_host(),
                "Mode": "CUDA graph" if self.cuda_graph else "eager",
                "Device": f"{device} ({device.name})",
                "warp-nn (current)": current,
                "warp-nn (baseline)": self._baseline or "not benchmarked",
                "Versions": (
                    f"warp-nn {warp_nn.__version__}, Warp {wp.__version__}, PyTorch {torch.__version__}, "
                    f"Python {platform_.python_version()}"
                ),
            }
        )
        if TORCH in names:
            lines["TF32 (PyTorch)"] = "allowed" if self._allow_tf32 else "disabled"
        else:
            lines["PyTorch"] = "not benchmarked"
        return lines


class WarpTorchPlatform(Platform[WarpTorchSession]):
    """Platform of the Warp-NN benchmarks: Warp-NN (current and baseline) and PyTorch on a Warp/PyTorch device."""

    @contextlib.contextmanager
    def configure(self) -> Iterator[None]:
        """Silence Warp's initialization and module loading messages, which would be mixed with the reports on stdout,
        and restore the global settings modified while running (Warp's log level, PyTorch's TF32 flags)."""
        previous = (wp.config.log_level, torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        wp.config.log_level = wp.LOG_WARNING
        try:
            yield
        finally:
            wp.config.log_level, torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous

    def add_arguments(self, parser: argparse.ArgumentParser, command: str) -> None:
        """The references (PyTorch and the baseline) and PyTorch's TF32 math are only options of the ``benchmark``
        command: profiling runs the current implementation alone."""
        if command == BENCHMARK:
            group = parser.add_argument_group("implementations")
            group.add_argument("--baseline-ref", default="develop", help="git reference of the baseline implementation")
            group.add_argument("--no-baseline", action="store_true", help="exclude the baseline implementation")
            group.add_argument("--no-pytorch", action="store_true", help="exclude the PyTorch counterparts")
        else:
            parser.set_defaults(no_baseline=True, no_pytorch=True, baseline_ref=None, disable_tf32=False)
        group = parser.add_argument_group("device")
        group.add_argument("--device", default="cuda:0" if wp.is_cuda_available() else "cpu", help="device")
        group.add_argument("--cuda-graph", action="store_true", help="replay captured CUDA graphs (no host overhead)")
        if command == BENCHMARK:
            group.add_argument(
                "--disable-tf32",
                action="store_true",
                help="disable TF32 math in PyTorch (cuBLAS and cuDNN matmuls/convolutions)",
            )

    def validate(self, parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
        try:
            device = wp.get_device(args.device)
        except Exception as e:
            parser.error(f"invalid --device '{args.device}': {e}")
        if args.cuda_graph and not device.is_cuda:
            parser.error("--cuda-graph requires a CUDA device")
        # benchmarks compare the current implementation against a reference (profiling runs it alone)
        if args.command == BENCHMARK and args.no_pytorch and args.no_baseline:
            parser.error("--no-pytorch requires the baseline (there would be nothing to compare against)")

    @contextlib.contextmanager
    def open(self, args: argparse.Namespace) -> Iterator[WarpTorchSession]:
        """Open a session: set PyTorch's TF32 flags and import the baseline (if benchmarked), unloaded afterwards. The
        session of the ``profile`` command only has the current implementation (see :py:meth:`add_arguments`).

        :param args: The parsed arguments.

        :raises RuntimeError: If the baseline cannot be imported.
        """
        if REPOSITORY not in pathlib.Path(warp_nn.__file__).resolve().parents:
            _log(f"Warning: the benchmarked warp-nn ({warp_nn.__file__}) is not the one of this repository")
        # allow TF32 math in PyTorch's matrix multiplications and convolutions (PyTorch itself only allows it in cuDNN
        # convolutions by default), or use full single precision math like warp-nn (--disable-tf32)
        torch.backends.cuda.matmul.allow_tf32 = not args.disable_tf32
        torch.backends.cudnn.allow_tf32 = not args.disable_tf32
        implementations = [Implementation(CURRENT, "warp-nn", handle=warp_nn)]
        if not args.no_pytorch:
            implementations.append(Implementation(TORCH, "PyTorch"))
        with contextlib.ExitStack() as stack:
            baseline = None
            if not args.no_baseline:
                # the exported package must exist while benchmarking (the kernels' source is read on instantiation)
                directory = pathlib.Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="warp_nn_baseline_")))
                try:
                    package, commit = import_baseline(args.baseline_ref, repository=REPOSITORY, destination=directory)
                except Exception as e:
                    raise RuntimeError(
                        f"unable to import the baseline '{args.baseline_ref}' (use --no-baseline to skip it): {e}"
                    ) from e
                # undo the import (module caches and search path) before removing the directory
                stack.callback(unload_baseline, destination=directory)
                _log(f"Baseline: {args.baseline_ref} ({commit})")
                baseline = f"{args.baseline_ref} ({commit})"
                # its errors (e.g. a module that it does not have yet) are expected
                implementations.append(Implementation(BASELINE, args.baseline_ref, handle=package, optional=True))
            yield WarpTorchSession(
                implementations,
                device=args.device,
                cuda_graph=args.cuda_graph,
                allow_tf32=not args.disable_tf32,
                baseline=baseline,
            )


# platform of the Warp-NN benchmarks (``perf.modules``, ``perf.models`` and ``perf.optimizers``)
PLATFORM = WarpTorchPlatform()
