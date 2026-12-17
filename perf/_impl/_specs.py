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

"""Generic description of a benchmark: what it compares (implementations), what it runs (specifications, built into
runners), where it runs (platform and session) and how it is presented (passes and display names).

The engine does not depend on what is benchmarked nor on the frameworks of the implementations: it compares a
candidate implementation against one or more reference implementations. For each specification (:py:class:`Spec`)
and implementation (:py:class:`Implementation`), the specification builds a runner (:py:data:`Runner`), whose passes
(callables) are timed or profiled. The platform (:py:class:`Platform`) adds the command line options of the
implementations and opens a session (:py:class:`Session`), which provides the implementations and the device
operations (e.g. synchronization) that the engine needs. An entry point declares all of it in a
:py:class:`Benchmark`.
"""

from __future__ import annotations

from typing import Any, Generic, Protocol, TypeVar

import abc
import argparse
import contextlib
import dataclasses
import gc
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence


# passes of an instance of an implementation, by pass name: each callable runs one iteration of the pass, and keeps
# alive the objects that it uses
Runner = Mapping[str, Callable[[], object]]

# error key of an unexpected failure of a whole specification. The other errors are keyed by implementation name, by
# pass name, or by implementation name followed by a parenthesized qualifier (e.g. ``baseline (forward)``): the names
# of the implementations and the passes must then be distinct, printable (e.g. without newlines, which would break the
# report rows), without parentheses or surrounding whitespace, and other than this key
SPEC_ERROR = "benchmark"

# type of the session that a specification needs (e.g. with a device), and that a platform opens
SessionT = TypeVar("SessionT", bound="Session")
SessionT_co = TypeVar("SessionT_co", bound="Session", covariant=True)
SessionT_contra = TypeVar("SessionT_contra", bound="Session", contravariant=True)


def _check_key(name: str, kind: str) -> None:
    # names of implementations and passes key the errors (see SPEC_ERROR)
    if not name or not name.isprintable() or name != name.strip() or "(" in name or ")" in name or name == SPEC_ERROR:
        raise ValueError(
            f"The {kind} name {name!r} must be non-blank, printable, without parentheses or surrounding whitespace, "
            f"and other than {SPEC_ERROR!r}"
        )


@dataclasses.dataclass(frozen=True)
class Implementation:
    """An implementation of the benchmarked specifications (e.g. a library, or a version of it).

    :raises ValueError: If the name is blank, is not printable, has parentheses or surrounding whitespace, or is
        :py:data:`SPEC_ERROR`.
    """

    name: str
    """Name of the implementation, which keys its timings, comparisons and errors (e.g. ``current``): non-blank,
    printable, without parentheses or surrounding whitespace, and other than :py:data:`SPEC_ERROR`."""

    label: str
    """Display name of the implementation in the reports."""

    handle: Any = dataclasses.field(default=None, compare=False)
    """Object that the specifications build the implementation from (e.g. its package), opaque to the engine."""

    optional: bool = False
    """Whether the errors of this implementation (e.g. a workload that an older version does not have yet) do not fail
    the run, as long as a non-optional reference is benchmarked."""

    def __post_init__(self) -> None:
        _check_key(self.name, "implementation")


def check_implementations(implementations: Iterable[Implementation], passes: Iterable[str]) -> None:
    """Check that the names of the implementations of a run are unique and distinct from the pass names, since both key
    the errors of the results (see :py:data:`SPEC_ERROR`).

    :param implementations: The implementations.
    :param passes: The pass names.

    :raises ValueError: If two implementations have the same name, or an implementation is named after a pass.
    """
    counts = Counter(implementation.name for implementation in implementations)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"The implementation names must be unique (repeated: {', '.join(duplicates)})")
    clashes = sorted(counts.keys() & set(passes))
    if clashes:
        raise ValueError(f"The implementation names must differ from the pass names (both: {', '.join(clashes)})")


def describe_parameters(parameters: Mapping[str, object], *, names: bool = True) -> str:
    """Describe the parameters of a workload (see :py:attr:`Spec.parameters`), e.g. ``batch size 4096``.

    :param parameters: The parameters, by display name.
    :param names: Whether to include the display names (otherwise, only the values: e.g. ``4096``).

    :return: The description (empty if there are no parameters).
    """
    return ", ".join(f"{name} {value}" if names else str(value) for name, value in parameters.items())


@dataclasses.dataclass(frozen=True)
class Context(Generic[SessionT_co]):
    """Parameters of the instance of an implementation that a specification builds.

    It is generic in the type of the session, so that a specification states the session it needs (e.g.
    ``Context[WarpTorchSession]``, with a device), which type checkers then match against the platform's.
    """

    seed: int
    """Seed of the random number generators (e.g. of the inputs), the same for all the implementations."""

    session: SessionT_co
    """The session (e.g. with the device and the execution mode of the platform)."""


class Spec(Protocol[SessionT_contra]):
    """Specification of a benchmarked workload, built for each implementation.

    It is generic in the type of the session that it needs (see :py:class:`Context`): a ``Spec[Session]`` runs in any
    session, while e.g. a ``Spec[WarpTorchSession]`` needs a platform that opens such sessions (see
    :py:class:`Benchmark`).
    """

    @property
    def name(self) -> str:
        """Name of the workload, used to select it and in the reports."""

    @property
    def passes(self) -> tuple[str, ...]:
        """Passes of the workload (some of the benchmark's passes), which its runners have."""

    @property
    def parameters(self) -> Mapping[str, object]:
        """Parameters that distinguish the workload from the other workloads of the same name (e.g. the batch size of
        its inputs), by display name, in the reports and the range names. Empty if there are none.

        The engine only displays them: the specification builds its own inputs, whatever they are.
        """

    def build(self, implementation: Implementation, context: Context[SessionT_contra]) -> Runner:
        """Build an instance of an implementation.

        The passes must be run at least once before returning (e.g. compiling code or allocating cached memory),
        so that it is neither timed nor profiled.

        :param implementation: The implementation.
        :param context: The parameters of the instance.

        :return: The runner of the instance.
        """


class Session(abc.ABC):
    """Implementations and device operations of a run, opened by a platform (see :py:meth:`Platform.open`).

    The default operations suit a host-only (synchronous) workload without memory limits.
    """

    @property
    @abc.abstractmethod
    def implementations(self) -> Sequence[Implementation]:
        """The benchmarked implementations: the candidate first, then the references it is compared against."""

    def synchronize(self) -> None:
        """Wait for the completion of all the work queued (e.g. on a device) by any implementation."""

    def warm_up(self, duration: float) -> None:
        """Keep the device busy for a while, so that its clocks ramp up before running.

        :param duration: The warmup duration (in seconds).
        """

    def memory(self) -> dict[str, tuple[int, int]]:
        """Free and total memory (in bytes) of the resources whose exhaustion would stop the run, by resource (e.g.
        ``device``). The engine adds the memory of the container (control group) of the process, if it is limited.

        :return: The free and total memory, by resource.
        """
        return {}

    def allocate_padding(self, implementation: Implementation, size: int) -> object:
        """Allocate a padding block in the memory pool of an implementation, before building an instance of it.

        Randomly sized padding blocks randomize the memory placement of the instances (see ``--robust``).

        :param implementation: The implementation.
        :param size: The size of the block (in bytes).

        :return: The block, which is kept alive while the instance is used.
        """
        return None

    def release(self) -> None:
        """Release the memory of the instances that are no longer referenced (after each specification)."""
        gc.collect()

    def capture_range(self) -> tuple[Callable[[], None], Callable[[], None]] | None:
        """Functions that start and stop the profilers' capture range (e.g. the CUDA profiler API), if any.

        :return: The start and stop functions, or None.
        """
        return None

    def environment(self) -> dict[str, str]:
        """Description of the environment (e.g. hardware, versions, execution mode), by display name, in the reports.

        :return: The description.
        """
        return {}


class Platform(abc.ABC, Generic[SessionT]):
    """Platform of the implementations: their command line options, global settings and sessions.

    It is generic in the type of the sessions that it opens, which the specifications of its benchmarks need (see
    :py:class:`Spec`).
    """

    def configure(self) -> contextlib.AbstractContextManager[None]:
        """Configure the global settings of a whole run (including parsing the command line), restored afterwards.

        :return: The context manager.
        """
        return contextlib.nullcontext()

    def add_arguments(self, parser: argparse.ArgumentParser, command: str) -> None:
        """Add the options of the platform to a command's parser (e.g. the selection of the reference
        implementations, for the ``benchmark`` command only, since profiling runs the candidate alone).

        :param parser: The parser of the command.
        :param command: The command (``benchmark`` or ``profile``).
        """

    def validate(self, parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
        """Validate the options of the platform, calling ``parser.error`` if they are invalid.

        :param parser: The parser of the command.
        :param args: The parsed arguments (whose ``command`` is ``benchmark`` or ``profile``).
        """

    def expand(self, specs: Sequence[Spec[SessionT]], args: argparse.Namespace) -> list[Spec[SessionT]]:
        """Expand the selected specifications into the run ones, e.g. one specification per batch size given by an
        option of the platform (see :py:attr:`Spec.parameters`).

        :param specs: The selected specifications, in order.
        :param args: The parsed arguments.

        :return: The specifications to run, in order (by default, the selected ones).
        """
        return list(specs)

    @abc.abstractmethod
    def open(self, args: argparse.Namespace) -> contextlib.AbstractContextManager[SessionT]:
        """Open a session (e.g. loading the implementations), closed after running. Profiling only runs the candidate:
        a platform can skip loading the references for the ``profile`` command (``args.command``).

        :param args: The parsed arguments.

        :return: The context manager of the session.
        """


@dataclasses.dataclass(frozen=True)
class Benchmark(Generic[SessionT]):
    """Declaration of a benchmark entry point (``perf.<name>``).

    It is generic in the type of the session, so that type checkers verify that the platform opens the sessions that
    the specifications need.

    :raises ValueError: If the passes are invalid (see :py:data:`SPEC_ERROR` for their names), or if a specification
        has passes that the benchmark does not have.
    """

    name: str
    """Name of the entry point module (``perf.<name>``), also the base name of the report files."""

    specs: Sequence[Spec[SessionT]]
    """Benchmarked specifications, in the order of the reports."""

    platform: Platform[SessionT]
    """Platform of the implementations."""

    description: str
    """Description of what is benchmarked, completing "Benchmark or profile " in the command line help."""

    passes: tuple[str, ...]
    """Names of the passes, in their order of timing, profiling and reporting."""

    item: str
    """Display name of a benchmarked item (e.g. ``module``), in the reports and the command line help."""

    example: str = "*"
    """Example of a name pattern, in the command line help."""

    list_names: bool = False
    """Whether the command line help lists the names of the specifications."""

    fail_on_errors: bool = False
    """Whether errors result in a nonzero exit status, after writing the reports (if any). The errors of the optional
    implementations (see :py:attr:`Implementation.optional`) do not fail, unless no other reference is benchmarked."""

    def __post_init__(self) -> None:
        if not self.passes or len(set(self.passes)) != len(self.passes):
            raise ValueError(f"The passes of the {self.name} benchmark must be non-empty and unique")
        for pass_ in self.passes:
            _check_key(pass_, "pass")
        for spec in self.specs:
            if not spec.passes or not set(spec.passes) <= set(self.passes):
                raise ValueError(
                    f"The passes of '{spec.name}' ({', '.join(spec.passes) or 'none'}) must be some of "
                    f"{', '.join(self.passes)}"
                )
