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

"""Benchmark of a specification: a candidate implementation against one or more reference implementations (see
:py:class:`_specs.Session`)."""

from __future__ import annotations

from typing import Any, Callable

import dataclasses
import functools
import math
import pathlib
import time
import zlib
from collections.abc import Sequence

import numpy as np

from ._specs import Context, Implementation, Runner, Session, SessionT, Spec, check_implementations, describe_parameters
from ._timing import Comparison, Measurement, Summary, TimingConfig, compare, measure, summarize


SLOW_BUILD_TIME = 1.0  # build time (in seconds) above which the device is warmed up again (for as long)
_MAX_PADDING = 1 << 22  # maximum size (in bytes) of the random padding allocated before building an instance
_PADDING_ALIGNMENT = 256  # alignment (in bytes) of the random padding sizes
# free memory kept when building more instance sets: a fraction of an instance set's footprint, and the largest of a
# minimum and a fraction of the total memory (e.g. for the other processes of devices that share host memory)
_MEMORY_FOOTPRINT_MARGIN = 0.1
_MIN_FREE_MEMORY = 1 << 30
_MIN_FREE_MEMORY_FRACTION = 0.05


@dataclasses.dataclass(frozen=True)
class StatisticsConfig:
    """Configuration of the comparisons between implementations."""

    confidence: float = 0.95
    """Confidence level of the confidence interval of the speedups."""

    min_effect: float = 0.02
    """Minimum relative difference for a speedup to be significant."""


@dataclasses.dataclass
class Result:
    """Result of the benchmark (or profiling) of a specification."""

    name: str
    """Name of the specification."""

    passes: tuple[str, ...]
    """Passes of the specification (the other passes of the benchmark are not applicable)."""

    parameters: dict[str, Any] = dataclasses.field(default_factory=dict)
    """Parameters of the specification, by display name (see :py:attr:`_specs.Spec.parameters`)."""

    timings: dict[str, dict[str, Summary]] = dataclasses.field(default_factory=dict)
    """Summary statistics of the timing samples, by pass and implementation."""

    comparisons: dict[str, dict[str, Comparison]] = dataclasses.field(default_factory=dict)
    """Comparison of the candidate implementation against each reference implementation, by pass and reference."""

    errors: dict[str, str] = dataclasses.field(default_factory=dict)
    """Errors, by implementation (when building it), by pass (when timing it), by implementation and parenthesized
    qualifier (e.g. ``baseline (other instance)``), or by :py:data:`_specs.SPEC_ERROR` (unexpected failure)."""

    notes: list[str] = dataclasses.field(default_factory=list)
    """Notes on how the benchmark was run (e.g. fewer instance sets than requested, for lack of memory)."""


def describe_error(error: BaseException, max_length: int = 300) -> str:
    """Describe an exception in a single, length-limited line.

    :param error: The exception.
    :param max_length: The maximum length of the description.

    :return: The description.
    """
    lines = str(error).strip().splitlines()
    description = f"{type(error).__name__}: {lines[0] if lines else ''}".strip().rstrip(":")
    return description if len(description) <= max_length else description[: max_length - 3] + "..."


_CGROUP = pathlib.Path("/sys/fs/cgroup")
_UNLIMITED = 1 << 60  # memory limits from this size on are unlimited (cgroup v1 reports a huge number)


def container_memory(root: pathlib.Path = _CGROUP) -> tuple[int, int] | None:
    """Get the free and total memory (in bytes) of the container (control group) of the process, if it is limited.

    The used memory excludes the inactive file cache, which the kernel reclaims before reaching the limit.
    Exceeding the limit kills the process (e.g. a CI job), including when the device shares the host memory and the
    device allocations count towards the limit (e.g. NVIDIA GB10).

    :param root: The mount point of the control group file system (cgroup v2, or v1 with a ``memory`` hierarchy).

    :return: The free and total memory, or None if the memory is not limited (or the limit is unknown).
    """
    for directory, limit_file, usage_file, inactive_key in (
        (root, "memory.max", "memory.current", "inactive_file"),
        (root / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"),
    ):
        try:
            limit = (directory / limit_file).read_text().strip()
            usage = int((directory / usage_file).read_text())
            stats = dict(line.split() for line in (directory / "memory.stat").read_text().splitlines())
        except (OSError, ValueError):
            continue
        if limit == "max" or int(limit) >= _UNLIMITED:
            return None
        used = usage - int(stats.get(inactive_key, 0))
        return max(0, int(limit) - used), int(limit)
    return None


def memory_info(session: Session) -> dict[str, tuple[int, int]]:
    """Get the free and total memory (in bytes) of the resources whose exhaustion would stop a benchmark: those of the
    session (e.g. ``device``), and the memory of the container of the process (``container``), if it is limited (see
    :py:func:`container_memory`).

    :param session: The session.

    :return: The free and total memory, by resource.
    """
    info = dict(session.memory())
    container = container_memory()
    if container is not None:
        info["container"] = container
    return info


def make_result(spec: Spec) -> Result:
    """Create the (empty) result of a specification.

    :param spec: The specification.

    :return: The result.
    """
    return Result(name=spec.name, passes=tuple(spec.passes), parameters=dict(spec.parameters))


def make_builders(spec: Spec[SessionT], *, session: SessionT, seed: int = 0) -> dict[str, Callable[[], Runner]]:
    """Create the builders of the instances of the implementations of a specification, in the session's order.

    Each builder checks that the runner of its instance has the passes of the specification.

    :param spec: The specification.
    :param session: The session (with the implementations).
    :param seed: The seed of the random number generators.

    :return: The builders, by implementation name.

    :raises ValueError: If the implementation names are not unique or clash with the passes of the specification (see
        :py:func:`_specs.check_implementations`). The benchmark loop already checks them once per run; this check
        guards the direct callers (e.g. of :py:func:`run_benchmark`), at a negligible cost per specification.
    """
    check_implementations(session.implementations, spec.passes)
    context = Context(seed=seed, session=session)

    def build(implementation: Implementation) -> Runner:
        runner = spec.build(implementation, context)
        missing = [pass_ for pass_ in spec.passes if pass_ not in runner]
        if missing:
            raise ValueError(f"The runner of '{spec.name}' has no {', '.join(missing)} pass")
        return runner

    return {implementation.name: functools.partial(build, implementation) for implementation in session.implementations}


def run_benchmark(
    spec: Spec[SessionT],
    *,
    session: SessionT,
    timing: TimingConfig,
    statistics: StatisticsConfig,
    seed: int = 0,
    instance_sets: int = 2,
    randomize_placement: bool = False,
    passes: Sequence[str] | None = None,
) -> Result:
    """Benchmark a specification: the candidate implementation of a session against its references.

    :param spec: The specification.
    :param session: The session: the implementations (the candidate first, then the references) and the device
        operations (synchronization, memory, padding and warmup).
    :param timing: The timing configuration.
    :param statistics: The statistics configuration.
    :param seed: The seed of the random number generators (e.g. inputs and parameters).
    :param instance_sets: The number of instance sets (sets of instances of all the implementations, which share the
        samples), whose build orders differ. More sets average out the effects of the memory placement of the
        instances, at the cost of more memory and calibration time. Fewer sets are built if the free memory (see
        :py:func:`memory_info`) cannot hold another set (the largest one built so far, with a safety margin): the
        result notes it.
    :param randomize_placement: Whether to randomize the memory placement of the instances (with randomly sized
        padding blocks allocated before building them, see :py:meth:`_specs.Session.allocate_padding`), so that
        placement effects average out over the instance sets (which should then be several) rather than biasing the
        comparisons systematically.
    :param passes: The timed passes, in order, or None for all the passes of the specification. The passes that the
        specification does not have are not timed.

    :return: The benchmark result.

    :raises ValueError: If the number of instance sets is not positive, if the session has no reference, or if the
        implementation names are invalid (see :py:func:`make_builders`).
    """
    if instance_sets < 1:
        raise ValueError(f"The number of instance sets must be positive (got {instance_sets})")
    implementations = list(session.implementations)
    if len(implementations) < 2:
        raise ValueError("The session must have a candidate and at least one reference implementation")
    candidate, references = implementations[0].name, [implementation.name for implementation in implementations[1:]]
    result = make_result(spec)
    builders = make_builders(spec, session=session, seed=seed)
    # build several instances of each implementation (instance sets), in different orders, and pool their
    # measurements, so that the effects of the build order (e.g. on the placement of the arrays in memory, which can
    # make an instance a few percent slower than an identical one) average out. Building the runners executes the
    # passes once (warmup execution), so that e.g. compiling code or allocating cached memory is not timed.
    # The order is rotated from one set to the next, so that every implementation changes its position
    orders = [
        implementations[i % len(implementations) :] + implementations[: i % len(implementations)]
        for i in range(instance_sets)
    ]
    instances: list[dict[str, Runner]] = [{} for _ in orders]
    failures: list[dict[str, str]] = [{} for _ in orders]
    start = time.perf_counter()
    # padding blocks (kept alive while benchmarking) and their (reproducible) random number generator
    paddings = []
    key = f"{spec.name} {describe_parameters(result.parameters)}".encode()
    padding_rng = np.random.default_rng([seed, zlib.crc32(key)])
    # all the instance sets are kept alive while benchmarking: only build the ones that fit in the free memory (e.g. on
    # devices that share the host memory, running out of memory can kill the process rather than raising an error).
    # The footprint of a set is the largest decrease of the free memory of a resource while building a set, which
    # includes the one-time costs of the first set (e.g. kernel loading): it is conservative
    memory, footprints, limited = memory_info(session), {}, None
    for index, (runners, errors, order) in enumerate(zip(instances, failures, orders)):
        if index > 0:
            for resource, (free, total) in memory.items():
                reserve = max(_MIN_FREE_MEMORY, _MIN_FREE_MEMORY_FRACTION * total)
                required = (1.0 + _MEMORY_FOOTPRINT_MARGIN) * footprints.get(resource, 0) + reserve
                if free < required:
                    limited = (resource, required, reserve, free)
                    break
            if limited is not None:
                del instances[index:]
                del failures[index:]
                break
        for implementation in order:
            name = implementation.name
            try:
                if randomize_placement:
                    nbytes = int(padding_rng.integers(1, _MAX_PADDING // _PADDING_ALIGNMENT + 1)) * _PADDING_ALIGNMENT
                    paddings.append(session.allocate_padding(implementation, nbytes))
                runners[name] = builders[name]()
            except Exception as e:
                errors[name] = describe_error(e)
        if memory:
            after = memory_info(session)
            for resource in memory.keys() & after.keys():
                footprint = memory[resource][0] - after[resource][0]
                footprints[resource] = max(footprints.get(resource, 0), footprint)
            memory = after
    # implementations that cannot be built are not benchmarked. If only other instances of an implementation cannot
    # be built (e.g. out of memory), only the leading instance sets that could be completely built are benchmarked
    result.errors.update(failures[0])
    for index, errors in enumerate(failures[1:], start=1):
        if set(errors) - set(failures[0]):
            result.errors.update(
                {f"{name} (other instance)": error for name, error in errors.items() if name not in failures[0]}
            )
            del instances[index:]
            break
    if limited is not None:
        resource, required, reserve, free = limited
        result.notes.append(
            f"built {len(instances)} of {instance_sets} instance sets: another one needs {required / 2**30:.1f} GiB of "
            f"free {resource} memory (including a {reserve / 2**30:.1f} GiB reserve), {free / 2**30:.1f} GiB free"
        )
    # the device idles (and its clocks drop) during long builds (e.g. compiling code), so ramp them up again
    if time.perf_counter() - start > SLOW_BUILD_TIME:
        session.warm_up(SLOW_BUILD_TIME)
    # the instance sets share the samples and the time budget (each set measures at least a complete cycle of the
    # orderings of the implementations, so that it is balanced on its own: e.g. 6 rounds for 3 implementations)
    config = dataclasses.replace(
        timing,
        samples=math.ceil(timing.samples / len(instances)),
        min_samples=math.ceil(timing.min_samples / len(instances)),
        max_time=timing.max_time / len(instances),
    )
    for pass_ in spec.passes if passes is None else [pass_ for pass_ in passes if pass_ in spec.passes]:
        sets = [
            {name: runner[pass_] for name, runner in runners.items() if name not in result.errors}
            for runners in instances
        ]
        if candidate not in sets[0]:
            continue
        try:
            subsets = [measure(fns, synchronize=session.synchronize, config=config) for fns in sets]
        except Exception as e:
            result.errors[pass_] = describe_error(e)
            continue
        # pool the (paired) samples of the instance sets, with the same number of rounds for each of them (the time
        # budget can result in different numbers), so that they are equally weighted
        rounds = min(len(measurement.times) for measurements in subsets for measurement in measurements.values())
        pooled = {
            name: Measurement(
                times=np.concatenate([measurements[name].times[:rounds] for measurements in subsets]),
                iterations=subsets[0][name].iterations,
            )
            for name in subsets[0]
        }
        result.timings[pass_] = {name: summarize(measurement) for name, measurement in pooled.items()}
        result.comparisons[pass_] = {
            reference: compare(
                pooled[reference].times,
                pooled[candidate].times,
                confidence=statistics.confidence,
                min_effect=statistics.min_effect,
                strata=len(subsets),
                seed=seed,
            )
            for reference in references
            if reference in pooled
        }
    return result
