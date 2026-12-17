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

"""Benchmark loop shared by the benchmark entry points: select, run and report the benchmarks of the specifications."""

from __future__ import annotations

from typing import Any

import argparse
import contextlib
import datetime
import functools
import sys
import time
from collections.abc import Callable, Sequence

from ._benchmark import Result, StatisticsConfig, describe_error, make_result, run_benchmark
from ._cli import BENCHMARK, parse_args, select_specs
from ._profiling import NsysProfiler, TracyProfiler, run_profile
from ._report import FORMATS
from ._specs import SPEC_ERROR, Benchmark, Implementation, Session, Spec, check_implementations, describe_parameters
from ._timing import TimingConfig


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def main(argv: list[str] | None, benchmark: Benchmark[Any]) -> int:
    """Run an entry point (command line interface): benchmark the specifications and write the reports, or profile them.

    With the ``benchmark`` command, the selected specifications are benchmarked and the reports are written. With the
    ``profile`` command, they are profiled instead (see :py:func:`_profiling.run_profile`), without writing reports.
    The global settings of the platform (see :py:meth:`_specs.Platform.configure`) are restored afterwards.

    :param argv: The command line arguments (without the program name), or None to use ``sys.argv``.
    :param benchmark: The benchmark of the entry point (specifications, platform, passes and display names).

    :return: The exit status.
    """
    with benchmark.platform.configure():
        return _run(argv, benchmark)


def _run(argv: list[str] | None, benchmark: Benchmark[Any]) -> int:
    args = parse_args(argv, benchmark)
    specs = select_specs(benchmark.specs, patterns=args.patterns)
    if not specs:
        _log(f"No {benchmark.item} matches the selection")
        return 1
    if args.list:
        print("\n".join(spec.name for spec in specs))
        return 0
    # e.g. one specification per parameter value given by an option of the platform
    specs = benchmark.platform.expand(specs, args)
    timed = args.command == BENCHMARK
    # create the output directory before benchmarking, so that an invalid directory does not lose the results
    if timed and args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        try:
            session: Session = stack.enter_context(benchmark.platform.open(args))
        except Exception as e:  # e.g. a baseline implementation that cannot be loaded
            _log(f"Unable to open the session: {e}")
            return 1
        implementations = list(session.implementations)
        # their names key the errors of the results, as the pass names do. Checked once for the whole run, against all
        # the passes of the benchmark (stricter than the per-spec check of the builders, which only knows the spec's
        # passes), so that an invalid platform fails before running anything rather than in every result
        try:
            check_implementations(implementations, benchmark.passes)
        except ValueError as e:
            _log(f"Invalid implementations: {e}")
            return 1
        if timed and len(implementations) < 2:
            _log("A benchmark needs a candidate and at least one reference implementation")
            return 1
        if not implementations:
            _log("There is no implementation to profile")
            return 1
        if timed:
            run = functools.partial(
                run_benchmark,
                session=session,
                timing=TimingConfig(
                    samples=args.samples,
                    min_samples=args.min_samples,
                    min_sample_time=args.min_sample_time,
                    max_time=args.max_time,
                    warmup_time=args.warmup_time,
                ),
                statistics=StatisticsConfig(confidence=args.confidence, min_effect=args.min_effect),
                seed=args.seed,
                instance_sets=args.instance_sets,
                randomize_placement=args.robust,
            )
        else:
            # the profiling session ends before the session is closed (e.g. the implementations unloaded)
            try:
                if args.profiler == TracyProfiler.name:
                    profiler = stack.enter_context(TracyProfiler(python=args.tracy_python))
                else:
                    profiler = stack.enter_context(NsysProfiler(capture=session.capture_range()))
            except Exception as e:  # e.g. Omniverse Kit not installed (Tracy)
                _log(f"Unable to start the {args.profiler} profiling session: {e}")
                return 1
            run = functools.partial(
                run_profile,
                session=session,
                profiler=profiler,
                iterations=args.profile_iterations,
                seed=args.seed,
                passes=args.passes,
            )
        session.warm_up(args.device_warmup)
        results = _run_specs(specs, run, release=session.release)
        if not timed:
            _log(f"Profiled {len(specs)} {benchmark.item} specs")
            return _exit_status(results, implementations, fail_on_errors=benchmark.fail_on_errors)
        metadata = _metadata(args, benchmark, session)
    failed = False
    for name in args.format:
        extension, formatter = FORMATS[name]
        try:
            report = formatter(results, metadata)
        except Exception as e:  # do not lose the other reports of a long benchmark
            _log(f"Unable to format the {name} report: {describe_error(e)}")
            failed = True
            continue
        if args.output_dir is None:
            print(report)
            continue
        path = args.output_dir / f"{args.output_name}{extension}"
        try:
            path.write_text(report, encoding="utf-8")
            _log(f"Report written to {path}")
        except OSError as e:  # do not lose the results of a long benchmark
            _log(f"Unable to write the report to {path} ({e}), printing it instead")
            print(report)
    return int(failed) or _exit_status(results, implementations, fail_on_errors=benchmark.fail_on_errors)


def _metadata(args: argparse.Namespace, benchmark: Benchmark[Any], session: Session) -> dict[str, Any]:
    # metadata of the reports: benchmark declaration, implementations, environment and configuration
    implementations = list(session.implementations)
    return {
        "title": f"{implementations[0].label} {benchmark.name.replace('_', ' ')} benchmark",
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        # the candidate first, then the references
        "implementations": [{"name": i.name, "label": i.label} for i in implementations],
        "environment": dict(session.environment()),
        # passes, and display name of the items
        "passes": list(benchmark.passes),
        "item_label": benchmark.item,
        "robust": args.robust,
        "timing": (
            f"{args.samples} interleaved samples (min. {args.min_samples}, within {args.max_time:g} s) of at least "
            f"{1e3 * args.min_sample_time:g} ms each, shared by {args.instance_sets} instance sets (at least a "
            f"complete cycle of orderings each{', randomized memory placement' if args.robust else ''}), "
            f"{1e3 * args.warmup_time:g} ms warmup per implementation, {args.device_warmup:g} s device warmup"
        ),
        "confidence": args.confidence,
        "min_effect": args.min_effect,
        "seed": args.seed,
    }


def _run_specs(
    specs: Sequence[Spec[Any]], run: Callable[[Spec[Any]], Result], *, release: Callable[[], None]
) -> list[Result]:
    # run (benchmark or profile) each specification, logging the progress, notes and errors
    results: list[Result] = []
    start = time.perf_counter()
    for spec in specs:
        elapsed = time.perf_counter() - start
        parameters = describe_parameters(spec.parameters)
        label = f"{spec.name} ({parameters})" if parameters else spec.name
        _log(f"[{len(results) + 1:>4}/{len(specs)}] {elapsed:7.1f} s  {label}")
        try:
            result = run(spec)
        except Exception as e:  # unexpected failure: report it and keep running the other specifications
            result = make_result(spec)
            result.errors[SPEC_ERROR] = describe_error(e)
        for note in result.notes:
            _log(f"       note: {note}")
        for key, error in result.errors.items():
            _log(f"       {key}: {error}")
        results.append(result)
        # release the memory of the benchmarked instances before the next benchmark
        release()
    return results


def _exit_status(results: Sequence[Result], implementations: Sequence[Implementation], *, fail_on_errors: bool) -> int:
    # errors are keyed by implementation (e.g. "baseline", "baseline (other instance)", or "baseline (<pass>)" when
    # profiling) or by pass. The errors of the optional implementations are expected (e.g. a workload that an older
    # version does not have yet), unless no other reference is benchmarked (their comparisons would then be missing)
    references = implementations[1:]
    tolerated = [i.name for i in references if i.optional] if any(not i.optional for i in references) else []

    def is_failure(key: str) -> bool:
        return not any(key == name or key.startswith(f"{name} (") for name in tolerated)

    failed = any(is_failure(key) for result in results for key in result.errors)
    return int(fail_on_errors and failed)
