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

import contextlib
import datetime
import functools
import gc
import pathlib
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
import torch

import warp as wp

import warp_nn
import warp_nn.nn

from ._baseline import import_baseline, unload_baseline
from ._benchmark import BASELINE, CURRENT, Result, StatisticsConfig, describe_error, run_benchmark, warm_up_device
from ._cli import BENCHMARK, ParseArgs, benchmark_name, select_specs, spec_categories
from ._environment import REPOSITORY, collect_metadata
from ._profiling import PROFILERS, TracyProfiler, run_profile
from ._report import FORMATS
from ._specs import Labels, ModuleSpec
from ._timing import TimingConfig


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _is_failure(error_key: str, *, pytorch: bool) -> bool:
    # errors are keyed by implementation (e.g. "baseline", "baseline (other instance)", or "baseline (forward)" when
    # profiling) or by pass (e.g. "forward").
    # The errors of the baseline implementation are expected (e.g. a module that it does not have yet), unless it is
    # the only reference (without PyTorch), whose comparisons would then be missing
    baseline = error_key == BASELINE or error_key.startswith(f"{BASELINE} (")
    return not baseline or not pytorch


def main(
    argv: list[str] | None = None,
    *,
    specs: Sequence[ModuleSpec],
    output_name: str,
    parse_args: ParseArgs,
    fail_on_errors: bool = False,
    labels: Labels | None = None,
) -> int:
    """Run an entry point (command line interface): benchmark the specifications and write the reports, or profile them.

    With the ``benchmark`` command, the selected specifications are benchmarked and the reports are written. With the
    ``profile`` command, they are profiled instead (see :py:func:`_profiling.run_profile`), without writing reports.
    The global settings modified while running (Warp's log level, PyTorch's TF32 flags) are restored afterwards.

    :param argv: The command line arguments (without the program name), or None to use ``sys.argv``.
    :param specs: Specifications of the modules or models to benchmark or profile.
    :param output_name: Report file base name and entry point name.
    :param parse_args: Command line parser of the entry point (e.g. :py:func:`_cli.parse_models_args`).
    :param fail_on_errors: Whether errors result in a nonzero exit status, after writing the reports (if any). Errors
        of the baseline implementation only (e.g. a module that it does not have yet) are reported but do not fail,
        unless PyTorch is not benchmarked (the baseline is then the only reference).
    :param labels: The labels of the entry point (display names of its passes, size axis and items), or None for the
        default ones (forward and backward passes, batch size, modules). Only the labeled passes are reported and
        profiled.

    :return: The exit status.
    """
    previous = (wp.config.log_level, torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    # silence Warp's initialization and module loading messages, which would be mixed with the reports on stdout
    wp.config.log_level = wp.LOG_WARNING
    try:
        return _run(
            argv,
            specs,
            output_name=output_name,
            parse_args=parse_args,
            fail_on_errors=fail_on_errors,
            labels=labels or Labels(),
        )
    finally:
        wp.config.log_level, torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


def _run(
    argv: list[str] | None,
    specs: Sequence[ModuleSpec],
    *,
    output_name: str,
    parse_args: ParseArgs,
    fail_on_errors: bool,
    labels: Labels,
) -> int:
    args = parse_args(argv, output_name=output_name, specs=specs, labels=labels)
    if REPOSITORY not in pathlib.Path(warp_nn.__file__).resolve().parents:
        _log(f"Warning: the benchmarked warp-nn ({warp_nn.__file__}) is not the one of this repository ({REPOSITORY})")
    # categories in the order of the specifications (the order of the report sections)
    categories = spec_categories(specs)
    specs = select_specs(specs, categories=args.categories, patterns=args.patterns)
    if not specs:
        _log(f"No {benchmark_name(output_name)} match the selection")
        return 1
    if args.list:
        # the category only distinguishes the specifications of a benchmark with several categories
        print("\n".join(f"{spec.category:<12} {spec.name}" if len(categories) > 1 else spec.name for spec in specs))
        return 0
    benchmark = args.command == BENCHMARK
    # create the output directory before benchmarking, so that an invalid directory does not lose the results
    if benchmark and args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    # this script allows TF32 math in PyTorch's matrix multiplications and convolutions (PyTorch itself only allows it
    # in cuDNN convolutions by default), or uses full single precision math like warp-nn (--disable-tf32)
    torch.backends.cuda.matmul.allow_tf32 = not args.disable_tf32
    torch.backends.cudnn.allow_tf32 = not args.disable_tf32
    with contextlib.ExitStack() as stack:
        implementations = {CURRENT: warp_nn.nn}
        baseline_commit = None
        if not args.no_baseline:
            # the exported package must exist while benchmarking (the kernels' source is read on instantiation)
            directory = pathlib.Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="warp_nn_baseline_")))
            try:
                implementations[BASELINE], baseline_commit = import_baseline(
                    args.baseline_ref, repository=REPOSITORY, destination=directory
                )
            except Exception as e:
                _log(f"Unable to import the baseline '{args.baseline_ref}' (use --no-baseline to skip it): {e}")
                return 1
            # undo the import (module caches and search path) before removing the directory
            stack.callback(unload_baseline, destination=directory)
            _log(f"Baseline: {args.baseline_ref} ({baseline_commit})")
        if benchmark:
            run = functools.partial(
                run_benchmark,
                implementations=implementations,
                device=args.device,
                cuda_graph=args.cuda_graph,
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
                pytorch=not args.no_pytorch,
                passes=list(labels.passes),
            )
        else:
            # the profiling session ends before the baseline is unloaded
            try:
                if args.tracy_python:
                    profiler = stack.enter_context(TracyProfiler(python=True))
                else:
                    profiler = stack.enter_context(PROFILERS[args.profiler]())
            except Exception as e:  # e.g. Omniverse Kit not installed (Tracy)
                _log(f"Unable to start the {args.profiler} profiling session: {e}")
                return 1
            run = functools.partial(
                run_profile,
                implementations=implementations,
                device=args.device,
                cuda_graph=args.cuda_graph,
                profiler=profiler,
                iterations=args.profile_iterations,
                seed=args.seed,
                pytorch=not args.no_pytorch,
                layers=not args.no_layer_ranges,
                passes=args.passes,
                labels=labels,
            )
        warm_up_device(args.device, args.device_warmup)
        results = _run_specs(specs, args.batch_sizes, run, sized=labels.size is not None)
        if not benchmark:
            sizes = f" x {len(args.batch_sizes)} sizes ({labels.size})" if labels.size is not None else ""
            _log(f"Profiled {len(specs)} {benchmark_name(output_name)}{sizes}")
            return _exit_status(results, pytorch=not args.no_pytorch, fail_on_errors=fail_on_errors)
        date = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        metadata = collect_metadata(args, date=date, baseline_commit=baseline_commit)
        metadata["title"] = f"warp-nn {benchmark_name(output_name)} benchmark"
        # order of the report sections (the categories of the specifications, not only of the benchmarked ones)
        metadata["category_order"] = list(categories)
        # display names of the passes, size axis and items in the reports
        metadata["pass_labels"] = dict(labels.passes)
        metadata["size_label"] = labels.size
        metadata["item_label"] = labels.item
    for name in args.format:
        extension, formatter = FORMATS[name]
        report = formatter(results, metadata)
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
    return _exit_status(results, pytorch=not args.no_pytorch, fail_on_errors=fail_on_errors)


def _run_specs(
    specs: Sequence[ModuleSpec],
    batch_sizes: Sequence[int],
    run: Callable[[ModuleSpec, int], Result],
    *,
    sized: bool = True,
) -> list[Result]:
    # run (benchmark or profile) each specification for each batch size, logging the progress, notes and errors
    results: list[Result] = []
    total, start = len(specs) * len(batch_sizes), time.perf_counter()
    for spec in specs:
        for batch_size in batch_sizes:
            elapsed = time.perf_counter() - start
            size = f" ({batch_size})" if sized else ""
            _log(f"[{len(results) + 1:>4}/{total}] {elapsed:7.1f} s  {spec.category}: {spec.name}{size}")
            try:
                result = run(spec, batch_size)
            except Exception as e:  # unexpected failure: report it and keep running the other specifications
                result = Result(spec.category, spec.name, batch_size, spec.differentiable)
                result.errors["benchmark"] = describe_error(e)
            for note in result.notes:
                _log(f"       note: {note}")
            for key, error in result.errors.items():
                _log(f"       {key}: {error}")
            results.append(result)
            # release the memory of the benchmarked modules before the next benchmark
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return results


def _exit_status(results: Sequence[Result], *, pytorch: bool, fail_on_errors: bool) -> int:
    failed = any(_is_failure(key, pytorch=pytorch) for result in results for key in result.errors)
    return int(fail_on_errors and failed)
