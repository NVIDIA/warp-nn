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

"""Command line interface of the entry points (arguments and selection of the specifications).

Each entry point has two commands: ``benchmark`` (time the candidate implementation against its references and write
reports) and ``profile`` (run the candidate alone under a profiler). Both commands share the selection and execution
options; the timing, statistics and output options are specific to ``benchmark``, and the profiling options to
``profile``, so that each command only accepts (and validates) the options that it uses. The platform adds its own
options to each command (see :py:meth:`_specs.Platform.add_arguments`, e.g. the reference implementations, for
``benchmark`` only).

The options depend on the benchmark declaration (see :py:class:`_specs.Benchmark`): the specifications are selected by
name patterns (``--select``) and the profiled passes by ``--passes`` (unless the benchmark has a single pass). The
platform adds its own options (e.g. the parameters of the specifications, see :py:meth:`_specs.Platform.expand`).

The parsed arguments do not depend on the entry point, so that the loop (``_main``) does not either: ``command``
(:py:data:`BENCHMARK` or :py:data:`PROFILE`), ``patterns`` (name patterns, None to select all of them), in addition to
the platform's options, the execution options and the options of the command (e.g. ``profiler``, the profiler name, and
``passes``, the profiled passes in the benchmark's order).
"""

from __future__ import annotations

import argparse
import fnmatch
import pathlib
from collections.abc import Sequence

from ._profiling import PROFILERS
from ._report import FORMATS
from ._specs import Benchmark, Spec


BENCHMARK = "benchmark"  # commands of the entry points
PROFILE = "profile"
ROBUST_INSTANCE_SETS = 6  # instance sets of the robust mode (all of them must agree for a significant difference)


def select_specs(specs: Sequence[Spec], *, patterns: Sequence[str] | None) -> list[Spec]:
    """Select the specifications by (case-insensitive, shell-style) name patterns.

    :param specs: The specifications.
    :param patterns: The name patterns to select, or None to select all the names.

    :return: The selected specifications.
    """
    return [
        spec
        for spec in specs
        if patterns is None or any(fnmatch.fnmatch(spec.name.lower(), pattern.lower()) for pattern in patterns)
    ]


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Help formatter that appends the default value of each option that takes values, unless the help states it.

    The help states the default (with ``(default: ...)``) when the default value alone would be unclear, e.g.
    ``(default: all)`` for an option whose default value (None) selects all the items. The defaults of the
    zero-argument actions (``nargs == 0``, e.g. ``store_true`` flags, which are off unless given) and the None defaults
    without such a statement (unset options) are not shown.
    """

    def _get_help_string(self, action: argparse.Action) -> str | None:
        stated = action.help is not None and "(default:" in action.help
        if stated or action.nargs == 0 or action.default is None:
            return action.help
        return super()._get_help_string(action)


def parse_args(argv: list[str] | None, benchmark: Benchmark) -> argparse.Namespace:
    """Parse the command line arguments of an entry point (``benchmark`` or ``profile`` command).

    :param argv: The command line arguments (without the program name), or None to use ``sys.argv``.
    :param benchmark: The benchmark of the entry point.

    :return: The parsed arguments.
    """
    description = benchmark.description  # completes "Benchmark or profile ", "Benchmark " or "Profile "
    names = ", ".join(spec.name for spec in benchmark.specs)
    epilog = f"{benchmark.item} names: {names}" if benchmark.list_names else None
    parser = argparse.ArgumentParser(
        prog=f"python -m perf.{benchmark.name}", description=f"Benchmark or profile {description}", epilog=epilog
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar=f"{{{BENCHMARK},{PROFILE}}}")
    subparsers = {
        BENCHMARK: commands.add_parser(
            BENCHMARK,
            help="time the implementations and report their speedups",
            description=f"Benchmark {description} Time the implementations and report their speedups.",
            epilog=epilog,
            formatter_class=HelpFormatter,
        ),
        PROFILE: commands.add_parser(
            PROFILE,
            help="run the candidate implementation under a profiler, in named ranges",
            description=f"Profile {description} Run each pass of the candidate implementation for a number of "
            "iterations in named ranges (NVTX ranges for Nsight Systems, under `nsys profile`, or Tracy zones "
            "through Omniverse Kit).",
            epilog=epilog,
            formatter_class=HelpFormatter,
        ),
    }
    for command, subparser in subparsers.items():
        _add_selection(subparser, benchmark)
        benchmark.platform.add_arguments(subparser, command)
        _add_execution(subparser)
    _add_benchmark(subparsers[BENCHMARK], benchmark.name)
    _add_profile(subparsers[PROFILE], benchmark.passes)
    args = parser.parse_args(argv)
    subparser = subparsers[args.command]
    _validate_shared(subparser, args)
    {BENCHMARK: _validate_benchmark, PROFILE: _validate_profile}[args.command](subparser, args)
    benchmark.platform.validate(subparser, args)
    if args.command == PROFILE:  # in the benchmark's order
        args.passes = [pass_ for pass_ in benchmark.passes if pass_ in args.passes]
    return args


def _add_selection(parser: argparse.ArgumentParser, benchmark: Benchmark) -> None:
    group = parser.add_argument_group("selection")
    group.add_argument(
        "--select",
        nargs="+",
        metavar="PATTERN",
        dest="patterns",
        help=f"{benchmark.item} name patterns, e.g. '{benchmark.example}' (default: all)",
    )
    group.add_argument(
        "--list", action="store_true", help=f"list the names of the selected {benchmark.item} specs and exit"
    )


def _add_execution(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("execution")
    group.add_argument("--device-warmup", type=float, default=2.0, help="device warmup time (s) before running")
    group.add_argument("--seed", type=int, default=0, help="seed of the random number generators")


def _add_benchmark(parser: argparse.ArgumentParser, output_name: str) -> None:
    group = parser.add_argument_group("timing and statistics")
    group.add_argument("--samples", type=int, default=30, help="timing samples (rounds) per implementation")
    group.add_argument("--min-samples", type=int, default=10, help="minimum samples when over the time budget")
    group.add_argument("--min-sample-time", type=float, default=20e-3, help="minimum duration (s) of a sample")
    group.add_argument("--max-time", type=float, default=5.0, help="time budget (s) of the rounds of a measurement")
    group.add_argument("--warmup-time", type=float, default=0.05, help="warmup time (s) per implementation")
    group.add_argument("--confidence", type=float, default=0.95, help="confidence level of the speedups")
    group.add_argument("--min-effect", type=float, default=0.02, help="minimum relative significant difference")
    group.add_argument(
        "--instance-sets",
        type=int,
        default=argparse.SUPPRESS,
        help=f"instance sets (alternating build orders) sharing the samples, each with at least a complete cycle of "
        f"orderings (default: 2, or {ROBUST_INSTANCE_SETS} with --robust)",
    )
    group.add_argument(
        "--robust",
        action="store_true",
        help="randomize the memory placement of the instances, and use more instance sets, so that placement effects "
        "average out (slower: for decisions on large, memory-bound workloads)",
    )
    group = parser.add_argument_group("output")
    group.add_argument("--format", nargs="+", choices=list(FORMATS), default=["markdown"], help="report formats")
    group.add_argument(
        "--output-dir", type=pathlib.Path, help="directory of the report files (default: print them to stdout)"
    )
    group.add_argument("--output-name", default=output_name, help="base name of the report files")


def _add_profile(parser: argparse.ArgumentParser, passes: Sequence[str]) -> None:
    group = parser.add_argument_group("profiling")
    group.add_argument("--profiler", choices=list(PROFILERS), default="nsys", help="profiler")
    group.add_argument("--profile-iterations", type=int, default=10, help="profiled iterations of each pass")
    if len(passes) > 1:
        group.add_argument(
            "--passes",
            nargs="+",
            choices=list(passes),
            default=list(passes),
            # stated in the help, rather than appended by the formatter as a Python list
            help=f"profiled passes (default: {' '.join(passes)})",
        )
    else:  # a single pass: always profiled
        parser.set_defaults(passes=list(passes))
    group.add_argument(
        "--tracy-python",
        action="store_true",
        help="record the Python function calls with Tracy, instead of the named zones (which carb's Python profiling "
        "drops), with a large host overhead",
    )


def _validate_shared(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.device_warmup < 0.0:
        parser.error("--device-warmup must be non-negative")


def _validate_benchmark(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not 0.0 < args.confidence < 1.0:
        parser.error("--confidence must be in (0, 1)")
    if args.samples < 1 or not 1 <= args.min_samples <= args.samples:
        parser.error("--samples and --min-samples must satisfy 1 <= min-samples <= samples")
    if not hasattr(args, "instance_sets"):
        args.instance_sets = ROBUST_INSTANCE_SETS if args.robust else 2
    if args.instance_sets < 1:
        parser.error("--instance-sets must be positive")
    if args.robust and args.instance_sets < 2:
        parser.error("--robust requires at least 2 instance sets (to average out the randomized placements)")
    if args.min_sample_time <= 0.0 or args.max_time <= 0.0:
        parser.error("--min-sample-time and --max-time must be positive")
    if args.warmup_time < 0.0 or args.min_effect < 0.0:
        parser.error("--warmup-time and --min-effect must be non-negative")
    if args.output_dir is not None and args.output_dir.exists() and not args.output_dir.is_dir():
        parser.error(f"--output-dir '{args.output_dir}' is not a directory")
    if pathlib.Path(args.output_name).name != args.output_name:
        parser.error("--output-name must be a file name (without directories)")


def _validate_profile(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.profile_iterations < 1:
        parser.error("--profile-iterations must be positive")
    if args.tracy_python and args.profiler != "tracy":
        parser.error("--tracy-python requires --profiler tracy")
