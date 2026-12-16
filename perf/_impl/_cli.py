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

"""Command line interfaces of the entry points (arguments and selection of the specifications).

Each entry point has two commands: ``benchmark`` (time the implementations and write reports) and ``profile`` (run
them under a profiler). Both commands share the selection, implementations (PyTorch and baseline comparisons) and
execution options; the timing, statistics and output options are specific to ``benchmark``, and the profiling options
to ``profile``, so that each command only accepts (and validates) the options that it uses. The entry points have
their own description and selection options: ``--categories`` and ``--modules`` for the modules, ``--models`` for the
models, ``--categories`` and ``--optimizers`` for the optimizers. The labels of an entry point (see
:py:class:`_specs.Labels`) remove the options that do not apply: ``--batch-sizes`` without a size axis, ``--passes``
with a single pass.

Both parsers have the same signature (:py:class:`ParseArgs`) and return the same attributes for a command, so that
the loop (``_main``) does not depend on the entry point: ``command`` (:py:data:`BENCHMARK` or :py:data:`PROFILE`),
``patterns`` (name patterns), ``categories`` (None to select all of them), ``baseline_ref``, ``no_baseline`` and
``no_pytorch``, in addition to the execution options and the options of the command (e.g. ``profiler``, the profiler
name, and ``passes``, the (internal names of the) profiled passes). Without a size axis, ``batch_sizes`` is ``[1]``.
"""

from __future__ import annotations

from typing import Protocol

import argparse
import fnmatch
import pathlib
from collections.abc import Callable, Sequence

import warp as wp

from ._profiling import PROFILERS
from ._report import FORMATS
from ._specs import Labels, ModuleSpec


BENCHMARK = "benchmark"  # commands of the entry points
PROFILE = "profile"
ROBUST_INSTANCE_SETS = 6  # instance sets of the robust mode (all of them must agree for a significant difference)
# single environment, Isaac Lab's play, training and large training defaults, and PPO mini-batch (4096 envs x 16 / 2)
BATCH_SIZES = (1, 50, 4096, 8192, 32768)


def benchmark_name(output_name: str) -> str:
    """Name of a benchmark (e.g. ``models``), given the name of its entry point module (``models`` for ``perf.models``).

    :param output_name: The name of the benchmark entry point module (without the package).

    :return: The name of the benchmark, with spaces instead of underscores.
    """
    return output_name.replace("_", " ")


def spec_categories(specs: Sequence[ModuleSpec]) -> tuple[str, ...]:
    """Categories of the specifications, in their order of appearance.

    :param specs: The specifications.

    :return: The categories.
    """
    return tuple(dict.fromkeys(spec.category for spec in specs))


def select_specs(
    specs: Sequence[ModuleSpec], *, categories: Sequence[str] | None, patterns: Sequence[str] | None
) -> list[ModuleSpec]:
    """Select the specifications by category and by (case-insensitive, shell-style) name patterns.

    :param specs: The specifications.
    :param categories: The categories to select, or None to select all of them.
    :param patterns: The name patterns to select, or None to select all the names.

    :return: The selected specifications.
    """
    return [
        spec
        for spec in specs
        if (categories is None or spec.category in categories)
        and (patterns is None or any(fnmatch.fnmatch(spec.name.lower(), pattern.lower()) for pattern in patterns))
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


class ParseArgs(Protocol):
    """Command line parser of an entry point (e.g. :py:func:`parse_modules_args`)."""

    def __call__(
        self, argv: list[str] | None, *, output_name: str, specs: Sequence[ModuleSpec], labels: Labels | None = None
    ) -> argparse.Namespace: ...


def parse_modules_args(
    argv: list[str] | None = None, *, output_name: str, specs: Sequence[ModuleSpec], labels: Labels | None = None
) -> argparse.Namespace:
    """Parse the command line arguments of the modules entry point (``benchmark`` or ``profile`` command).

    :param argv: The command line arguments (without the program name), or None to use ``sys.argv``.
    :param output_name: The name of the entry point, also the default base name of the report files.
    :param specs: The specifications of the modules (whose categories can be selected).
    :param labels: The labels of the entry point, or None for the default ones (forward and backward passes, batch size).

    :return: The parsed arguments.
    """
    labels = labels or Labels()
    categories = spec_categories(specs)
    return _parse(
        argv,
        output_name=output_name,
        description="the forward and backward passes of the Warp-NN modules (activations, layers and operators), "
        "their PyTorch counterparts and a baseline Warp-NN implementation.",
        add_selection=lambda parser: _add_selection(
            parser, items="modules", example="Conv*", categories=categories, sized=labels.size is not None
        ),
        labels=labels,
    )


def parse_models_args(
    argv: list[str] | None = None, *, output_name: str, specs: Sequence[ModuleSpec], labels: Labels | None = None
) -> argparse.Namespace:
    """Parse the command line arguments of the models entry point (``benchmark`` or ``profile`` command).

    :param argv: The command line arguments (without the program name), or None to use ``sys.argv``.
    :param output_name: The name of the entry point, also the default base name of the report files.
    :param specs: The specifications of the models (whose names are listed in the help).
    :param labels: The labels of the entry point, or None for the default ones (forward and backward passes, batch size).

    :return: The parsed arguments.
    """
    labels = labels or Labels()
    return _parse(
        argv,
        output_name=output_name,
        description="the inference of custom models in Warp-NN, matching PyTorch models and a baseline Warp-NN "
        "implementation.",
        add_selection=lambda parser: _add_selection(
            parser, items="models", example="Newton*", sized=labels.size is not None
        ),
        epilog=f"models: {', '.join(spec.name for spec in specs)}",
        labels=labels,
    )


def parse_optimizers_args(
    argv: list[str] | None = None, *, output_name: str, specs: Sequence[ModuleSpec], labels: Labels | None = None
) -> argparse.Namespace:
    """Parse the command line arguments of the optimizers entry point (``benchmark`` or ``profile`` command).

    :param argv: The command line arguments (without the program name), or None to use ``sys.argv``.
    :param output_name: The name of the entry point, also the default base name of the report files.
    :param specs: The specifications of the optimizers (whose categories can be selected).
    :param labels: The labels of the entry point (e.g. a single ``step`` pass, without a size axis), or None for the
        default ones.

    :return: The parsed arguments.
    """
    labels = labels or Labels()
    categories = spec_categories(specs)
    return _parse(
        argv,
        output_name=output_name,
        description="the optimization steps of the Warp-NN optimizers on the parameters of representative models, "
        "their PyTorch counterparts and a baseline Warp-NN implementation.",
        add_selection=lambda parser: _add_selection(
            parser, items="optimizers", example="Adam*", categories=categories, sized=labels.size is not None
        ),
        labels=labels,
        layer_ranges=False,
    )


def _parse(
    argv: list[str] | None,
    *,
    output_name: str,
    description: str,
    add_selection: Callable[[argparse.ArgumentParser], None],
    epilog: str | None = None,
    labels: Labels,
    layer_ranges: bool = True,
) -> argparse.Namespace:
    # the description completes "Benchmark or profile ", "Benchmark " or "Profile "
    parser = argparse.ArgumentParser(
        prog=f"python -m perf.{output_name}", description=f"Benchmark or profile {description}", epilog=epilog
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
            help="run the implementations under a profiler, in named ranges",
            description=f"Profile {description} Run each pass of the implementations for a number of iterations in "
            "named ranges (NVTX ranges for Nsight Systems, under `nsys profile`, or Tracy zones through Omniverse "
            "Kit).",
            epilog=epilog,
            formatter_class=HelpFormatter,
        ),
    }
    for subparser in subparsers.values():
        add_selection(subparser)
        _add_implementations(subparser)
        _add_execution(subparser)
    _add_benchmark(subparsers[BENCHMARK], output_name)
    _add_profile(subparsers[PROFILE], labels=labels, layer_ranges=layer_ranges)
    args = parser.parse_args(argv)
    subparser = subparsers[args.command]
    _validate_shared(subparser, args)
    {BENCHMARK: _validate_benchmark, PROFILE: _validate_profile}[args.command](subparser, args)
    return args


def _add_selection(
    parser: argparse.ArgumentParser,
    *,
    items: str,
    example: str,
    categories: Sequence[str] | None = None,
    sized: bool = True,
) -> None:
    item = items.removesuffix("s")
    group = parser.add_argument_group("selection")
    if categories is not None:
        group.add_argument("--categories", nargs="+", choices=categories, help=f"{item} categories (default: all)")
    else:  # no category selection: all of them are selected
        parser.set_defaults(categories=None)
    group.add_argument(
        f"--{items}",
        nargs="+",
        metavar="PATTERN",
        dest="patterns",
        help=f"{item} name patterns, e.g. '{example}' (default: all)",
    )
    if sized:
        group.add_argument("--batch-sizes", nargs="+", type=int, default=list(BATCH_SIZES), help="batch sizes")
    else:  # a single size: each specification is run once
        parser.set_defaults(batch_sizes=[1])
    group.add_argument("--list", action="store_true", help=f"list the selected {items} and exit")


def _add_implementations(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("implementations")
    group.add_argument("--baseline-ref", default="develop", help="git reference of the baseline implementation")
    group.add_argument("--no-baseline", action="store_true", help="exclude the baseline implementation")
    group.add_argument("--no-pytorch", action="store_true", help="exclude the PyTorch counterparts")


def _add_execution(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("execution")
    group.add_argument("--device", default="cuda:0" if wp.is_cuda_available() else "cpu", help="device")
    group.add_argument("--cuda-graph", action="store_true", help="replay captured CUDA graphs (no host overhead)")
    group.add_argument(
        "--disable-tf32",
        action="store_true",
        help="disable TF32 math in PyTorch (cuBLAS and cuDNN matmuls/convolutions)",
    )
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
        "average out (slower: for decisions on large-batch, memory-bound workloads)",
    )
    group = parser.add_argument_group("output")
    group.add_argument("--format", nargs="+", choices=list(FORMATS), default=["markdown"], help="report formats")
    group.add_argument(
        "--output-dir", type=pathlib.Path, help="directory of the report files (default: print them to stdout)"
    )
    group.add_argument("--output-name", default=output_name, help="base name of the report files")


def _add_profile(parser: argparse.ArgumentParser, *, labels: Labels, layer_ranges: bool) -> None:
    group = parser.add_argument_group("profiling")
    group.add_argument("--profiler", choices=list(PROFILERS), default="nsys", help="profiler")
    group.add_argument(
        "--profile-iterations", type=int, default=10, help="profiled iterations of each pass of each implementation"
    )
    passes = list(labels.passes)
    if len(passes) > 1:
        group.add_argument(
            "--passes",
            nargs="+",
            choices=passes,
            default=passes,
            # stated in the help, rather than appended by the formatter as a Python list
            help=f"profiled passes (default: {' '.join(passes)})",
        )
    else:  # a single pass: always profiled
        parser.set_defaults(passes=passes)
    group.add_argument(
        "--tracy-python",
        action="store_true",
        help="record the Python function calls with Tracy, instead of the named zones (which carb's Python profiling "
        "drops), with a large host overhead",
    )
    if layer_ranges:
        group.add_argument(
            "--no-layer-ranges",
            action="store_true",
            help="do not annotate the submodule (layer) calls of the eager forward passes (which add host overhead)",
        )
    else:  # nothing to annotate (e.g. the optimizers have no submodules)
        parser.set_defaults(no_layer_ranges=True)


def _validate_shared(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    try:
        device = wp.get_device(args.device)
    except Exception as e:
        parser.error(f"invalid --device '{args.device}': {e}")
    if args.cuda_graph and not device.is_cuda:
        parser.error("--cuda-graph requires a CUDA device")
    if any(batch_size < 1 for batch_size in args.batch_sizes):
        parser.error("--batch-sizes must be positive")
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
    # unlike profiling, which can run the current implementation alone, benchmarks compare it against a reference
    if args.no_pytorch and args.no_baseline:
        parser.error("--no-pytorch requires the baseline (there would be nothing to compare against)")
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
