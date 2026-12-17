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

"""Tests of the generic engine (``perf._impl``) with a pure-Python platform, independent of Warp-NN and PyTorch.

The fake platform benchmarks sorting-like workloads, whose input length is a parameter given by its ``--lengths``
option (the engine knows nothing about it): each selected spec is expanded into one spec per length.
"""

import pytest

import argparse
import contextlib
import dataclasses
import json
import re
import sys
import types

from perf._impl import _benchmark, _cli, _main, _profiling, _specs
from perf._impl._specs import Benchmark, Context, Implementation, Platform, Runner, Session
from perf._impl._timing import TimingConfig


TIMING = TimingConfig(samples=2, min_samples=2, min_sample_time=1e-4, max_time=0.05, warmup_time=0.0)
STATISTICS = _benchmark.StatisticsConfig()
FAST_TIMING_ARGS = [
    *("--samples", "2", "--min-samples", "2", "--min-sample-time", "0.0001", "--max-time", "0.05"),
    *("--warmup-time", "0", "--device-warmup", "0"),
]


def _work(n: int) -> int:
    return sum(range(n))


@dataclasses.dataclass(frozen=True)
class FakeSpec:
    """Specification of a pure-Python workload, whose passes sum ``handle * length`` integers."""

    name: str
    passes: tuple[str, ...] = ("run", "check")
    length: int | None = None  # input length (a parameter, if given)
    failing: tuple[str, ...] = ()  # implementations that cannot be built
    missing: tuple[str, ...] = ()  # passes that the runners do not have
    builds: list = dataclasses.field(default_factory=list, compare=False)  # names of the built implementations

    @property
    def parameters(self) -> dict[str, object]:
        return {} if self.length is None else {"length": self.length}

    def build(self, implementation: Implementation, context: Context[Session]) -> Runner:
        self.builds.append(implementation.name)
        if implementation.name in self.failing:
            raise RuntimeError(f"cannot build {implementation.name}")
        n = implementation.handle * (self.length or 1)
        return {pass_: (lambda n=n: _work(n)) for pass_ in self.passes if pass_ not in self.missing}


class FakeSession(Session):
    def __init__(self, implementations, *, memory=None):
        self._implementations = tuple(implementations)
        self._memory = memory or {}
        self.paddings: list[tuple[str, int]] = []
        self.warmups: list[float] = []
        self.synchronizations = 0
        self.releases = 0

    @property
    def implementations(self):
        return self._implementations

    def synchronize(self) -> None:
        self.synchronizations += 1

    def warm_up(self, duration: float) -> None:
        self.warmups.append(duration)

    def memory(self):
        return dict(self._memory)

    def allocate_padding(self, implementation, size):
        self.paddings.append((implementation.name, size))
        return bytearray(size)

    def release(self) -> None:
        self.releases += 1

    def environment(self):
        return {"Machine": "fake"}


def _implementations(*names: str, optional: tuple[str, ...] = ()) -> list[Implementation]:
    return [
        Implementation(name, name.capitalize(), handle=10 + i, optional=name in optional)
        for i, name in enumerate(names)
    ]


class FakePlatform(Platform[FakeSession]):
    """Platform of the fake workloads: the input lengths (``--lengths``) expand the specs."""

    def __init__(self, implementations=None, *, fail_open=False):
        self.implementations = implementations if implementations is not None else _implementations("fast", "slow")
        self.fail_open = fail_open
        self.validated: list[str] = []
        self.commands: list[str] = []  # commands whose options were added
        self.sessions: list[FakeSession] = []
        self.configured = 0

    @contextlib.contextmanager
    def configure(self):
        self.configured += 1
        yield

    def add_arguments(self, parser: argparse.ArgumentParser, command: str) -> None:
        self.commands.append(command)
        parser.add_argument("--lengths", nargs="+", type=int, default=[1, 2], help="input lengths")
        parser.add_argument("--flag", action="store_true", help="a platform option")
        if command == _cli.BENCHMARK:
            parser.add_argument("--reference", action="store_true", help="a benchmark-only platform option")

    def validate(self, parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
        self.validated.append(args.command)
        if any(length < 1 for length in args.lengths):
            parser.error("--lengths must be positive")
        if args.flag and args.command == _cli.PROFILE:
            parser.error("--flag is not supported when profiling")

    def expand(self, specs, args):
        return [dataclasses.replace(spec, length=length) for spec in specs for length in args.lengths]

    @contextlib.contextmanager
    def open(self, args: argparse.Namespace):
        if self.fail_open:
            raise RuntimeError("cannot open")
        session = FakeSession(self.implementations)
        self.sessions.append(session)
        yield session


def _benchmark_of(**kwargs) -> Benchmark[FakeSession]:
    defaults = dict(
        name="algorithms",
        specs=(FakeSpec("sort"), FakeSpec("search")),
        platform=FakePlatform(),
        description="pure-Python algorithms.",
        passes=("run", "check"),
        item="algorithm",
        example="s*",
    )
    return Benchmark(**{**defaults, **kwargs})


class RecordingProfiler(_profiling.Profiler):
    name = "recording"

    def __init__(self):
        self.ranges: list[tuple[int, str]] = []  # (depth, name) of each opened range
        self.depth = 0
        self.captures = 0

    def push(self, name: str) -> None:
        self.ranges.append((self.depth, name))
        self.depth += 1

    def pop(self) -> None:
        self.depth -= 1

    def start_capture(self) -> None:
        self.captures += 1


# --- benchmark declaration and specifications


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"passes": ()}, "passes .* non-empty and unique"),
        ({"passes": ("run", "run")}, "passes .* non-empty and unique"),
        ({"specs": (FakeSpec("sort", passes=("other",)),)}, r"passes of 'sort' \(other\) must be some of run, check"),
        ({"specs": (FakeSpec("sort", passes=()),)}, r"passes of 'sort' \(none\)"),
        # the pass names key the errors of the results
        ({"passes": ("run", "")}, "pass name '' must be non-blank"),
        ({"passes": ("run", " ")}, "pass name ' ' must be non-blank"),
        ({"passes": ("run", "check\u00a0all")}, re.escape("pass name 'check\\xa0all' must be non-blank, printable")),
        ({"passes": ("run", "check\nall")}, r"pass name 'check\\nall' must be non-blank, printable"),
        ({"passes": ("run", "check ")}, "pass name 'check ' must be .* without parentheses or surrounding whitespace"),
        ({"passes": ("run", "check (fast)")}, r"pass name 'check \(fast\)' must be .* without parentheses"),
        (
            {"passes": ("run", _specs.SPEC_ERROR)},
            f"pass name {re.escape(repr(_specs.SPEC_ERROR))} must be .* other than",
        ),
    ],
)
def test_benchmark_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _benchmark_of(**kwargs)


@pytest.mark.parametrize(
    "name",
    [
        "",
        " ",
        " fast",
        "slow\t",
        "fa\nst",
        "fa\x00st",
        "fast\u00a0slow",
        "fast (other instance)",
        "slow)",
        _specs.SPEC_ERROR,
    ],
)
def test_implementation_name_validation(name):
    match = f"implementation name {re.escape(repr(name))} must be non-blank, printable, without parentheses"
    with pytest.raises(ValueError, match=match):
        Implementation(name, "Label")


def test_check_implementations():
    _specs.check_implementations(_implementations("fast", "slow"), ("run", "check"))
    _specs.check_implementations([], ("run",))
    with pytest.raises(ValueError, match="must be unique \\(repeated: fast\\)"):
        _specs.check_implementations(_implementations("fast", "slow", "fast"), ("run",))
    with pytest.raises(ValueError, match="must differ from the pass names \\(both: run\\)"):
        _specs.check_implementations(_implementations("fast", "run"), ("run", "check"))


def test_describe_parameters():
    parameters = {"batch size": 4096, "length": 8}
    assert _specs.describe_parameters(parameters) == "batch size 4096, length 8"
    assert _specs.describe_parameters(parameters, names=False) == "4096, 8"
    assert _specs.describe_parameters({}) == "" and _specs.describe_parameters({}, names=False) == ""


def test_session_defaults():
    class MinimalSession(Session):
        implementations = ()

    session = MinimalSession()
    session.synchronize()
    session.warm_up(1.0)
    session.release()
    assert session.memory() == {} and session.environment() == {} and session.capture_range() is None
    assert session.allocate_padding(Implementation("a", "A"), 256) is None


def test_platform_defaults():
    class MinimalPlatform(Platform):
        def open(self, args):
            return contextlib.nullcontext(FakeSession([]))

    platform, specs = MinimalPlatform(), [FakeSpec("sort"), FakeSpec("search")]
    # the selected specs are run as they are
    expanded = platform.expand(specs, argparse.Namespace())
    assert expanded == specs and expanded is not specs
    with platform.configure():
        pass
    parser = argparse.ArgumentParser()
    platform.add_arguments(parser, _cli.BENCHMARK)
    platform.validate(parser, argparse.Namespace(command=_cli.BENCHMARK))
    assert parser.parse_args([]) == argparse.Namespace()


# --- command line


def test_parse_args():
    platform = FakePlatform()
    benchmark = _benchmark_of(platform=platform)
    args = _cli.parse_args(["benchmark", "--lengths", "3", "4", "--select", "s*"], benchmark)
    assert (args.command, args.lengths, args.patterns) == ("benchmark", [3, 4], ["s*"])
    assert args.instance_sets == 2 and args.output_name == "algorithms" and args.flag is False
    # the platform adds the options of each command
    assert platform.commands == ["benchmark", "profile"] and args.reference is False
    assert platform.validated == ["benchmark"]
    args = _cli.parse_args(["profile"], benchmark)
    assert (args.passes, args.patterns, args.lengths) == (["run", "check"], None, [1, 2])
    assert not hasattr(args, "reference")
    # the profiled passes are reordered (and deduplicated) in the benchmark's order
    args = _cli.parse_args(["profile", "--passes", "check", "run", "check"], benchmark)
    assert args.passes == ["run", "check"]


@pytest.mark.parametrize(
    "argv, message",
    [
        (["benchmark", "--lengths", "0"], "--lengths must be positive"),
        (["profile", "--flag"], "--flag is not supported when profiling"),
        (["profile", "--passes", "other"], "invalid choice"),
        (["profile", "--reference"], "unrecognized arguments"),  # a benchmark-only platform option
    ],
)
def test_parse_args_validation(capsys, argv, message):
    with pytest.raises(SystemExit):
        _cli.parse_args(argv, _benchmark_of())
    assert message in capsys.readouterr().err


def test_parse_args_single_pass():
    benchmark = _benchmark_of(passes=("run",), specs=(FakeSpec("sort", passes=("run",)),))
    assert _cli.parse_args(["profile"], benchmark).passes == ["run"]
    with pytest.raises(SystemExit):
        _cli.parse_args(["profile", "--passes", "run"], benchmark)


def test_parse_args_help(capsys):
    with pytest.raises(SystemExit):
        _cli.parse_args(["benchmark", "--help"], _benchmark_of(list_names=True))
    help_text = capsys.readouterr().out
    assert "--lengths" in help_text and "--select PATTERN" in help_text and "--flag" in help_text
    assert "algorithm names: sort, search" in help_text  # the names are listed
    assert "Benchmark pure-Python algorithms." in help_text
    with pytest.raises(SystemExit):
        _cli.parse_args(["benchmark", "--help"], _benchmark_of())
    assert "algorithm names: sort" not in capsys.readouterr().out


def test_select_specs():
    specs = [FakeSpec("Sort"), FakeSpec("search"), FakeSpec("hash")]
    assert _cli.select_specs(specs, patterns=None) == specs
    # case-insensitive, shell-style patterns
    assert _cli.select_specs(specs, patterns=["S*"]) == specs[:2]
    assert _cli.select_specs(specs, patterns=["sort", "h*"]) == [specs[0], specs[2]]


# --- benchmark


def test_make_result():
    result = _benchmark.make_result(FakeSpec("sort", length=3))
    assert (result.name, result.passes, result.parameters) == ("sort", ("run", "check"), {"length": 3})
    assert not result.timings and not result.comparisons and not result.errors and not result.notes
    assert _benchmark.make_result(FakeSpec("sort")).parameters == {}


def test_make_builders():
    session = FakeSession(_implementations("fast", "slow"))
    builders = _benchmark.make_builders(FakeSpec("sort"), session=session, seed=5)
    assert list(builders) == ["fast", "slow"]
    assert set(builders["fast"]()) == {"run", "check"}
    with pytest.raises(ValueError, match="The runner of 'sort' has no check pass"):
        _benchmark.make_builders(FakeSpec("sort", missing=("check",)), session=session)["fast"]()
    # the implementation names key the results: they cannot repeat nor be a pass name of the spec
    with pytest.raises(ValueError, match="must be unique"):
        _benchmark.make_builders(FakeSpec("sort"), session=FakeSession(_implementations("fast", "fast")))
    with pytest.raises(ValueError, match="must differ from the pass names"):
        _benchmark.make_builders(FakeSpec("sort"), session=FakeSession(_implementations("fast", "check")))


def test_make_builders_context():
    contexts = []

    @dataclasses.dataclass(frozen=True)
    class ContextSpec(FakeSpec):
        def build(self, implementation, context):
            contexts.append(context)
            return super().build(implementation, context)

    session = FakeSession(_implementations("fast"))
    _benchmark.make_builders(ContextSpec("sort"), session=session, seed=5)["fast"]()
    assert contexts == [Context(seed=5, session=session)]


def _run(spec, session, **kwargs):
    return _benchmark.run_benchmark(spec, session=session, timing=TIMING, statistics=STATISTICS, **kwargs)


def test_run_benchmark():
    session = FakeSession(_implementations("fast", "slow", "slower"))
    result = _run(FakeSpec("sort", length=2), session)
    assert (result.name, result.passes, result.parameters) == ("sort", ("run", "check"), {"length": 2})
    assert not result.errors
    # the candidate is compared against each reference
    assert set(result.timings) == {"run", "check"}
    assert set(result.timings["run"]) == {"fast", "slow", "slower"}
    assert set(result.comparisons["run"]) == {"slow", "slower"}
    assert session.synchronizations > 0


def test_run_benchmark_rotates_build_orders():
    spec = FakeSpec("sort")
    _run(spec, FakeSession(_implementations("a", "b", "c")), instance_sets=3)
    assert spec.builds == ["a", "b", "c", "b", "c", "a", "c", "a", "b"]


def test_run_benchmark_passes():
    # the passes that the spec does not have are not timed
    result = _run(FakeSpec("sort"), FakeSession(_implementations("fast", "slow")), passes=["check", "other"])
    assert set(result.timings) == {"check"}


def test_run_benchmark_build_errors():
    # a reference that cannot be built has no comparisons
    result = _run(FakeSpec("sort", failing=("slow",)), FakeSession(_implementations("fast", "slow", "slower")))
    assert result.errors == {"slow": "RuntimeError: cannot build slow"}
    assert set(result.comparisons["run"]) == {"slower"}
    # without the candidate, nothing is timed
    result = _run(FakeSpec("sort", failing=("fast",)), FakeSession(_implementations("fast", "slow")))
    assert set(result.errors) == {"fast"} and not result.timings and not result.comparisons


def test_run_benchmark_validation():
    with pytest.raises(ValueError, match="at least one reference"):
        _run(FakeSpec("sort"), FakeSession(_implementations("fast")))
    with pytest.raises(ValueError, match="instance sets must be positive"):
        _run(FakeSpec("sort"), FakeSession(_implementations("fast", "slow")), instance_sets=0)
    # the implementation names key the results: nothing is built
    spec = FakeSpec("sort")
    with pytest.raises(ValueError, match="must be unique"):
        _run(spec, FakeSession(_implementations("fast", "fast")))
    with pytest.raises(ValueError, match="must differ from the pass names"):
        _run(spec, FakeSession(_implementations("fast", "run")))
    assert not spec.builds


def test_run_benchmark_randomized_placement():
    session = FakeSession(_implementations("fast", "slow"))
    _run(FakeSpec("sort"), session, instance_sets=2, randomize_placement=True)
    # a padding block before building each instance, in the build orders
    assert [name for name, _ in session.paddings] == ["fast", "slow", "slow", "fast"]
    assert all(size > 0 and size % 256 == 0 for _, size in session.paddings)
    session = FakeSession(_implementations("fast", "slow"))
    _run(FakeSpec("sort"), session)
    assert not session.paddings


def test_run_benchmark_memory_limit(monkeypatch):
    monkeypatch.setattr(_benchmark, "container_memory", lambda: None)
    # no free memory for another instance set (beyond the reserve)
    session = FakeSession(_implementations("fast", "slow"), memory={"device": (0, 8 << 30)})
    spec = FakeSpec("sort")
    result = _run(spec, session, instance_sets=3)
    assert len(result.notes) == 1 and result.notes[0].startswith("built 1 of 3 instance sets")
    assert "free device memory" in result.notes[0]
    assert spec.builds == ["fast", "slow"]


def test_memory_info(monkeypatch):
    session = FakeSession(_implementations("fast"), memory={"device": (1, 2)})
    monkeypatch.setattr(_benchmark, "container_memory", lambda: (3, 4))
    assert _benchmark.memory_info(session) == {"device": (1, 2), "container": (3, 4)}
    monkeypatch.setattr(_benchmark, "container_memory", lambda: None)
    assert _benchmark.memory_info(session) == {"device": (1, 2)}


# --- profiling


def _profile(spec, session, *, iterations=1, **kwargs):
    profiler = RecordingProfiler()
    result = _profiling.run_profile(spec, session=session, profiler=profiler, iterations=iterations, **kwargs)
    return result, profiler


def test_spec_label():
    assert _profiling.spec_label(FakeSpec("sort", length=4)) == "sort [4]"
    assert _profiling.spec_label(FakeSpec("sort")) == "sort"

    @dataclasses.dataclass(frozen=True)
    class TwoParameterSpec(FakeSpec):
        @property
        def parameters(self):
            return {"length": 4, "keys": 2}

    assert _profiling.spec_label(TwoParameterSpec("sort")) == "sort [4, 2]"


def test_run_profile():
    spec = FakeSpec("sort", length=4)
    result, profiler = _profile(spec, FakeSession(_implementations("fast", "slow")), iterations=2)
    assert not result.errors and not result.timings and profiler.captures == 1
    assert result.parameters == {"length": 4}
    # the candidate alone: the references are never built
    assert spec.builds == ["fast"]
    # the passes in order, each iteration in its range
    ranges = [(1, f"sort [4] / fast / {pass_}") for pass_ in ("run", "check") for _ in range(2)]
    assert profiler.ranges == [(0, "sort [4]"), *ranges]
    assert profiler.depth == 0


def test_run_profile_without_parameters_and_selected_passes():
    _, profiler = _profile(FakeSpec("sort"), FakeSession(_implementations("fast")), passes=["check"])
    assert profiler.ranges == [(0, "sort"), (1, "sort / fast / check")]


def test_run_profile_no_applicable_pass():
    spec = FakeSpec("sort")
    result, profiler = _profile(spec, FakeSession(_implementations("fast")), passes=["other"])
    assert result.notes == ["no pass to profile (the passes of the spec are: run, check)"]
    assert not profiler.ranges and not spec.builds


def test_run_profile_errors():
    @dataclasses.dataclass(frozen=True)
    class FailingPassSpec(FakeSpec):
        def build(self, implementation, context):
            runner = dict(super().build(implementation, context))
            if implementation.name == "fast":
                runner["check"] = lambda: 1 / 0
            return runner

    # a failing pass: the other passes are still profiled, and the ranges closed
    session = FakeSession(_implementations("fast", "slow"))
    result, profiler = _profile(FailingPassSpec("sort", failing=("slow",)), session)
    assert result.errors == {"fast (check)": "ZeroDivisionError: division by zero"}
    # (the failing warmup call, before the iteration ranges, opens no range)
    assert profiler.ranges == [(0, "sort"), (1, "sort / fast / run")]
    assert profiler.depth == 0
    # a candidate that cannot be built: nothing is profiled
    result, profiler = _profile(FakeSpec("sort", failing=("fast",)), session)
    assert result.errors == {"fast": "RuntimeError: cannot build fast"}
    assert profiler.ranges == [(0, "sort")] and profiler.depth == 0


def test_run_profile_validation():
    session = FakeSession(_implementations("fast"))
    with pytest.raises(ValueError, match="iterations must be positive"):
        _profile(FakeSpec("sort"), session, iterations=0)
    with pytest.raises(ValueError, match="at least one profiled pass"):
        _profile(FakeSpec("sort"), session, passes=[])
    # invalid implementation names are raised (not reported as build errors of the candidate): nothing is built
    spec = FakeSpec("sort")
    with pytest.raises(ValueError, match="must be unique"):
        _profile(spec, FakeSession(_implementations("fast", "fast")))
    with pytest.raises(ValueError, match="must differ from the pass names"):
        _profile(spec, FakeSession(_implementations("check")))
    assert not spec.builds


@pytest.fixture
def nvtx(monkeypatch):
    calls = []
    module = types.SimpleNamespace(
        push_range=lambda name: calls.append(("push", name)), pop_range=lambda: calls.append(("pop",))
    )
    monkeypatch.setitem(sys.modules, "nvtx", module)
    return calls


def test_nsys_profiler_capture(nvtx, monkeypatch, capsys):
    monkeypatch.setenv("NSYS_PROFILING_SESSION_ID", "1")
    calls = []
    with _profiling.NsysProfiler(capture=(lambda: calls.append("start"), lambda: calls.append("stop"))) as profiler:
        with profiler.capture(), profiler.range("a"):
            pass
    assert calls == ["start", "stop"] and nvtx == [("push", "a"), ("pop",)]
    assert capsys.readouterr().err == ""


def test_nsys_profiler_without_capture(nvtx, monkeypatch, capsys):
    monkeypatch.delenv("NSYS_PROFILING_SESSION_ID", raising=False)
    with _profiling.NsysProfiler() as profiler:
        with profiler.capture(), profiler.range("a"):
            pass
    err = capsys.readouterr().err
    assert "nsys profile --trace=nvtx,osrt" in err and "there are no capture ranges" in err
    assert nvtx == [("push", "a"), ("pop",)]


def test_nsys_profiler_session_not_started():
    with pytest.raises(RuntimeError, match="not started"):
        _profiling.NsysProfiler().push("a")


# --- main


def test_main_list(capsys):
    platform = FakePlatform()
    # the selected (unexpanded) names, one per line
    assert _main.main(["benchmark", "--list", "--lengths", "1", "2", "3"], _benchmark_of(platform=platform)) == 0
    assert capsys.readouterr().out.splitlines() == ["sort", "search"]
    assert platform.configured == 1 and not platform.sessions
    assert _main.main(["benchmark", "--list", "--select", "none"], _benchmark_of()) == 1
    assert "No algorithm matches the selection" in capsys.readouterr().err


def test_main_benchmark_reports(tmp_path, capsys):
    platform = FakePlatform()
    argv = ["benchmark", *FAST_TIMING_ARGS, "--format", "markdown", "json", "--output-dir", str(tmp_path / "out")]
    assert _main.main(argv, _benchmark_of(platform=platform)) == 0
    markdown = (tmp_path / "out" / "algorithms.md").read_text()
    assert markdown.startswith("# Fast algorithms benchmark")
    # the parameters of the expanded specs are columns of a single table
    assert markdown.count("| Algorithm | Length | Run vs Slow | Check vs Slow |") == 1
    assert "- **Machine:** fake" in markdown
    data = json.loads((tmp_path / "out" / "algorithms.json").read_text())
    metadata = data["metadata"]
    assert metadata["implementations"] == [{"name": "fast", "label": "Fast"}, {"name": "slow", "label": "Slow"}]
    assert (metadata["passes"], metadata["item_label"]) == (["run", "check"], "algorithm")
    # the selected specs expanded by the platform, in order
    names = [(result["name"], result["parameters"]) for result in data["results"]]
    assert names == [
        ("sort", {"length": 1}),
        ("sort", {"length": 2}),
        ("search", {"length": 1}),
        ("search", {"length": 2}),
    ]
    # one release per run spec, and the device warmup
    session = platform.sessions[0]
    assert session.releases == 4 and session.warmups[0] == 0.0
    # the progress log names the specs and their parameters
    err = capsys.readouterr().err
    assert "sort (length 2)" in err and "algorithms:" not in err


def test_main_report_formatting_failure(monkeypatch, tmp_path, capsys):
    # a report that cannot be formatted does not prevent the other ones, but fails the run
    def fail(results, metadata):
        raise ValueError("unformattable")

    monkeypatch.setitem(_main.FORMATS, "markdown", (".md", fail))
    argv = ["benchmark", *FAST_TIMING_ARGS, "--lengths", "1", "--format", "markdown", "json"]
    argv += ["--output-dir", str(tmp_path)]
    assert _main.main(argv, _benchmark_of(platform=FakePlatform())) == 1
    assert not (tmp_path / "algorithms.md").exists() and (tmp_path / "algorithms.json").exists()
    assert "Unable to format the markdown report: ValueError: unformattable" in capsys.readouterr().err


@pytest.mark.parametrize(
    "failing, optional, fail_on_errors, status",
    [
        ((), (), True, 0),
        (("slow",), (), True, 1),  # a required reference
        (("slow",), (), False, 0),  # errors do not fail
        (("opt",), ("opt",), True, 0),  # an optional reference, with a required one
        (("fast",), ("opt",), True, 1),  # the candidate
    ],
)
def test_main_exit_status(tmp_path, failing, optional, fail_on_errors, status):
    platform = FakePlatform(_implementations("fast", "slow", "opt", optional=optional))
    spec = FakeSpec("sort", failing=failing)
    benchmark = _benchmark_of(specs=(spec,), platform=platform, fail_on_errors=fail_on_errors)
    argv = ["benchmark", *FAST_TIMING_ARGS, "--lengths", "1", "--output-dir", str(tmp_path)]
    assert _main.main(argv, benchmark) == status


def test_main_exit_status_optional_only_reference(tmp_path):
    # the errors of an optional reference fail without another reference (its comparisons are missing)
    platform = FakePlatform(_implementations("fast", "opt", optional=("opt",)))
    benchmark = _benchmark_of(specs=(FakeSpec("sort", failing=("opt",)),), platform=platform, fail_on_errors=True)
    argv = ["benchmark", *FAST_TIMING_ARGS, "--lengths", "1", "--output-dir", str(tmp_path)]
    assert _main.main(argv, benchmark) == 1


def test_main_profile(monkeypatch, capsys):
    profilers = []

    def make_profiler(capture=None):
        profilers.append(RecordingProfiler())
        return profilers[-1]

    monkeypatch.setattr(_main, "NsysProfiler", make_profiler)
    argv = ["profile", "--lengths", "3", "--passes", "run", "--profile-iterations", "1", "--device-warmup", "0"]
    # the candidate alone, with or without references in the session
    for implementations in (_implementations("fast"), _implementations("fast", "slow")):
        benchmark = _benchmark_of(specs=(FakeSpec("sort"),), platform=FakePlatform(implementations))
        assert _main.main(argv, benchmark) == 0
        assert profilers[-1].ranges == [(0, "sort [3]"), (1, "sort [3] / fast / run")]
    captured = capsys.readouterr()
    assert "Profiled 1 algorithm specs" in captured.err and captured.out == ""  # no report


def test_main_profile_never_builds_references(monkeypatch):
    built = []

    class RecordingPlatform(FakePlatform):
        def expand(self, specs, args):
            # the expanded specs record their builds in a shared list
            return [dataclasses.replace(spec, length=1, builds=built) for spec in specs]

    monkeypatch.setattr(_main, "NsysProfiler", lambda capture=None: RecordingProfiler())
    platform = RecordingPlatform(_implementations("fast", "slow", "slower"))
    argv = ["profile", "--profile-iterations", "1", "--device-warmup", "0"]
    assert _main.main(argv, _benchmark_of(platform=platform)) == 0
    assert built == ["fast", "fast"]


def test_main_profiler_failure(monkeypatch, capsys):
    def make_profiler(capture=None):
        raise RuntimeError("no profiler")

    monkeypatch.setattr(_main, "NsysProfiler", make_profiler)
    assert _main.main(["profile", "--device-warmup", "0"], _benchmark_of()) == 1
    assert "Unable to start the nsys profiling session: no profiler" in capsys.readouterr().err


def test_main_session_failures(capsys):
    argv = ["benchmark", "--device-warmup", "0"]
    assert _main.main(argv, _benchmark_of(platform=FakePlatform(fail_open=True))) == 1
    assert "Unable to open the session: cannot open" in capsys.readouterr().err
    # a benchmark needs a reference
    assert _main.main(argv, _benchmark_of(platform=FakePlatform(_implementations("fast")))) == 1
    assert "at least one reference" in capsys.readouterr().err
    # and profiling needs a candidate
    assert _main.main(["profile", "--device-warmup", "0"], _benchmark_of(platform=FakePlatform([]))) == 1
    assert "There is no implementation to profile" in capsys.readouterr().err
    # the implementation names key the errors of the results, as the pass names do
    platform = FakePlatform(_implementations("fast", "fast"))
    assert _main.main(argv, _benchmark_of(platform=platform)) == 1
    assert "Invalid implementations: The implementation names must be unique" in capsys.readouterr().err
    platform = FakePlatform(_implementations("fast", "check"))
    assert _main.main(["profile", "--device-warmup", "0"], _benchmark_of(platform=platform)) == 1
    assert "must differ from the pass names (both: check)" in capsys.readouterr().err
    assert not platform.sessions[0].warmups  # nothing is run
