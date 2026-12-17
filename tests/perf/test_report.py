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

import pytest

import csv
import dataclasses
import io
import json

from perf._impl import _report
from perf._impl._benchmark import Result
from perf._impl._timing import Comparison, Summary


IMPLEMENTATIONS = [
    {"name": "current", "label": "warp-nn"},
    {"name": "torch", "label": "PyTorch"},
    {"name": "baseline", "label": "develop"},
]
METADATA = {
    "title": "warp-nn modules benchmark",
    "date": "2026-10-03T00:00:00+00:00",
    "implementations": IMPLEMENTATIONS,
    "environment": {"GPU": "GPU model (sm_89)", "CPU": "CPU model, 8 logical cores", "Baseline": "develop (def)"},
    "passes": ["forward", "backward"],
    "item_label": "module",
    "confidence": 0.95,
    "min_effect": 0.02,
    "timing": "30 interleaved samples",
}
BOTH = ("forward", "backward")


def _summary(median: float) -> Summary:
    return Summary(median=median, q1=0.9 * median, q3=1.1 * median, samples=30, iterations=10)


def _comparison(speedup: float, significant: bool = True) -> Comparison:
    return Comparison(speedup=speedup, ci_low=0.95 * speedup, ci_high=1.05 * speedup, significant=significant)


def _results() -> list[Result]:
    linear_1 = Result("Linear", BOTH, {"batch size": 1})
    linear_1.timings = {
        "forward": {"current": _summary(10e-6), "torch": _summary(20e-6), "baseline": _summary(10e-6)},
        "backward": {"current": _summary(40e-6), "torch": _summary(20e-6)},
    }
    linear_1.comparisons = {
        "forward": {"torch": _comparison(2.0), "baseline": _comparison(1.004, significant=False)},
        "backward": {"torch": _comparison(0.5)},
    }
    linear_1.errors = {"baseline": "AttributeError: <missing>"}
    linear_4096 = Result("Linear", BOTH, {"batch size": 4096})
    linear_4096.timings = {"forward": {"current": _summary(2e-3), "torch": _summary(1e-3)}}
    linear_4096.comparisons = {"forward": {"torch": _comparison(0.5)}}
    linear_4096.notes = ["built 1 of 2 instance sets: another one needs 9.0 GiB of free device memory"]
    bitwise = Result("BitwiseAnd", ("forward",), {"batch size": 1})
    bitwise.timings = {"forward": {"current": _summary(10e-6), "torch": _summary(10e-6)}}
    bitwise.comparisons = {"forward": {"torch": _comparison(1.0, significant=False)}}
    relu = Result("ReLU", BOTH, {"batch size": 1})
    return [linear_1, linear_4096, bitwise, relu]


def test_format_time():
    assert _report.format_time(12.34e-6) == "12.3 µs"
    assert _report.format_time(1.5e-3) == "1.50 ms"
    assert _report.format_time(2.0) == "2.00 s"
    # rounding up to the next unit
    assert _report.format_time(0.99996e-3) == "1.00 ms"


def test_make_cell_states():
    linear, _, bitwise, relu = _results()
    faster = _report.make_cell(linear, "forward", "torch", METADATA)
    assert (faster.text, faster.state) == ("2.00x", "faster")
    # the timings are named after the labels of the implementations
    assert "warp-nn: 10.0 µs" in faster.details and "PyTorch: 20.0 µs" in faster.details
    assert "95% CI [1.900, 2.100]" in faster.details and "n=30" in faster.details
    linear.comparisons["forward"]["torch"] = dataclasses.replace(_comparison(2.0), strata=(1.9, 2.1))
    assert "per instance set: 1.900x, 2.100x" in _report.make_cell(linear, "forward", "torch", METADATA).details
    same = _report.make_cell(linear, "forward", "baseline", METADATA)
    assert (same.text, same.state) == ("1.00x ~", "same")
    assert "develop: 10.0 µs" in same.details
    slower = _report.make_cell(linear, "backward", "torch", METADATA)
    assert (slower.text, slower.state) == ("0.50x", "slower")
    not_available = _report.make_cell(linear, "backward", "baseline", METADATA)
    assert (not_available.text, not_available.state) == ("n/a", "na")
    assert "AttributeError" in not_available.details
    # a pass that the spec does not have
    not_applicable = _report.make_cell(bitwise, "backward", "torch", METADATA)
    assert (not_applicable.text, not_applicable.state, not_applicable.details) == ("—", "none", "not applicable")
    assert _report.make_cell(relu, "forward", "torch", METADATA).state == "na"


def test_make_cell_candidate_errors():
    # the errors of the candidate make the cells of all its references unavailable
    result = Result("Linear", BOTH)
    result.errors = {"current": "RuntimeError: failure"}
    cell = _report.make_cell(result, "forward", "torch", METADATA)
    assert (cell.text, cell.details) == ("n/a", "RuntimeError: failure")


def test_to_markdown():
    report = _report.to_markdown(_results(), METADATA)
    lines = report.splitlines()
    assert lines[0] == "# warp-nn modules benchmark"
    # a single table, with a column per parameter
    header = (
        "| Module | Batch size | Forward vs PyTorch | Backward vs PyTorch | Forward vs develop | Backward vs develop |"
    )
    assert lines.count(header) == 1
    # the results in their order, and the name only in the first row of consecutive results of the same name
    assert "| **Linear** | 1 | 🟢 2.00x | 🔴 0.50x | ⚪ 1.00x ~ | n/a |" in lines
    assert "|  | 4096 | 🔴 0.50x | n/a | n/a | n/a |" in lines
    assert "| **BitwiseAnd** | 1 | ⚪ 1.00x ~ | — | n/a | — |" in lines
    assert lines.index("| **Linear** | 1 | 🟢 2.00x | 🔴 0.50x | ⚪ 1.00x ~ | n/a |") < lines.index(
        "| **ReLU** | 1 | n/a | n/a | n/a | n/a |"
    )
    # a single table: no other section than the errors and the notes
    assert not [line for line in lines if line.startswith("## ") and line not in ("## Errors", "## Notes")]
    assert "🟢 significantly faster, 🔴 significantly slower, ⚪ no significant difference." in report
    # the legend is named after the implementations, and explains the not applicable cells with several passes
    assert "Speedup of warp-nn = reference time / warp-nn time, where the reference (PyTorch or develop)" in report
    assert "`—`: not applicable (the module has no such pass)." in report
    # the environment lines first (in their order), then the date and the timing
    assert lines[2:7] == [
        "- **GPU:** GPU model (sm_89)",
        "- **CPU:** CPU model, 8 logical cores",
        "- **Baseline:** develop (def)",
        "- **Date:** 2026-10-03T00:00:00+00:00",
        "- **Timing:** 30 interleaved samples",
    ]
    assert "## Errors" in report and "Linear (batch size 1), baseline: `AttributeError: <missing>`" in report


def test_to_markdown_without_environment():
    for metadata in ({**METADATA, "environment": {}}, {k: v for k, v in METADATA.items() if k != "environment"}):
        lines = _report.to_markdown(_results()[:1], metadata).splitlines()
        assert lines[2].startswith("- **Date:**")


def test_parameter_columns():
    # specs with different parameters: a column per parameter name (in their order of appearance), empty if a spec
    # does not have it
    first = Result("sort", ("forward",), {"length": 10})
    second = Result("hash", ("forward",), {"keys": 5, "length": 20})
    third = Result("noop", ("forward",))
    results = [first, second, third]
    report = _report.to_markdown(results, METADATA)
    assert "| Module | Length | Keys | Forward vs PyTorch |" in report
    assert "| **sort** | 10 |  | n/a |" in report and "| **hash** | 20 | 5 | n/a |" in report
    assert "| **noop** |  |  | n/a |" in report
    html = _report.to_html(results, METADATA)
    assert "<th>Length</th><th>Keys</th>" in html.replace("\n", "")
    rows = list(csv.DictReader(io.StringIO(_report.to_csv(results, METADATA))))
    assert list(rows[0])[:4] == ["name", "length", "keys", "pass"]
    assert [(row["name"], row["length"], row["keys"]) for row in rows] == [
        ("sort", "10", ""),
        ("hash", "20", "5"),
        ("noop", "", ""),
    ]
    data = json.loads(_report.to_json(results, METADATA))["results"]
    assert [result["parameters"] for result in data] == [{"length": 10}, {"keys": 5, "length": 20}, {}]
    # several parameters in the locations of the errors and notes
    second.errors = {"torch": "RuntimeError: failure"}
    assert "- hash (keys 5, length 20), torch: `RuntimeError: failure`" in _report.to_markdown(results, METADATA)


def test_single_reference():
    # e.g. only the baseline: its columns only, in all the formats
    metadata = {**METADATA, "implementations": [IMPLEMENTATIONS[0], IMPLEMENTATIONS[2]]}
    result = _results()[0]
    result.timings = {pass_: {k: v for k, v in t.items() if k != "torch"} for pass_, t in result.timings.items()}
    result.comparisons = {
        pass_: {k: v for k, v in c.items() if k != "torch"} for pass_, c in result.comparisons.items()
    }
    report = _report.to_markdown([result], metadata)
    assert "| Module | Batch size | Forward vs develop | Backward vs develop |" in report
    assert "vs PyTorch" not in report and "(develop) is 1x" in report
    html = _report.to_html([result], metadata)
    assert "Forward vs develop" in html and "vs PyTorch" not in html
    rows = list(csv.DictReader(io.StringIO(_report.to_csv([result], metadata))))
    assert "torch_median_us" not in rows[0] and "speedup_vs_torch" not in rows[0]
    assert float(rows[0]["speedup_vs_baseline"]) == pytest.approx(1.004)


def test_other_implementations():
    # any implementations: named after their labels, with the CSV columns named after their names
    metadata = {
        **METADATA,
        "implementations": [{"name": "fast", "label": "Fast"}, {"name": "slow", "label": "Slow"}],
        "passes": ["run"],
        "item_label": "algorithm",
    }
    result = Result("sort", ("run",), {"length": 1000})
    result.timings = {"run": {"fast": _summary(1e-6), "slow": _summary(3e-6)}}
    result.comparisons = {"run": {"slow": _comparison(3.0)}}
    report = _report.to_markdown([result], metadata)
    assert "| Algorithm | Length | Run vs Slow |" in report and "| **sort** | 1000 | 🟢 3.00x |" in report
    assert "Speedup of Fast = reference time / Fast time, where the reference (Slow)" in report
    # a single pass: no not applicable legend
    assert "not applicable" not in report
    rows = list(csv.DictReader(io.StringIO(_report.to_csv([result], metadata))))
    assert float(rows[0]["fast_median_us"]) == pytest.approx(1.0)
    assert float(rows[0]["speedup_vs_slow"]) == pytest.approx(3.0)


def test_notes():
    note = "built 1 of 2 instance sets: another one needs 9.0 GiB of free device memory"
    markdown = _report.to_markdown(_results(), METADATA)
    assert f"## Notes\n\n- Linear (batch size 4096): {note}" in markdown
    html = _report.to_html(_results(), METADATA)
    assert "<h2>Notes</h2>" in html and f"<li>Linear (batch size 4096): {note}</li>" in html
    results = json.loads(_report.to_json(_results(), METADATA))["results"]
    assert [result["notes"] for result in results] == [[], [note], [], []]
    rows = list(csv.DictReader(io.StringIO(_report.to_csv(_results(), METADATA))))
    assert {row["notes"] for row in rows if row["batch size"] == "4096"} == {note}
    # without notes, no section
    results = [result for result in _results() if not result.notes]
    assert "## Notes" not in _report.to_markdown(results, METADATA)
    assert "<h2>Notes</h2>" not in _report.to_html(results, METADATA)


def test_to_json():
    data = json.loads(_report.to_json(_results(), METADATA))
    assert data["metadata"] == METADATA
    linear = data["results"][0]
    assert (linear["name"], linear["parameters"], linear["passes"]) == (
        "Linear",
        {"batch size": 1},
        ["forward", "backward"],
    )
    assert linear["timings"]["forward"]["torch"]["median_us"] == pytest.approx(20.0)
    assert linear["comparisons"]["forward"]["baseline"]["significant"] is False
    assert linear["errors"] == {"baseline": "AttributeError: <missing>"}
    assert data["results"][2]["passes"] == ["forward"]


def test_to_csv():
    rows = list(csv.DictReader(io.StringIO(_report.to_csv(_results(), METADATA))))
    assert list(rows[0])[:3] == ["name", "batch size", "pass"]
    # one row per item, parameters and applicable pass (no backward pass for the specs without it)
    assert [(row["name"], row["batch size"], row["pass"]) for row in rows] == [
        ("Linear", "1", "forward"),
        ("Linear", "1", "backward"),
        ("Linear", "4096", "forward"),
        ("Linear", "4096", "backward"),
        ("BitwiseAnd", "1", "forward"),
        ("ReLU", "1", "forward"),
        ("ReLU", "1", "backward"),
    ]
    assert float(rows[0]["current_median_us"]) == pytest.approx(10.0)
    assert float(rows[0]["speedup_vs_torch"]) == pytest.approx(2.0)
    assert rows[0]["significant_vs_baseline"] == "False"
    assert rows[1]["baseline_median_us"] == "" and rows[1]["speedup_vs_baseline"] == ""
    assert "AttributeError" in rows[0]["errors"]


def test_to_csv_parameter_named_as_another_column():
    # a parameter named as another column is prefixed, rather than overwriting (or duplicating) it
    results = [Result("hash", ("forward",), {"pass": 3, "keys": 5})]
    rows = list(csv.DictReader(io.StringIO(_report.to_csv(results, METADATA))))
    assert list(rows[0])[:4] == ["name", "parameter pass", "keys", "pass"]
    assert (rows[0]["parameter pass"], rows[0]["keys"], rows[0]["pass"]) == ("3", "5", "forward")


def test_to_json_parameter_values_not_representable():
    # parameter values that JSON cannot represent (e.g. other numeric types) are written as strings
    class Value:
        def __str__(self) -> str:
            return "value"

    data = json.loads(_report.to_json([Result("hash", ("forward",), {"keys": Value()})], METADATA))
    assert data["results"][0]["parameters"] == {"keys": "value"}


def test_to_html():
    report = _report.to_html(_results(), METADATA)
    assert report.startswith("<!DOCTYPE html>")
    assert "<title>warp-nn modules benchmark</title>" in report
    assert '<td class="name" rowspan="2">Linear</td>' in report
    assert "<th>Batch size</th>" in report and report.count("<table>") == 1
    assert 'class="num faster"' in report and 'class="num slower"' in report and 'class="num same"' in report
    assert "<tr><td><b>GPU</b></td><td>GPU model (sm_89)</td></tr>" in report
    # escaped content
    assert "&lt;missing&gt;" in report and "<missing>" not in report


def test_default_title_and_item_label():
    metadata = {key: value for key, value in METADATA.items() if key not in ("title", "item_label")}
    report = _report.to_markdown(_results(), metadata)
    assert report.startswith("# Benchmark\n") and "| Name | Batch size |" in report
    assert "<title>Benchmark</title>" in _report.to_html(_results(), metadata)


def test_formats():
    assert set(_report.FORMATS) == {"markdown", "json", "csv", "html"}
    for extension, formatter in _report.FORMATS.values():
        assert extension.startswith(".")
        assert formatter(_results(), METADATA)


# metadata of a benchmark with a single "step" pass, whose specs have no parameters (e.g. the optimizers)
STEP_METADATA = {**METADATA, "passes": ["step"], "item_label": "optimizer"}


def _step_results() -> list[Result]:
    sgd = Result("SGD, tiny", ("step",))
    sgd.timings = {"step": {"current": _summary(10e-6), "torch": _summary(20e-6)}}
    sgd.comparisons = {"step": {"torch": _comparison(2.0)}}
    sgd.errors = {"baseline": "AttributeError: <missing>"}
    sgd.notes = ["a note"]
    adamw = Result("AdamW, tiny", ("step",))
    return [sgd, adamw]


def test_to_markdown_single_pass_without_parameters():
    report = _report.to_markdown(_step_results(), STEP_METADATA)
    lines = report.splitlines()
    # the passes of the benchmark only, without parameter columns
    assert "| Optimizer | Step vs PyTorch | Step vs develop |" in lines
    assert "|:---|---:|---:|" in lines
    assert "| **SGD, tiny** | 🟢 2.00x | n/a |" in lines
    # errors and notes without parameters, and no not applicable legend with a single pass
    assert "- SGD, tiny, baseline: `AttributeError: <missing>`" in lines
    assert "- SGD, tiny: a note" in lines
    assert "Batch size" not in report and "batch size" not in report and "not applicable" not in report


def test_to_csv_without_parameters():
    rows = list(csv.DictReader(io.StringIO(_report.to_csv(_step_results(), STEP_METADATA))))
    assert list(rows[0])[:2] == ["name", "pass"]
    assert [(row["name"], row["pass"]) for row in rows] == [("SGD, tiny", "step"), ("AdamW, tiny", "step")]
    assert float(rows[0]["speedup_vs_torch"]) == pytest.approx(2.0)


def test_to_html_single_pass_without_parameters():
    report = _report.to_html(_step_results(), STEP_METADATA)
    assert "<th>Optimizer</th>" in report and "<th>Step vs PyTorch</th>" in report
    assert "Batch size" not in report and "Backward" not in report
    assert "<li>SGD, tiny, baseline: <code>AttributeError: &lt;missing&gt;</code></li>" in report
    assert "<li>SGD, tiny: a note</li>" in report


def test_capitalize():
    assert [_report._capitalize(text) for text in ("SGD", "AdamW", "layers", "")] == ["SGD", "AdamW", "Layers", ""]


def test_errors_keyed_by_pass():
    # e.g. a timing error, keyed by the pass name
    results = _step_results()
    results[0].errors = {"step": "RuntimeError: failure"}
    assert "- SGD, tiny, step: `RuntimeError: failure`" in _report.to_markdown(results, STEP_METADATA)
