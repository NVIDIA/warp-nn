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

"""Reports (Markdown, JSON, CSV and HTML) of the benchmark results.

The passes and the benchmarked items are named after the benchmark declaration (see :py:class:`_specs.Benchmark`),
given by the ``passes`` and ``item_label`` keys of the metadata, and
the implementations (the candidate first, then its references) by its ``implementations`` key (their names and
display names). The ``environment`` key describes the environment (display name and description of each line).
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

import csv
import dataclasses
import html
import io
import itertools
import json

from ._benchmark import Result
from ._specs import SPEC_ERROR, describe_parameters


NOT_APPLICABLE = "—"
NOT_AVAILABLE = "n/a"
NOT_SIGNIFICANT = "~"
# markers of the speedup cells in the Markdown report (which has no colors), by cell state
MARKDOWN_MARKERS = {"faster": "🟢", "slower": "🔴", "same": "⚪"}


@dataclasses.dataclass(frozen=True)
class Cell:
    """Speedup cell of the report table."""

    text: str
    """Displayed text."""

    state: str
    """One of: ``"faster"``, ``"slower"``, ``"same"`` (not significant), ``"na"`` (not available) and ``"none"``."""

    details: str = ""
    """Details (e.g. absolute timings and confidence interval)."""


def _labels(metadata: dict[str, Any]) -> dict[str, str]:
    # display name of each implementation, by name (the candidate first)
    return {implementation["name"]: implementation["label"] for implementation in metadata["implementations"]}


def _candidate(metadata: dict[str, Any]) -> str:
    return metadata["implementations"][0]["name"]


def _references(metadata: dict[str, Any]) -> list[str]:
    return [implementation["name"] for implementation in metadata["implementations"][1:]]


def _capitalize(text: str) -> str:
    # upper-case the first letter only, keeping the others (e.g. "SGD", "AdamW"), unlike str.capitalize
    return text[:1].upper() + text[1:]


def _passes(metadata: dict[str, Any]) -> list[str]:
    # reported passes, in order
    return list(metadata["passes"])


def _item_label(metadata: dict[str, Any]) -> str:
    return metadata.get("item_label") or "name"


def _location(result: Result) -> str:
    # benchmarked item and parameters of an error or note, e.g. "Linear (batch size 1)"
    parameters = describe_parameters(result.parameters)
    return f"{result.name} ({parameters})" if parameters else result.name


def _parameter_names(results: Iterable[Result]) -> list[str]:
    # display names of the parameters of the results, in their order of appearance (a column each)
    return list(dict.fromkeys(name for result in results for name in result.parameters))


def _columns(metadata: dict[str, Any]) -> list[tuple[str, str, str]]:
    # (pass, reference implementation, header) of each speedup column
    labels = _labels(metadata)
    passes = _passes(metadata)
    return [(pass_, ref, f"{_capitalize(pass_)} vs {labels[ref]}") for ref in _references(metadata) for pass_ in passes]


def _confidence(metadata: dict[str, Any]) -> str:
    return f"{100 * metadata.get('confidence', 0.95):g}%"


def format_time(seconds: float) -> str:
    """Format a duration with a suitable unit.

    :param seconds: The duration (in seconds).

    :return: The formatted duration.
    """
    if round(seconds * 1e6, 1) < 1000.0:
        return f"{seconds * 1e6:.1f} µs"
    if round(seconds * 1e3, 2) < 1000.0:
        return f"{seconds * 1e3:.2f} ms"
    return f"{seconds:.2f} s"


def make_cell(result: Result, pass_: str, reference: str, metadata: dict[str, Any]) -> Cell:
    """Create the speedup cell of the candidate implementation against a reference implementation.

    :param result: The benchmark result.
    :param pass_: The pass name.
    :param reference: The reference implementation.
    :param metadata: The report metadata.

    :return: The cell.
    """
    if pass_ not in result.passes:
        return Cell(NOT_APPLICABLE, "none", "not applicable")
    comparison = result.comparisons.get(pass_, {}).get(reference)
    if comparison is None:
        keys = (SPEC_ERROR, pass_, _candidate(metadata), reference)
        errors = [result.errors[key] for key in keys if key in result.errors]
        return Cell(NOT_AVAILABLE, "na", "; ".join(errors))
    text = f"{comparison.speedup:.2f}x"
    if not comparison.significant:
        state, text = "same", f"{text} {NOT_SIGNIFICANT}"
    else:
        state = "faster" if comparison.speedup > 1.0 else "slower"
    labels = _labels(metadata)
    timings = result.timings[pass_]
    details = ", ".join(
        f"{labels[name]}: {format_time(timings[name].median)} (IQR {format_time(timings[name].iqr)})"
        for name in (_candidate(metadata), reference)
    )
    if len(comparison.strata) > 1:
        details += "; per instance set: " + ", ".join(f"{value:.3f}x" for value in comparison.strata)
    details += f"; {_confidence(metadata)} CI [{comparison.ci_low:.3f}, {comparison.ci_high:.3f}]"
    details += f"; n={timings[_candidate(metadata)].samples}"
    return Cell(text, state, details)


def _group(results: Iterable[Result]) -> list[list[Result]]:
    # consecutive results of the same name (e.g. with different parameters), in the order of the results
    return [list(group) for _, group in itertools.groupby(results, key=lambda result: result.name)]


def _metadata_lines(metadata: dict[str, Any]) -> list[tuple[str, str]]:
    environment = [(str(key), str(value)) for key, value in (metadata.get("environment") or {}).items()]
    return [*environment, ("Date", metadata.get("date", "")), ("Timing", metadata.get("timing", ""))]


def _legend(metadata: dict[str, Any]) -> str:
    min_effect = 100 * metadata.get("min_effect", 0.02)
    labels = _labels(metadata)
    candidate = labels[_candidate(metadata)]
    references = " or ".join(labels[name] for name in _references(metadata))
    legend = (
        f"Speedup of {candidate} = reference time / {candidate} time, where the reference ({references}) is 1x: "
        f"> 1x means that {candidate} is faster. `{NOT_SIGNIFICANT}`: no "
        f"significant difference ({_confidence(metadata)} confidence interval includes 1x, the difference is "
        f"below {min_effect:g}%, or the instance sets disagree). `{NOT_AVAILABLE}`: not "
        "available (see errors)."
    )
    if len(_passes(metadata)) > 1:
        legend += f" `{NOT_APPLICABLE}`: not applicable (the {_item_label(metadata)} has no such pass)."
    return legend


def _notes(results: Iterable[Result]) -> list[tuple[str, str]]:
    # (location, note) of each note (see _location)
    return [(_location(result), note) for result in results for note in result.notes]


def _errors(results: Iterable[Result]) -> list[tuple[str, str, str]]:
    # (location, key, error) of each error (see _location), keyed by implementation or pass (e.g. a timing error)
    return [(_location(result), key, error) for result in results for key, error in result.errors.items()]


def _markdown_cell(cell: Cell) -> str:
    marker = MARKDOWN_MARKERS.get(cell.state)
    return f"{marker} {cell.text}" if marker else cell.text


def to_markdown(results: list[Result], metadata: dict[str, Any]) -> str:
    """Format the benchmark results as Markdown.

    :param results: The benchmark results.
    :param metadata: The report metadata.

    :return: The Markdown report.
    """
    columns = _columns(metadata)
    lines = [f"# {metadata.get('title', 'Benchmark')}", ""]
    lines += [f"- **{key}:** {value}" for key, value in _metadata_lines(metadata)]
    markers = (
        f"{MARKDOWN_MARKERS['faster']} significantly faster, {MARKDOWN_MARKERS['slower']} significantly slower, "
        f"{MARKDOWN_MARKERS['same']} no significant difference."
    )
    lines += ["", f"{_legend(metadata)} {markers}", ""]
    parameters = _parameter_names(results)
    headers = [_capitalize(_item_label(metadata)), *(_capitalize(name) for name in parameters)]
    headers += [header for _, _, header in columns]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|:---|" + "---:|" * (len(headers) - 1))
    for group in _group(results):
        for i, result in enumerate(group):
            cells = [f"**{result.name}**" if i == 0 else ""]
            cells += [str(result.parameters.get(name, "")) for name in parameters]
            cells += [_markdown_cell(make_cell(result, pass_, ref, metadata)) for pass_, ref, _ in columns]
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    errors = _errors(results)
    if errors:
        lines += ["## Errors", ""]
        lines += [
            # backticks would end the inline code span
            f"- {location}, {key}: `{error.replace('`', chr(39))}`"
            for location, key, error in errors
        ]
        lines.append("")
    notes = _notes(results)
    if notes:
        lines += ["## Notes", ""]
        lines += [f"- {location}: {note}" for location, note in notes]
        lines.append("")
    return "\n".join(lines)


def _to_dict(result: Result) -> dict[str, Any]:
    return {
        "name": result.name,
        "parameters": dict(result.parameters),
        "passes": list(result.passes),
        "timings": {
            pass_: {
                name: {
                    "median_us": 1e6 * summary.median,
                    "q1_us": 1e6 * summary.q1,
                    "q3_us": 1e6 * summary.q3,
                    "samples": summary.samples,
                    "iterations": summary.iterations,
                }
                for name, summary in timings.items()
            }
            for pass_, timings in result.timings.items()
        },
        "comparisons": {
            pass_: {reference: dataclasses.asdict(comparison) for reference, comparison in comparisons.items()}
            for pass_, comparisons in result.comparisons.items()
        },
        "errors": dict(result.errors),
        "notes": list(result.notes),
    }


def to_json(results: list[Result], metadata: dict[str, Any]) -> str:
    """Format the benchmark results as JSON (with the raw summary statistics).

    :param results: The benchmark results.
    :param metadata: The report metadata.

    :return: The JSON report.
    """
    # parameter values that JSON cannot represent (e.g. NumPy scalars) are written as strings
    document = {"metadata": metadata, "results": [_to_dict(result) for result in results]}
    return json.dumps(document, indent=2, default=str) + "\n"


def to_csv(results: list[Result], metadata: dict[str, Any]) -> str:
    """Format the benchmark results as CSV, with one row per benchmarked item (with its parameters, a column each, see
    :py:attr:`_specs.Spec.parameters`) and (applicable) pass.

    :param results: The benchmark results.
    :param metadata: The report metadata.

    :return: The CSV report.
    """
    names = [implementation["name"] for implementation in metadata["implementations"]]
    fields = ["name", "pass"]
    for name in names:
        fields += [f"{name}_median_us", f"{name}_q1_us", f"{name}_q3_us", f"{name}_samples", f"{name}_iterations"]
    for reference in _references(metadata):
        fields += [f"speedup_vs_{reference}", f"ci_low_vs_{reference}", f"ci_high_vs_{reference}"]
        fields += [f"significant_vs_{reference}"]
    fields += ["errors", "notes"]
    # a column per parameter, after the name (prefixed if its name is the one of another column, e.g. "pass")
    columns = {name: f"parameter {name}" if name in fields else name for name in _parameter_names(results)}
    fields[1:1] = columns.values()
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for result in results:
        for pass_ in _passes(metadata):
            if pass_ not in result.passes:
                continue
            row = {"name": result.name, "pass": pass_}
            row.update({columns[name]: value for name, value in result.parameters.items()})
            for name, summary in result.timings.get(pass_, {}).items():
                row[f"{name}_median_us"] = f"{1e6 * summary.median:.4f}"
                row[f"{name}_q1_us"] = f"{1e6 * summary.q1:.4f}"
                row[f"{name}_q3_us"] = f"{1e6 * summary.q3:.4f}"
                row[f"{name}_samples"] = summary.samples
                row[f"{name}_iterations"] = summary.iterations
            for reference, comparison in result.comparisons.get(pass_, {}).items():
                row[f"speedup_vs_{reference}"] = f"{comparison.speedup:.4f}"
                row[f"ci_low_vs_{reference}"] = f"{comparison.ci_low:.4f}"
                row[f"ci_high_vs_{reference}"] = f"{comparison.ci_high:.4f}"
                row[f"significant_vs_{reference}"] = comparison.significant
            row["errors"] = "; ".join(f"{key}: {error}" for key, error in result.errors.items())
            row["notes"] = "; ".join(result.notes)
            writer.writerow(row)
    return buffer.getvalue()


_HTML_STYLE = """
body { font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 2em; color: #1f2328; }
h1 { font-size: 1.6em; } h2 { font-size: 1.25em; margin-top: 1.6em; }
table { border-collapse: collapse; margin: 0.5em 0; font-size: 0.92em; }
th, td { border: 1px solid #d0d7de; padding: 4px 10px; }
th { background: #f6f8fa; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
td.name { font-weight: 600; vertical-align: top; }
td.faster { background: #dafbe1; color: #116329; font-weight: 600; }
td.slower { background: #ffebe9; color: #a40e26; font-weight: 600; }
td.same { color: #57606a; }
td.na, td.none { color: #8c959f; text-align: center; }
table.metadata td { border: none; padding: 2px 10px 2px 0; }
p.legend { color: #57606a; max-width: 60em; }
"""


def to_html(results: list[Result], metadata: dict[str, Any]) -> str:
    """Format the benchmark results as a standalone HTML page (e.g. to be exposed as a CI artifact).

    The speedup cells are color-coded (faster, slower or not significant),
    and their tooltips show the absolute timings and the confidence interval.

    :param results: The benchmark results.
    :param metadata: The report metadata.

    :return: The HTML report.
    """

    def escape(value: Any) -> str:
        return html.escape(str(value))

    columns = _columns(metadata)
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        f'<head><meta charset="utf-8"><title>{escape(metadata.get("title", "Benchmark"))}</title>',
        f"<style>{_HTML_STYLE}</style></head>",
        "<body>",
        f"<h1>{escape(metadata.get('title', 'Benchmark'))}</h1>",
        '<table class="metadata">',
    ]
    parts += [
        f"<tr><td><b>{escape(key)}</b></td><td>{escape(value)}</td></tr>" for key, value in _metadata_lines(metadata)
    ]
    parts += ["</table>", f'<p class="legend">{escape(_legend(metadata)).replace("`", "")}</p>']
    parameters = _parameter_names(results)
    parts += ["<table>", f"<thead><tr><th>{_capitalize(escape(_item_label(metadata)))}</th>"]
    parts += [f"<th>{_capitalize(escape(name))}</th>" for name in parameters]
    parts += [f"<th>{escape(header)}</th>" for _, _, header in columns]
    parts += ["</tr></thead>", "<tbody>"]
    for group in _group(results):
        for i, result in enumerate(group):
            row = "<tr>"
            if i == 0:
                row += f'<td class="name" rowspan="{len(group)}">{escape(result.name)}</td>'
            row += "".join(f'<td class="num">{escape(result.parameters.get(name, ""))}</td>' for name in parameters)
            for pass_, ref, _ in columns:
                cell = make_cell(result, pass_, ref, metadata)
                row += f'<td class="num {cell.state}" title="{escape(cell.details)}">{escape(cell.text)}</td>'
            parts.append(row + "</tr>")
    parts += ["</tbody>", "</table>"]
    errors = _errors(results)
    if errors:
        parts += ["<h2>Errors</h2>", "<ul>"]
        parts += [
            f"<li>{escape(location)}, {escape(key)}: <code>{escape(error)}</code></li>"
            for location, key, error in errors
        ]
        parts.append("</ul>")
    notes = _notes(results)
    if notes:
        parts += ["<h2>Notes</h2>", "<ul>"]
        parts += [f"<li>{escape(location)}: {escape(note)}</li>" for location, note in notes]
        parts.append("</ul>")
    parts += ["</body>", "</html>", ""]
    return "\n".join(parts)


# report formats: file extension and formatting function, by format name
FORMATS: dict[str, tuple[str, Callable[[list[Result], dict[str, Any]], str]]] = {
    "markdown": (".md", to_markdown),
    "json": (".json", to_json),
    "csv": (".csv", to_csv),
    "html": (".html", to_html),
}
