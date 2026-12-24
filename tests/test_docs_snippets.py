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

"""Run the documentation snippets (included in the docs via ``literalinclude``) and check that the README example
is a copy of the quickstart snippet."""

import pytest

import pathlib
import re
import subprocess
import sys

from .utilities import skip_if_device_unavailable


ROOT = pathlib.Path(__file__).parents[1]
SNIPPETS_DIR = ROOT / "docs" / "snippets"
SNIPPETS = sorted(SNIPPETS_DIR.glob("*.py"))
# marker placed right before the README.md code block that copies the quickstart snippet
README_MARKER = "<!-- copy of docs/snippets/quickstart.py (checked by tests/test_docs_snippets.py) -->"


def _quickstart_code() -> str:
    """Code of the quickstart snippet between its ``[quickstart-start]`` and ``[quickstart-end]`` markers."""
    text = (SNIPPETS_DIR / "quickstart.py").read_text()
    _, start, text = text.partition("# [quickstart-start]\n")
    code, end, _ = text.partition("# [quickstart-end]")
    assert start and end, "missing [quickstart-start] or [quickstart-end] marker in docs/snippets/quickstart.py"
    return code


def test_snippets_found():
    assert SNIPPETS, "no documentation snippets found"


# the snippets hard-code the "cuda" device
@pytest.mark.parametrize("snippet", SNIPPETS, ids=lambda path: path.name)
def test_snippet(snippet):
    skip_if_device_unavailable("cuda")
    # run each snippet in a new process, as a user would, so that no Warp state is shared with other tests
    # the timeout (generous, for a cold kernel cache) fails a hanging snippet before the CI job times out
    result = subprocess.run([sys.executable, str(snippet)], capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_readme_matches_quickstart():
    readme = (ROOT / "README.md").read_text()
    match = re.search(rf"{re.escape(README_MARKER)}\n```python\n(.*?)```", readme, re.DOTALL)
    assert match, f"no Python code block right after the {README_MARKER!r} marker in README.md"
    assert match.group(1) == _quickstart_code(), (
        "the README.md code block after the marker must be a copy of docs/snippets/quickstart.py "
        "(between its [quickstart-start] and [quickstart-end] markers)"
    )
