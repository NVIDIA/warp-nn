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

"""
Benchmark the optimization step of the Warp-NN optimizers against their PyTorch counterparts (fused implementations)
and against a baseline Warp-NN implementation (by default, the ``develop`` branch).

Each optimizer configuration (e.g. Adam with gradient clipping) updates the parameters of representative models (from
a small policy to a large MLP), whose gradients are fixed: only the optimization step is measured (including the
gradient clipping, if any). The reports have a single ``Step`` pass and no batch size (the cost of a step depends on
the parameters, which the benchmark names state).

Usage from the repository root::

    python -m perf.optimizers benchmark --format markdown html --output-dir benchmark-results
    python perf/optimizers.py benchmark --cuda-graph --categories Adam AdamW
    python -m perf.optimizers profile --optimizers "Adam*large*"  # profile instead of benchmarking

The benchmarked optimizers (configurations and parameter layouts) are defined in the :py:mod:`perf.specs.optimizers`
package.
"""

from __future__ import annotations

import pathlib
import sys


if __package__ in (None, ""):  # run as a script (python perf/optimizers.py)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    __package__ = "perf"

from ._impl import _cli, _main
from .specs.optimizers import LABELS, SPECS


def main(argv: list[str] | None = None) -> int:
    """Benchmark the optimizers and write the reports, or profile them (``profile`` command); return a failure status
    if any optimizer cannot be measured.

    :param argv: The command line arguments (without the program name), or None to use ``sys.argv``.

    :return: The exit status.
    """
    return _main.main(
        argv,
        specs=SPECS,
        output_name="optimizers",
        parse_args=_cli.parse_optimizers_args,
        fail_on_errors=True,
        labels=LABELS,
    )


if __name__ == "__main__":
    sys.exit(main())
