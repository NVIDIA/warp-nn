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

"""Benchmark the performance of the warp-nn modules (activations, layers and operators).

The forward and backward passes of the current warp-nn implementation (the working tree) are compared against
their PyTorch counterparts and against a baseline warp-nn implementation (by default, the ``develop`` branch),
for the batch sizes (number of environments) most commonly used in Isaac Lab tasks.

Usage (from the repository root)::

    python -m perf.modules benchmark [--cuda-graph] [--modules Linear "Conv*"] [--format markdown html] ...
    python -m perf.modules profile --modules Linear  # profile instead of benchmarking (under nsys profile)

Run with ``<command> --help`` (e.g. ``benchmark --help``) for all the options of a command.
"""

from __future__ import annotations

import pathlib
import sys


if __package__ in (None, ""):  # run as a script (python perf/modules.py)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    __package__ = "perf"

from ._impl import _cli, _main
from .specs.modules import SPECS


def main(argv: list[str] | None = None) -> int:
    """Benchmark the modules and write the reports, or profile them (``profile`` command).

    :param argv: The command line arguments (without the program name), or None to use ``sys.argv``.

    :return: The exit status.
    """
    return _main.main(argv, specs=SPECS, output_name="modules", parse_args=_cli.parse_modules_args)


if __name__ == "__main__":
    sys.exit(main())
