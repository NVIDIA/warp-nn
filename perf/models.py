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
Benchmark the inference of custom models (whole networks) in Warp-NN against matching PyTorch models and against a
baseline Warp-NN implementation (by default, the ``develop`` branch).

Unlike :py:mod:`perf.modules`, which measures each Warp-NN module in isolation, this benchmark
measures complete models as they are deployed. Only the forward (inference) pass is measured: input preparation and
output processing are excluded. Recurrent models receive preallocated zero states and process one time step; their
output states are not fed back during timing.

Usage from the repository root::

    python -m perf.models benchmark --format markdown html json csv --output-dir benchmark-results
    python perf/models.py benchmark --cuda-graph --select "*LSTM*"
    python -m perf.models profile --profiler tracy --select "H1*"  # profile instead of benchmarking
    python -m perf.models benchmark --select "Isaac Lab*" --batch-sizes 12 49152  # Isaac Lab's ONNX actuators

The benchmarked models (architectures and specifications) are defined in the :py:mod:`perf.specifications.models`
package.
"""

from __future__ import annotations

import pathlib
import sys


if __package__ in (None, ""):  # run as a script (python perf/models.py)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    __package__ = "perf"
if __name__ == "__main__":  # (as a script or with python -m) the specs import this very module, not a second copy
    sys.modules.setdefault(f"{__package__}.models", sys.modules[__name__])

from ._impl import _main
from ._impl._specs import Benchmark
from .implementations import WarpTorchSession
from .modules import FORWARD, BatchSizePlatform


def benchmark() -> Benchmark[WarpTorchSession]:
    """Declare the models benchmark (its models are defined in :py:mod:`perf.specifications.models`): the inference
    (forward pass) of each model, specified as a module (see :py:class:`perf.modules.ModuleSpec`).

    :return: The benchmark.
    """
    from .specifications.models import ONNX_SPECS, SPECS  # (the specifications use the definitions of perf.modules)

    return Benchmark(
        name="models",
        specs=(*SPECS, *ONNX_SPECS),
        platform=BatchSizePlatform(),
        description="the inference of custom models in Warp-NN, matching PyTorch models and a baseline Warp-NN "
        "implementation.",
        passes=(FORWARD,),
        item="model",
        example="Newton*",
        list_names=True,
        fail_on_errors=True,
    )


def main(argv: list[str] | None = None) -> int:
    """Benchmark the models and write the reports, or profile them (``profile`` command); return a failure status if
    any model cannot be measured.

    :param argv: The command line arguments (without the program name), or None to use ``sys.argv``.

    :return: The exit status.
    """
    return _main.main(argv, benchmark())


if __name__ == "__main__":
    sys.exit(main())
