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

"""Description of the benchmark environment (repository, hardware, software versions and configuration)."""

from __future__ import annotations

from typing import Any

import argparse
import contextlib
import os
import pathlib
import platform
import subprocess
import torch

import warp as wp

import warp_nn


REPOSITORY = pathlib.Path(__file__).resolve().parents[1]


def _git_output(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPOSITORY, check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return ""


def describe_device(device: wp.Device) -> str:
    """Describe the specifications of a device (e.g. for a GPU: model, architecture, memory, driver).

    :param device: The device.

    :return: The description.
    """
    if not device.is_cuda:
        return describe_host()
    driver = ".".join(str(value) for value in wp.get_cuda_driver_version())
    toolkit = ".".join(str(value) for value in wp.get_cuda_toolkit_version())
    return (
        f"{device.name} (sm_{device.arch}, {device.sm_count} SMs, {device.total_memory / 1024**3:.0f} GiB), "
        f"CUDA driver {driver}, CUDA toolkit {toolkit} (Warp) / {torch.version.cuda or 'n/a'} (PyTorch)"
    )


def describe_host() -> str:
    """Describe the host CPU (model and number of logical cores).

    :return: The description.
    """
    model = ""
    with contextlib.suppress(OSError):
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    return f"{model or platform.processor() or platform.machine()}, {os.cpu_count()} logical cores"


def collect_metadata(args: argparse.Namespace, *, date: str, baseline_commit: str | None) -> dict[str, Any]:
    """Collect the metadata of the benchmark (environment and configuration).

    :param args: The command line arguments.
    :param date: The (start) date of the benchmark.
    :param baseline_commit: The commit hash of the baseline implementation, or None if it is not benchmarked.

    :return: The metadata.
    """
    device = wp.get_device(args.device)
    return {
        "date": date,
        "device": str(device),
        "device_name": device.name,
        "gpu": describe_device(device) if device.is_cuda else None,
        "cpu": describe_host(),
        "cuda_graph": args.cuda_graph,
        "current_commit": _git_output("rev-parse", "HEAD").strip() or "unknown",
        "current_dirty": bool(_git_output("status", "--porcelain", "--", "warp_nn").strip()),
        "baseline_ref": None if baseline_commit is None else args.baseline_ref,
        "baseline_commit": baseline_commit,
        "versions": (
            f"warp-nn {warp_nn.__version__}, Warp {wp.__version__}, PyTorch {torch.__version__}, "
            f"Python {platform.python_version()}"
        ),
        "pytorch": not args.no_pytorch,
        "allow_tf32": not args.disable_tf32,
        "robust": args.robust,
        "batch_sizes": args.batch_sizes,
        "timing": (
            f"{args.samples} interleaved samples (min. {args.min_samples}, within {args.max_time:g} s) of at least "
            f"{1e3 * args.min_sample_time:g} ms each, shared by {args.instance_sets} instance sets (at least a "
            f"complete cycle of orderings each{', randomized memory placement' if args.robust else ''}), "
            f"{1e3 * args.warmup_time:g} ms warmup per implementation, {args.device_warmup:g} s device warmup"
        ),
        "confidence": args.confidence,
        "min_effect": args.min_effect,
        "seed": args.seed,
    }
