.. _benchmark-profile:

Benchmark & Profile
===================

The repository includes tools to measure and inspect the performance of |warp-nn| on your own machine:

* :ref:`Benchmarking <benchmark>` answers *"how fast is it?"*: it times the forward and backward passes of the
  |warp-nn| modules (or of complete models) and reports their speedups against PyTorch and against a previous
  |warp-nn| version, with statistical confidence.
* :ref:`Profiling <profile>` answers *"where does the time go?"*: it runs the same workloads, with the current
  implementation alone, under `NVIDIA Nsight Systems <https://developer.nvidia.com/nsight-systems>`_ or
  `Tracy <https://github.com/wolfpld/tracy>`_, with named ranges for every pass, to inspect them on a timeline.

Both tools share the same command line entry points and options to select the workloads, so a workload that stands
out in a benchmark report can be profiled by replacing the ``benchmark`` command with ``profile`` (and dropping the
benchmark-only options, such as the report options, see `Shared options`_).

.. toctree::
    :hidden:

    benchmark
    profile

Setup
-----

The tools live in the ``perf`` package of the repository (they are not part of the installed library).
Clone the repository and install |warp-nn| in editable mode with the extras of the tools to use:

.. list-table::
    :header-rows: 1
    :widths: 25 75

    * - Extra
      - Use
    * - ``benchmark``
      - Benchmarking.
    * - ``profile-nsys``
      - Profiling with Nsight Systems.
    * - ``profile-tracy``
      - Profiling with Tracy and Omniverse Kit (Python 3.12 on Linux and Windows).

.. code-block:: bash

    git clone https://github.com/NVIDIA/warp-nn.git
    cd warp-nn
    pip install -e ".[benchmark]"
    # or, e.g., for all the tools
    pip install -e ".[benchmark,profile-nsys,profile-tracy]"

By default, the current implementation is compared against the ``develop`` branch (see `Implementations`_), which
must exist locally. If it does not, fetch it, or point to the remote branch:

.. code-block:: bash

    git fetch origin develop:develop
    # or, in each command: --baseline-ref origin/develop

Run all the commands from the root of the repository. There are three entry points, according to what is measured:

.. list-table::
    :header-rows: 1
    :widths: 25 75

    * - Entry point
      - What it measures
    * - ``python -m perf.modules``
      - Each |warp-nn| module (activations, layers and operators) in isolation: forward and backward passes.
    * - ``python -m perf.models``
      - Complete custom models (e.g. actuator networks and locomotion policies), as they are deployed: forward
        (inference) pass only.
    * - ``python -m perf.optimizers``
      - The optimization step of each optimizer configuration (e.g. Adam with gradient clipping) on the parameters of
        representative models: a single ``step`` pass, without batch sizes.

Each entry point has two commands, according to what is done with the workloads:

.. list-table::
    :header-rows: 1
    :widths: 25 75

    * - Command
      - What it does
    * - ``benchmark``
      - Times the implementations and reports their speedups (see :ref:`benchmark`).
    * - ``profile``
      - Runs the current implementation alone under a profiler (``--profiler nsys``, the default, or
        ``--profiler tracy``), in named ranges (see :ref:`profile`).

.. code-block:: bash

    python -m perf.modules benchmark --select Linear      # benchmark the Linear module
    python -m perf.modules profile --select Linear        # profile it (under nsys profile)

    # list what can be benchmarked/profiled
    python -m perf.modules benchmark --list
    python -m perf.models benchmark --list
    python -m perf.optimizers benchmark --list

    # all the options of a command
    python -m perf.modules benchmark --help
    python -m perf.modules profile --help

Implementations
---------------

Every workload is benchmarked with up to three implementations, side by side (profiling only runs ``current``):

.. list-table::
    :header-rows: 1
    :widths: 20 80

    * - Implementation
      - Description
    * - ``current``
      - |warp-nn| from the working tree (including uncommitted changes).
    * - ``torch``
      - The PyTorch counterpart. Disable it with ``--no-pytorch``.
    * - ``baseline``
      - |warp-nn| exported from a git reference (``develop`` by default, set it with ``--baseline-ref``).
        Disable it with ``--no-baseline``.

To add a benchmark, or to compare other implementations, see ``perf/README.md``: the benchmark and profiling engine
(``perf/_impl``) does not depend on |warp-nn|, Warp or PyTorch. The names of the implementations and of the passes key
the errors of the reports (see :ref:`errors <benchmark-errors>`), so they must be non-blank, printable, without parentheses
or surrounding whitespace, and other than ``benchmark``. The implementation names must also be unique and differ from
the pass names.

.. _shared-options:

Shared options
--------------

Both commands accept the following options. See :ref:`benchmark <benchmark-options>` and
:ref:`profile <profile-options>` for the options of each command.

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Option
      - Description
    * - ``--select``
      - Modules, models or optimizers to select, by name (case-insensitive shell-style patterns, e.g. ``"Conv*"``,
        ``"Newton*"`` or ``"Adam*"``) (default: all).
    * - ``--batch-sizes``
      - Batch sizes (default: ``1 50 4096 8192 32768``) (not ``perf.optimizers``).
    * - ``--list``
      - List the selected modules/models/optimizers and exit.
    * - ``--baseline-ref``, ``--no-baseline``, ``--no-pytorch``
      - Reference implementations to compare against (see `Implementations`_) (``benchmark`` only).
    * - ``--device``
      - Device (default: ``cuda:0``, or ``cpu`` without CUDA).
    * - ``--cuda-graph``
      - Replay captured CUDA graphs instead of running eagerly.
    * - ``--disable-tf32``
      - Disable TF32 math in PyTorch (cuBLAS and cuDNN matrix multiplications and convolutions) (``benchmark``
        only).
    * - ``--device-warmup``
      - Warmup time of the device before running, in seconds (default: 2).
    * - ``--seed``
      - Seed of the random number generators (default: 0).
