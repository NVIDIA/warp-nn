.. _profile:

Profile
=======

Profiling runs the same workloads as the :ref:`benchmarks <benchmark>` under a profiler, so that each pass,
implementation and layer can be inspected on a timeline. Use the ``profile`` command instead of ``benchmark``, with
NVIDIA Nsight Systems (``--profiler nsys``, the default) or Tracy (``--profiler tracy``) (see
:ref:`benchmark-profile` for the setup).

Quickstart
----------

.. tab-set::

    .. tab-item:: Nsight Systems

        .. code-block:: bash

            # profile the Linear module (current Warp-NN implementation only) with Nsight Systems
            nsys profile --trace=cuda,nvtx,osrt \
                python -m perf.modules profile --modules Linear --batch-sizes 1024 --no-pytorch --no-baseline

            # summarize the time per iteration and per layer
            nsys stats --report nvtx_sum report1.nsys-rep

            # open the timeline
            nsys-ui report1.nsys-rep

    .. tab-item:: Tracy

        .. code-block:: bash

            # launch the Tracy client (./Tracy) and click on Connect, then
            # profile the Linear module (current Warp-NN implementation only) with Tracy
            export OMNI_KIT_ACCEPT_EULA=yes  # accept the Omniverse Kit EULA
            python -m perf.modules profile --profiler tracy \
                --modules Linear --batch-sizes 1024 --no-pytorch --no-baseline

        See `Tracy`_ for the requirements (Omniverse Kit and a Tracy client).

.. _profile-options:

Options
-------

In addition to the :ref:`shared options <shared-options>` (selection, implementations and execution), the
``profile`` command accepts the following options. Unlike benchmarks, profiling does not compare the implementations
and writes no report: the timing, statistics and output options of ``benchmark`` are not accepted.

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Option
      - Description
    * - ``--profiler {nsys,tracy}``
      - Profiler to emit the ranges for (default: ``nsys``).
    * - ``--profile-iterations``
      - Profiled iterations of each pass of each implementation (default: 10).
    * - ``--passes {forward,backward}``
      - Profiled passes (default: both) (not ``perf.optimizers``, whose single ``step`` pass is always profiled, in
        ``<spec> / <impl> / step`` ranges).
    * - ``--no-layer-ranges``
      - Do not annotate the submodule (layer) calls of the eager forward passes (not ``perf.optimizers``).
    * - ``--tracy-python``
      - Record the Python function calls with Tracy, instead of the named zones.

.. tip::

    Combine ``--no-pytorch`` and ``--no-baseline`` to profile the current implementation alone, and narrow the
    selection to one module/model and batch size to keep the timeline readable.

What is in the timeline
-----------------------

Named ranges
^^^^^^^^^^^^

Every iteration is wrapped in a named range and ends with a device synchronization, so that the range spans its whole
execution, including the kernels.

.. list-table::
    :header-rows: 1
    :widths: 50 50

    * - Range
      - Contents
    * - ``<name> [<batch size>]``
      - All the passes of all the implementations of a module/model, for a batch size.
    * - ``<name> [<batch size>] / <implementation> / <pass>``
      - One iteration of a pass of an implementation (``torch``, ``current`` or ``baseline``).
    * - ``<name> [<batch size>] / <implementation> / <layer> (<class>)``
      - One call of a submodule (e.g. ``mlp.0 (Linear)``), nested in the iterations.

For example, ``Linear [1024] / current / forward``. Modules without submodules (such as ``Linear``) have no layer
ranges: the layers of a model are named, for example, ``H1 policy MLP [1024] / current / mlp.0 (Linear)``.
The names are fully qualified so that the profilers' summaries, which aggregate the ranges by name, directly give the
statistics of each module/model, batch size, implementation and pass (or layer).

.. note::

    Layer ranges are only emitted in **eager forward** passes: the replays of CUDA graphs and the backward passes do not
    call the submodules. The annotations add a little host overhead (e.g. they disable PyTorch's fast path of module
    calls); disable them with ``--no-layer-ranges`` when the host overhead matters.

Execution order
^^^^^^^^^^^^^^^

For each module/model and batch size, one instance of each implementation is built, then each pass is profiled
implementation by implementation, so that the implementations of a pass are next to each other in the timeline:

.. code-block:: text

    1. build (outside the profiled ranges), one implementation after the other:
       torch      forward, forward recorded for the backward pass (autograd graph), backward
       current    forward (compiling/loading the kernels), forward recorded for the backward pass (tape), backward
       baseline   same as current
       (with --cuda-graph, each implementation also captures its graphs)
    2. profiling (in the "<name> [<batch size>]" range), pass by pass:
       forward    torch: warmup + N iterations, then current: warmup + N, then baseline: warmup + N
       backward   torch: warmup + N iterations, then current: warmup + N, then baseline: warmup + N

The backward iterations replay the backward pass of the forward pass recorded when building (PyTorch's
``retain_graph=True``, |warp-nn|'s tape): they do not run a forward pass. Disabled implementations, unselected passes
(``--passes``; the builds still run both), and the backward pass of non-differentiable modules/models are skipped,
without changing the order of the remaining steps.

NVIDIA Nsight Systems
---------------------

The ranges are NVTX ranges, emitted with the ``nvtx`` package, and recorded when running under ``nsys profile``
(a warning is printed otherwise).

Recording
^^^^^^^^^

.. code-block:: bash

    # whole run in a single report (the builds, e.g. kernel compilation, are between the profiled ranges)
    nsys profile --trace=cuda,nvtx,osrt \
        python -m perf.modules profile --modules Linear --batch-sizes 1024

    # one report per module/model and batch size, excluding the builds
    nsys profile --trace=cuda,nvtx,osrt --capture-range=cudaProfilerApi --capture-range-end=repeat \
        python -m perf.modules profile --modules Linear LSTM

The reports are written to the current directory as ``report<n>.nsys-rep``, numbered from the first unused number
(so ``report1.nsys-rep`` in the examples may be another number). With ``--capture-range-end=repeat``, there is one
report per module/model and batch size, in the order of the profiling. The profiled work of each module/model and
batch size is surrounded by a CUDA profiler API capture range (``cudaProfilerStart``/``cudaProfilerStop``), which
``--capture-range=cudaProfilerApi`` uses to skip the builds.

.. warning::

    With ``--capture-range=cudaProfilerApi``, always add ``--capture-range-end=repeat``: Nsight Systems' default
    (``stop-shutdown``) terminates the process after the first module/model.

.. note::

    If Nsight Systems warns that CPU profiling cannot be enabled (CPU IP/backtrace sampling and context switch tracing
    disabled), the Linux kernel paranoid level is too high (e.g. ``4``, Ubuntu's default; check it with
    ``nsys status --environment``). The NVTX ranges, CUDA kernels and OS runtime calls are still recorded. Either
    disable the CPU profiling explicitly (``--sample=none --cpuctxsw=none``) or lower the level to allow unprivileged
    users to profile processes:

    .. code-block:: bash

        sudo sysctl -w kernel.perf_event_paranoid=2                                # until reboot
        echo 'kernel.perf_event_paranoid=2' | sudo tee /etc/sysctl.d/99-nsys.conf  # persistent

Summary statistics
^^^^^^^^^^^^^^^^^^

``nsys stats`` aggregates the ranges by name, giving e.g. the median time per iteration and per layer of each
implementation:

.. code-block:: bash

    nsys stats --report nvtx_sum report1.nsys-rep

Timeline
^^^^^^^^

Open a report with ``nsys-ui``, or copy it to a machine with Nsight Systems and open it with *File > Open*:

.. code-block:: bash

    nsys-ui report1.nsys-rep

* In the *Timeline View*, expand the Python process: the **NVTX** row of its main thread shows the ranges (nested as
  described above), and the **CUDA HW** rows show the kernels and memory operations on the device, with the NVTX
  ranges projected onto them (the device time of each range).
* Right-click a range and select *Zoom into Selection* to zoom on a module/model, an implementation's iterations, or a
  single iteration.
* The *Events View* and the *Stats System View* (e.g. *NVTX Range Summary*, *CUDA GPU Kernel Summary*) at the bottom
  give the same statistics as ``nsys stats``.

Profile on the CPU
^^^^^^^^^^^^^^^^^^

The CPU device (``--device cpu``) can also be profiled. The NVTX ranges do not require CUDA, but the capture ranges do.
On a machine with CUDA, the capture ranges initialize it (creating a context on the default GPU), so
``--capture-range=cudaProfilerApi`` works as with a CUDA device. Without CUDA, the capture ranges are skipped (with a
warning): profile the whole run, without ``--capture-range=cudaProfilerApi``, e.g. with
``nsys profile --trace=nvtx,osrt``.

Tracy
-----

The ranges are Tracy zones, emitted with the profiler of an Omniverse Kit application (``carb.profiler``), which the
profiling session starts with the Tracy backend.

.. note::

    The zones are emitted through Omniverse Kit rather than with Tracy's own client library (from its GitHub
    repository), because Kit ships a prebuilt Tracy backend with a Python API (``carb.profiler``), installed with
    ``pip``. Tracy's Python bindings, instead, have to be built from source (C++, CMake). This is also why the Tracy
    client version must match the one of Kit's backend (see the requirements below).

Requirements
^^^^^^^^^^^^

* Omniverse Kit (Python 3.12, Linux or Windows), installed with the ``profile-tracy`` extra (see
  :doc:`index`) or directly, and its EULA accepted:

  .. code-block:: bash

      pip install omniverse-kit  # or: pip install -e ".[profile-tracy]"
      export OMNI_KIT_ACCEPT_EULA=yes  # accept its EULA

* A Tracy client (profiler GUI) version 0.11: only this version is compatible with the protocol used by Omniverse
  Kit (other versions fail to connect). Build it from the `Tracy v0.11.x sources
  <https://github.com/wolfpld/tracy/releases>`_.

Recording
^^^^^^^^^

1. Launch the Tracy client (profiler GUI) and click on *Connect*.
2. Run the workload with the ``profile`` command and ``--profiler tracy``, e.g.:

   .. code-block:: bash

       python -m perf.modules profile --profiler tracy --modules Linear --batch-sizes 1024

The zones are host (CPU) zones: the iteration zones include the device execution (thanks to the device
synchronization), but the kernels are not shown. At the end, the session waits 2 seconds before stopping, so that the
client completes the capture. The Kit application is not shut down (its shutdown would terminate the process,
losing the exit status): it is released when the process exits.

Python function calls
^^^^^^^^^^^^^^^^^^^^^

With ``--tracy-python``, the Python function calls of the main thread are recorded instead of the named zones, only
while profiling (without the builds). Carb's Python profiling drops the zones begun from Python, so the named ranges are
not recorded in this mode, and it adds a large host overhead.
