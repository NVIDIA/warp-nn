.. _benchmark:

Benchmark
=========

Benchmarks time the |warp-nn| implementation of the working tree against PyTorch and against a baseline |warp-nn|
version (see :ref:`benchmark-profile` for the setup), and report the speedups with their statistical significance.

Quickstart
----------

.. code-block:: bash

    # benchmark all the modules (eager execution), Markdown report on the terminal
    python -m perf.modules benchmark

    # benchmark some modules with CUDA graphs, and write all the report formats to a directory
    python -m perf.modules benchmark --select Linear "Conv*" LSTM --cuda-graph \
        --format markdown html json csv --output-dir benchmark-results

    # benchmark a module for a single batch size
    python -m perf.modules benchmark --select Linear --batch-sizes 1024

.. tip::

    A full run of all the modules takes a while. While iterating on a change, select only the modules of interest
    (``--select``), the relevant batch sizes (``--batch-sizes``) and a single reference
    (``--no-pytorch`` to compare against the baseline only, or ``--no-baseline`` to compare against PyTorch only).

What is benchmarked
-------------------

Modules
^^^^^^^

``perf.modules`` benchmarks the forward and backward passes of each |warp-nn| module (activations, layers and
operators). Select them by name (``--select``, case-insensitive shell-style patterns, e.g.
``--select Linear "*Norm"``).

By default, each module is benchmarked for the batch sizes (number of environments) most commonly used in
Isaac Lab tasks, and with input sizes representative of Isaac Lab policies:

.. list-table::
    :header-rows: 1
    :widths: 20 80

    * - Batch size
      - Use case
    * - ``1``
      - Single environment
    * - ``50``
      - Play
    * - ``4096``
      - Training default
    * - ``8192``
      - Large-scale training
    * - ``32768``
      - PPO mini-batch (4096 environments × 16 rollouts / 2 mini-batches)

Use ``--batch-sizes`` to benchmark other batch sizes.

Models
^^^^^^

``perf.models`` benchmarks the inference (forward pass) of complete models, as they are deployed, rather than of each
module in isolation. Input preparation and output processing are excluded. Recurrent models process one time step from
preallocated zero states (their output states are not fed back).

Optimizers
^^^^^^^^^^

``perf.optimizers`` benchmarks the optimization step (``optimizer.step()``) of each optimizer on the parameters of
representative models, from a small policy to a large MLP, and many small tensors. The gradients are fixed (random)
and only the step is timed, including the gradient clipping (if any). The cost of a step depends on the parameters,
not on a batch size: the reports have a single ``Step`` column per reference, and the benchmark
names state the number of parameters.

The PyTorch counterparts are the fused optimizers (``fused=True``) on CUDA devices, which clip the gradients with
``torch.nn.utils.clip_grad_norm_``. In the eager mode, the |warp-nn| optimizers are used as by default: they capture
their own CUDA graph on the first step and replay it. With ``--cuda-graph``, their kernels are captured in the
benchmark's graph instead (``disable_graph=True``), and the PyTorch optimizers are capturable (``capturable=True``).

Execution modes
---------------

.. list-table::
    :header-rows: 1
    :widths: 20 80

    * - Mode
      - What it measures
    * - Eager (default)
      - The end-to-end throughput, including the host overhead (Python, kernel launches) that is not hidden by the
        device execution. This overhead dominates for small batch sizes.
    * - CUDA graph (``--cuda-graph``)
      - The replay of captured CUDA graphs: (mostly) the device execution, without the host overhead.

What is timed for each pass:

* **Forward pass**: inference, without recording the operations for differentiation (no ``wp.Tape`` for |warp-nn|,
  ``torch.no_grad()`` for PyTorch).
* **Backward pass** (modules only): backpropagation of the gradients of all the outputs to the inputs and parameters,
  through the operations recorded by a single forward pass (``wp.Tape.backward(grads=...)`` and
  ``torch.autograd.backward(..., retain_graph=True)``).

.. note::

    * PyTorch is allowed to use TF32 math in its matrix multiplications and convolutions (cuBLAS and cuDNN) by
      default, while |warp-nn| runs in full single precision. Use ``--disable-tf32`` for a like-for-like comparison.
    * The |warp-nn| backward pass includes copying the incoming gradients into the outputs' gradients on every call,
      as required by ``wp.Tape.backward(grads=...)``, while PyTorch uses them directly. This copy is a noticeable part
      of the backward pass of cheap modules for small batch sizes.

Reading the report
------------------

Each row of the report is a module (or model) and each sub-row is a batch size. The columns are the **speedups of the
current implementation**, i.e. *reference time / current time*:

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Column
      - Reference (1x)
    * - Forward vs PyTorch
      - PyTorch forward pass
    * - Backward vs PyTorch
      - PyTorch backward pass
    * - Forward vs ``<baseline-ref>``
      - Baseline |warp-nn| forward pass
    * - Backward vs ``<baseline-ref>``
      - Baseline |warp-nn| backward pass

The columns of a disabled reference (``--no-pytorch`` or ``--no-baseline``) are omitted.

.. list-table::
    :header-rows: 1
    :widths: 20 80

    * - Value
      - Meaning
    * - ``> 1x``
      - The current implementation is significantly faster (🟢 in the Markdown report).
    * - ``< 1x``
      - The current implementation is significantly slower (🔴 in the Markdown report).
    * - ``~`` suffix (e.g. ``1.01x ~``)
      - No significant difference (⚪ in the Markdown report): the confidence interval includes 1x, the difference is
        below ``--min-effect`` (2% by default), or the instance sets disagree.
    * - ``n/a``
      - Unavailable comparison, e.g. a module that does not exist in the baseline (see the errors section of the
        report), or ``BatchNorm`` with a batch size of 1 (not supported in training mode, neither by |warp-nn| nor
        PyTorch).
    * - ``—``
      - Not applicable: the backward pass of a non-differentiable module. The models benchmark has no backward
        column (only their inference is benchmarked).

Report formats
^^^^^^^^^^^^^^

Select the formats with ``--format`` and write them to files with ``--output-dir`` (otherwise, they are printed on the
terminal). The Markdown and HTML reports start with the specifications of the GPU and CPU, the software versions and
the commits, since the results depend on them (the JSON report has them under its ``metadata`` key).

.. list-table::
    :header-rows: 1
    :widths: 20 80

    * - Format
      - Contents
    * - ``markdown``
      - Speedup tables (default), e.g. to paste into a merge request.
    * - ``html``
      - Standalone page with color-coded cells. Hover a cell to see the absolute times and the confidence interval.
    * - ``json``, ``csv``
      - Raw statistics: median and quartiles of the per-iteration times, number of samples and iterations per sample,
        speedups and their confidence intervals. Each result is keyed by its ``name``, its parameters (``batch size``
        for the modules and models; none for ``perf.optimizers``) and, in the CSV report, its ``pass``. The JSON
        results have their ``parameters`` and ``passes``, and the ``metadata`` lists the ``implementations``
        (``current`` first, then its references) and the ``environment``.

.. _benchmark-errors:

Errors (e.g. a module that fails to build) are listed in the errors section of the reports, and under the ``errors``
key of each JSON result. Each error is keyed by what failed:

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Key
      - Failure
    * - ``<implementation>`` (e.g. ``baseline``)
      - The implementation cannot be built (e.g. a module that the baseline does not have yet): none of its passes
        are timed.
    * - ``<implementation> (other instance)``
      - Another instance of the implementation cannot be built (e.g. out of memory): only the instance sets built
        before it are timed.
    * - ``<pass>`` (e.g. ``backward``)
      - The pass fails while it is timed.
    * - ``benchmark``
      - An unexpected failure of the whole module, model or optimizer.

The models and optimizers benchmarks also exit with a nonzero status, after writing the reports, unless only the
baseline implementation failed (e.g. a model with a module that the baseline does not have yet) and PyTorch is
benchmarked.

Getting reliable results
------------------------

Small differences (a few percent) are easily drowned in noise. To make results usable for optimization decisions:

* Close other GPU and CPU intensive applications (the host overhead is sensitive to CPU frequency scaling), and use a
  machine with stable clocks (e.g. a plugged-in laptop, or locked GPU clocks).
* To decide on small differences, increase the sample time and/or the number of samples for the modules of interest,
  e.g. ``--min-sample-time 0.04 --samples 60``, and use more instance sets (``--instance-sets 4``).
* For large-batch, memory-bound modules, use the **robust mode** (``--robust``, about 2-3x slower), e.g.
  ``--robust --select LayerNorm "*Norm"``. See :ref:`benchmark-methodology` for why.
* Run an A/A test (with the baseline equal to the current implementation, e.g. on a clean working tree with
  ``--baseline-ref HEAD``) to see the noise floor of the machine.

.. _benchmark-options:

Options
-------

In addition to the :ref:`shared options <shared-options>` (selection, implementations and execution), the
``benchmark`` command accepts the following options. ``--no-pytorch`` requires the baseline (without
``--no-baseline``): there would be nothing to compare against otherwise.

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Option
      - Description
    * - ``--samples``, ``--min-samples``
      - Timing samples (rounds) per implementation (default: 30), and minimum when over the time budget (default: 10).
    * - ``--min-sample-time``
      - Minimum duration of a sample, in seconds (default: 0.02).
    * - ``--max-time``
      - Time budget of the rounds of a measurement, in seconds (default: 5).
    * - ``--warmup-time``
      - Warmup time per implementation, in seconds (default: 0.05).
    * - ``--confidence``
      - Confidence level of the speedups (default: 0.95).
    * - ``--min-effect``
      - Minimum relative difference to be significant (default: 0.02).
    * - ``--instance-sets``, ``--robust``
      - Instance sets (default: 2, or 6 with ``--robust``), and robust mode (randomized memory placement).
    * - ``--format``
      - Report formats (default: ``markdown``).
    * - ``--output-dir``, ``--output-name``
      - Directory (default: print to the terminal) and base name (default: ``modules`` or ``models``) of the report
        files.

.. _benchmark-methodology:

Methodology
-----------

This section describes how the measurements are made robust. It is not needed to run the benchmarks, but it helps to
interpret the results.

Warmup
    Every pass is executed once when it is built (compiling/loading the |warp-nn| kernels, allocating the cached arrays,
    initializing PyTorch libraries) and before capturing CUDA graphs. Each implementation is then warmed up again
    before every measurement, and the device is kept busy for a while before benchmarking (and after slow builds, e.g.
    kernel compilation) so that its clocks ramp up.

Samples
    Each timing sample runs a batch of iterations, calibrated so that it lasts at least ``--min-sample-time``, between
    device synchronizations. An untimed iteration precedes each sample. The garbage collector is disabled while timing.

Interleaving
    The samples of the implementations are interleaved, one sample of each per round, cycling through all their
    orderings. Slow drifts of the device and host state (clocks, temperature, other processes) then affect all the
    implementations alike, and none of them is favored by the state left by the previous one.

Instance sets
    Several instances of each implementation are built (``--instance-sets``), in rotated orders (current, PyTorch and
    baseline, then PyTorch, baseline and current, and so on), so that every implementation changes its position, and
    each set is measured with its share of the samples and of the time budget (and the same number of rounds). The
    memory placement of an instance, which depends on the allocation history, can make it a few percent slower than an
    identical one: rotating build orders and averaging over the instances reduce this bias. For decisions on small
    differences, use more instance sets (e.g. ``--instance-sets 4``, which also makes the speedup robust to an outlier
    instance). If the other instances cannot be built (e.g. out of memory), only the first set is measured.

Statistics
    The speedup of each instance set is the median of its per-round (paired) time ratios, and the reported speedup is
    the median of those (in log space; the geometric mean of two sets). Its confidence interval is estimated by
    bootstrapping the rounds within each instance set, and extended to cover the speedups of all the sets. A difference
    is only significant if all the instance sets agree on it. The (percentile bootstrap) confidence interval is
    slightly optimistic for few samples, and many cells are compared in a full run: expect a few spurious significant
    cells, which the minimum effect (``--min-effect``) mostly filters out.

Robust mode
    The performance of some kernels (e.g. memory-bound ones, for large batch sizes) depends on the memory placement of
    their arrays, sometimes by tens of percent, so a single instance can be "lucky" or "unlucky". With a fixed build
    order, such effects can show up as small (a few percent) but reproducible differences between identical
    implementations. The robust mode (``--robust``) randomizes the placement of every instance (with randomly sized
    padding blocks allocated before building it) and uses 6 instance sets (unless ``--instance-sets`` is set), so that
    placement effects average out, and can only be reported as significant if all the sets agree. Each instance set
    measures at least a complete cycle of the orderings of the implementations (6 rounds for 3 implementations), so 6
    instance sets measure at least 36 rounds with 3 implementations, regardless of ``--samples`` and ``--max-time``.
    The per-instance-set speedups (in the HTML tooltips and the JSON report) show how sensitive a module is to its
    placement.
