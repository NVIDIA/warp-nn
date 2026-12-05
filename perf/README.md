# Performance: benchmarks and profiling

| File | Contents |
|:---|:---|
| `modules.py` | Entry point of the [modules benchmark](#modules-benchmark) |
| `models.py` | Entry point of the [models benchmark](#models-benchmark) |
| `specs/modules/` | Benchmarked modules (`SPECS`, by category) |
| `specs/models/` | Benchmarked models: their architectures (Warp-NN and PyTorch) and specifications (`SPECS`) |
| `_impl/` | Implementation (private), shared by the entry points: |
| `_impl/_specs.py` | Input and module specifications (`InputSpec`, `ModuleSpec`), shared by the modules and models |
| `_impl/_cli.py` | Command line arguments and selection of the specifications |
| `_impl/_main.py` | Benchmark loop: run (or profile) the selected specifications and write the reports |
| `_impl/_environment.py` | Description of the environment (hardware, software versions, commits) in the report metadata |
| `_impl/_benchmark.py` | Benchmark of a specification at a batch size (instances, measurements and statistics) |
| `_impl/_runners.py` | Forward and backward runners (eager or CUDA graph) of the implementations |
| `_impl/_timing.py` | Interleaved timing of the runners |
| `_impl/_profiling.py` | [Profiling](#profiling) of the runners with Nsight Systems or Tracy (named ranges, layer annotations) |
| `_impl/_baseline.py` | Export and import of the baseline implementation from a git reference |
| `_impl/_report.py` | Reports (Markdown, HTML, JSON and CSV) |

The entry points only declare what they benchmark (specifications and defaults), so a new benchmark is a new
`<name>.py` that calls `_impl._main.main` with its specifications (e.g. defined in a `specs/<name>/` package).

## Modules benchmark

`modules.py` measures the performance of the forward and backward passes of the warp-nn modules
(activations, layers and operators) of the working tree (**current** implementation), against:

- their **PyTorch** counterparts, and
- a **baseline** warp-nn implementation, exported from a git reference (by default, the `develop` branch).

Each module is benchmarked for the batch sizes (number of environments) most commonly used in Isaac Lab tasks:
`1` (single environment), `50` (play), `4096` (training default), `8192` (large-scale training) and `32768`
(PPO mini-batch: 4096 environments × 16 rollouts / 2 mini-batches).
The other input sizes are representative of Isaac Lab policies (see `specs/modules/specs.py`).

### Usage

From the repository root (with the `tests` extra installed, which provides PyTorch):

```bash
# all the modules, eager execution, Markdown report on stdout
python -m perf.modules

# some modules (case-insensitive, shell-style patterns), CUDA graphs, all the report formats
python -m perf.modules --modules Linear "Conv*" LSTM --cuda-graph \
    --format markdown json csv html --output-dir benchmark-results

# list the modules, and all the options
python -m perf.modules --list
python -m perf.modules --help
```

The baseline git reference must exist locally (`git fetch origin develop:develop` in CI, or use `--baseline-ref
origin/develop`). In CI, the pipelines and merge requests of `develop` itself are compared against `main` instead.
Use `--no-baseline` to compare against PyTorch only, or `--no-pytorch` to compare against the baseline only (e.g. to
check a performance regression faster).

### Report

Each table row is a module and each sub-row is a batch size. The columns are the speedups of the current warp-nn
implementation:

| Column | Speedup = reference time / warp-nn time |
|:---|:---|
| Forward vs PyTorch | PyTorch forward pass is the baseline (1x) |
| Backward vs PyTorch | PyTorch backward pass is the baseline (1x) |
| Forward vs develop | baseline warp-nn forward pass is the baseline (1x) |
| Backward vs develop | baseline warp-nn backward pass is the baseline (1x) |

The columns of a reference that is not benchmarked (`--no-pytorch` or `--no-baseline`) are omitted.

`> 1x` means that the current warp-nn implementation is faster. A `~` marks differences that are not significant
(the confidence interval includes 1x, the difference is below `--min-effect` (2% by default), or the instance sets
disagree). `n/a` marks
unavailable comparisons (e.g. a module that does not exist in the baseline, see the errors section), and `—` the
backward pass of non-differentiable modules.
In the Markdown report (which has no colors), the speedups are prefixed with 🟢 (significantly faster),
🔴 (significantly slower) or ⚪ (no significant difference).

The `json` and `csv` reports contain the raw statistics (median and quartiles of the per-iteration times, number of
samples and iterations per sample, speedups and their confidence intervals). The `html` report is a standalone page
(color-coded cells, with the absolute times and confidence interval in their tooltips). All the reports start with
the specifications of the GPU and CPU, since the results depend on both.

### Methodology

What is measured:

- **Forward pass**: inference, without recording the operations for differentiation (no `wp.Tape` for warp-nn,
  `torch.no_grad()` for PyTorch).
- **Backward pass**: backpropagation of the gradients of all the outputs to the inputs and parameters, through the
  operations recorded by a single forward pass (`wp.Tape.backward(grads=...)` and
  `torch.autograd.backward(..., retain_graph=True)`).
- **Eager** mode (default) measures the end-to-end throughput, including the host overhead (Python, kernel launches)
  that is not hidden by the device execution, which dominates for small batch sizes. **CUDA graph** mode
  (`--cuda-graph`) replays captured graphs, measuring (mostly) the device execution.
- The benchmark allows TF32 math in PyTorch's matrix multiplications and convolutions (cuBLAS and cuDNN) by default,
  while warp-nn runs in full single precision. Use `--disable-tf32` to run PyTorch in full single precision too.
- The warp-nn backward pass includes copying the incoming gradients into the outputs' gradients on every call, as
  required by `wp.Tape.backward(grads=...)` (the adjoint kernels zero the outputs' gradients), while PyTorch uses
  them directly. This copy is a noticeable part of the backward pass of cheap modules for small batch sizes.
- `BatchNorm` (in training mode) does not support a batch size of 1, neither in warp-nn nor in PyTorch, so it is
  reported as `n/a`.

How it is measured, to produce results that can be used to make optimization decisions:

- **Warmup**: every pass is executed once when it is built (compiling/loading the warp-nn kernels, allocating the
  cached arrays, initializing PyTorch libraries) and before capturing CUDA graphs. Each implementation is then warmed
  up again before every measurement, and the device is kept busy for a while before benchmarking (and after slow
  builds, e.g. kernel compilation) so that its clocks ramp up.
- **Samples**: each timing sample runs a batch of iterations, calibrated so that it lasts at least
  `--min-sample-time` (20 ms by default), between device synchronizations. An untimed iteration precedes each
  sample. The garbage collector is disabled while timing.
- **Interleaving**: the samples of the implementations (PyTorch, current and baseline) are interleaved, one sample of
  each per round, cycling through all their orderings. Slow drifts of the device and host state (clocks, temperature,
  other processes) then affect all the implementations alike, and none of them is favored by the state left by the
  previous one.
- **Instance sets**: several instances of each implementation are built (`--instance-sets`, 2 by default), in
  alternating orders (PyTorch first, then the warp-nn implementations in swapped orders: current and baseline, then
  baseline and current), and each set of instances is measured with its share of the samples and of the time budget
  (and the same number of rounds). The memory placement of an instance, which depends on the allocation history,
  can make it a few percent slower than an identical one: alternating orders and averaging over the instances reduce
  this bias. For decisions on small differences, use more instance sets (e.g. `--instance-sets 4`, which also makes
  the speedup robust to an outlier instance). If the other instances cannot be built (e.g. out of memory), only the
  first set is measured.
- **Statistics**: the speedup of each instance set is the median of its per-round (paired) time ratios, and the
  reported speedup is the median of those (in log space; the geometric mean of two sets). Its confidence interval is
  estimated by bootstrapping the rounds within each instance set, and extended to cover the speedups of all the sets.
  A difference is only significant if all the instance sets agree on it.
  The (percentile bootstrap) confidence interval is slightly optimistic for few samples,
  and many cells are compared in a full run: expect a few spurious significant cells, which the minimum effect
  (`--min-effect`) mostly filters out.
- **Robust mode** (`--robust`): the performance of some kernels (e.g. memory-bound ones, for large batch sizes)
  depends on the memory placement of their arrays, sometimes by tens of percent, so a single instance can be
  "lucky" or "unlucky". With a fixed build order, such effects can show up as small (a few percent) but reproducible
  differences between identical implementations. The robust mode randomizes the placement of every instance (with
  randomly sized padding blocks allocated before building it) and uses 6 instance sets (unless `--instance-sets` is
  set), so that placement effects average out, and can only be reported as significant if all the sets agree.
  Each instance set measures at least a complete cycle of the orderings of the implementations (6 rounds for 3
  implementations), so 6 instance sets measure at least 36 rounds, regardless of `--samples` and `--max-time`.
  It is slower (about 2-3x), so use it before optimization decisions on large-batch, memory-bound modules
  (e.g. `--robust --modules LayerNorm "*Norm"`). The per-instance-set speedups (in the HTML tooltips and in the JSON
  report) show how sensitive a module is to its placement.

Tips:

- Close other GPU and CPU intensive applications (the host overhead is sensitive to CPU frequency scaling), and
  use a machine with stable clocks (e.g. a plugged-in laptop, or locked GPU clocks) for the most reliable results.
- To decide on small differences, increase the sample time and/or the number of samples (e.g.
  `--min-sample-time 0.04 --samples 60`) for the modules of interest. Running with the baseline equal to the
  current implementation (A/A test) shows the noise floor of the machine.

## Models benchmark

`models.py` benchmarks the inference of complete custom models in Warp-NN against matching PyTorch models
and against a baseline warp-nn implementation (as the modules benchmark). Unlike the modules benchmark, which measures
each Warp-NN module in isolation, it measures whole networks as they are deployed. Only the forward (inference)
pass is measured: input preparation and output processing are excluded. Recurrent models process one time step from
preallocated zero states, and their output states are not fed back during timing.

```bash
python -m perf.models --format markdown html json csv --output-dir benchmark-results
python perf/models.py --cuda-graph --models "*LSTM*"
```

| Model | Architecture | Mirrors |
|:---|:---|:---|
| `Newton MLP` | 2 → 3×32 ELU → 1 | A representative Newton `DriveNeuralMLP` actuator checkpoint |
| `Newton MLP (history)` | 6 → 3×32 ELU → 1 | The same, with history-stacked features |
| `Newton MLP (linear reference)` | 2 → 1 | Newton's `_build_mlp_onnx` fixture |
| `Newton LSTM` | LSTM (2 → 8) → Linear → 1 | Newton's `_LSTMNet` (`DriveNeuralLSTM`) |
| `Newton GRU` | GRUCell (4 → 4) → Linear → 1 | Newton's `TestDriveNeuralGRU` fixture (`DriveNeuralGRU`) |
| `Newton GRU (stacked, Tanh head)` | 2 GRUCells (4 → 4) → Linear → Tanh → 1 | The same, stacked with a Tanh head |
| `H1 policy MLP` | 69 → 3×128 ELU → 19 | Isaac Sim's H1 locomotion policy (`policy.onnx` of its `benchmarks.robot_motion.policy.h1` benchmark) |

The batch size is the number of independent model evaluations (e.g. actuators for the Newton networks, robots for the
H1 policy). Neither Newton nor Isaac Sim is required: the architectures are rebuilt with random weights.

To benchmark another model, append a `ModuleSpec` (the Warp-NN model, its PyTorch counterpart and its input
specifications) to `SPECS` in `specs/models/specs.py`. Reusable architectures (`MlpModel`, `LstmModel`, `GruCellModel`
and their `Torch*` counterparts) are defined in the `specs/models` package. The Warp-NN model must be built from the
`nn` namespace given to the spec's `warp` factory (the current or the baseline implementation): the architectures
provide class factories for it (e.g. `mlp_model_class(nn)`).

Models are selected with `--models` (case-insensitive, shell-style name patterns, e.g. `--models "Newton*"`; the
help lists the models). The other options are the same as the modules benchmark's, including the comparisons
(`--baseline-ref`, `--no-baseline` and `--no-pytorch`). Errors produce a nonzero exit status after writing the
reports, except errors of the baseline implementation only (e.g. a model with a module that it does not have yet).

## Profiling

Both entry points can profile the selected modules or models instead of benchmarking them (`--profile`), with
**NVIDIA Nsight Systems** (`nsys`) or **Tracy** (`tracy`, through Omniverse Kit's profiler). The selection, batch sizes,
implementations (PyTorch, current and baseline, with `--no-pytorch` and `--no-baseline`, which can be combined to
profile the current implementation alone), `--device`, `--cuda-graph` and `--seed` options apply. The timing,
statistics and output options are ignored: no report is written.

For each module/model and batch size, one instance of each implementation is built, then each pass of each
implementation is run once (warmup) and for `--profile-iterations` (10 by default) iterations. Each iteration is in its
own named range and ends with a device synchronization, so that the range spans its whole execution. The execution
order is (with N iterations):

```text
1. build (before the capture range, without ranges), one implementation after the other:
   torch      forward, forward recorded for the backward pass (autograd graph), backward
   current    forward (compiling/loading the kernels), forward recorded for the backward pass (tape), backward
   baseline   same as current
   (with --cuda-graph, each implementation also captures its graphs, running a few more passes, before the next one)
2. profiling (in the capture range and the "<name> [<batch size>]" range), pass by pass:
   forward    torch: warmup + N iterations, then current: warmup + N, then baseline: warmup + N
   backward   torch: warmup + N iterations, then current: warmup + N, then baseline: warmup + N
```

So the implementations of a pass are next to each other in the timeline. The backward iterations replay the backward
pass of the forward pass recorded when building (PyTorch's `retain_graph=True`, warp-nn's tape): they do not run a
forward pass. `--passes` selects the profiled passes (e.g. `--passes forward`; the builds still run both),
`--no-pytorch` and `--no-baseline` the profiled implementations, and the modules/models that are not differentiable
have no backward pass: the order of the remaining steps is the same.

In eager forward passes, the calls of the submodules (layers) of the modules and models are also annotated (warp-nn and
PyTorch), unless `--no-layer-ranges` is set. The annotations add a little host overhead (e.g. they disable PyTorch's
fast path of module calls), and the replays of CUDA graphs and the backward passes do not call the submodules (no layer
ranges).

| Range | Contents |
|:---|:---|
| `<name> [<batch size>]` | All the passes of all the implementations of a module/model, for a batch size |
| `<name> [<batch size>] / <implementation> / <pass>` | One iteration of a pass of an implementation (`torch`, `current` or `baseline`) |
| `<name> [<batch size>] / <implementation> / <layer> (<class>)` | One call of a submodule (e.g. `mlp.0 (Linear)`), nested in the iterations |

The range names are fully qualified (rather than relative to their parent range), so that the profilers' summaries,
which aggregate the ranges by name, give the statistics of each module/model, batch size, implementation and pass (or
layer).

### Nsight Systems

The ranges are NVTX ranges (emitted with PyTorch's NVTX bindings: no extra dependency), recorded when running under
`nsys profile` (a warning is printed otherwise):

```bash
# whole run in a single report (the builds, e.g. kernel compilation, are between the profiled ranges)
nsys profile --trace=cuda,nvtx,osrt \
    python -m perf.models --profile nsys --models "Newton*" --batch-sizes 4096

# one report per module/model and batch size, excluding the builds
nsys profile --trace=cuda,nvtx,osrt --capture-range=cudaProfilerApi --capture-range-end=repeat \
    python -m perf.modules --profile nsys --modules Linear LSTM

# statistics of the ranges (e.g. median time per iteration and per layer of each implementation)
nsys stats --report nvtx_sum report1.nsys-rep
```

The reports are written to the current directory as `report<n>.nsys-rep`, numbered from the first unused number (one
report per module/model and batch size with `--capture-range-end=repeat`, in the order of the profiling). The profiled
work of each module/model and batch size is surrounded by a CUDA profiler API capture range
(`cudaProfilerStart`/`cudaProfilerStop`). With `--capture-range=cudaProfilerApi`, use `--capture-range-end=repeat`:
nsys's default (`stop-shutdown`) terminates the process after the first module/model.

The CPU device (`--device cpu`) can also be profiled: the NVTX ranges only require a PyTorch build with CUDA support
(PyTorch's CPU-only builds do not have the NVTX bindings), and the capture ranges require CUDA. On a machine with CUDA,
the capture ranges initialize it (creating a context on the default GPU, before the first one), so
`--capture-range=cudaProfilerApi` works as with a CUDA device. Without CUDA, the capture ranges are skipped (with a
warning): profile the whole run, without `--capture-range=cudaProfilerApi`, e.g. with `nsys profile --trace=nvtx,osrt`.

To inspect a report in the Nsight Systems GUI, open it with `nsys-ui` (installed with Nsight Systems, e.g.
`/opt/nvidia/nsight-systems/<version>/bin/nsys-ui`), or copy it to a machine with Nsight Systems and open it with
*File > Open*:

```bash
nsys-ui report1.nsys-rep
```

In the *Timeline View*, expand the Python process: the **NVTX** row of its main thread shows the ranges (nested as
above), and the **CUDA HW** rows show the kernels and memory operations on the device, with the NVTX ranges projected
onto them (the device time of each range). Right-click a range and select *Zoom into Selection* to zoom on a
module/model, an implementation's iterations or a single iteration. The *Events View* and the *Stats System View* (e.g.
*NVTX Range Summary*, *CUDA GPU Kernel Summary*) at the bottom give the same statistics as `nsys stats`.

### Tracy

The ranges are Tracy zones, emitted with the profiler of an Omniverse Kit application (`carb.profiler`), which the
profiling session starts with the Tracy backend. It requires Omniverse Kit (`pip install omniverse-kit
--extra-index-url https://pypi.nvidia.com`, accepting its EULA, e.g. with `OMNI_KIT_ACCEPT_EULA=yes`) and a Tracy
client: download and unzip [tracy_bin](https://omnipackages.nvidia.com/packages/cloudfront/tracy_bin) version 0.11.1
(or 0.9.1 if you get protocol compatibility issues when connecting).

1. Launch `./Tracy` and click on *Connect*.
2. Run the benchmark with `--profile tracy`, e.g.:

    ```bash
    python -m perf.models --profile tracy --models "H1*" --batch-sizes 4096
    ```

The zones are host (CPU) zones: the iteration zones include the device execution (the device synchronization), but
the kernels are not shown. With `--tracy-python`, the Python function calls (of the main thread) are recorded instead,
in the capture ranges only (the profiled work of each module/model and batch size, without the builds): carb's Python
profiling drops the zones begun from Python, so the named zones (ranges) are not recorded, and Python profiling adds a
large host overhead. Setting `CARB_PROFILING_PYTHON=1` is not supported: it has no effect once Kit is imported (and the
zones lose their names when it is set before). At the end, the session waits 2 seconds before stopping the Tracy
profiler, so that the client completes the capture (e.g. fetching the zone names, which are shown as `???` otherwise).
The Kit application is not shut down (its shutdown terminates the process, losing the exit status): it is released when
the process exits.
