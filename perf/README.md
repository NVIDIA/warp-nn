# Benchmarking and profiling

The usage of the benchmarks and profiling (setup, commands, reports, methodology, Nsight Systems and Tracy) is
documented in the **User Guide > Benchmark & Profile** section of the documentation
(`docs/guide/benchmark-profile/`).

```bash
# Warp-NN modules (forward and backward passes)
python -m perf.modules benchmark --help
python -m perf.modules profile --help

# custom models (inference)
python -m perf.models benchmark --help
python -m perf.models profile --help

# optimizers (optimization step)
python -m perf.optimizers benchmark --help
python -m perf.optimizers profile --help
```

## Layout

| File | Contents |
|:---|:---|
| `modules.py` | Entry point of the modules benchmark, and how a module (or model) is benchmarked: `ModuleSpec`, `InputSpec`, forward and backward passes, batch sizes (`BatchSizePlatform`, `--batch-sizes`) |
| `models.py` | Entry point of the models benchmark (models are specified as modules, or as ONNX graphs run by the ONNX runtime; forward pass only) |
| `optimizers.py` | Entry point of the optimizers benchmark, and how an optimizer is benchmarked: `OptimizerSpec`, `Layout`, optimization steps (Warp-NN and PyTorch) |
| `implementations/platform.py` | Implementations compared by the Warp-NN benchmarks (current and baseline Warp-NN, PyTorch) and their platform: device operations, CUDA graph capture, command line options, environment description (re-exported by `implementations/`) |
| `implementations/baseline.py` | Export and import of the baseline Warp-NN implementation from a git reference |
| `specifications/modules/` | Benchmarked modules (`SPECS`) |
| `specifications/models/` | Benchmarked models: their architectures (Warp-NN and PyTorch) and specifications (`SPECS`) |
| `specifications/models/isaac_lab.py` | Isaac Lab's ONNX actuator networks (`ONNX_SPECS`), benchmarked through `warp_nn.runtime.OnnxRuntime` (`OnnxModelSpec`) |
| `specifications/optimizers/` | Benchmarked optimizers: configurations, parameter layouts and specifications (`SPECS`) |
| `_impl/` | Generic engine (private), independent of what is benchmarked and of the frameworks: |
| `_impl/_specs.py` | Contract between the engine and the entry points: `Benchmark`, `Spec`, `Runner`, `Implementation`, `Context`, `Session` and `Platform` |
| `_impl/_cli.py` | Command line arguments (derived from the `Benchmark`) and selection of the specifications |
| `_impl/_main.py` | Benchmark loop: open the platform's session, run (or profile) the selected specifications and write the reports |
| `_impl/_benchmark.py` | Benchmark of a specification: instance sets, measurements and comparisons of the candidate against its references |
| `_impl/_timing.py` | Interleaved timing and statistics |
| `_impl/_profiling.py` | Profiling with Nsight Systems or Tracy (named ranges per spec and pass of the candidate implementation) |
| `_impl/_report.py` | Reports (Markdown, HTML, JSON and CSV) |

The engine compares a candidate implementation against one or more reference implementations: it only sees
specifications that build, for each implementation, a runner (a mapping of pass names to callables), and a session
that provides the implementations and the device operations (synchronization, memory, padding, warmup). Nothing in
`_impl/` depends on Warp, PyTorch or Warp-NN, nor on the passes (forward, backward, step) of what is benchmarked.

The engine knows nothing about the workloads: each specification builds its own inputs (whatever they are) and only
describes itself with display `parameters` (e.g. its batch size), which the reports and the profiling ranges show.
Options that parametrize the specifications (e.g. `--batch-sizes`) belong to the platform, which expands the selected
specifications (`Platform.expand`).

A new benchmark is a new `<name>.py` that declares a `Benchmark` (its specifications, platform, passes and display
names) and calls `_impl._main.main(argv, benchmark)`. Its specifications implement the `Spec` protocol (`name`,
`passes`, `parameters` and `build(implementation, context)`), e.g. by deriving from
`implementations.WarpTorchSpec` to compare Warp-NN against PyTorch on the `implementations.PLATFORM`, or with another
`Platform` to compare other implementations.

`Context`, `Spec`, `Platform` and `Benchmark` are generic in the type of the session, so that type checkers verify that
the platform opens the session that the specifications need: e.g. `WarpTorchSpec` builds from a
`Context[WarpTorchSession]` and `WarpTorchPlatform` is a `Platform[WarpTorchSession]`, while a specification that
builds from a `Context[Session]` runs on any platform.

The names of the implementations and of the passes key the errors of the results (e.g. `baseline`, `forward`,
`baseline (forward)`, or `benchmark` for an unexpected failure of a whole specification). They must then be non-blank,
printable (e.g. without newlines, which would break the report rows), without parentheses or surrounding whitespace,
and other than `benchmark` (`_specs.SPEC_ERROR`). The implementation names must also be unique and differ from the
pass names. A benchmark or a session that breaks these rules is rejected before running anything.
