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
| `modules.py` | Entry point of the modules benchmark |
| `models.py` | Entry point of the models benchmark |
| `optimizers.py` | Entry point of the optimizers benchmark |
| `specs/modules/` | Benchmarked modules (`SPECS`, by category) |
| `specs/models/` | Benchmarked models: their architectures (Warp-NN and PyTorch) and specifications (`SPECS`) |
| `specs/optimizers/` | Benchmarked optimizers: configurations, parameter layouts, steps (Warp-NN and PyTorch), specifications (`SPECS`) and labels (`LABELS`) |
| `_impl/` | Implementation (private), shared by the entry points: |
| `_impl/_specs.py` | Input and module specifications (`InputSpec`, `ModuleSpec`) and benchmark labels (`Labels`), shared by the entry points |
| `_impl/_cli.py` | Command line arguments and selection of the specifications |
| `_impl/_main.py` | Benchmark loop: run (or profile) the selected specifications and write the reports |
| `_impl/_environment.py` | Description of the environment (hardware, software versions, commits) in the report metadata |
| `_impl/_benchmark.py` | Benchmark of a specification at a batch size (instances, measurements and statistics) |
| `_impl/_runners.py` | Forward and backward runners (eager or CUDA graph) of the implementations |
| `_impl/_timing.py` | Interleaved timing of the runners |
| `_impl/_profiling.py` | Profiling of the runners with Nsight Systems or Tracy (named ranges, layer annotations) |
| `_impl/_baseline.py` | Export and import of the baseline implementation from a git reference |
| `_impl/_report.py` | Reports (Markdown, HTML, JSON and CSV) |

The entry points only declare what they benchmark (specifications and defaults), so a new benchmark is a new
`<name>.py` that calls `_impl._main.main` with its specifications (e.g. defined in a `specs/<name>/` package), and
its labels (`Labels`) if its passes or size axis are not the modules' ones (e.g. the optimizers: a single `step` pass,
without batch sizes).
