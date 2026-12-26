<h1 align="center">Warp-NN</h1>

<p align="center">
  <b>Neural Networks for <a href="https://nvidia.github.io/warp">NVIDIA Warp</a></b>
</p>

<p align="center">
  <a href="https://pypi.org/project/warp-nn"><img alt="PyPI" src="https://img.shields.io/pypi/v/warp-nn?color=76b900"></a>
  <a href="https://github.com/NVIDIA/warp-nn/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/NVIDIA/warp-nn/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://opensource.org/licenses/Apache-2.0"><img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg"></a>
</p>

<p align="center">
  <a href="https://nvidia.github.io/warp-nn/latest"><b>Documentation</b></a> ·
  <a href="https://nvidia.github.io/warp-nn/latest/examples/index.html">Examples</a> ·
  <a href="https://github.com/NVIDIA/warp-nn/blob/main/CHANGELOG.md">Changelog</a> ·
  <a href="https://github.com/NVIDIA/warp-nn/discussions">Discussions</a>
</p>

---

Warp-NN is a Warp-native Python library for building, training and running neural networks
for Physical AI: simulation, robotics, control and differentiable computing.
Models are made of Warp arrays and Warp kernels, so they sit right next to your simulation code:
no framework bridge, no host round-trips, and a whole training step can be replayed as a single CUDA graph.

## Why Warp-NN

- **Warp-native.** Models are Warp arrays (`wp.array`) and kernels (`wp.kernel`), differentiable with `wp.Tape` alongside your own code.
- **CUDA graph-capturable.** Capture a full training step (forward, backward and optimizer) into a single CUDA graph.
- **ONNX inference on Warp.** Load an `.onnx` model and run it on Warp kernels, with no `onnxruntime` dependency.

It all comes with a PyTorch-like API (`nn.Module`, `nn.Linear`, `optimizers.Adam`…),
a broad set of [layers, activations, operators and optimizers](https://nvidia.github.io/warp-nn/latest/api/index.html),
and readable kernels with [tunable launch configurations](https://nvidia.github.io/warp-nn/latest/guide/benchmark-profile/index.html).

## Quickstart

Install Warp-NN using the following command.
See the [installation guide](https://nvidia.github.io/warp-nn/latest/guide/installation.html) for more details.

```bash
pip install warp-nn          # default
pip install warp-nn[onnx]    # with ONNX support
```

Train an MLP, capturing the whole training step in a CUDA graph:

<!-- copy of docs/snippets/quickstart.py (checked by tests/test_docs_snippets.py) -->
```python
import warp as wp
from warp_nn import nn, optimizers


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )
        super().__post_init__()  # must be called last

    def __call__(self, x):
        return self.net(x)


@wp.kernel
def mse_loss(
    pred: wp.array2d[wp.float32],
    target: wp.array2d[wp.float32],
    loss: wp.array1d[wp.float32],
):
    i, j = wp.tid()
    diff = pred[i, j] - target[i, j]
    wp.atomic_add(loss, 0, diff * diff)


model = MLP().to("cuda")
optimizer = optimizers.Adam(model.parameters(), lr=1e-3, disable_graph=True)

x = wp.ones((256, 128), dtype=wp.float32, device="cuda")
y = wp.zeros((256, 10), dtype=wp.float32, device="cuda")
loss = wp.zeros(1, dtype=wp.float32, device="cuda", requires_grad=True)


def train_step():
    loss.zero_()
    with wp.Tape() as tape:
        pred = model(x)
        wp.launch(mse_loss, dim=pred.shape, inputs=[pred, y], outputs=[loss])
    tape.backward(loss)
    optimizer.step()
    tape.zero()


train_step()  # warm-up: compiles kernels and allocates buffers
with wp.ScopedCapture() as capture:  # forward + backward + optimizer -> one CUDA graph
    train_step()

for _ in range(1000):
    wp.capture_launch(capture.graph)
```

Run an exported ONNX policy on Warp kernels (requires the `onnx` extra):

```python
from warp_nn.runtime import OnnxRuntime

observations = wp.zeros((4, 6), dtype=wp.float32, device="cuda")  # batch of 4 observations

policy = OnnxRuntime("policy.onnx", device="cuda")
actions = policy({"obs": observations})["actions"]
```

## What's inside

| Component | Contents |
|---|---|
| [**Layers**](https://nvidia.github.io/warp-nn/latest/api/layers.html) | Linear, convolutional, recurrent, normalization, pooling and container layers |
| [**Activations**](https://nvidia.github.io/warp-nn/latest/api/activations.html) | Common activation functions |
| [**Operators**](https://nvidia.github.io/warp-nn/latest/api/operators.html) | Math, logical, bitwise, reduction and shape operators |
| [**Optimizers**](https://nvidia.github.io/warp-nn/latest/api/optimizers.html) | Gradient-based optimizers, with gradient clipping |
| [**Initializers**](https://nvidia.github.io/warp-nn/latest/api/initializers.html) | Parameter initialization functions |
| [**Runtime**](https://nvidia.github.io/warp-nn/latest/api/runtime.html) | Run ONNX models on Warp kernels |

See the [API reference](https://nvidia.github.io/warp-nn/latest/api/index.html) for the full list.

## Examples and integrations

- [Variational Autoencoder (VAE)](https://github.com/NVIDIA/warp-nn/tree/main/examples/vae): train and test a VAE on MNIST.
- [skrl](https://skrl.readthedocs.io): GPU-accelerated reinforcement learning in PyTorch, JAX and Warp.

## Scope

Warp-NN focuses on **neural networks running inside Warp-based pipelines**.
It is not a general-purpose replacement for PyTorch, JAX or other ML frameworks.
Although the library strives to offer high-performance implementations,
they may not always outperform other highly optimized solutions for NVIDIA GPUs that use
[cuBLAS](https://developer.nvidia.com/cublas) / [cuDNN](https://developer.nvidia.com/cudnn).

> **Disclaimer:**
> Warp-NN is not part of the `warp-lang` package, and it is not maintained by the [NVIDIA Warp](https://nvidia.github.io/warp) core team.
> It is a Warp ecosystem library maintained by [@Toni-SM](https://github.com/Toni-SM) / [NVIDIA Isaac Sim](https://github.com/isaac-sim).
> Issues, releases, roadmap, and support are managed by the maintainers of this repository.

## Support and contributing

- Questions and ideas: [GitHub Discussions](https://github.com/NVIDIA/warp-nn/discussions)
- Bugs and feature requests: [GitHub Issues](https://github.com/NVIDIA/warp-nn/issues)
- Contributions are welcome. See the [Contribution Guide](https://github.com/NVIDIA/warp-nn/blob/main/CONTRIBUTING.md).

## License

Warp-NN is released under the [Apache License 2.0](https://github.com/NVIDIA/warp-nn/blob/main/LICENSE.md).
This project will download and install additional third-party open source software projects.
Review the license terms of these open source projects before use.
