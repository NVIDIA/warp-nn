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

import hypothesis
import hypothesis.strategies as st
import pytest

import torch

import numpy as np
import warp as wp

import warp_nn.nn as nn
from warp_nn.optimizers import Adam, AdamW, Optimizer

from .. import utilities


@wp.kernel
def _sum_loss(a: wp.array2d(dtype=float), loss: wp.array1d(dtype=float)):
    i, j = wp.tid()
    wp.atomic_add(loss, 0, a[i, j])


def _create_modules(device: str) -> tuple[torch.nn.Module, nn.Module]:
    """Create a PyTorch and a Warp-NN linear module with the same parameters."""
    torch_module = torch.nn.Linear(in_features=2, out_features=2)
    torch_module.to(device)
    warp_module = nn.Linear(in_features=2, out_features=2)
    warp_module.to(device)
    utilities.init_parameters(torch_module.parameters())
    utilities.init_parameters(warp_module.parameters(as_array=True))
    return torch_module, warp_module


def _check_steps(
    torch_module: torch.nn.Module,
    warp_module: nn.Module,
    torch_optimizer: torch.optim.Optimizer,
    warp_optimizer: Optimizer,
    *,
    device: str,
    dtype: type,
    max_norm: float | None,
    steps: int = 10,
) -> None:
    """Run optimization steps with both frameworks, and check that gradients and parameters match."""
    torch_old_parameters = [torch.clone(parameter) for parameter in torch_module.parameters()]
    warp_old_parameters = [wp.clone(parameter) for parameter in warp_module.parameters(as_array=True)]
    warp_loss = wp.zeros((1,), dtype=wp.float32, requires_grad=True, device=device)
    for i in range(steps):
        msg = f"optimization step {i+1}/{steps}"
        # create inputs
        array_input = utilities.sample_array(shape=[10, 2], dtype=dtype)
        torch_input = torch.tensor(array_input, device=device, requires_grad=True)
        warp_input = wp.array(array_input, device=device, requires_grad=True)
        # compute loss
        # - torch
        torch_output = torch_module(torch_input)
        torch_loss = torch_output.sum()
        torch_loss.backward()
        # - warp
        warp_loss.zero_()
        with wp.Tape() as warp_tape:
            warp_output = warp_module(warp_input)
            wp.launch(_sum_loss, dim=warp_output.shape, inputs=[warp_output, warp_loss], device=device)
        warp_tape.backward(warp_loss)
        # step optimizers
        if max_norm is not None:
            torch.nn.utils.clip_grad_norm_(torch_module.parameters(), max_norm)
        torch_optimizer.step()
        warp_optimizer.step()
        # check (clipped, if any) gradients
        utilities.check_arrays(
            [parameter.grad for parameter in torch_module.parameters()],
            [parameter.grad for parameter in warp_module.parameters(as_array=True)],
            flatten=True,
            msg=msg,
        )
        # - reset gradients
        torch_optimizer.zero_grad()
        warp_tape.zero()
        # check parameters
        torch_new_parameters = [torch.clone(parameter) for parameter in torch_module.parameters()]
        warp_new_parameters = [wp.clone(parameter) for parameter in warp_module.parameters(as_array=True)]
        # - check different between both frameworks
        utilities.check_arrays(torch_new_parameters, warp_new_parameters, flatten=True, msg=msg)
        # - check different between old and new parameters
        utilities.check_arrays(torch_old_parameters, torch_new_parameters, test="not-equal", msg=msg)
        utilities.check_arrays(warp_old_parameters, warp_new_parameters, test="not-equal", msg=msg)
        torch_old_parameters = torch_new_parameters
        warp_old_parameters = warp_new_parameters


@hypothesis.given(learning_rate=st.floats(min_value=1e-5, max_value=1e-1))
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    max_examples=15,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
# optimizer-specific parameters
@pytest.mark.parametrize("max_norm", [None, 1.0])
@pytest.mark.parametrize("eps", [1e-8, 1e-6])
@pytest.mark.parametrize("betas", [(0.9, 0.999), (0.8, 0.888)])
# test-specific parameters
@pytest.mark.parametrize("disable_graph", [True, False])
@pytest.mark.parametrize("ndim", [2])
@pytest.mark.parametrize("dtype", [wp.float32])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_step(capsys, device, dtype, ndim, disable_graph, betas, eps, max_norm, learning_rate):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")

    torch_module, warp_module = _create_modules(device)
    torch_optimizer = torch.optim.Adam(torch_module.parameters(), lr=learning_rate, betas=betas, eps=eps)
    warp_optimizer = Adam(
        warp_module.parameters(as_array=True),
        lr=learning_rate,
        betas=betas,
        eps=eps,
        max_norm=max_norm,
        device=device,
        disable_graph=disable_graph,
    )
    _check_steps(
        torch_module, warp_module, torch_optimizer, warp_optimizer, device=device, dtype=dtype, max_norm=max_norm
    )


# optimizer-specific parameters
@pytest.mark.parametrize("max_norm", [None, 1.0])
@pytest.mark.parametrize("weight_decay", [0.1, 0.9])
@pytest.mark.parametrize("variant", ["coupled", "decoupled", "adamw"])
# test-specific parameters
@pytest.mark.parametrize("disable_graph", [True, False])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_weight_decay(capsys, device, disable_graph, variant, weight_decay, max_norm):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")

    lr = 1e-2
    torch_module, warp_module = _create_modules(device)
    parameters = warp_module.parameters(as_array=True)
    kwargs = {
        "lr": lr,
        "weight_decay": weight_decay,
        "max_norm": max_norm,
        "device": device,
        "disable_graph": disable_graph,
    }
    if variant == "adamw":
        torch_optimizer = torch.optim.AdamW(torch_module.parameters(), lr=lr, weight_decay=weight_decay)
        warp_optimizer = AdamW(parameters, **kwargs)
    else:
        decoupled = variant == "decoupled"
        torch_optimizer = (torch.optim.AdamW if decoupled else torch.optim.Adam)(
            torch_module.parameters(), lr=lr, weight_decay=weight_decay
        )
        warp_optimizer = Adam(parameters, decoupled_weight_decay=decoupled, **kwargs)
    _check_steps(
        torch_module, warp_module, torch_optimizer, warp_optimizer, device=device, dtype=wp.float32, max_norm=max_norm
    )


# test-specific parameters
@pytest.mark.parametrize("disable_graph", [True, False])
@pytest.mark.parametrize("optimizer_class", [Adam, AdamW])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_step_lr(capsys, device, optimizer_class, disable_graph):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")

    # the learning rate given to `step` (read by the captured graph) scales the update and the decoupled weight decay
    torch_module, warp_module = _create_modules(device)
    torch_class = torch.optim.AdamW if optimizer_class is AdamW else torch.optim.Adam
    torch_optimizer = torch_class(torch_module.parameters(), lr=1e-3)
    warp_optimizer = optimizer_class(
        warp_module.parameters(as_array=True), lr=1e-3, device=device, disable_graph=disable_graph
    )
    # each step's learning rate is set by the PyTorch step (run first), and passed to the Warp-NN step
    lrs = iter([1e-2, 1e-2, 5e-2, 1e-3, 2e-2, 2e-2, 1e-2, 5e-3, 1e-1, 1e-2])
    torch_step, warp_step = torch_optimizer.step, warp_optimizer.step

    def torch_step_with_lr():
        lr = next(lrs)
        for group in torch_optimizer.param_groups:
            group["lr"] = lr
        torch_step()

    torch_optimizer.step = torch_step_with_lr
    warp_optimizer.step = lambda: warp_step(lr=torch_optimizer.param_groups[0]["lr"])
    _check_steps(
        torch_module, warp_module, torch_optimizer, warp_optimizer, device=device, dtype=wp.float32, max_norm=None
    )


# test-specific parameters
@pytest.mark.parametrize("disable_graph", [True, False])
@pytest.mark.parametrize("optimizer_class", [Adam, AdamW])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_clip_by_total_norm_then_step(capsys, device, optimizer_class, disable_graph):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")

    # `clip_by_total_norm` sets the `max_norm` of the subsequent steps (an integer one too, or None to stop clipping),
    # recreating their kernels, whether the step is captured as a graph or not
    torch_module, warp_module = _create_modules(device)
    torch_class = torch.optim.AdamW if optimizer_class is AdamW else torch.optim.Adam
    torch_optimizer = torch_class(torch_module.parameters(), lr=1e-2)
    warp_optimizer = optimizer_class(
        warp_module.parameters(as_array=True), lr=1e-2, device=device, disable_graph=disable_graph
    )
    # a step without clipping, with zero gradients (PyTorch skips the parameters without gradients)
    for parameter in torch_module.parameters():
        parameter.grad = torch.zeros_like(parameter)
    torch_optimizer.step()
    warp_optimizer.step()
    # change `max_norm` (between steps, the gradients are zero: there is nothing to clip)
    for max_norm in [1, 2.0, None]:
        warp_optimizer.clip_by_total_norm(max_norm, disable_graph=disable_graph)
        _check_steps(
            torch_module,
            warp_module,
            torch_optimizer,
            warp_optimizer,
            device=device,
            dtype=wp.float32,
            max_norm=max_norm,
            steps=3,
        )


def test_adamw_defaults(capsys):
    # AdamW is Adam with decoupled weight decay, and PyTorch's default weight decay
    optimizer = AdamW([wp.zeros((3,), dtype=wp.float32, device="cpu", requires_grad=True)], device="cpu")
    assert optimizer._decoupled_weight_decay is True
    assert optimizer._weight_decay == torch.optim.AdamW([torch.zeros(1, requires_grad=True)]).defaults["weight_decay"]


# test-specific parameters
@pytest.mark.parametrize("betas", [(0.9, 0.999), (0.9, 0.9999999), (0.99, 0.99999)])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_bias_correction_precision(capsys, device, betas):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")

    # with beta close to 1, the bias correction (1 - beta^t) computed from beta in single precision suffers from
    # cancellation and from beta's rounding: it is updated from (1 - beta) instead. Constant gradients give an update of
    # exactly lr * gradient / (|gradient| + eps) at each step, over the first steps and later ones.
    # Note: the bias corrections' precision over long runs is checked by `test_bias_correction_long_run`
    gradient = np.full((10,), 1e-3, dtype=np.float32)
    parameter = wp.zeros(gradient.shape, dtype=wp.float32, device=device, requires_grad=True)
    parameter.grad.assign(gradient)
    optimizer = Adam([parameter], lr=1e-2, betas=betas, eps=0.0, device=device)
    for i in range(1000):
        optimizer.step()
        if i < 3 or (i + 1) % 100 == 0:
            expected = wp.array(np.full_like(gradient, -(i + 1.0) * 1e-2))
            utilities.check_arrays([expected], [parameter], rtol=1e-4, atol=0.0, msg=f"step {i + 1}")


# test-specific parameters
@pytest.mark.parametrize("beta", [0.999, 0.9999, 0.99999, 0.9999999, 0.99999999])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_bias_correction_long_run(capsys, device, beta):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")

    # the bias corrections (1 - beta^t) must stay accurate (to double precision) after many steps: kept in single
    # precision, they would lose that accuracy, and their update (1 - beta) * (1 - c) would stall far from 1 for the
    # betas closest to 1 (where it is below half a float32 ulp of c). The steps start from the exact bias corrections
    # after `start` steps, set in the (private) device state: reaching them by stepping would take up to ~1e9 steps
    start, steps = int(5.0 / (1.0 - beta)), 100
    parameter = wp.zeros((10,), dtype=wp.float32, device=device, requires_grad=True)
    optimizer = Adam([parameter], betas=(beta, beta), device=device)

    def exact(t: int) -> float:
        # 1 - beta^t, in double precision
        return -np.expm1(t * np.log1p(-(1.0 - beta)))

    optimizer._bias_corrections.assign(np.full(2, exact(start)))
    for _ in range(steps):
        optimizer.step()
    expected = exact(start + steps)
    assert np.allclose(optimizer._bias_corrections.numpy(), expected, rtol=0.0, atol=1e-12), expected
    # ... with the change of the bias corrections (above the single-precision stall)
    assert np.all(1.0 - optimizer._bias_corrections.numpy() < 1.0 - exact(start))


# test-specific parameters
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_eps(capsys, device):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")

    # each `eps` specializes the kernels: optimizers (created one after the other in the same process)
    # must not share them. After the first step, the update is: lr * gradient / (|gradient| + eps)
    gradient = np.full((100,), 1e-3, dtype=np.float32)
    for eps in [1e-8, 1.0]:
        parameter = wp.zeros(gradient.shape, dtype=wp.float32, device=device, requires_grad=True)
        parameter.grad.assign(gradient)
        optimizer = Adam([parameter], lr=1.0, eps=eps, device=device)
        optimizer.step()
        expected = wp.array(-gradient / (np.abs(gradient) + eps))
        utilities.check_arrays([expected], [parameter], atol=1e-4, msg=f"eps: {eps}")
