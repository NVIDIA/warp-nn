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

"""Tests of the launches recorded once per input shape (see :py:class:`~warp_nn.utils.launch.KernelLauncher`) by the
modules that launch their kernels themselves (rather than through a common implementation)."""

import pytest

import numpy as np
import warp as wp

import warp_nn.nn as nn
from warp_nn.utils import cache

from .. import utilities


# module factory, input shapes, and whether the inputs may be strided views
_MODULES = [
    (lambda: nn.Linear(5, 4), [(3, 5)], False),
    (lambda: nn.Linear(5, 4, bias=False), [(3, 5)], False),
    (lambda: nn.Conv1D(3, 4, 3, padding=1), [(2, 3, 8)], False),
    (lambda: nn.Conv2D(3, 4, 3, stride=2), [(2, 3, 7, 7)], False),
    (lambda: nn.MaxPool1D(2), [(2, 3, 8)], True),
    (lambda: nn.MaxPool2D(3, stride=2, padding=1), [(2, 3, 7, 7)], True),
    (lambda: nn.AvgPool1D(3, padding=1), [(2, 3, 8)], True),
    (lambda: nn.AvgPool2D(2), [(2, 3, 6, 6)], True),
    (lambda: nn.GlobalAvgPool(), [(2, 3, 6, 6)], True),
    (lambda: nn.GlobalMaxPool(), [(2, 3, 8)], True),
    (lambda: nn.Softmax(dim=1), [(3, 4, 5)], True),
    (lambda: nn.LogSoftmax(dim=0), [(3, 4, 5)], True),
    (lambda: nn.Concatenate(dim=1), [(2, 3), (2, 0), (2, 4)], False),
]
_IDS = [
    "Linear",
    "Linear-no-bias",
    "Conv1D",
    "Conv2D",
    "MaxPool1D",
    "MaxPool2D",
    "AvgPool1D",
    "AvgPool2D",
    "GlobalAvgPool",
    "GlobalMaxPool",
    "Softmax",
    "LogSoftmax",
    "Concatenate",
]


def _module(factory, device):
    module = factory().to(device)
    utilities.init_parameters(module.parameters())
    return module


def _strided(values, device):
    # a strided view (along the last dimension) with the given values
    wide = np.zeros(values.shape[:-1] + (2 * values.shape[-1],), dtype=values.dtype)
    wide[..., ::2] = values
    return wp.array(wide, device=device)[(slice(None),) * (values.ndim - 1) + (slice(None, None, 2),)]


def _reference(module, inputs):
    # the output of the module computed without its recorded launches
    cache.clear(module)
    return module(*inputs).numpy()


@pytest.mark.parametrize("factory, shapes, strided", _MODULES, ids=_IDS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_inputs_replayed(capsys, device, factory, shapes, strided):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    module = _module(factory, device)
    # other input arrays (and strided views, if supported) of the same shapes, passed to the launches recorded by the
    # last reference
    first = [wp.array(utilities.sample_array(shape), device=device) for shape in shapes]
    cases = [[wp.array(utilities.sample_array(shape), device=device) for shape in shapes]]
    if strided:
        cases.append([_strided(utilities.sample_array(shape), device) for shape in shapes])
    expected = [_reference(module, inputs) for inputs in cases]
    module(*first)
    for inputs, reference in zip(cases, expected):
        np.testing.assert_allclose(module(*inputs).numpy(), reference, rtol=1e-5, atol=1e-6)
    # the same launches are replayed for every input of the same shapes, with the same output
    assert len(module.cache.group("launch")) == 1
    assert len(module.cache.group("output")) == 1
    # one launch per input shape
    module(*[wp.array(utilities.sample_array((shape[0] + 1,) + shape[1:]), device=device) for shape in shapes])
    assert len(module.cache.group("launch")) == 2


@pytest.fixture
def set_params(monkeypatch):
    # the indices of the arguments bound again by the replays
    calls = []
    original = wp.Launch.set_param_at_index

    def set_param_at_index(self, index, value, adjoint=False):
        calls.append(index)
        return original(self, index, value, adjoint)

    monkeypatch.setattr(wp.Launch, "set_param_at_index", set_param_at_index)
    return calls


@pytest.mark.parametrize("factory, shapes, strided", _MODULES, ids=_IDS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_same_inputs_not_bound(capsys, device, factory, shapes, strided, set_params):
    # replaying with the same inputs binds no argument again (e.g. the window vectors of the pooling modules)
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    module = _module(factory, device)
    inputs = [wp.array(utilities.sample_array(shape), device=device) for shape in shapes]
    expected = module(*inputs).numpy()
    for _ in range(2):
        np.testing.assert_allclose(module(*inputs).numpy(), expected, rtol=1e-6)
    assert set_params == []


@pytest.mark.parametrize(
    "factory, attribute, value",
    [
        (lambda: nn.MaxPool2D(2), "stride", (1, 1)),
        (lambda: nn.MaxPool1D(3), "dilation", (2,)),
        (lambda: nn.AvgPool2D(3), "padding", (1, 1)),
    ],
    ids=["MaxPool2D-stride", "MaxPool1D-dilation", "AvgPool2D-padding"],
)
def test_window_after_clearing_cache(capsys, factory, attribute, value):
    # the window arguments are cached with the launchers: clearing the cache applies a changed window
    module = factory()
    input = wp.array(utilities.sample_array((2, 3) + (9,) * len(module.kernel_size)))
    module(input)
    setattr(module, attribute, value)
    cache.clear(module)
    reference = factory()
    setattr(reference, attribute, value)
    np.testing.assert_allclose(module(input).numpy(), reference(input).numpy())


@pytest.mark.parametrize("factory, shapes, strided", _MODULES, ids=_IDS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_gradients_replayed(capsys, device, factory, shapes, strided):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    module = _module(factory, device)
    values = [utilities.sample_array(shape) for shape in shapes]
    weights = None

    def gradients():
        nonlocal weights
        for parameter in module.parameters():
            parameter.grad.zero_()
        inputs = [wp.array(value, device=device, requires_grad=True) for value in values]
        tape = wp.Tape()
        with tape:
            output = module(*inputs)
        if weights is None:
            weights = wp.array(utilities.sample_array(tuple(output.shape)), device=device)
        tape.backward(grads={output: weights})
        return [input.grad.numpy() for input in inputs] + [parameter.grad.numpy() for parameter in module.parameters()]

    # recorded launches, and new launchers at every call (without the cache) for the expected gradients
    gradients()
    cache.set_enabled(False)
    try:
        expected = gradients()
    finally:
        cache.set_enabled(True)
    # replayed launches, recorded on another tape
    for result, array in zip(gradients(), expected):
        np.testing.assert_allclose(result, array, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dropout_replayed(capsys, device):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    module = nn.Dropout(0.5).to(device)
    values = utilities.sample_array((64, 32))
    input = wp.array(values, device=device)
    masks = []
    for _ in range(3):
        output = module(input).numpy()
        # the kept values are scaled
        mask = output != 0.0
        np.testing.assert_allclose(output[mask], 2.0 * values[mask], rtol=1e-6)
        masks.append(mask)
    # the replayed launches increment the seed: another mask at every call
    assert not np.array_equal(masks[0], masks[1]) and not np.array_equal(masks[1], masks[2])
    # the mask launchers (for the input shape) and the seed launcher (for all the shapes)
    assert len(module.cache.group("launch")) == 2
    module(wp.array(utilities.sample_array((8, 32)), device=device))
    assert len(module.cache.group("launch")) == 3


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dropout_gradients_replayed(capsys, device):
    # the gradients of the replayed launches are those of the mask drawn at each call
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    module = nn.Dropout(0.5).to(device)
    values = utilities.sample_array((64, 32))
    weights = utilities.sample_array((64, 32))
    masks = []
    for _ in range(3):  # recorded, then replayed
        input = wp.array(values, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            output = module(input)
        tape.backward(grads={output: wp.array(weights, device=device)})
        mask = output.numpy() != 0.0
        np.testing.assert_allclose(input.grad.numpy(), np.where(mask, 2.0 * weights, 0.0), rtol=1e-6)
        masks.append(mask)
    assert not np.array_equal(masks[0], masks[1]) and not np.array_equal(masks[1], masks[2])
