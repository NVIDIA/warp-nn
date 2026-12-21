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

"""Tests of the common implementation of the normalization modules (``TrailingNormalization`` and
``ChannelNormalization``): the layout of the input views, and the launches recorded per input shape."""

import pytest

import numpy as np
import warp as wp

import warp_nn.nn as nn
from warp_nn.modules._impl.normalization_module import Layout
from warp_nn.utils import cache

from .. import utilities


# modules, and their input shape
_MODULES = [
    (lambda: nn.LayerNorm((4, 5)), (3, 4, 5)),
    (lambda: nn.RMSNorm(5), (3, 4, 5)),
    (lambda: nn.GroupNorm(2, 4), (3, 4, 5)),
    (lambda: nn.InstanceNorm(4, affine=True), (3, 4, 5)),
    (lambda: nn.BatchNorm(4), (3, 4, 5)),
    (lambda: nn.BatchNorm(4, track_running_stats=False), (3, 4, 5)),
]
_IDS = ["LayerNorm", "RMSNorm", "GroupNorm", "InstanceNorm", "BatchNorm", "BatchNorm-untracked"]


def _module(factory, device):
    # a module with non-trivial (and deterministic) affine parameters, if any
    module = factory().to(device)
    utilities.init_parameters(module.parameters())
    return module


def _reference(module, input):
    # the output of the module computed without its recorded launches
    cache.clear(module)
    return module(input).numpy()


@pytest.mark.parametrize(
    "factory, shape, expected",
    [
        (
            lambda: nn.LayerNorm((4, 5)),
            (2, 3, 4, 5),
            Layout(statistics_shape=(1, 6, 20), view_shape=(6, 20, 1), batch_stride=1, group_size=20),
        ),
        (
            lambda: nn.RMSNorm(5),
            (2, 3, 5),
            Layout(statistics_shape=(1, 6, 5), view_shape=(6, 5, 1), batch_stride=1, group_size=5),
        ),
        (
            lambda: nn.GroupNorm(2, 6),
            (3, 6, 4, 5),
            Layout(statistics_shape=(1, 6, 60), view_shape=(3, 6, 20), batch_stride=2, group_size=3),
        ),
        (
            lambda: nn.InstanceNorm(6),
            (3, 6, 4),
            Layout(statistics_shape=(1, 18, 4), view_shape=(3, 6, 4), batch_stride=6, group_size=1),
        ),
        (
            lambda: nn.BatchNorm(6),
            (3, 6, 4, 5),
            Layout(statistics_shape=(3, 6, 20), view_shape=(3, 6, 20), batch_stride=0, group_size=1),
        ),
        (
            lambda: nn.BatchNorm(6),
            (3, 6),
            Layout(statistics_shape=(3, 6, 1), view_shape=(3, 6, 1), batch_stride=0, group_size=1),
        ),
    ],
    ids=["LayerNorm", "RMSNorm", "GroupNorm", "InstanceNorm", "BatchNorm", "BatchNorm-2D"],
)
def test_layout(capsys, factory, shape, expected):
    layout = factory()._layout(shape)
    assert layout == expected
    assert layout.count == expected.statistics_shape[0] * expected.statistics_shape[2]


@pytest.mark.parametrize("factory, shape", _MODULES, ids=_IDS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_inputs_replayed(capsys, device, factory, shape):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    module = _module(factory, device)
    # other input arrays (and a strided view) of the same shape, passed after the launches were recorded
    first = wp.array(utilities.sample_array(shape), device=device)
    second = wp.array(utilities.sample_array(shape), device=device)
    wide = wp.array(utilities.sample_array(shape[:-1] + (2 * shape[-1],)), device=device)
    strided = wide[:, :, ::2]
    expected = {name: _reference(module, input) for name, input in [("second", second), ("strided", strided)]}
    module(first)
    for name, input in [("second", second), ("strided", strided)]:
        np.testing.assert_allclose(module(input).numpy(), expected[name], rtol=1e-5, atol=1e-6)
    # the same launches are replayed for every input of the same shape (with the same output and statistics), and
    # the running statistics update of batch normalization for every shape
    tracked = isinstance(module, nn.BatchNorm) and module.track_running_stats
    assert len(module.cache.group("launch")) == (2 if tracked else 1)
    assert len(module.cache.group("output")) == 1
    assert len(module.cache.group("moments")) == 1
    # one launch per input shape
    module(wp.array(utilities.sample_array((2,) + shape[1:]), device=device))
    assert len(module.cache.group("output")) == 2


@pytest.mark.parametrize("factory, shape", _MODULES, ids=_IDS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_gradients_replayed(capsys, device, factory, shape):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    module = _module(factory, device)
    values = utilities.sample_array(shape)
    weights = wp.array(utilities.sample_array(shape), device=device)

    def gradients():
        for parameter in module.parameters():
            parameter.grad.zero_()
        input = wp.array(values, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            output = module(input)
        tape.backward(grads={output: weights})
        return [input.grad.numpy(), *(parameter.grad.numpy() for parameter in module.parameters())]

    # reference: launches recorded on the tape (the first call)
    expected = gradients()
    assert np.abs(expected[0]).sum() > 0
    # replayed launches, recorded on another tape
    for result, array in zip(gradients(), expected):
        np.testing.assert_allclose(result, array, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_batch_norm_modes_replayed(capsys, device):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    # the launches recorded in training mode are replayed in evaluation mode (with the running statistics)
    shape = (6, 4, 5)
    input = wp.array(utilities.sample_array(shape) + 3.0, device=device)
    module = _module(lambda: nn.BatchNorm(4, momentum=0.5), device)
    reference = _module(lambda: nn.BatchNorm(4, momentum=0.5), device)
    for mode in [True, False, True, False]:
        module.train(mode)
        reference.train(mode)
        cache.clear(reference)
        np.testing.assert_allclose(module(input).numpy(), reference(input).numpy(), rtol=1e-5, atol=1e-6)
        utilities.check_arrays(reference.buffers(), module.buffers(), test="equal")
    # the running statistics were updated in training mode only, with the momentum of each call
    module.momentum = reference.momentum = 0.25
    module.train()
    reference.train()
    cache.clear(reference)
    module(input)
    reference(input)
    utilities.check_arrays(reference.buffers(), module.buffers(), test="equal")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_eps_replayed(capsys, device):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    # an attribute changed after the launches were recorded is bound at the next call
    input = wp.array(utilities.sample_array((3, 5)), device=device)
    module = _module(lambda: nn.LayerNorm(5), device)
    before = module(input).numpy().copy()  # the output array is reused (and shares memory with NumPy on CPU)
    module.eps = 10.0
    after = module(input).numpy()
    assert not np.allclose(after, before)
    np.testing.assert_allclose(after, _reference(module, input), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("factory, shape", _MODULES, ids=_IDS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_output_cache_cleared(capsys, device, factory, shape):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    module = _module(factory, device)
    input = wp.array(utilities.sample_array(shape), device=device)
    expected = _reference(module, input)
    # the launches bind the arrays allocated again (rather than the ones of the cleared groups)
    module.cache.group("output").clear()
    module.cache.group("moments").clear()
    np.testing.assert_allclose(module(input).numpy(), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("factory, shape", _MODULES, ids=_IDS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cache_disabled(capsys, device, factory, shape):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    module = _module(factory, device).eval()
    input = wp.array(utilities.sample_array(shape), device=device)
    expected = module(input).numpy()
    cache.clear(module)
    cache.set_enabled(False)
    try:
        outputs = [module(input) for _ in range(2)]
    finally:
        cache.set_enabled(True)
    assert outputs[0] is not outputs[1] and len(module.cache) == 0
    for output in outputs:
        np.testing.assert_allclose(output.numpy(), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("factory, shape", _MODULES, ids=_IDS)
@pytest.mark.parametrize("recorded", ["before", "during"])
def test_cuda_graph(capsys, recorded, factory, shape):
    if not utilities.is_device_available("cuda"):
        pytest.skip("Device 'cuda' is not available")
    module = _module(factory, "cuda").eval()
    reference = _module(factory, "cuda").eval()
    input = wp.array(utilities.sample_array(shape), device="cuda")
    # the launches recorded before the capture are replayed in it, or recorded in it
    if recorded == "before":
        module(input).zero_()
    with wp.ScopedCapture(device="cuda") as capture:
        output = module(input)
    # (the arrays allocated during the capture are only accessible once the graph has been launched)
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(output.numpy(), reference(input).numpy(), rtol=1e-6, atol=1e-6)
    # with other input values, copied into the captured input array
    input.assign(utilities.sample_array(shape))
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(output.numpy(), reference(input).numpy(), rtol=1e-6, atol=1e-6)
