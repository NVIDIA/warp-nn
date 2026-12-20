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

"""Tests of the common implementation of the recurrent cells and layers (``RecurrentCell`` and ``RecurrentLayer``):
the launches recorded per input shape, and the reuse of the cached views of the input."""

import pytest

import numpy as np
import warp as wp

import warp_nn.nn as nn
from warp_nn.modules._impl.recurrent_module import can_store_final_states
from warp_nn.utils import cache

from .. import utilities


_LAYERS = [nn.RNN, nn.GRU, nn.LSTM]
_CELLS = [nn.RNNCell, nn.GRUCell, nn.LSTMCell]


def _numpy(outputs):
    # the output sequence and the final states (an array, or a tuple of arrays) of a layer, as NumPy arrays
    output, states = outputs
    return [output.numpy(), *(state.numpy() for state in (states if isinstance(states, tuple) else (states,)))]


def _reference(module, input):
    # the outputs of the module computed without its cached launches and views
    cache.clear(module)
    return _numpy(module(input))


@pytest.mark.parametrize("module_class", _LAYERS)
@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_layer_inputs_replayed(capsys, device, batch_first, module_class):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    module = module_class(5, 4, num_layers=2, bidirectional=True, batch_first=batch_first).to(device)
    shape = (3, 6, 5)
    # other input arrays (and a strided view) of the same shape, passed after the launches were recorded
    first = wp.array(utilities.sample_array(shape), device=device)
    second = wp.array(utilities.sample_array(shape), device=device)
    wide = wp.array(utilities.sample_array((3, 6, 10)), device=device)
    strided = wide[:, :, ::2]
    expected = {name: _reference(module, input) for name, input in [("second", second), ("strided", strided)]}
    module(first)
    for name, input in [("second", second), ("strided", strided)]:
        for output, array in zip(_numpy(module(input)), expected[name]):
            np.testing.assert_allclose(output, array, rtol=1e-6, atol=1e-6)
    # the same launches are replayed for every input of the same shape
    assert len(module.cache.group("launch")) == 1


@pytest.mark.parametrize("module_class", _LAYERS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_layer_input_gradients_replayed(capsys, device, module_class):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    module = module_class(5, 4, num_layers=2).to(device)
    values = utilities.sample_array((3, 6, 5))

    def input_gradient(input):
        tape = wp.Tape()
        with tape:
            output = module(input)[0]
        tape.backward(grads={output: wp.ones_like(output)})
        return input.grad.numpy()

    # reference: launches recorded with an input that requires gradients
    expected = input_gradient(wp.array(values, device=device, requires_grad=True))
    assert np.abs(expected).sum() > 0
    # launches recorded with an input without gradients: the step views of the input are created again (with the
    # gradient array) for an input that requires them
    cache.clear(module)
    module(wp.array(values, device=device))
    np.testing.assert_allclose(input_gradient(wp.array(values, device=device, requires_grad=True)), expected)


@pytest.mark.parametrize("module_class", _CELLS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cell_inputs_replayed(capsys, device, module_class):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    module = module_class(5, 4).to(device)
    lstm = module_class is nn.LSTMCell

    def call(input, hidden):
        outputs = module(input, [hidden, hidden] if lstm else hidden)  # LSTM states can be given as a list
        return [output.numpy() for output in (outputs if lstm else (outputs,))]

    inputs = [wp.array(utilities.sample_array((3, 5)), device=device) for _ in range(2)]
    hidden = wp.array(utilities.sample_array((3, 4)), device=device)
    expected = []
    for input in inputs:
        cache.clear(module)
        expected.append(call(input, hidden))
    for input, arrays in zip(inputs, expected):
        for output, array in zip(call(input, hidden), arrays):
            np.testing.assert_allclose(output, array, rtol=1e-6, atol=1e-6)
    # one launch per input shape
    call(wp.array(utilities.sample_array((2, 5)), device=device), wp.zeros((2, 4), device=device))
    assert len(module.cache.group("launch")) == 2


@pytest.mark.parametrize("module_class", _LAYERS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_layer_output_cache_cleared(capsys, device, module_class):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    module = module_class(5, 4, num_layers=2, bidirectional=True).to(device)
    input = wp.array(utilities.sample_array((3, 6, 5)), device=device)
    expected = _reference(module, input)
    # the launches bind the output arrays allocated again (rather than the ones of the cleared group)
    module.cache.group("output").clear()
    for output, array in zip(_numpy(module(input)), expected):
        np.testing.assert_allclose(output, array, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("module_class", _LAYERS + _CELLS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cache_disabled(capsys, device, module_class):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    cell = module_class in _CELLS
    module = module_class(5, 4).to(device)
    input = wp.array(utilities.sample_array((3, 5) if cell else (3, 6, 5)), device=device)
    if cell:
        hidden = wp.array(utilities.sample_array((3, 4)), device=device)
        states = (hidden, hidden) if module_class is nn.LSTMCell else hidden

        def call():
            outputs = module(input, states)
            return [output.numpy() for output in (outputs if isinstance(outputs, tuple) else (outputs,))]

    else:

        def call():
            return _numpy(module(input))

    expected = call()
    cache.set_enabled(False)
    try:
        for _ in range(2):
            for output, array in zip(call(), expected):
                np.testing.assert_allclose(output, array, rtol=1e-6, atol=1e-6)
    finally:
        cache.set_enabled(True)


def _zeros(shape):
    return wp.zeros(shape, dtype=wp.float32, device="cpu")


@pytest.mark.parametrize("batch_first", [True, False])
def test_can_store_final_states(capsys, batch_first):
    sequence = _zeros((4, 3, 2) if batch_first else (3, 4, 2))  # batch_size 4, sequence_length 3, features 2
    initial, final = _zeros((4, 2)), _zeros((4, 2))
    kwargs = {"initial_states": (initial,), "final_states": (final,)}
    # disjoint arrays, in both directions
    assert can_store_final_states(sequence, [0, 1, 2], batch_first, **kwargs)
    assert can_store_final_states(sequence, [2, 1, 0], batch_first, **kwargs)
    # no time step
    assert not can_store_final_states(sequence, [], batch_first, **kwargs)


def test_can_store_final_states_overlapping_input(capsys):
    # sequence-first input whose time steps are the final states of the layer's directions (stacked)
    finals = _zeros((2, 4, 2))
    kwargs = {"initial_states": (_zeros((4, 2)),)}
    # the last time step reads the final states to store: not safe
    assert not can_store_final_states(finals, [0, 1], False, final_states=(finals[1],), **kwargs)
    assert not can_store_final_states(finals, [1, 0], False, final_states=(finals[0],), **kwargs)
    # only an earlier time step reads them (already completed by previous kernels): safe
    assert can_store_final_states(finals, [0, 1], False, final_states=(finals[0],), **kwargs)


def test_can_store_final_states_overlapping_batch_first_input(capsys):
    # batch-first input (batch_size 4, sequence_length 2, features 2), whose time steps are strided views
    sequence = _zeros((4, 2, 2))
    kwargs = {"initial_states": (_zeros((4, 2)),)}
    # the last time step reads (a strided view of) the array storing the final states: not safe
    assert not can_store_final_states(sequence, [0, 1], True, final_states=(sequence[:, 1],), **kwargs)
    # the first time step of the first batch element, right before the memory span of the last time step: safe
    # (its shape is chosen only to probe the boundary of the span, which the function does not check)
    assert can_store_final_states(sequence, [0, 1], True, final_states=(sequence[:1, 0],), **kwargs)


def test_can_store_final_states_overlapping_initial_states(capsys):
    sequence = _zeros((1, 4, 2))
    hidden, cell = _zeros((4, 2)), _zeros((4, 2))
    final_hidden = _zeros((4, 2))
    # a single time step reads the initial states: not safe if any of them overlaps any final state
    assert not can_store_final_states(
        sequence, [0], False, initial_states=(hidden, cell), final_states=(final_hidden, cell)
    )
    assert not can_store_final_states(sequence, [0], False, initial_states=(hidden,), final_states=(hidden,))
    # a single time step whose initial states are disjoint from the final states: safe
    assert can_store_final_states(
        sequence, [0], False, initial_states=(hidden, cell), final_states=(final_hidden, _zeros((4, 2)))
    )
    # several time steps only read the initial states at the first one: safe
    sequence = _zeros((3, 4, 2))
    assert can_store_final_states(sequence, [0, 1, 2], False, initial_states=(hidden,), final_states=(hidden,))
