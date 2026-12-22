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

from typing import Any

import pytest

import math

import numpy as np
import warp as wp

import warp_nn.nn as nn
from warp_nn.utils import KernelLauncher, cache, launch

from ..utilities import is_device_available


@wp.kernel
def _scale_kernel(x: wp.array(dtype=float), scale: float, y: wp.array(dtype=float)):
    i = wp.tid()
    y[i] = x[i] * scale


class Scale(nn.Module):
    def __init__(self, device: str = "cpu") -> None:
        super().__init__()
        super().__post_init__()
        self.to(device)
        self.launch_cache = self.cache.group("launch")
        self.launchers = 0  # number of launchers created

    def _launcher(self, size: int) -> KernelLauncher:
        self.launchers += 1
        return KernelLauncher(_scale_kernel, dim=size, device=self.device)

    def __call__(self, x: wp.array, scale: float, *, record_tape: bool = True) -> wp.array:
        launcher = self.launch_cache.get(x.shape, lambda: self._launcher(x.shape[0]))
        output = self.cache.get(x.shape, lambda: wp.empty(x.shape, device=self.device, requires_grad=True))
        launcher(inputs=[x, scale], outputs=[output], record_tape=record_tape)
        return output


def _sample(size: int, seed: int, device="cpu", requires_grad: bool = False) -> tuple[np.ndarray, wp.array]:
    values = np.random.default_rng(seed).standard_normal(size).astype(np.float32)
    return values, wp.array(values, device=device, requires_grad=requires_grad)


@pytest.fixture
def set_params(monkeypatch):
    # count the bound arguments
    calls = []
    original = wp.Launch.set_param_at_index

    def set_param_at_index(self, index, value, adjoint=False):
        calls.append(index)
        return original(self, index, value, adjoint)

    monkeypatch.setattr(wp.Launch, "set_param_at_index", set_param_at_index)
    return calls


@pytest.fixture
def launches(monkeypatch):
    # whether each launch (wp.launch) records the launch (instead of launching it as usual)
    calls = []
    original = wp.launch

    def launch_(*args, **kwargs):
        calls.append(kwargs.get("record_cmd", False))
        return original(*args, **kwargs)

    monkeypatch.setattr(wp, "launch", launch_)
    return calls


def test_recorded_on_first_call(capsys, launches):
    # recorded (and launched) the first time, and replayed afterwards
    module = Scale()
    a, x = _sample(8, 0)
    for scale in (2.0, 3.0, 4.0):
        np.testing.assert_allclose(module(x, scale).numpy(), a * scale)
    assert launches == [True]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_replay(capsys, device, set_params):
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    module = Scale(device)
    a, x = _sample(8, 0, device)
    b, y = _sample(8, 1, device)
    np.testing.assert_allclose(module(x, 2.0).numpy(), a * 2.0)
    # same arguments: nothing is bound (recorded, then replayed)
    np.testing.assert_allclose(module(x, 2.0).numpy(), a * 2.0)
    np.testing.assert_allclose(module(x, 2.0).numpy(), a * 2.0)
    assert set_params == []
    # other array, then other scalar (the launcher is created once)
    np.testing.assert_allclose(module(y, 2.0).numpy(), b * 2.0)
    assert set_params == [0]
    np.testing.assert_allclose(module(y, -3.0).numpy(), b * -3.0)
    assert set_params == [0, 1]
    assert module.launchers == 1 and len(module.cache) == 2
    # another key: another launch
    c, z = _sample(5, 2, device)
    np.testing.assert_allclose(module(z, 1.5).numpy(), c * 1.5)
    assert module.launchers == 2 and len(module.cache) == 4


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("tiled", [False, True])
def test_warp_keeps_bound_arguments(capsys, device, tiled):
    # the launcher compares the arguments of each call with the ones kept (and updated when binding) by Warp's
    # recorded launch (``warp.Launch.fwd_args``)
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    launcher = KernelLauncher(_scale_kernel, dim=4, device=device, block_dim=32 if tiled else None, tiled=tiled)
    x, y, z = (wp.zeros(4, dtype=wp.float32, device=device) for _ in range(3))
    launcher(inputs=[x, 2.0], outputs=[y])
    assert len(launcher._command.fwd_args) == 3
    assert all(a is b for a, b in zip(launcher._command.fwd_args, [x, 2.0, y]))
    launcher(inputs=[z, 3.0], outputs=[y])
    assert all(a is b for a, b in zip(launcher._command.fwd_args, [z, 3.0, y]))


def test_same_parameter(capsys, set_params):
    # new array objects that make the same kernel parameter are not bound again
    module = Scale()
    a, x = _sample(8, 0)
    module(x[:], 2.0)
    module(x[:], 2.0)
    np.testing.assert_allclose(module(x[:], 2.0).numpy(), a * 2.0)
    assert set_params == []
    # ... unlike views of other elements
    b, y = _sample(16, 1)
    np.testing.assert_allclose(module(y[::2], 2.0).numpy(), b[::2] * 2.0)
    np.testing.assert_allclose(module(y[1::2], 2.0).numpy(), b[1::2] * 2.0)
    assert set_params == [0, 0]


@pytest.mark.parametrize(
    "bound, value, expected",
    [
        (1, 1, True),
        (1.5, 1.5, True),
        (True, True, True),
        (1.5, 2.5, False),
        (0.0, -0.0, False),  # signed zeros
        (-0.0, -0.0, True),
        (1, 1.0, False),  # other type
        (True, 1, False),
        (None, None, True),
        (None, 0, False),
        (wp.vec2i(1, 2), wp.vec2i(1, 2), False),  # another object (other values are bound by identity)
    ],
)
def test_is_bound(capsys, bound, value, expected):
    assert launch._is_bound(value, bound, None) is expected


def test_is_bound_by_identity(capsys):
    # values packed as they are (e.g. Warp vectors): the same object is still bound, whatever its contents
    vector = wp.vec2i(1, 2)
    assert launch._is_bound(vector, vector, vector)
    assert not launch._is_bound(wp.vec2i(1, 2), vector, vector)


def test_is_bound_arrays(capsys):
    x = wp.zeros(8, dtype=wp.float32, device="cpu", requires_grad=True)

    def is_bound(bound, value):
        return launch._is_bound(value, bound, None if bound is None else bound.__ctype__())

    assert is_bound(x, x)
    assert is_bound(x, x[:])  # the same kernel parameter
    assert is_bound(x.view(wp.uint32), x.view(wp.uint32))
    assert not is_bound(x, x.view(wp.uint32))  # data type
    assert not is_bound(x, x[1:])  # pointer
    assert not is_bound(x, x[::2])  # shape and strides
    assert not is_bound(x, wp.zeros(8, dtype=wp.float32, device="cpu", requires_grad=True))
    assert not is_bound(None, x)
    assert not is_bound(x, None)
    # the same array, packed again with another gradient
    packed = x.__ctype__()
    x.grad = wp.zeros(8, dtype=wp.float32, device="cpu")
    assert not launch._is_bound(x, x, packed)
    packed = x.__ctype__()
    x.requires_grad = False
    assert not launch._is_bound(x, x, packed)


def test_rebound_gradient(capsys):
    # the gradient of a bound array is reassigned: the launch is recorded on the tape with the new gradient
    module = Scale()
    _, x = _sample(8, 0, requires_grad=True)
    module(x, 2.0)
    module(x, 2.0)  # replayed
    x.grad = wp.zeros(8, dtype=wp.float32, device="cpu")
    tape = wp.Tape()
    with tape:
        output = module(x, 2.0)
    tape.backward(grads={output: wp.ones_like(output)})
    np.testing.assert_allclose(x.grad.numpy(), np.full(8, 2.0))


def test_signed_zero(capsys):
    @wp.kernel
    def reciprocal_kernel(scale: float, y: wp.array(dtype=float)):
        y[wp.tid()] = 1.0 / scale

    launcher = KernelLauncher(reciprocal_kernel, dim=1, device="cpu")
    output = wp.zeros(1, dtype=wp.float32, device="cpu")
    for scale in (0.0, 0.0, -0.0, 0.0):  # recorded, then replayed
        launcher(inputs=[scale], outputs=[output])
        assert output.numpy()[0] == float("inf") * math.copysign(1.0, scale)


@pytest.mark.parametrize("calls", [0, 1], ids=["recorded", "replayed"])
@pytest.mark.parametrize("record_tape", [True, False])
def test_tape(capsys, record_tape, calls):
    # the launch is recorded (on the first call), or replayed (after one call), on the tape
    module = Scale()
    _, x = _sample(8, 0)
    for _ in range(calls):
        module(x, 2.0)
    _, x = _sample(8, 1, requires_grad=True)
    tape = wp.Tape()
    with tape:
        output = module(x, 3.0, record_tape=record_tape)
    assert len(tape.launches) == (1 if record_tape else 0)
    if record_tape:
        assert tape.launches[0][1] == (8,)
        tape.backward(grads={output: wp.ones_like(output)})
        np.testing.assert_allclose(x.grad.numpy(), np.full(8, 3.0))


@pytest.mark.parametrize("calls", [0, 1], ids=["recorded", "replayed"])
def test_tiled_tape(capsys, calls):
    # the dimensions recorded on the tape include the block dimension (when recorded, or replayed, on the tape)
    module = nn.Abs().to("cpu")
    x = wp.array(np.linspace(-1.0, 1.0, 64, dtype=np.float32), device="cpu", requires_grad=True)
    for _ in range(calls):
        module(x)
    tape = wp.Tape()
    with tape:
        output = module(x)
    _, dim, *_, block_dim, _ = tape.launches[0]
    assert dim[-1] == block_dim and len(dim) == 2
    tape.backward(grads={output: wp.ones_like(output)})
    np.testing.assert_allclose(x.grad.numpy(), np.sign(x.numpy()))


def test_cache_disabled(capsys):
    module = Scale()
    a, x = _sample(8, 0)
    cache.set_enabled(False)
    try:
        np.testing.assert_allclose(module(x, 2.0).numpy(), a * 2.0)
        np.testing.assert_allclose(module(x, 4.0).numpy(), a * 4.0)
    finally:
        cache.set_enabled(True)
    assert len(module.cache) == 0


@pytest.mark.parametrize(
    "setting", ["verify_cuda", "print_launches", "verify_autograd_array_access", "enable_array_function_overrides"]
)
def test_debugging_aids(capsys, monkeypatch, setting):
    # launched as usual (without recording the launch) while Warp's launch-time debugging aids (or the array function
    # overrides, that may intercept warp.launch) are enabled
    if not hasattr(wp.config, setting):
        pytest.skip(f"Warp has no '{setting}' setting")
    monkeypatch.setattr(wp.config, setting, True)
    module = Scale()
    a, x = _sample(8, 0)
    for scale in (2.0, 3.0, 4.0):
        np.testing.assert_allclose(module(x, scale).numpy(), a * scale)
    assert module.launch_cache.values()[0]._command is None  # not recorded


def test_debugging_aids_after_recording(capsys, monkeypatch, set_params):
    # launched as usual while a debugging aid is enabled after recording the launch, and replayed afterwards
    module = Scale()
    a, x = _sample(8, 0)
    b, y = _sample(8, 1)
    module(x, 2.0)
    module(x, 2.0)  # replayed
    with monkeypatch.context() as context:
        context.setattr(wp.config, "verify_cuda", True)
        np.testing.assert_allclose(module(y, 3.0).numpy(), b * 3.0)
    assert set_params == []  # not bound (launched as usual)
    np.testing.assert_allclose(module(y, 4.0).numpy(), b * 4.0)
    assert set_params == [0, 1]
    assert module.launchers == 1


def test_numpy_dim(capsys):
    launcher = KernelLauncher(_scale_kernel, dim=np.int64(4), device="cpu")
    a, x = _sample(4, 0)
    output = wp.zeros(4, dtype=wp.float32, device="cpu")
    for scale in (2.0, 3.0, 4.0):  # recorded, then replayed
        launcher(inputs=[x, scale], outputs=[output])
        np.testing.assert_allclose(output.numpy(), a * scale)


def test_launch_array_access_mode(capsys, monkeypatch):
    assert launch._replays_launches()
    monkeypatch.setattr(wp.config, "launch_array_access_mode", wp.config.LaunchArrayAccessMode.CHECKED)
    assert not launch._replays_launches()


def test_empty_launch(capsys):
    module = Scale()
    x = wp.zeros(0, dtype=wp.float32, device="cpu", requires_grad=True)
    tape = wp.Tape()
    with tape:
        assert module(x, 2.0).shape == (0,)
        module(x, 2.0)
        module(x, 2.0)
    assert len(tape.launches) == 3  # launched (and recorded on tapes) as usual
    assert module.launchers == 1 and module.launch_cache.values()[0]._command is None  # not recorded


def test_number_of_arguments(capsys):
    # the same error when recording and replaying
    launcher = KernelLauncher(_scale_kernel, dim=4, device="cpu")
    x = wp.zeros(4, dtype=wp.float32, device="cpu")
    for _ in range(2):  # recorded, then replayed
        with pytest.raises(RuntimeError, match="arguments"):
            launcher(inputs=[x], outputs=[x])
        launcher(inputs=[x, 2.0], outputs=[x])
    with pytest.raises(RuntimeError, match="requires 3 arguments, got 2"):
        launcher(inputs=[x], outputs=[x])


@wp.kernel
def _offset_kernel(offset: wp.vec2, y: wp.array(dtype=wp.vec2)):
    y[wp.tid()] = offset


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_by_value_arguments(capsys, device, set_params):
    # other vector objects are bound again at every replay (even with the same contents)
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    launcher = KernelLauncher(_offset_kernel, dim=2, device=device)
    output = wp.zeros(2, dtype=wp.vec2, device=device)
    for value in (1.0, 1.0, 2.0, 3.0):  # recorded, then replayed
        launcher(inputs=[wp.vec2(value, -value)], outputs=[output])
        np.testing.assert_allclose(output.numpy(), [[value, -value]] * 2)
    assert set_params == [0, 0, 0]


@wp.struct
class _Offset:
    value: wp.vec2


@wp.kernel
def _struct_offset_kernel(offset: _Offset, y: wp.array(dtype=wp.vec2)):
    y[wp.tid()] = offset.value


@pytest.mark.parametrize(
    "kernel, make",
    [
        (_offset_kernel, lambda value: (value, -value)),  # a tuple for a vector: packed as a new vector
        (_struct_offset_kernel, None),  # a struct: packed as its ctypes value
    ],
    ids=["tuple", "struct"],
)
def test_values_packed_as_new_objects(capsys, set_params, kernel, make):
    # the same object is bound again at every replay, since it is not the packed parameter
    if make is None:
        offset = _Offset()

        def make(value):
            offset.value = wp.vec2(value, -value)
            return offset

    launcher = KernelLauncher(kernel, dim=2, device="cpu")
    output = wp.zeros(2, dtype=wp.vec2, device="cpu")
    for value in (1.0, 2.0, 3.0):  # recorded, then replayed
        launcher(inputs=[make(value)], outputs=[output])
        np.testing.assert_allclose(output.numpy(), [[value, -value]] * 2)
    assert set_params == [0, 0]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_same_vector_object(capsys, device, set_params):
    # the same vector object is not bound again, and the launch reads its current contents (as warp.launch)
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    launcher = KernelLauncher(_offset_kernel, dim=2, device=device)
    output = wp.zeros(2, dtype=wp.vec2, device=device)
    offset = wp.vec2(1.0, -1.0)
    for value in (1.0, 1.0, 2.0):  # recorded, then replayed
        offset[0], offset[1] = value, -value
        launcher(inputs=[offset], outputs=[output])
        np.testing.assert_allclose(output.numpy(), [[value, -value]] * 2)
    assert set_params == []


def test_generic_kernel(capsys):
    # the recording fixes the overload of generic kernels (the data types of the arrays)
    @wp.kernel
    def copy_kernel(x: wp.array(dtype=Any), y: wp.array(dtype=Any)):
        y[wp.tid()] = x[wp.tid()]

    launcher = KernelLauncher(copy_kernel, dim=4, device="cpu")
    for _ in range(3):  # recorded, then replayed
        x, y = wp.ones(4, dtype=wp.float32, device="cpu"), wp.zeros(4, dtype=wp.float32, device="cpu")
        launcher(inputs=[x], outputs=[y])
        np.testing.assert_array_equal(y.numpy(), np.ones(4))
    x, y = wp.ones(4, dtype=wp.float64, device="cpu"), wp.zeros(4, dtype=wp.float64, device="cpu")
    with pytest.raises(RuntimeError, match="dtype"):
        launcher(inputs=[x], outputs=[y])


@pytest.mark.parametrize("calls", [0, 1], ids=["recorded", "replayed"])
def test_cuda_graph(capsys, calls):
    # the launch is recorded, or replayed, while capturing
    if not is_device_available("cuda"):
        pytest.skip("Device 'cuda' is not available")
    module = Scale("cuda")
    _, x = _sample(8, 0, "cuda")
    b, _ = _sample(8, 1)
    for _ in range(calls):
        module(x, 2.0)
    with wp.ScopedCapture(device="cuda") as capture:
        output = module(x, 2.0)
    x.assign(b)
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(output.numpy(), b * 2.0)


def test_scoped_stream(capsys):
    if not is_device_available("cuda"):
        pytest.skip("Device 'cuda' is not available")
    module = Scale("cuda")
    a, x = _sample(8, 0, "cuda")
    module(x, 2.0)
    module(x, 2.0)  # replayed
    stream = wp.Stream("cuda")
    with wp.ScopedStream(stream):
        output = module(x, 5.0)
    wp.synchronize_stream(stream)
    np.testing.assert_allclose(output.numpy(), a * 5.0)


def test_default_device(capsys):
    # the launcher launches on the default device (if not given)
    with wp.ScopedDevice("cpu"):
        launcher = KernelLauncher(_scale_kernel, dim=4)
    a, x = _sample(4, 0)
    output = wp.zeros(4, dtype=wp.float32, device="cpu")
    for scale in (2.0, 3.0, 4.0):  # recorded, then replayed
        launcher(inputs=[x, scale], outputs=[output])
        np.testing.assert_allclose(output.numpy(), a * scale)
