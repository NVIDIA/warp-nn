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

import functools

import numpy as np
import warp as wp

from warp_nn.modules._bases.elementwise import BinaryModule, TernaryModule, UnaryModule
from warp_nn.modules._common.kernel_factory import create_elementwise_kernels, define_tiled_kernels, is_differentiable
from warp_nn.utils import cache, get_kernel_config
from warp_nn.utils.dtypes import FLOAT_DTYPES, INT_DTYPES

from ..utilities import is_device_available


@wp.func
def _double(x: Any):
    return x + x


@wp.func
def _subtract(a: Any, b: Any):
    return a - b


@wp.func
def _is_positive(x: Any):
    return wp.uint8(x > x.dtype(0))


@wp.func
def _negate(x: Any):
    return wp.uint8(not x)  # tile_map cannot return Booleans


@wp.func
def _greater(a: Any, b: Any):
    return wp.uint8(a > b)


@functools.cache
def _select(dtype: type) -> wp.Function:
    # concrete argument types: tile_map with three tiles cannot call a generic function
    if dtype is wp.bool:

        @wp.func
        def function(condition: wp.bool, a: dtype, b: dtype):
            return wp.uint8(wp.where(condition, a, b))  # tile_map cannot return Booleans

    else:

        @wp.func
        def function(condition: wp.bool, a: dtype, b: dtype):
            return wp.where(condition, a, b)

    return function


class Double(UnaryModule):
    def __init__(self, **kwargs) -> None:
        super().__init__(_double, **kwargs)

    def __call__(self, input: wp.array) -> wp.array:
        return self._forward(input)


class Subtract(BinaryModule):
    def __init__(self, **kwargs) -> None:
        super().__init__(_subtract, **kwargs)

    def __call__(self, a: wp.array, b: wp.array) -> wp.array:
        return self._forward(a, b)


class IsPositive(UnaryModule):
    def __init__(self) -> None:
        super().__init__(_is_positive, dtypes=(*FLOAT_DTYPES, *INT_DTYPES), output_dtype=wp.bool)

    def __call__(self, input: wp.array) -> wp.array:
        return self._forward(input)


class Negate(UnaryModule):
    def __init__(self) -> None:
        super().__init__(_negate, dtypes=(wp.bool,))  # same output data type as the input

    def __call__(self, input: wp.array) -> wp.array:
        return self._forward(input)


class Greater(BinaryModule):
    def __init__(self) -> None:
        super().__init__(_greater, dtypes=FLOAT_DTYPES, output_dtype=wp.bool)

    def __call__(self, a: wp.array, b: wp.array) -> wp.array:
        return self._forward(a, b)


class Select(TernaryModule):
    def __init__(self) -> None:
        super().__init__(_select, dtypes=(wp.float32, wp.int32, wp.bool))

    def _signature(self, dtype: type) -> tuple[type, ...]:
        return (wp.bool, dtype, dtype, dtype)

    def __call__(self, condition: wp.array, a: wp.array, b: wp.array) -> wp.array:
        return self._forward(condition, a, b, dtype=a.dtype)


def _sample(shape, dtype, seed=0):
    rng = np.random.default_rng(seed)
    if dtype is wp.bool:
        return rng.random(shape) > 0.5
    return rng.integers(-50, 50, size=shape).astype(wp.dtype_to_numpy(dtype))


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [wp.float32, wp.int32], ids=lambda dtype: dtype.__name__)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_forward_same_dtype(capsys, device, dtype, ndim):
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    dtypes = FLOAT_DTYPES if wp.types.type_is_float(dtype) else INT_DTYPES
    a, b = _sample((5,) * ndim, dtype, 1), _sample((5,) * ndim, dtype, 2)
    # unary
    module = Double(dtypes=dtypes).to(device)
    output = module(wp.array(a, device=device))
    assert output.dtype == dtype and output.shape == a.shape
    np.testing.assert_array_equal(output.numpy(), a + a)
    # binary
    module = Subtract(dtypes=dtypes).to(device)
    output = module(wp.array(a, device=device), wp.array(b, device=device))
    assert output.dtype == dtype and output.shape == a.shape
    np.testing.assert_array_equal(output.numpy(), a - b)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_forward_other_dtype(capsys, device, ndim):
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    shape = (5,) * ndim
    x, y = _sample(shape, wp.float32, 1), _sample(shape, wp.float32, 2)
    condition = _sample(shape, wp.bool, 3)
    array = functools.partial(wp.array, device=device)
    # unary: other output data type
    output = IsPositive().to(device)(array(x))
    assert output.dtype is wp.bool and output.shape == shape
    np.testing.assert_array_equal(output.numpy(), x > 0)
    # unary: Boolean input and output (uint8 views)
    output = Negate().to(device)(array(condition, dtype=wp.bool))
    assert output.dtype is wp.bool
    np.testing.assert_array_equal(output.numpy(), ~condition)
    # binary
    output = Greater().to(device)(array(x), array(y))
    assert output.dtype is wp.bool
    np.testing.assert_array_equal(output.numpy(), x > y)
    # ternary: one function per data type, Boolean condition
    module = Select().to(device)
    for dtype in (wp.float32, wp.int32, wp.bool):
        a, b = _sample(shape, dtype, 4), _sample(shape, dtype, 5)
        output = module(array(condition, dtype=wp.bool), array(a, dtype=dtype), array(b, dtype=dtype))
        assert output.dtype is dtype
        np.testing.assert_array_equal(output.numpy(), np.where(condition, a, b))


@pytest.mark.parametrize("cls", [Double, Subtract, Greater])
def test_cached_output(capsys, cls):
    module = cls()
    inputs = [wp.array(_sample((4, 3), wp.float32, seed)) for seed in range(module._num_inputs)]
    output = module(*inputs)
    assert module(*inputs) is output
    # only the output array is cached (not the view that the kernels store into), with the recorded launch
    assert module.cache.group("output").values() == [output]
    assert len(module.cache.group("launch")) == 1 and len(module.cache) == 2


@pytest.mark.parametrize("cls", [Double, Subtract, Greater])
def test_kernel_launcher(capsys, cls):
    # the launch is replayed with the arrays of each call
    module = cls()
    num_inputs = module._num_inputs
    function = {Double: lambda x: x + x, Subtract: lambda a, b: a - b, Greater: lambda a, b: a > b}[cls]
    for seed in range(3):
        samples = [_sample((4, 3), wp.float32, seed + index) for index in range(num_inputs)]
        output = module(*[wp.array(sample) for sample in samples])
        np.testing.assert_array_equal(output.numpy(), function(*samples))
    assert len(module.cache) == 2  # one output and one launch, for all the calls


@pytest.mark.parametrize("cls", [Double, Greater])
def test_cache_disabled(capsys, monkeypatch, cls):
    # a new launcher (recording its launch) and output array at every call
    records = []
    original = wp.launch_tiled

    def launch_tiled(*args, **kwargs):
        records.append(kwargs.get("record_cmd", False))
        return original(*args, **kwargs)

    monkeypatch.setattr(wp, "launch_tiled", launch_tiled)
    module = cls()
    function = {Double: lambda x: x + x, Greater: lambda a, b: a > b}[cls]
    samples = [_sample((4, 3), wp.float32, seed) for seed in range(module._num_inputs)]
    cache.set_enabled(False)
    try:
        outputs = [module(*[wp.array(sample) for sample in samples]) for _ in range(2)]
    finally:
        cache.set_enabled(True)
    assert outputs[0] is not outputs[1] and len(module.cache) == 0
    assert records == [True, True]
    for output in outputs:
        np.testing.assert_array_equal(output.numpy(), function(*samples))


@pytest.mark.parametrize("cls", [Double, Subtract])
@pytest.mark.parametrize(
    "dtypes, requires_grad, expected",
    [
        (FLOAT_DTYPES, True, True),
        (FLOAT_DTYPES, False, False),
        (INT_DTYPES, True, False),  # non-float data types are not differentiable
        ((wp.float32, wp.int32), True, False),
    ],
    ids=["float", "float-no-grad", "int", "mixed"],
)
def test_differentiability(capsys, cls, dtypes, requires_grad, expected):
    module = cls(dtypes=dtypes, requires_grad=requires_grad)
    assert module.requires_grad is expected
    inputs = [wp.array(_sample((8,), dtypes[0], seed)) for seed in range(module._num_inputs)]
    tape = wp.Tape()
    with tape:
        output = module(*inputs)
    assert output.requires_grad is expected
    # only the differentiable modules record their launches (regardless of requires_grad)
    assert len(tape.launches) == (1 if all(wp.types.type_is_float(dtype) for dtype in dtypes) else 0)


@pytest.mark.parametrize("cls", [IsPositive, Greater, Select])
def test_not_differentiable(capsys, cls):
    # floating-point inputs, but Boolean outputs (or a Boolean condition)
    module = cls()
    assert module.requires_grad is False
    inputs = [wp.array(_sample((8,), wp.float32, seed)) for seed in range(module._num_inputs)]
    if cls is Select:
        inputs[0] = wp.array(_sample((8,), wp.bool), dtype=wp.bool)
    tape = wp.Tape()
    with tape:
        output = module(*inputs)
    assert output.requires_grad is False
    assert len(tape.launches) == 0


def test_backward(capsys):
    a = wp.array(_sample((6,), wp.float32, 1), requires_grad=True)
    b = wp.array(_sample((6,), wp.float32, 2), requires_grad=True)
    module = Subtract()
    tape = wp.Tape()
    with tape:
        output = module(a, b)
    tape.backward(grads={output: wp.ones_like(output)})
    np.testing.assert_array_equal(a.grad.numpy(), np.ones(6))
    np.testing.assert_array_equal(b.grad.numpy(), -np.ones(6))


@pytest.mark.parametrize("cls", [Double, Subtract, Greater])
def test_unsupported_input(capsys, cls):
    module = cls()
    num_inputs = module._num_inputs
    # data type (the supported data types are listed)
    with pytest.raises(TypeError, match=r"Unsupported input: 1D arrays of int32 \(supported: .*float32"):
        module(*[wp.zeros(4, dtype=wp.int32) for _ in range(num_inputs)])
    # number of dimensions
    with pytest.raises(TypeError, match="Unsupported input: 4D arrays of float32"):
        module(*[wp.zeros((1, 2, 3, 4), dtype=wp.float32) for _ in range(num_inputs)])
    # reported before caching anything (e.g. the output array)
    assert len(module.cache) == 0


def test_mismatched_inputs(capsys):
    with pytest.raises(ValueError, match=r"same shape \(got \(4,\) and \(5,\)\)"):
        Subtract()(wp.zeros(4, dtype=wp.float32), wp.zeros(5, dtype=wp.float32))
    with pytest.raises(TypeError, match=r"same data type \(got float32 and float64\)"):
        Subtract()(wp.zeros(4, dtype=wp.float32), wp.zeros(4, dtype=wp.float64))
    with pytest.raises(TypeError, match=r"same data type \(got float32 and int32\)"):
        Select()(wp.zeros(4, dtype=wp.bool), wp.zeros(4, dtype=wp.float32), wp.zeros(4, dtype=wp.int32))
    # data type differing from the signature (subclasses check such inputs themselves for a specific message)
    with pytest.raises(TypeError, match=r"same data type \(got bool and float32\)"):
        values = wp.zeros(4, dtype=wp.float32)
        Select()(values, values, values)
    # the data types are checked before the shapes
    with pytest.raises(TypeError, match="same data type"):
        Greater()(wp.zeros(4, dtype=wp.float32), wp.zeros(5, dtype=wp.float64))
    # the data types are checked before their support
    with pytest.raises(TypeError, match="same data type"):
        Greater()(wp.zeros(4, dtype=wp.float32), wp.zeros(4, dtype=wp.int32))


@pytest.mark.parametrize("cls", [Double, Subtract, Greater, Select])
def test_device_mismatch(capsys, cls):
    if not is_device_available("cuda"):
        pytest.skip("Device 'cuda' is not available")
    module = cls()
    *dtypes, _ = module._signature(wp.float32)
    # any of the inputs (Warp launches would not detect it)
    for index, dtype in enumerate(dtypes):
        inputs = [wp.zeros(4, dtype=t, device="cuda") for t in dtypes]
        inputs[index] = wp.zeros(4, dtype=dtype, device="cpu")
        with pytest.raises(ValueError, match="The input array is on device cpu, expected cuda"):
            module.to("cuda")(*inputs)


def test_create_elementwise_kernels(capsys):
    config = get_kernel_config()
    # one function for all the data types: the overloads (created for all the data types) share the generic kernels
    kernels = create_elementwise_kernels(
        config=config,
        function=lambda dtype: _greater,
        signatures={dtype: (dtype, dtype, wp.bool) for dtype in FLOAT_DTYPES},
    )
    assert set(kernels) == {(ndim, dtype) for ndim in (1, 2, 3) for dtype in FLOAT_DTYPES}
    assert kernels[(1, wp.float32)].options["enable_backward"] is False  # Boolean outputs are not differentiable
    assert kernels[(1, wp.float32)].module is kernels[(1, wp.float64)].module
    assert kernels[(1, wp.float32)].module is not kernels[(2, wp.float32)].module
    with pytest.raises(
        TypeError, match=r"1D arrays of int32 \(supported: 1D to 3D arrays of float16, float32, float64\)"
    ):
        kernels[(1, wp.int32)]
    # one function per data type: generic kernels for each function
    kernels = create_elementwise_kernels(
        config=config,
        function=_select,
        signatures={dtype: (wp.bool, dtype, dtype, dtype) for dtype in (wp.float32, wp.int32)},
    )
    assert len(kernels) == 6
    assert kernels[(1, wp.float32)].module is not kernels[(1, wp.int32)].module
    # floating-point arrays only: differentiable kernels (following the global setting)
    kernels = create_elementwise_kernels(
        config=config, function=lambda dtype: _subtract, signatures={dtype: (dtype,) * 3 for dtype in FLOAT_DTYPES}
    )
    assert kernels[(1, wp.float32)].options.get("enable_backward") is not False


def test_define_tiled_kernels(capsys):
    kernels = define_tiled_kernels(config=get_kernel_config(), function=_greater, num_inputs=2)
    assert len(kernels) == 3
    with pytest.raises(ValueError, match="1 to 3"):
        define_tiled_kernels(config=get_kernel_config(), function=_greater, num_inputs=4)


@pytest.mark.parametrize(
    "signatures, expected",
    [
        ([(dtype, dtype) for dtype in FLOAT_DTYPES], True),
        ([(dtype, dtype) for dtype in INT_DTYPES], False),
        ([(wp.float32, wp.float32), (wp.int32, wp.int32)], False),  # any non-float signature
        ([(wp.float32, wp.float32, wp.bool)], False),  # Boolean output
        ([(wp.bool, wp.float32, wp.float32, wp.float32)], False),  # Boolean input
    ],
    ids=["float", "int", "mixed", "bool-output", "bool-input"],
)
def test_is_differentiable(capsys, signatures, expected):
    assert is_differentiable(signatures) is expected


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_strided_boolean_input(capsys, device):
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    # Boolean inputs are loaded as they are: non-contiguous views too
    condition = _sample((6, 10), wp.bool, 6)
    view = wp.array(condition, dtype=wp.bool, device=device)[:, ::2]
    assert not view.is_contiguous
    output = Negate().to(device)(view)
    np.testing.assert_array_equal(output.numpy(), ~condition[:, ::2])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_empty_input(capsys, device):
    if not is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")
    output = Greater().to(device)(wp.zeros((0, 3), dtype=wp.float32, device=device), wp.zeros((0, 3), device=device))
    assert output.dtype is wp.bool and output.shape == (0, 3)
