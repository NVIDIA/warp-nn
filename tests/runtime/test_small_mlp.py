# SPDX-License-Identifier: Apache-2.0
"""CUDA regression tests for small ONNX policy networks."""

import pytest

import numpy as np
import warp as wp


onnx = pytest.importorskip("onnx")
from onnx.reference import ReferenceEvaluator

from tests.runtime.test_onnx_runtime import _build_mlp_policy_model
from tests.utilities import is_device_available
from warp_nn.runtime import OnnxRuntime, _small_mlp


@pytest.fixture
def sm80():
    if not is_device_available("cuda") or wp.get_device("cuda").arch != 80:
        pytest.skip("Fused policy kernels target SM80")
    return wp.get_device("cuda")


def _runtime(tmp_path, model, device, *, requires_grad=True):
    onnx.checker.check_model(model)
    path = tmp_path / "policy.onnx"
    onnx.save(model, str(path))
    return OnnxRuntime(str(path), device=device, requires_grad=requires_grad)


@pytest.mark.parametrize("features", [2, 4, 6])
@pytest.mark.parametrize("hidden", [8, 16, 32, 64])
@pytest.mark.parametrize("activation", ["Elu", "Relu"])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_small_mlp_replay(tmp_path, sm80, monkeypatch, features, hidden, activation, requires_grad):
    model = _build_mlp_policy_model((features, hidden, 1), batch=37, seed=147)
    if activation == "Relu":
        node = model.graph.node[1]
        node.op_type = "Relu"
        node.ClearField("attribute")
    for spec in (model.graph.input[0], model.graph.output[0]):
        spec.type.tensor_type.shape.dim[0].dim_param = "batch"
    runtime = _runtime(tmp_path, model, sm80, requires_grad=requires_grad)
    reference = ReferenceEvaluator(model)
    expected_kernel = _small_mlp._narrow_mlp if (features, hidden) == (2, 8) else _small_mlp._small_mlp
    launches = []
    launch = wp.launch

    def track(kernel, *args, **kwargs):
        launches.append(kernel)
        return launch(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", track)
    rng = np.random.default_rng(23)
    for batch in (1, 37, 1):
        values = rng.standard_normal((batch, features)).astype(np.float32)
        obs = wp.array(values, device=sm80, requires_grad=requires_grad)
        launches.clear()
        result = runtime({"observation": obs})["action"]
        assert launches == [expected_kernel]
        expected = reference.run(None, {"observation": values})[0]
        np.testing.assert_allclose(result.numpy(), expected, rtol=1e-5, atol=1e-6)
        with wp.ScopedCapture(device=sm80) as capture:
            replay = runtime({"observation": obs})["action"]
        assert result.ptr == replay.ptr
        obs.assign(-values)
        wp.capture_launch(capture.graph)
        expected = reference.run(None, {"observation": -values})[0]
        np.testing.assert_allclose(replay.numpy(), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("hidden", [8, 32])
def test_bias_after_dot(tmp_path, sm80, hidden):
    model = _build_mlp_policy_model((2, hidden, 1))
    w = np.zeros((hidden, 2), dtype=np.float32)
    w[0] = [2**25, -(2**25)]
    z = np.zeros((1, hidden), dtype=np.float32)
    z[0, 0] = 1
    for param, value in zip(model.graph.initializer, (w, np.ones(hidden), z, np.zeros(1))):
        param.CopyFrom(onnx.numpy_helper.from_array(value.astype(np.float32), param.name))
    rt = _runtime(tmp_path, model, sm80)
    x = wp.ones((1, 2), dtype=wp.float32, device=sm80)
    np.testing.assert_array_equal(rt({"observation": x})["action"].numpy(), [[1.0]])


@pytest.mark.parametrize("hidden", [8, 32])
def test_small_mlp_tape_fallback(tmp_path, sm80, hidden):
    model = _build_mlp_policy_model((2, hidden, 1), batch=7)
    rt = _runtime(tmp_path, model, sm80)
    w, b, z, _ = [onnx.numpy_helper.to_array(p) for p in model.graph.initializer]
    values = np.random.default_rng(3).standard_normal((7, 2)).astype(np.float32)
    x = wp.array(values, device=sm80, requires_grad=True)
    rt({"observation": x})
    with wp.Tape() as tape:
        y = rt({"observation": x})["action"]
    assert len(tape.launches) == 3
    tape.backward(grads={y: wp.ones_like(y)})
    h = values @ w.T + b
    expected = (np.where(h >= 0, 1, np.exp(h)) * z) @ w
    np.testing.assert_allclose(x.grad.numpy(), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dims", [(2, 7, 1), (2, 65, 1), (3, 16, 1), (2, 8, 3), (2, 8, 8, 1)])
def test_unmatched_policy(tmp_path, sm80, dims):
    model = _build_mlp_policy_model(dims)
    rt = _runtime(tmp_path, model, sm80)
    assert rt._mlp is None
    values = np.ones((1, dims[0]), dtype=np.float32)
    result = rt({"observation": wp.array(values, device=sm80)})["action"]
    expected = ReferenceEvaluator(model).run(None, {"observation": values})[0]
    np.testing.assert_allclose(result.numpy(), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "dims,eligible", [((2, 8, 1), True), ((6, 64, 1), True), ((2, 7, 1), False), ((2, 8, 8, 1), False)]
)
def test_cpu_policy(tmp_path, dims, eligible):
    rt = _runtime(tmp_path, _build_mlp_policy_model(dims), "cpu")
    assert rt._mlp is None
    matched = _small_mlp.match_mlp(rt._operations, rt.inputs, rt.outputs)
    assert (matched is not None) == eligible
