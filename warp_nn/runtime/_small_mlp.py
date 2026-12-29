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

"""SM80 CUDA forward path for small single-output actuator networks."""
import warp as wp

from warp_nn.modules.activations.elu import ELU
from warp_nn.modules.activations.relu import ReLU
from warp_nn.modules.layers.linear import Linear
from warp_nn.runtime._onnx_compilers import _ElementwiseOperation, _ModuleOperation


@wp.kernel(enable_backward=False, grid_stride=False)
def _narrow_mlp(
    x: wp.array2d[float],
    w: wp.array2d[float],
    b: wp.array2d[float],
    z: wp.array2d[float],
    c: wp.array2d[float],
    relu: bool,
    y: wp.array2d[float],
):
    # For eight hidden units there is too little work to amortize a warp reduction.
    i = wp.tid()
    v = float(0.0)
    for j in range(8):
        h = x[i, 0] * w[j, 0] + x[i, 1] * w[j, 1] + b[j, 0]
        if relu:
            a = 0.0 if h <= 0.0 else h
        else:
            a = h if h >= 0.0 else wp.exp(h) - 1.0
        v += a * z[0, j]
    y[i, 0] = v + c[0, 0]


@wp.kernel(enable_backward=False, grid_stride=False)
def _small_mlp(
    x: wp.array2d[float],
    w: wp.array2d[float],
    b: wp.array2d[float],
    z: wp.array2d[float],
    c: wp.array2d[float],
    relu: bool,
    y: wp.array2d[float],
):
    # One warp owns one row. Keep all 32 lanes active at the reduction.
    i, lane = wp.tid()
    v = float(0.0)
    for j in range(lane, w.shape[0], 32):
        h = float(0.0)
        if w.shape[1] == 2:
            h = x[i, 0] * w[j, 0] + x[i, 1] * w[j, 1]
        else:
            for k in range(w.shape[1]):
                h += x[i, k] * w[j, k]
        h += b[j, 0]
        if relu:
            a = 0.0 if h <= 0.0 else h
        else:
            a = h if h >= 0.0 else wp.exp(h) - 1.0
        v += a * z[0, j]
    total = wp.tile_sum(wp.tile(v))
    value = total[0]
    if lane == 0:
        y[i, 0] = value + c[0, 0]


def match_mlp(operations, inputs, outputs):
    """Match the whole graph so no consumer can observe an intermediate activation."""
    if len(operations) != 3 or len(inputs) != 1 or len(outputs) != 1:
        return None
    first, act, last = operations
    if not (
        isinstance(first, _ModuleOperation)
        and isinstance(act, _ElementwiseOperation)
        and isinstance(last, _ModuleOperation)
    ):
        return None
    if first.node.op_type != "Gemm" or last.node.op_type != "Gemm":
        return None
    if (
        first.inputs != (inputs[0].name,)
        or act.operands != tuple(first.node.outputs)
        or last.inputs != tuple(act.node.outputs)
        or tuple(last.node.outputs) != (outputs[0].name,)
    ):
        return None
    if len(act.chain) != 1:
        return None
    activation = act.chain[0]
    relu = isinstance(activation, ReLU)
    if not relu and not (isinstance(activation, ELU) and activation.alpha == 1.0):
        return None
    left, right = first.module, last.module
    if not all(isinstance(m, Linear) and m.bias is not None for m in (left, right)):
        return None
    hidden, features = left.weight.data.shape
    # Restrict dispatch to the small actuator shapes benchmarked on SM80.
    if hidden not in (8, 16, 32, 64) or features not in (2, 4, 6) or right.weight.data.shape != (1, hidden):
        return None
    return left, right, relu


def launch_mlp(x, left, right, relu):
    """Reuse the last layer’s output cache, including across eager calls and capture."""
    shape = (x.shape[0], 1)
    y = right.cache.get(
        (shape, x.dtype),
        lambda: wp.empty(shape, dtype=x.dtype, device=x.device, requires_grad=right.requires_grad),
    )
    narrow = left.weight.data.shape == (8, 2)
    wp.launch(
        _narrow_mlp if narrow else _small_mlp,
        dim=x.shape[0] if narrow else (x.shape[0], 32),
        device=x.device,
        block_dim=128 if narrow else 32,
        inputs=[x, left.weight.data, left.bias.data, right.weight.data, right.bias.data, relu],
        outputs=[y],
    )
    return y
