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

import numpy as np
import warp as wp
from warp_nn import nn, optimizers


# [cuda-graphs-operators-start]
class ResidualBlock(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.fc1 = nn.Linear(features, features)
        self.fc2 = nn.Linear(features, features)
        self.act1 = nn.ReLU()
        self.act2 = nn.ReLU()  # one instance per call site (see below)
        self.add = nn.Add()  # operators are modules too: x + y -> self.add(x, y)
        super().__post_init__()

    def __call__(self, x):
        h = self.act1(self.fc1(x))
        return self.act2(self.add(x, self.fc2(h)))
        # [cuda-graphs-operators-end]


block = ResidualBlock(64)
block.to("cuda")
assert block(wp.zeros((4, 64), dtype=wp.float32, device="cuda")).shape == (4, 64)


# [cuda-graphs-reuse-start]
relu = nn.ReLU()
a = wp.full((2, 3), -1.0, dtype=wp.float32, device="cuda")
b = wp.full((2, 3), 2.0, dtype=wp.float32, device="cuda")

out_a = relu(a)
out_b = relu(b)  # same instance, same shape and data type -> same output array
assert out_a is out_b  # `out_a` now holds relu(b): the first result was overwritten
# [cuda-graphs-reuse-end]
assert np.all(out_a.numpy() == 2.0)


epochs = 10
dataset = [(np.random.rand(10, 128).astype(np.float32), np.random.rand(10, 10).astype(np.float32)) for _ in range(4)]


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(128, 64)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(64, 10)
        super().__post_init__()  # must be called last

    def __call__(self, x):
        return self.fc2(self.act(self.fc1(x)))


@wp.kernel
def mse_loss(
    prediction: wp.array2d[wp.float32],
    target: wp.array2d[wp.float32],
    loss: wp.array1d[wp.float32],
):
    i, j = wp.tid()
    diff = prediction[i, j] - target[i, j]
    wp.atomic_add(loss, 0, diff * diff)


# [cuda-graphs-capture-start]
model = MLP()
model.to("cuda")

# the training step is captured as a whole: the optimizer must not capture its own graph
optimizer = optimizers.Adam(model.parameters(), lr=1e-3, device="cuda", disable_graph=True)

# static data/target arrays (initialized with the first batch, used by the warm-up step):
# the captured graph reads from (and writes to) these exact memory addresses
data = wp.array(dataset[0][0], dtype=wp.float32, requires_grad=True, device="cuda")
target = wp.array(dataset[0][1], dtype=wp.float32, device="cuda")
loss = wp.zeros((1,), dtype=wp.float32, requires_grad=True, device="cuda")


def train_step():
    loss.zero_()  # reset loss array before each loss computation
    with wp.Tape() as tape:
        prediction = model(data)  # model's forward pass
        wp.launch(  # loss computation
            mse_loss,
            dim=prediction.shape,
            inputs=[prediction, target],
            outputs=[loss],
            device="cuda",
        )
    tape.backward(loss)  # compute gradients
    optimizer.step()
    tape.zero()  # reset tape and zero gradients


train_step()  # warm-up: compiles the kernels, allocates the cached outputs and records the launches
with wp.ScopedCapture() as capture:
    train_step()
# [cuda-graphs-capture-end]

# [cuda-graphs-replay-start]
for _ in range(epochs):
    for data_batch, target_batch in dataset:
        # copy the new data into the captured arrays (do not rebind `data` or `target` to new arrays)
        data.assign(data_batch)
        target.assign(target_batch)
        wp.capture_launch(capture.graph)
# [cuda-graphs-replay-end]

wp.synchronize()
assert np.isfinite(loss.numpy()).all()
