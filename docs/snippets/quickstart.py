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

# [quickstart-start]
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
# [quickstart-end]
