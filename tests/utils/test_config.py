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

import pytest

import dataclasses
import pickle

import numpy as np
import warp as wp

from warp_nn import nn
from warp_nn.optimizers import SGD, Adam
from warp_nn.utils import AdaptationPolicy, KernelConfig, get_kernel_config, kernel_config

from .. import utilities


def test_kernel_config(capsys):
    default = get_kernel_config()
    with kernel_config(tile_2d=(16, 16)):
        # unspecified values keep their default values
        config = get_kernel_config()
        assert config.tile_2d == (16, 16)
        assert config.block_dim == default.block_dim and config.tile_1d == default.tile_1d
        with kernel_config(block_dim=64):
            # unspecified values are inherited from the enclosing context
            config = get_kernel_config()
            assert config.block_dim == 64 and config.tile_2d == (16, 16)
        assert get_kernel_config() == dataclasses.replace(default, tile_2d=(16, 16))
    # exiting the outermost context restores the default values
    assert get_kernel_config() == default


def test_kernel_config_adaptive(capsys):
    assert get_kernel_config().adaptive is True
    with kernel_config(adaptive=False):
        assert get_kernel_config().adaptive is False
        with kernel_config(block_dim=64):
            # unspecified values are inherited from the enclosing context
            assert get_kernel_config().adaptive is False
        with kernel_config(adaptive=True):
            assert get_kernel_config().adaptive is True
        assert get_kernel_config().adaptive is False
    assert get_kernel_config().adaptive is True


def test_kernel_config_non_positive_block_dim(capsys):
    # a non-positive block dimension is the default one, as in Warp's launches (and the adaptation needs a positive one)
    default = get_kernel_config()
    for block_dim in (0, -1):
        with kernel_config(block_dim=block_dim):
            assert get_kernel_config() == default
        assert dataclasses.replace(default, block_dim=block_dim) == default
        assert KernelConfig(**{**dataclasses.asdict(default), "block_dim": block_dim}) == default
        # the default one, not the block dimension of the enclosing context
        with kernel_config(block_dim=64), kernel_config(block_dim=block_dim):
            assert get_kernel_config() == default


def test_kernel_config_tiles_as_tuples(capsys):
    # tiles given as lists are stored as tuples, so that the configurations are hashable
    with kernel_config(tile_1d=[256], tile_2d=[16, 16], tile_3d=[2, 4, 8], tile_4d=[1, 2, 4, 8]):
        config = get_kernel_config()
    assert (config.tile_1d, config.tile_2d, config.tile_3d, config.tile_4d) == (
        (256,),
        (16, 16),
        (2, 4, 8),
        (1, 2, 4, 8),
    )
    assert hash(config) == hash(dataclasses.replace(config))


def test_kernel_config_kernel_kwargs(capsys):
    default = get_kernel_config()
    assert default.kernel_kwargs == {"grid_stride": False}
    kernel_kwargs = {"grid_stride": True, "module_options": {"enable_mathdx_gemm": False}}
    with kernel_config(kernel_kwargs=kernel_kwargs):
        config = get_kernel_config()
        assert config.kernel_kwargs == kernel_kwargs
        with kernel_config(block_dim=64):
            # unspecified values are inherited from the enclosing context
            assert get_kernel_config().kernel_kwargs == kernel_kwargs
        with kernel_config(kernel_kwargs={"cuda_max_registers": 64}):
            # the arguments of the enclosing context are replaced, not merged
            assert get_kernel_config().kernel_kwargs == {"grid_stride": False, "cuda_max_registers": 64}
        # the arguments are copied
        kernel_kwargs["module_options"]["enable_mathdx_gemm"] = True
        assert get_kernel_config() == config and config.kernel_kwargs != kernel_kwargs
    # unsupported and unknown arguments are rejected when entering the context, leaving the configuration unchanged
    for name in ("module", "entry_point_abi", "grid_strides"):
        with pytest.raises(ValueError, match=rf"Unsupported arguments in 'kernel_kwargs': \['{name}'\]"):
            with kernel_config(block_dim=64, kernel_kwargs={name: None}):
                pass
    assert get_kernel_config() == default


def test_kernel_config_kernel_kwargs_hash(capsys):
    def create(**options):
        return dataclasses.replace(get_kernel_config(), kernel_kwargs={"module_options": options})

    # equal arguments hash equally, whatever their order
    assert create(a=1, b=2) == create(b=2, a=1) and hash(create(a=1, b=2)) == hash(create(b=2, a=1))
    # nested structures are hashed
    for first, second in ((1, 2), ([1], [2]), (([1],), ([2],)), ({1}, {2}), ([{"b": [1]}], [{"b": [2]}])):
        assert hash(create(a=first)) == hash(create(a=first)) != hash(create(a=second))
    # other unhashable values only take part in the equality
    first, second = create(a=bytearray(b"1")), create(a=bytearray(b"2"))
    assert first != second and hash(first) == hash(second)
    # the cached properties are not pickled (hashes of strings differ between processes)
    first.adapt((64, 8), wp.get_device("cpu"))
    loaded = pickle.loads(pickle.dumps(first))
    assert loaded == first and not {"_hash", "_adapted"}.intersection(vars(loaded))


def test_kernel_kwargs_in_kernels(capsys):
    kernel_kwargs = {"grid_stride": True, "enable_backward": True, "module_options": {"enable_mathdx_gemm": False}}
    with kernel_config(kernel_kwargs=kernel_kwargs):
        cells = [cls(4, 4) for cls in (nn.Linear, nn.RNNCell, nn.GRUCell, nn.LSTMCell)]
        convolutions = [cls(4, 4, 3) for cls in (nn.Conv1D, nn.Conv2D)]
        relu, greater, reduce_sum = nn.ReLU(), nn.Greater(), nn.ReduceSum()
        parameters = [wp.zeros(4, dtype=wp.float32, device="cpu", requires_grad=True)]
        optimizers = [cls(parameters, device="cpu") for cls in (Adam, SGD)]

    def select(module):
        return module.kernels.select(config=module.config)

    differentiable = [*map(select, cells), *(module._kernel for module in convolutions), *select(relu).values()]
    non_differentiable = [*select(greater).values(), *select(reduce_sum).values()]
    for optimizer in optimizers:
        non_differentiable += [optimizer._kernel_prepare, optimizer._kernel_step]
        non_differentiable += [optimizer._kernel_sum_squares, optimizer._kernel_clip_by_total_norm]
    for kernel in differentiable + non_differentiable:
        assert kernel.options["grid_stride"] is True
        assert kernel.module.options["enable_mathdx_gemm"] is False
    # the arguments required by the kernels prevail over the configured ones
    assert all(kernel.options["enable_backward"] is True for kernel in differentiable)
    assert all(kernel.options["enable_backward"] is False for kernel in non_differentiable)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_kernel_kwargs_launch(capsys, device):
    if not utilities.is_device_available(device):
        pytest.skip(f"Device '{device}' is not available")

    input = wp.array(utilities.sample_array(shape=(10, 6)), dtype=wp.float32, device=device)
    reference = nn.Linear(6, 5).to(device)
    kernel_kwargs = {"grid_stride": True, "module_options": {"enable_mathdx_gemm": False}}
    with kernel_config(kernel_kwargs=kernel_kwargs):
        module = nn.Linear(6, 5).to(device)
    # the adapted configurations keep the arguments
    adapted = module.config.adapt((10, 5), wp.get_device(device), policy=AdaptationPolicy.MATMUL)
    assert adapted != module.config and adapted.kernel_kwargs == kernel_kwargs
    wp.copy(module.weight.data, reference.weight.data)
    wp.copy(module.bias.data, reference.bias.data)
    np.testing.assert_allclose(module(input).numpy(), reference(input).numpy(), rtol=1e-5, atol=1e-6)
