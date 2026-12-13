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

import dataclasses

from warp_nn.utils import KernelConfig, get_kernel_config, kernel_config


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


def test_kernel_config_mathdx_gemm(capsys):
    # the tile matrix multiplications use Warp's built-in GEMM by default
    default = get_kernel_config()
    assert default.mathdx_gemm is False
    assert default.gemm_module_options == {"enable_mathdx_gemm": False}
    with kernel_config(mathdx_gemm=True):
        config = get_kernel_config()
        # Warp's configuration decides when cuBLASDx is allowed
        assert config.mathdx_gemm is True and config.gemm_module_options is None
        with kernel_config(block_dim=64):
            # unspecified values are inherited from the enclosing context
            assert get_kernel_config().mathdx_gemm is True
    assert get_kernel_config() == default
    # the GEMM backend keys the kernels of the modules
    assert hash(config) != hash(default)
