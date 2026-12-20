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

import warp as wp

from warp_nn.utils import KernelConfig


# Maximum size of the reduction (K) chunk loaded per matrix-multiplication step. The operand tiles of each step have
# ``tile_dim * residual_dim`` elements, so tying the chunk to the tile width makes them (and the shared memory that
# the backward pass keeps for them, for each GEMM in a kernel) grow quadratically with the tile width.
MAX_RESIDUAL_DIM = 16


def reduction_chunk(config: KernelConfig, size: int) -> int:
    """Get the size of the reduction (K) chunks of a layer's matrix multiplications.

    It is the width of the configured tile (rather than of the adapted tiles, whose narrower widths would take more
    reduction steps), up to ``MAX_RESIDUAL_DIM``, or up to 8 for reduction sizes up to 8 (instead of zero-padding
    them to 16).

    :param config: The layer's kernel configuration.
    :param size: The largest reduction size (e.g. the input features) of the layer's matrix multiplications.

    :return: The size of the reduction chunks.
    """
    return min(config.tile_2d[1], 8 if size <= 8 else MAX_RESIDUAL_DIM)


def tile_gemm_2d(shape: tuple[int, int], residual_dim: int | None = None) -> wp.Function:
    """Create a function that computes the ``index`` (row, column) tile of ``C = A @ B``, with shape ``shape``.

    :param shape: The shape of the computed tiles.
    :param residual_dim: The size of the reduction (K) chunk loaded per matrix-multiplication step.
        If ``None``, ``shape[1]`` up to ``MAX_RESIDUAL_DIM``.

    :return: The Warp function.
    """
    (d0, d1) = shape
    residual_dim = min(d1, MAX_RESIDUAL_DIM) if residual_dim is None else residual_dim

    @wp.func
    def function(
        A: wp.array2d[float],
        B: wp.array2d[float],
        index: tuple[int, int],
    ):
        i, j = index[0], index[1]
        # number of reduction steps (ceiling division)
        count = (A.shape[1] + residual_dim - 1) / residual_dim
        # C += A @ B
        C = wp.tile_zeros(shape=(d0, d1), dtype=A.dtype)
        for k in range(count):
            a = wp.tile_load(A, shape=(d0, residual_dim), offset=(i * d0, k * residual_dim))
            b = wp.tile_load(B, shape=(residual_dim, d1), offset=(k * residual_dim, j * d1))
            wp.tile_matmul(a, b, C)
        return C

    return function


def tile_transposed_gemm_2d(shape: tuple[int, int], residual_dim: int | None = None) -> wp.Function:
    """Create a function that computes the transposed tile ``C^T = A @ B^T`` of the ``index`` (row, column) tile of
    ``C = B @ A^T``, with shape ``(shape[1], shape[0])``.

    The rows of ``A`` start at ``row`` (e.g. the first row of a gate in the stacked weights of recurrent layers).

    :param shape: The shape of the computed tiles (of ``C``).
    :param residual_dim: The size of the reduction (K) chunk loaded per matrix-multiplication step.
        If ``None``, ``shape[1]`` up to ``MAX_RESIDUAL_DIM``.

    :return: The Warp function.
    """
    (d0, d1) = shape
    residual_dim = min(d1, MAX_RESIDUAL_DIM) if residual_dim is None else residual_dim

    @wp.func
    def function(
        A: wp.array2d[float],
        B: wp.array2d[float],
        index: tuple[int, int],
        row: int = 0,
    ):
        i, j = index[0], index[1]
        # number of reduction steps (ceiling division)
        count = (A.shape[1] + residual_dim - 1) / residual_dim
        # C^T += A @ B^T
        C = wp.tile_zeros(shape=(d1, d0), dtype=A.dtype)
        for k in range(count):
            a = wp.tile_load(A, shape=(d1, residual_dim), offset=(row + j * d1, k * residual_dim))
            b = wp.tile_load(B, shape=(d0, residual_dim), offset=(i * d0, k * residual_dim))
            wp.tile_matmul(a, wp.tile_transpose(b), C)
        return C

    return function


def tile_dual_gemm_2d(shape: tuple[int, int], residual_dim: int | None = None) -> wp.Function:
    """Same as :func:`tile_gemm_2d`, but accumulating two GEMMs (``A1 @ B1`` and ``A2 @ B2``).

    Accumulating both products in a single tile (instead of summing two tiles) saves one tile expression (and its
    shared memory) per call, which matters for kernels with many gates.

    :param shape: The shape of the computed tiles.
    :param residual_dim: The size of the reduction (K) chunk loaded per matrix-multiplication step.
        If ``None``, ``shape[1]`` up to ``MAX_RESIDUAL_DIM``.

    :return: The Warp function.
    """
    (d0, d1) = shape
    residual_dim = min(d1, MAX_RESIDUAL_DIM) if residual_dim is None else residual_dim

    @wp.func
    def function(
        A1: wp.array2d[float],
        B1: wp.array2d[float],
        A2: wp.array2d[float],
        B2: wp.array2d[float],
        index: tuple[int, int],
    ):
        i, j = index[0], index[1]
        # the products share a single loop (consecutive loops with tile_matmul segfault in the backward pass),
        # but each one only iterates over its own reduction size (instead of multiplying zero-padded tiles)
        count1 = (A1.shape[1] + residual_dim - 1) / residual_dim
        count2 = (A2.shape[1] + residual_dim - 1) / residual_dim
        C = wp.tile_zeros(shape=(d0, d1), dtype=A1.dtype)
        for k in range(wp.max(count1, count2)):
            if k < count1:
                a1 = wp.tile_load(A1, shape=(d0, residual_dim), offset=(i * d0, k * residual_dim))
                b1 = wp.tile_load(B1, shape=(residual_dim, d1), offset=(k * residual_dim, j * d1))
                wp.tile_matmul(a1, b1, C)
            if k < count2:
                a2 = wp.tile_load(A2, shape=(d0, residual_dim), offset=(i * d0, k * residual_dim))
                b2 = wp.tile_load(B2, shape=(residual_dim, d1), offset=(k * residual_dim, j * d1))
                wp.tile_matmul(a2, b2, C)
        return C

    return function


def tile_transposed_dual_gemm_2d(shape: tuple[int, int], residual_dim: int | None = None) -> wp.Function:
    """Same as :func:`tile_transposed_gemm_2d`, but accumulating two GEMMs (``A1 @ B1^T`` and ``A2 @ B2^T``).

    Accumulating both products in a single tile (instead of summing two tiles) saves one tile expression (and its
    shared memory) per call, which matters for kernels with many gates. The rows of ``A1`` and ``A2`` start at ``row``.

    :param shape: The shape of the computed tiles (of ``C``).
    :param residual_dim: The size of the reduction (K) chunk loaded per matrix-multiplication step.
        If ``None``, ``shape[1]`` up to ``MAX_RESIDUAL_DIM``.

    :return: The Warp function.
    """
    (d0, d1) = shape
    residual_dim = min(d1, MAX_RESIDUAL_DIM) if residual_dim is None else residual_dim

    @wp.func
    def function(
        A1: wp.array2d[float],
        B1: wp.array2d[float],
        A2: wp.array2d[float],
        B2: wp.array2d[float],
        index: tuple[int, int],
        row: int = 0,
    ):
        i, j = index[0], index[1]
        # the products share a single loop (consecutive loops with tile_matmul segfault in the backward pass),
        # but each one only iterates over its own reduction size (instead of multiplying zero-padded tiles)
        count1 = (A1.shape[1] + residual_dim - 1) / residual_dim
        count2 = (A2.shape[1] + residual_dim - 1) / residual_dim
        C = wp.tile_zeros(shape=(d1, d0), dtype=A1.dtype)
        for k in range(wp.max(count1, count2)):
            if k < count1:
                a1 = wp.tile_load(A1, shape=(d1, residual_dim), offset=(row + j * d1, k * residual_dim))
                b1 = wp.tile_load(B1, shape=(d0, residual_dim), offset=(i * d0, k * residual_dim))
                wp.tile_matmul(a1, wp.tile_transpose(b1), C)
            if k < count2:
                a2 = wp.tile_load(A2, shape=(d1, residual_dim), offset=(row + j * d1, k * residual_dim))
                b2 = wp.tile_load(B2, shape=(d0, residual_dim), offset=(i * d0, k * residual_dim))
                wp.tile_matmul(a2, wp.tile_transpose(b2), C)
        return C

    return function
