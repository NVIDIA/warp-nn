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

"""Base classes of the normalization modules over the trailing dimensions (:py:class:`TrailingNormalization`) and
over the channels (:py:class:`ChannelNormalization`) of the input.

The modules differ only in the 3D views of the input (see :py:class:`Layout`) that their kernels operate on:

- the statistics (the mean and the biased variance, or only the mean square if not centered) of each group of an
  ``(outer, groups, inner)`` view are computed over its ``outer * inner`` elements, which are split into chunks: the
  partial sums of the chunks are computed in parallel and then summed, which limits the accumulated rounding error.
  The accumulation loops are linear, so their adjoints are exact.
- each element ``(n, c, s)`` of a ``(batch, channels, features)`` view is normalized with the statistics at index
  ``n * batch_stride + c // group_size``, and scaled and shifted by the (optional) per-channel weight and bias.

The launches are recorded once per input shape (see :py:class:`~warp_nn.utils.launch.KernelLauncher`).
"""

from __future__ import annotations

import dataclasses
import math

import warp as wp

from warp_nn.initializers import ones, zeros
from warp_nn.modules.module import Module
from warp_nn.modules.parameter import Parameter
from warp_nn.utils import KernelLauncher, contiguous


_CHUNK_SIZE = wp.constant(256)


@wp.kernel(grid_stride=False)
def _partial_sums_kernel(input: wp.array3d[float], partial: wp.array2d[float]):
    b, k = wp.tid()
    inner = input.shape[2]
    start = k * _CHUNK_SIZE
    end = wp.min(start + _CHUNK_SIZE, input.shape[0] * inner)
    total = float(0.0)
    for j in range(start, end):
        total += input[j // inner, b, j % inner]
    partial[b, k] = total


@wp.kernel(grid_stride=False)
def _partial_squares_kernel(
    input: wp.array3d[float], mean: wp.array1d[float], centered: bool, partial: wp.array2d[float]
):
    b, k = wp.tid()
    inner = input.shape[2]
    start = k * _CHUNK_SIZE
    end = wp.min(start + _CHUNK_SIZE, input.shape[0] * inner)
    # read the mean once, so that its adjoint is accumulated locally rather than atomically for each element
    m = float(0.0)
    if centered:
        m = mean[b]
    total = float(0.0)
    for j in range(start, end):
        d = input[j // inner, b, j % inner] - m
        total += d * d
    partial[b, k] = total


@wp.kernel(grid_stride=False)
def _average_kernel(partial: wp.array2d[float], count: int, output: wp.array1d[float]):
    b = wp.tid()
    total = float(0.0)
    for k in range(partial.shape[1]):
        total += partial[b, k]
    output[b] = total / float(count)


@wp.kernel(grid_stride=False)
def _normalize_kernel(
    input: wp.array3d[float],  # (batch, channels, features)
    mean: wp.array1d[float],
    var: wp.array1d[float],
    weight: wp.array1d[float],  # (channels,)
    bias: wp.array1d[float],  # (channels,)
    eps: float,
    batch_stride: int,
    group_size: int,
    centered: bool,
    use_weight: bool,
    use_bias: bool,
    output: wp.array3d[float],  # (batch, channels, features)
):
    # the statistics of the element (n, c, s) are at index n * batch_stride + c // group_size
    n, c, s = wp.tid()
    i = n * batch_stride + c // group_size
    y = input[n, c, s]
    if centered:
        y = y - mean[i]
    y = y / wp.sqrt(var[i] + eps)
    if use_weight:
        y = y * weight[c]
    if use_bias:
        y = y + bias[c]
    output[n, c, s] = y


def _num_chunks(count: int) -> int:
    """The number of chunks (at least one) of the partial sums of each group of statistics."""
    return max(1, math.ceil(count / _CHUNK_SIZE))


def _view(array: wp.array, shape: tuple[int, ...]) -> wp.array:
    """Get a view of a contiguous array with the given shape (the array itself if it already has it)."""
    return array if array.shape == shape else array.reshape(shape)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Layout:
    """3D views of the input array of a normalization module (see the module's documentation)."""

    statistics_shape: tuple[int, int, int]  # (outer, groups, inner): the statistics of each group
    view_shape: tuple[int, int, int]  # (batch, channels, features): the normalized elements
    batch_stride: int  # the statistics of the batch sample n start at index n * batch_stride
    group_size: int  # the number of consecutive channels sharing the same statistics

    @property
    def count(self) -> int:
        """The number of elements per group of statistics."""
        return self.statistics_shape[0] * self.statistics_shape[2]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Moments:
    """Statistics arrays (and their partial sums per chunk) of the groups of a :py:class:`Layout`."""

    mean: wp.array | None  # (groups,), only if centered
    var: wp.array  # (groups,): the biased variance, or the mean square if not centered
    partial_sums: wp.array | None  # (groups, chunks), only if centered
    partial_squares: wp.array  # (groups, chunks)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Launchers:
    """Kernel launchers of the forward pass for an input shape, and the layout of its views."""

    layout: Layout
    partial_sums: KernelLauncher | None  # only if centered
    mean: KernelLauncher | None  # only if centered
    partial_squares: KernelLauncher
    var: KernelLauncher
    normalize: KernelLauncher


class _NormalizationModule(Module):
    def __init__(self, *, eps: float, centered: bool, requires_grad: bool) -> None:
        """Common implementation of :py:class:`TrailingNormalization` and :py:class:`ChannelNormalization`.

        :param eps: The value added to the variance for numerical stability.
        :param centered: Whether to subtract the mean, or to assume a zero mean (normalizing by the root mean square).
        :param requires_grad: Whether the parameters and the cached output arrays of the module require gradients.
        """
        super().__init__(requires_grad=requires_grad)
        self.eps = eps
        self._centered = centered
        self.weight: Parameter | None = None
        self.bias: Parameter | None = None
        # runtime variables
        self._output_cache = self.cache.group("output")
        self._moments_cache = self.cache.group("moments")
        self._launch_cache = self.cache.group("launch")

    def _create_parameters(self, shape: tuple[int, ...], *, weight: bool, bias: bool) -> None:
        """Create and register the (optional) affine parameters, with the given shape."""
        if weight:
            self.weight = self.register_parameter(
                "weight",
                Parameter(
                    wp.empty(shape=shape, dtype=wp.float32, device=self.device), requires_grad=self.requires_grad
                ),
            )
        if bias:
            self.bias = self.register_parameter(
                "bias",
                Parameter(
                    wp.empty(shape=shape, dtype=wp.float32, device=self.device), requires_grad=self.requires_grad
                ),
            )

    def _initialize_parameters(self):
        if self.weight:
            ones(self.weight.data)
        if self.bias:
            zeros(self.bias.data)

    def _layout(self, shape: tuple[int, ...]) -> Layout:
        """The layout of the views of an input array with the given shape.

        It is called once per input shape (unless the cache is disabled), when its launches are recorded.

        :raises ValueError: If the input shape is not supported.
        """
        raise NotImplementedError

    def _launchers(self, shape: tuple[int, ...]) -> Launchers:
        layout = self._layout(shape)
        groups = layout.statistics_shape[1]
        partial_dim = (groups, _num_chunks(layout.count))
        centered = self._centered
        return Launchers(
            layout=layout,
            partial_sums=(
                KernelLauncher(_partial_sums_kernel, dim=partial_dim, device=self.device) if centered else None
            ),
            mean=KernelLauncher(_average_kernel, dim=groups, device=self.device) if centered else None,
            partial_squares=KernelLauncher(_partial_squares_kernel, dim=partial_dim, device=self.device),
            var=KernelLauncher(_average_kernel, dim=groups, device=self.device),
            normalize=KernelLauncher(_normalize_kernel, dim=layout.view_shape, device=self.device),
        )

    def _allocate_moments(self, layout: Layout) -> Moments:
        """Allocate the statistics arrays, for the given layout."""
        groups = layout.statistics_shape[1]
        partial_shape = (groups, _num_chunks(layout.count))
        mean, partial_sums = None, None
        if self._centered:
            mean = wp.empty(groups, dtype=wp.float32, device=self.device, requires_grad=self.requires_grad)
            # separate partial sums for each pass, so that their gradients do not accumulate into each other
            partial_sums = wp.empty(
                partial_shape, dtype=wp.float32, device=self.device, requires_grad=self.requires_grad
            )
        return Moments(
            mean=mean,
            var=wp.empty(groups, dtype=wp.float32, device=self.device, requires_grad=self.requires_grad),
            partial_sums=partial_sums,
            partial_squares=wp.empty(
                partial_shape, dtype=wp.float32, device=self.device, requires_grad=self.requires_grad
            ),
        )

    def _statistics(self, input: wp.array, launchers: Launchers) -> tuple[wp.array | None, wp.array]:
        """Compute the statistics of the input array.

        Subclasses override it to normalize with other statistics (e.g. running estimates).

        :param input: The (contiguous) input array.
        :param launchers: The launchers recorded for the input shape.

        :return: The (cached) mean (None if not centered) and variance arrays.
        """
        layout = launchers.layout
        count = layout.count
        # cache statistics
        moments = self._moments_cache.get(input.shape, lambda: self._allocate_moments(layout))
        # launch kernels
        view = _view(input, layout.statistics_shape)
        if self._centered:
            launchers.partial_sums(inputs=(view,), outputs=(moments.partial_sums,))
            launchers.mean(inputs=(moments.partial_sums, count), outputs=(moments.mean,))
        launchers.partial_squares(inputs=(view, moments.mean, self._centered), outputs=(moments.partial_squares,))
        launchers.var(inputs=(moments.partial_squares, count), outputs=(moments.var,))
        return moments.mean, moments.var

    def _allocate_output(self, shape: tuple[int, ...], view_shape: tuple[int, int, int]) -> tuple[wp.array, wp.array]:
        """Allocate the output array and its 3D view, for the given input shape."""
        output = wp.empty(shape, dtype=wp.float32, device=self.device, requires_grad=self.requires_grad)
        return output, _view(output, view_shape)

    def _forward(self, input: wp.array) -> wp.array:
        """Normalize the input array.

        :param input: The input array.

        :return: The (cached) output array, with the same shape as the input array.

        :raises ValueError: If the input array's shape is not supported.
        """
        shape = tuple(input.shape)
        # cache launchers (laying out the views of the input validates its shape)
        launchers = self._launch_cache.get(shape, lambda: self._launchers(shape))
        layout = launchers.layout
        input = contiguous(input)
        mean, var = self._statistics(input, launchers)
        # cache output
        output, output_view = self._output_cache.get(shape, lambda: self._allocate_output(shape, layout.view_shape))
        # launch kernel (with the parameters as their (channels,) views)
        weight = _view(self.weight.data, (self.weight.data.size,)) if self.weight else None
        bias = _view(self.bias.data, (self.bias.data.size,)) if self.bias else None
        launchers.normalize(
            inputs=(
                _view(input, layout.view_shape),
                mean,
                var,
                weight,
                bias,
                float(self.eps),
                layout.batch_stride,
                layout.group_size,
                self._centered,
                weight is not None,
                bias is not None,
            ),
            outputs=(output_view,),
        )
        return output


class TrailingNormalization(_NormalizationModule):
    def __init__(
        self,
        normalized_shape: int | tuple[int, ...],
        *,
        eps: float,
        centered: bool,
        weight: bool,
        bias: bool,
        initialize_parameters: bool,
        requires_grad: bool,
    ) -> None:
        """Base of the normalizations over the trailing dimensions of the input (e.g. layer normalization).

        The statistics are computed separately for each element of the leading dimensions, and the (optional)
        affine parameters have the normalized shape. Subclasses call :py:meth:`_forward` in their forward pass.

        :param normalized_shape: The shape of the trailing dimensions to normalize over.
        :param eps: The value added to the variance for numerical stability.
        :param centered: Whether to subtract the mean, or to assume a zero mean (normalizing by the root mean square).
        :param weight: Whether to include learnable per-element weights.
        :param bias: Whether to include a learnable per-element bias.
        :param initialize_parameters: Whether to initialize the parameters with their default/initial values.
        :param requires_grad: Whether the parameters and the cached output arrays of the module require gradients.
        """
        super().__init__(eps=eps, centered=centered, requires_grad=requires_grad)
        self.normalized_shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        # create/register parameters
        self._create_parameters(self.normalized_shape, weight=weight, bias=bias)
        # set default/initial values
        if initialize_parameters:
            self._initialize_parameters()

    def _layout(self, shape: tuple[int, ...]) -> Layout:
        if shape[len(shape) - len(self.normalized_shape) :] != self.normalized_shape:
            raise ValueError(
                f"The trailing dimensions of the input array {shape} must match the normalized shape "
                f"{self.normalized_shape}"
            )
        features = math.prod(self.normalized_shape)
        rows = math.prod(shape) // features
        return Layout(
            statistics_shape=(1, rows, features), view_shape=(rows, features, 1), batch_stride=1, group_size=features
        )


class ChannelNormalization(_NormalizationModule):
    def __init__(
        self,
        num_channels: int,
        *,
        num_groups: int | None,
        eps: float,
        affine: bool,
        initialize_parameters: bool,
        requires_grad: bool,
    ) -> None:
        """Base of the normalizations over the channels of ``(batch_size, num_channels, *)`` inputs (e.g. batch and
        group normalization).

        The (optional) affine parameters are per channel. Subclasses call :py:meth:`_forward` in their forward pass.

        :param num_channels: The number of channels expected in the input.
        :param num_groups: The number of groups of consecutive channels whose statistics are computed separately for
            each sample. If None, the statistics of each channel are computed over the batch.
        :param eps: The value added to the variance for numerical stability.
        :param affine: Whether to include learnable per-channel affine parameters.
        :param initialize_parameters: Whether to initialize the parameters with their default/initial values.
        :param requires_grad: Whether the parameters and the cached output arrays of the module require gradients.

        :raises ValueError: If ``num_channels`` is not divisible by ``num_groups``.
        """
        super().__init__(eps=eps, centered=True, requires_grad=requires_grad)
        if num_groups is not None and (num_groups <= 0 or num_channels % num_groups):
            raise ValueError(f"num_channels ({num_channels}) must be divisible by num_groups ({num_groups})")
        self._num_channels = num_channels
        self._num_groups = num_groups
        # create/register parameters
        self._create_parameters((num_channels,), weight=affine, bias=affine)
        # set default/initial values
        if initialize_parameters:
            self._initialize_parameters()

    def _layout(self, shape: tuple[int, ...]) -> Layout:
        channels = self._num_channels
        if len(shape) < 2 or shape[1] != channels:
            raise ValueError(f"Expected an input array with shape (batch_size, {channels}, *), got shape {shape}")
        batch_size = shape[0]
        view_shape = (batch_size, channels, math.prod(shape[2:]))
        if self._num_groups is None:
            # the statistics of each channel, over the batch
            return Layout(statistics_shape=view_shape, view_shape=view_shape, batch_stride=0, group_size=1)
        # the statistics of each group of each sample (the groups' channels are consecutive)
        group_size = channels // self._num_groups
        return Layout(
            statistics_shape=(1, batch_size * self._num_groups, group_size * view_shape[2]),
            view_shape=view_shape,
            batch_stride=self._num_groups,
            group_size=group_size,
        )
