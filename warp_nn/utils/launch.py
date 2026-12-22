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

"""Kernel launches replayed with a fraction of the host overhead of :py:func:`warp.launch` and
:py:func:`warp.launch_tiled` (see :py:class:`KernelLauncher`).

A launch is recorded (:py:class:`warp.Launch`) once, and replayed afterwards, binding only the arguments that changed.
Its owner decides where to keep the launcher: e.g. modules keep their launchers in a named group of their own cache
(:py:attr:`~warp_nn.modules.module.Module.cache`, see :py:meth:`~warp_nn.utils.cache.Cache.group`).
"""

from __future__ import annotations

from typing import Any

import math
import numbers
from collections.abc import Sequence

import warp as wp


__all__ = ["KernelLauncher"]


class KernelLauncher:
    __slots__ = (
        "_block_dim",
        "_command",
        "_device",
        "_dim",
        "_kernel",
        "_recordable",
        "_tape_dim",
        "_tiled",
    )

    def __init__(
        self,
        kernel: wp.Kernel,
        *,
        dim: int | Sequence[int],
        device: wp.DeviceLike = None,
        block_dim: int | None = None,
        tiled: bool = False,
    ) -> None:
        """Kernel launcher, replaying its launch (:py:class:`warp.Launch`) with a fraction of the host overhead of
        :py:func:`warp.launch` (or :py:func:`warp.launch_tiled`).

        Calling it is equivalent to launching the kernel with :py:func:`warp.launch` (or
        :py:func:`warp.launch_tiled`), with the arguments of the call. The first call records the launch (and launches
        it), which is replayed afterwards, binding only the arguments that changed (arrays by the kernel parameter
        they make, ``int``, ``float`` and ``bool`` values by value, and other values, such as Warp vectors, by
        identity: pass the same object at every call to avoid binding it again). It is launched as usual when it is
        empty, or when Warp's launch-time debugging aids (e.g. ``wp.config.verify_cuda``) or array function
        overrides (``wp.config.enable_array_function_overrides``) are enabled.

        .. important::

            The recording fixes what :py:func:`warp.launch` resolves at every call: the argument types (e.g. the data
            types of the arrays, which select the overload of generic kernels), the compiled kernel module, the block
            dimension (e.g. as affected by ``wp.config.enable_cpu_blocks``) and Warp's deterministic mode. Create
            another launcher for arguments of other types (e.g. per data type), or when any of them changes.

        .. note::

            The recorded launch references its last bound arguments (e.g. the input arrays of the last call), which
            are then kept alive until they are bound again or the launcher is released. A launcher is not
            thread-safe: calling it concurrently from several threads may launch the kernel with the arguments of
            another call.

        :param kernel: The kernel.
        :param dim: The launch dimensions (the tile grid, without the block dimension, if ``tiled``).
        :param device: The device to launch on (the arrays passed to the calls must be on it).
            If None, the default device.
        :param block_dim: The number of threads per block (Warp's default if None).
        :param tiled: Whether the launch is tiled (see :py:func:`warp.launch_tiled`).
        """
        dim = (int(dim),) if isinstance(dim, numbers.Integral) else tuple(dim)
        self._kernel = kernel
        self._dim = dim
        self._device = wp.get_device(device)
        self._block_dim = block_dim
        self._tiled = tiled
        self._command: wp.Launch | None = None  # the recorded launch (none until the first call)
        self._tape_dim = dim  # the launch dimensions recorded on tapes (with the block dimension, if tiled)
        self._recordable = math.prod(dim) > 0  # Warp does not record empty launches

    def __call__(self, *, inputs: Sequence[Any] = (), outputs: Sequence[Any] = (), record_tape: bool = True) -> None:
        """Launch the kernel.

        :param inputs: The input arguments of the kernel.
        :param outputs: The output arguments of the kernel.
        :param record_tape: Whether to record the launch on the active tape (if any).

        :raises RuntimeError: If the arguments do not match the kernel's parameters (e.g. their number), as
            :py:func:`warp.launch`.
        """
        command = self._command
        if command is None:
            # record the launch the first time (or launch as usual, if empty or while the debugging aids are enabled)
            if not self._recordable or not _replays_launches():
                self._launch(inputs, outputs, record_tape=record_tape)
                return
            command = self._record(inputs, outputs)
        elif not _replays_launches():
            self._launch(inputs, outputs, record_tape=record_tape)
            return
        else:
            # bind the arguments that changed
            args = command.fwd_args  # the bound arguments (kept by Warp, updated when binding)
            params = command.params  # the packed parameters: the launch bounds, then the arguments
            values = (*inputs, *outputs)
            if len(values) != len(args):
                raise RuntimeError(f"The kernel requires {len(args)} arguments, got {len(values)}")
            for index, value in enumerate(values):
                if not _is_bound(value, args[index], params[index + 1]):
                    command.set_param_at_index(index, value)
        command.launch()
        if record_tape:
            tape = wp._src.context.runtime.tape  # the active tape (set by warp.Tape)
            if tape is not None:
                tape.record_launch(
                    command.kernel, self._tape_dim, 0, list(inputs), list(outputs), self._device, command.block_dim
                )

    def _launch(
        self, inputs: Sequence[Any], outputs: Sequence[Any], *, record_tape: bool, record_cmd: bool = False
    ) -> wp.Launch | None:
        # launch as usual (or record the launch, without launching it)
        function = wp.launch_tiled if self._tiled else wp.launch
        return function(
            self._kernel,
            dim=self._dim,
            inputs=inputs,
            outputs=outputs,
            device=self._device,
            block_dim=self._block_dim,
            record_tape=record_tape,
            record_cmd=record_cmd,
        )

    def _record(self, inputs: Sequence[Any], outputs: Sequence[Any]) -> wp.Launch:
        # record the launch, bound to the arguments
        command = self._launch(inputs, outputs, record_tape=False, record_cmd=True)
        self._command = command
        if self._tiled:
            self._tape_dim = (*self._tape_dim, command.block_dim)
        return command


def _replays_launches() -> bool:
    # Warp's launch-time debugging aids, and the array function overrides (Warp >= 1.20) that may intercept
    # warp.launch, would be skipped by the replays: launch as usual while any is enabled
    config = wp.config
    return not (
        config.verify_cuda
        or config.print_launches
        or config.verify_autograd_array_access
        or config.launch_array_access_mode != config.LaunchArrayAccessMode.RELAXED
        or getattr(config, "enable_array_function_overrides", False)
    )


def _is_bound(value: Any, bound: Any, packed: Any) -> bool:
    # whether binding the value would pass the kernel the same parameter as the bound argument, packed as given
    kind = type(value)
    if kind is wp.array:
        # arrays are packed as their data and gradient pointers, shape, strides and flags, cached until their gradient
        # changes (``ctype``, reset by Warp): the same array, still packed as bound, or another array with the same
        # fields as the bound one, still packed as bound (e.g. a new view of the same array, created at every call)
        if value.ctype is packed:
            return True
        return (
            value is not bound
            and type(bound) is wp.array
            and bound.ctype is packed
            and value.ptr == bound.ptr
            and _grad_ptr(value) == _grad_ptr(bound)
            and value.dtype is bound.dtype
            and value.shape == bound.shape
            and value.strides == bound.strides
            and value.retain_grad == bound.retain_grad
        )
    if value is None:
        return bound is None
    if kind is not type(bound):
        return False
    if kind is float:
        return value == bound and math.copysign(1.0, value) == math.copysign(1.0, bound)  # -0.0 is not 0.0
    if kind is int or kind is bool:
        return value == bound
    # other values (e.g. Warp vectors) packed as they are: the launch reads the object (its current contents), so
    # the same object is still bound; other objects (even with the same contents) are bound again
    return value is packed


def _grad_ptr(array: wp.array) -> int | None:
    grad = array.grad
    return None if grad is None else grad.ptr
