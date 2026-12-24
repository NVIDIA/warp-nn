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

"""Base classes of the element-wise modules, applying the tiled kernels of
:py:func:`~warp_nn.modules._common.kernel_factory.create_elementwise_kernels`.

The output has the same shape as the inputs, and the same data type unless another one is given (e.g. comparisons into
Boolean arrays). The operations are differentiable only if all their arrays are floating-point.

Tiles can hold Booleans, but ``tile_map`` cannot return them: the element-wise functions take Boolean inputs as they
are, and return ``uint8`` (0 or 1) where the operation returns Booleans, which is stored into the output's ``uint8``
view (the same storage).
"""

from typing import Callable, Sequence

import functools

import warp as wp

from warp_nn.modules._common.kernel_factory import create_elementwise_kernels, is_differentiable
from warp_nn.modules.module import Module
from warp_nn.utils import KernelLauncher, resolve_dim
from warp_nn.utils.dtypes import FLOAT_DTYPES


class _ElementwiseModule(Module):
    _num_inputs: int

    def __init__(
        self,
        function: wp.Function | Callable[[type], wp.Function],
        *,
        dtypes: Sequence[type] = FLOAT_DTYPES,
        output_dtype: type | None = None,
        requires_grad: bool = True,
    ) -> None:
        """Common implementation of :py:class:`UnaryModule`, :py:class:`BinaryModule` and :py:class:`TernaryModule`.

        :param function: The Warp function, taking one scalar per input and returning ``uint8`` (0 or 1) for Boolean
            outputs, or a callable returning the function for a data type (e.g. for functions that need concrete
            argument types).
        :param dtypes: The supported data types.
        :param output_dtype: The output data type. If None, the output has the same data type as the inputs.
        :param requires_grad: Whether the cached output arrays of the module require gradients. The module is
            differentiable only if all its arrays are floating-point: otherwise, its output arrays never require
            gradients, and its launches are not recorded on tapes.
        """
        self._output_dtype = output_dtype
        signatures = {dtype: self._signature(dtype) for dtype in dtypes}
        differentiable = is_differentiable(signatures.values())
        super().__init__(requires_grad=requires_grad and differentiable)
        self._signatures = signatures
        self._record_tape: bool = differentiable
        # runtime variables
        self._output_cache = self.cache.group("output")
        self._launch_cache = self.cache.group("launch")
        self.kernels.factory = functools.partial(
            create_elementwise_kernels,
            function=(lambda dtype: function) if isinstance(function, wp.Function) else function,
            signatures=signatures,
        )

    def _signature(self, dtype: type) -> tuple[type, ...]:
        """The data types of the kernels' arrays (inputs, then output) for a data type.

        Subclasses override it for inputs with other data types (e.g. a Boolean condition). It is called by the
        constructor of this class: overrides that use the subclass' attributes must set them before calling it.
        """
        return (dtype,) * self._num_inputs + (self._output_dtype or dtype,)

    def _forward(self, *inputs: wp.array, dtype: type | None = None) -> wp.array:
        """Apply the element-wise function to the input arrays.

        :param inputs: The input arrays, with the same shape (up to 3 dimensions).
        :param dtype: The data type that selects the kernels (see :py:meth:`_signature`). If None, the first input
            array's data type.

        :return: The (cached) output array, with the same shape as the input arrays.

        :raises ValueError: If the input arrays' shapes differ, or if they are not on the module's device.
        :raises TypeError: If the input arrays' data types differ from the signature's, or if the data type or number of
            dimensions is not supported. Subclasses whose signature has inputs of another data type (e.g. a Boolean
            condition) check those inputs themselves, for a specific error message.
        """
        assert len(inputs) == self._num_inputs, f"expected {self._num_inputs} input arrays, got {len(inputs)}"
        if dtype is None:
            dtype = inputs[0].dtype
        shape = inputs[0].shape
        device = self.device
        # the signature of unsupported data types too: mismatched data types are reported before unsupported ones
        signature = self._signatures.get(dtype) or self._signature(dtype)
        # a single loop, and identity checks first: they run on every call
        for input, expected in zip(inputs, signature):
            if input.dtype is not expected:
                raise TypeError(
                    "The input arrays must have the same data type "
                    f"(got {expected.__name__} and {input.dtype.__name__})"
                )
            if input.shape != shape:
                raise ValueError(f"The input arrays must have the same shape (got {shape} and {input.shape})")
            if input.device is not device and input.device != device:
                raise ValueError(f"The input array is on device {input.device}, expected {device}")
        # cache launcher and output
        output_dtype = signature[-1]
        launcher = self._launch_cache.get((shape, dtype), lambda: self._launcher(shape, dtype))
        output = self._output_cache.get(
            (shape, output_dtype),
            lambda: wp.empty(shape, dtype=output_dtype, device=device, requires_grad=self.requires_grad),
        )
        # launch kernel (Boolean outputs are stored into their uint8 view)
        launcher(
            inputs=inputs,
            outputs=(output.view(wp.uint8) if output_dtype is wp.bool else output,),
            record_tape=self._record_tape,
        )
        return output

    def _launcher(self, shape: tuple[int, ...], dtype: type) -> KernelLauncher:
        # the module's configuration adapted to the input shape (on the module's device) selects the kernel
        config = self.config.adapt(shape, self.device)
        return KernelLauncher(
            self.kernels.select(config=config, key=(len(shape), dtype)),
            dim=resolve_dim(config=config, shape=shape, tiled=True),
            device=self.device,
            block_dim=config.block_dim,
            tiled=True,
        )


class UnaryModule(_ElementwiseModule):
    """Base of the element-wise unary modules: ``output = function(input)``.

    Subclasses pass their Warp function to the constructor, and call :py:meth:`_forward` in their forward pass.
    """

    _num_inputs = 1


class BinaryModule(_ElementwiseModule):
    """Base of the element-wise binary modules: ``output = function(a, b)``, for input arrays with the same shape and
    data type.

    Subclasses pass their Warp function to the constructor, and call :py:meth:`_forward` in their forward pass.
    """

    _num_inputs = 2


class TernaryModule(_ElementwiseModule):
    """Base of the element-wise ternary modules: ``output = function(a, b, c)``, for input arrays with the same shape.

    Subclasses pass their Warp function to the constructor, call :py:meth:`_forward` in their forward pass, and
    override :py:meth:`_signature` for inputs with different data types. ``tile_map`` with three tiles cannot call a
    generic (``Any``) function: the function must have concrete argument types (one function per data type).
    """

    _num_inputs = 3
