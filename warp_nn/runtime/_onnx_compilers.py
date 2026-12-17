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

"""Compilation of ONNX graph nodes into operations executed by Warp-NN modules (used by ``OnnxRuntime``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Iterable

import functools
import math
from abc import ABC, abstractmethod
from collections.abc import Hashable
from dataclasses import dataclass, field

import numpy as np
import warp as wp

from warp_nn import nn
from warp_nn.runtime._onnx_kernels import gather_axis, reverse_sequence, to_onnx_sequence
from warp_nn.utils import cache
from warp_nn.utils.ops import copy


if TYPE_CHECKING:
    from warp_nn.runtime.onnx_runtime import _Node


_Operand = str | np.ndarray  # name of a runtime array in the tensor table, or constant value

# operators that are never folded into constants (or evaluated on the host), since their outputs are random (Dropout:
# in training mode, which its compiler rejects)
_NONDETERMINISTIC = frozenset({"Bernoulli", "Dropout", "Multinomial", "RandomNormalLike", "RandomUniformLike"})
_Compiler = Callable[["_Node", "CompilationContext"], "_Operation"]


# Compilation helpers


@dataclass(kw_only=True)
class CompilationContext:
    """Model data shared by node compilers."""

    device: wp.Device
    requires_grad: bool
    opset: int
    constants: dict[str, np.ndarray]
    # constants read as runtime arrays (rather than being loaded into modules), which must be uploaded to the device
    runtime_constants: set[str] = field(default_factory=set)
    # values computed on the host at runtime from the input shapes (see compile_on_host)
    host_values: set[str] = field(default_factory=set)
    # names of the device copies of host values, by host value and whether scalars are uploaded as 1-element arrays
    uploads: dict[tuple[str, bool], str] = field(default_factory=dict)
    # operations to run before the operation being compiled: the uploads of the host values it reads
    pending: list[_Operation] = field(default_factory=list)

    @staticmethod
    def input_name(node: _Node, index: int) -> str:
        """Get the name of a node input, or an empty name if it is absent."""
        return node.inputs[index] if index < len(node.inputs) else ""

    def on_host(self, node: _Node) -> bool:
        """Whether a node is computed on the host: a ``Shape`` node (which only reads the shape of its input), or a
        deterministic node whose inputs are all constants or host values."""
        if node.op_type == "Shape":
            return True
        inputs = [name for name in node.inputs if name]
        return (
            bool(inputs)
            and node.op_type not in _NONDETERMINISTIC
            and all(name in self.constants or name in self.host_values for name in inputs)
        )

    def upload(self, name: str, *, vector: bool = False) -> str:
        """Get the name of the device copy of a host value, scheduling its upload (once) before the operation being
        compiled.

        :param name: The name of the host value.
        :param vector: Whether a scalar value is uploaded as a 1-element array, rather than rejected (for operands
            broadcast with runtime arrays, which have at least one dimension).
        """
        key = (name, vector)
        if key not in self.uploads:
            self.uploads[key] = f"{name}\0{'vector' if vector else 'device'}"
            self.pending.append(
                _UploadOperation(source=name, output=self.uploads[key], vector=vector, device=self.device)
            )
        return self.uploads[key]

    def constant(self, node: _Node, index: int, *, required: bool = True) -> np.ndarray | None:
        """Get the value of a node input that must be constant, or None if it is absent and optional."""
        name = self.input_name(node, index)
        if not name:
            if required:
                raise ValueError(f"OnnxRuntime {node.op_type}: input {index} is required")
            return None
        if name not in self.constants:
            raise NotImplementedError(
                f"OnnxRuntime {node.op_type}: input '{name}' must be a constant (initializer or Constant node)"
            )
        return self.constants[name]

    def tensor(self, node: _Node, index: int, *, required: bool = True) -> str | None:
        """Get the name of a node input read at runtime, or None if it is absent and optional."""
        name = self.input_name(node, index)
        if not name:
            if required:
                raise ValueError(f"OnnxRuntime {node.op_type}: input {index} is required")
            return None
        if name in self.constants:
            self.runtime_constants.add(name)
        elif name in self.host_values:
            return self.upload(name)
        return name

    def operand(self, node: _Node, index: int, *, elementwise: bool = True) -> _Operand:
        """Get a required operand: its constant value if known, or the name of its runtime array otherwise.

        :param elementwise: Whether the operand is broadcast with runtime arrays, so that a scalar host value can be
            read as a 1-element array.
        """
        name = self.input_name(node, index)
        if not name:
            raise ValueError(f"OnnxRuntime {node.op_type}: input {index} is required")
        if name in self.host_values:
            return self.upload(name, vector=elementwise)
        return self.constants.get(name, name)

    def value(self, node: _Node, index: int) -> _Operand:
        """Get a required node input read on the host: its constant value, or the name of a host value (e.g. a shape
        computed at runtime)."""
        name = self.input_name(node, index)
        if name in self.host_values:
            return name
        return self.constant(node, index)


def _attributes(node: _Node, **defaults: Any) -> dict[str, Any]:
    """Get the node attributes (or their defaults), rejecting any attribute that is not listed."""
    if unsupported := set(node.attributes) - set(defaults):
        raise NotImplementedError(f"OnnxRuntime {node.op_type}: unsupported attributes {sorted(unsupported)}")
    return {name: node.attributes.get(name, default) for name, default in defaults.items()}


def _check_outputs(node: _Node, count: int) -> None:
    """Reject the node if any optional output beyond the first ``count`` ones is used."""
    if any(node.outputs[count:]):
        raise NotImplementedError(f"OnnxRuntime {node.op_type}: only the first {count} output(s) are supported")


def _load_state(module: nn.Module, **values: np.ndarray) -> None:
    """Load constant values into a module's parameters/buffers, checking their shapes."""
    state = module.state_dict()
    for name, value in values.items():
        expected = tuple(state[name].shape)
        if np.shape(value) != expected:
            raise ValueError(
                f"OnnxRuntime: '{name}' of module '{type(module).__name__}' requires shape {expected}, "
                f"got {np.shape(value)}"
            )
    module.load_state_dict({name: np.ascontiguousarray(value, dtype=np.float32) for name, value in values.items()})


def _padding(node: _Node, auto_pad: str, pads: tuple[int, ...] | None, spatial_dims: int) -> tuple[int, ...]:
    """Convert ONNX (begin..., end...) pads to the symmetric padding supported by the modules."""
    if auto_pad not in ("NOTSET", "VALID"):
        raise NotImplementedError(f"OnnxRuntime {node.op_type}: auto_pad '{auto_pad}' is not supported")
    if auto_pad == "VALID" or pads is None:
        return (0,) * spatial_dims
    begin, end = tuple(pads[:spatial_dims]), tuple(pads[spatial_dims:])
    if begin != end:
        raise NotImplementedError(f"OnnxRuntime {node.op_type}: only symmetric pads are supported, got {pads}")
    return begin


def _spatial_dims(node: _Node, kernel_shape: tuple[int, ...]) -> int:
    """Get the number of spatial dimensions of a convolution/pooling node, which must be 1 or 2."""
    if len(kernel_shape) not in (1, 2):
        raise NotImplementedError(
            f"OnnxRuntime {node.op_type}: only 1D and 2D kernels are supported, got kernel shape {kernel_shape}"
        )
    return len(kernel_shape)


def _broadcast_view(array: wp.array, shape: tuple[int, ...]) -> wp.array:
    """Create a (non-contiguous) view of an array broadcast to a shape, with zero strides in broadcast dimensions."""
    offset = len(shape) - array.ndim
    strides = tuple(
        0 if i < offset or array.shape[i - offset] != size else array.strides[i - offset]
        for i, size in enumerate(shape)
    )
    return wp.array(ptr=array.ptr, shape=shape, strides=strides, dtype=array.dtype, device=array.device)


# Operations


class _Operation(ABC):
    """Graph node executed by Warp-NN modules."""

    node: _Node

    @property
    @abstractmethod
    def modules(self) -> tuple[nn.Module, ...]:
        """Modules executing the operation."""

    @abstractmethod
    def __call__(self, tensors: dict[str, wp.array]) -> None:
        """Read the inputs from, and write the outputs to, the tensor table."""


class _CachedOperation(_Operation):
    """Graph node that caches data (e.g. intermediate arrays) in its own sub-cache of the global cache."""

    @property
    def cache(self) -> cache.Cache:
        """Sub-cache of the operation in the global cache (see :py:mod:`~warp_nn.utils.cache`), acquired on first access."""
        try:
            return self._cache
        except AttributeError:
            self._cache: cache.Cache = cache.acquire(self)
            return self._cache


@dataclass(eq=False, kw_only=True)
class _ModuleOperation(_Operation):
    """Call a module (or a function wrapping it) with named runtime inputs and register its outputs."""

    node: _Node
    module: nn.Module
    inputs: tuple[str, ...]
    forward: Callable[..., wp.array | tuple[wp.array, ...]] | None = None

    @property
    def modules(self) -> tuple[nn.Module, ...]:
        return (self.module,)

    def __call__(self, tensors: dict[str, wp.array]) -> None:
        forward = self.module if self.forward is None else self.forward
        outputs = forward(*(tensors[name] for name in self.inputs))
        if not isinstance(outputs, tuple):
            outputs = (outputs,)
        for name, output in zip(self.node.outputs, outputs):
            tensors[name] = output


@dataclass(eq=False, kw_only=True)
class _ReshapeOperation(_Operation):
    """Reshape a runtime array into a view (no data is copied, and no kernel is launched)."""

    node: _Node
    input: str
    # maps the input shape (followed by the values of the arguments) to the output shape
    output_shape: Callable[..., tuple[int, ...]]
    arguments: tuple[str, ...] = ()  # host values read at runtime (e.g. a target shape computed from the input shapes)

    @property
    def modules(self) -> tuple[nn.Module, ...]:
        return ()

    def __call__(self, tensors: dict[str, wp.array]) -> None:
        input = tensors[self.input]
        shape = self.output_shape(tuple(input.shape), *(tensors[name] for name in self.arguments))
        tensors[self.node.outputs[0]] = input.reshape(shape)


@dataclass(eq=False, kw_only=True)
class _ShapeOperation(_Operation):
    """Read the shape of a runtime array (dimensions ``start`` to ``end``) into a host value."""

    node: _Node
    input: str
    start: int
    end: int | None

    @property
    def modules(self) -> tuple[nn.Module, ...]:
        return ()

    def __call__(self, tensors: dict[str, wp.array]) -> None:
        tensors[self.node.outputs[0]] = np.array(tensors[self.input].shape[self.start : self.end], dtype=np.int64)


@dataclass(eq=False, kw_only=True)
class _HostOperation(_Operation):
    """Evaluate a node on the host with the ONNX reference implementation, from constants and host values.

    Host values only change with the input shapes, so the outputs are memoized per input values.
    """

    node: _Node
    evaluator: Any  # onnx.reference.ReferenceEvaluator of the node
    constants: dict[str, np.ndarray]  # constant inputs
    memo: dict[tuple, list[np.ndarray]] = field(default_factory=dict)

    @property
    def modules(self) -> tuple[nn.Module, ...]:
        return ()

    def __call__(self, tensors: dict[str, wp.array]) -> None:
        values = {name: tensors[name] for name in self.node.inputs if name and name not in self.constants}
        key = tuple((value.dtype.str, value.shape, value.tobytes()) for value in values.values())
        outputs = self.memo.get(key)
        if outputs is None:
            outputs = self.memo[key] = [
                np.asarray(output) for output in self.evaluator.run(None, self.constants | values)
            ]
        for name, output in zip((name for name in self.node.outputs if name), outputs):
            tensors[name] = output


@dataclass(eq=False, kw_only=True)
class _UploadOperation(_CachedOperation):
    """Copy a host value to the device, into a cached array per value (so that the upload only happens when the
    input shapes change, e.g. not during CUDA graph capture after the runtime is prepared)."""

    source: str
    output: str
    vector: bool  # whether a scalar is uploaded as a 1-element array, rather than rejected
    device: wp.Device

    @property
    def modules(self) -> tuple[nn.Module, ...]:
        return ()

    def __call__(self, tensors: dict[str, wp.array]) -> None:
        value = tensors[self.source]
        if value.ndim == 0:
            if not self.vector:
                raise NotImplementedError(
                    f"OnnxRuntime: scalar value '{self.source}' computed from shapes cannot be used as a runtime array"
                )
            value = value.reshape(1)
        tensors[self.output] = self.cache.get(
            (value.dtype.str, value.shape, value.tobytes()),
            lambda: wp.array(np.ascontiguousarray(value), dtype=wp.dtype_from_numpy(value.dtype), device=self.device),
        )


@dataclass(eq=False, kw_only=True)
class _SliceOperation(_CachedOperation):
    """Slice a runtime array into a view.

    A non-contiguous view (sliced along a non-leading axis, or with a step) is copied into a cached array by a kernel
    recorded on the active tape (if any), since the operations reading it may require contiguous arrays.
    """

    node: _Node
    input: str
    starts: tuple[int, ...]
    ends: tuple[int, ...]
    axes: tuple[int, ...]
    steps: tuple[int, ...]
    requires_grad: bool

    @property
    def modules(self) -> tuple[nn.Module, ...]:
        return ()

    def __call__(self, tensors: dict[str, wp.array]) -> None:
        input = tensors[self.input]
        shape = tuple(input.shape)
        if any(not -len(shape) <= axis < len(shape) for axis in self.axes):
            raise ValueError(f"OnnxRuntime Slice: axes {self.axes} are out of range for input shape {shape}")
        if len({axis % len(shape) for axis in self.axes}) != len(self.axes):
            raise ValueError(f"OnnxRuntime Slice: axes {self.axes} contain duplicates for input shape {shape}")
        key = [slice(None)] * len(shape)
        for start, end, axis, step in zip(self.starts, self.ends, self.axes, self.steps):
            # clamp the (possibly negative or out-of-range) bounds to the axis, as for a positive ONNX step
            size = shape[axis]
            start = min(max(start + size if start < 0 else start, 0), size)
            end = min(max(end + size if end < 0 else end, 0), size)
            if end <= start:
                raise NotImplementedError(
                    f"OnnxRuntime Slice: empty outputs are not supported, got bounds [{start}, {end}) for axis {axis} "
                    f"of input shape {shape}"
                )
            key[axis] = slice(start, end, step)
        output = input[tuple(key)]
        if not output.is_contiguous:
            buffer = self.cache.get(
                (tuple(output.shape), output.dtype),
                lambda: wp.empty(
                    output.shape, dtype=output.dtype, device=output.device, requires_grad=self.requires_grad
                ),
            )
            output = copy(output, buffer)
        tensors[self.node.outputs[0]] = output


@dataclass(eq=False, kw_only=True)
class _ExpandOperation(_CachedOperation):
    """Broadcast a runtime array to a shape (NumPy-style) into a cached array.

    The input is returned as it is if broadcasting leaves its shape unchanged.
    """

    node: _Node
    input: str
    shape: tuple[int, ...] | str  # target shape, or name of the host value holding it
    requires_grad: bool

    @property
    def modules(self) -> tuple[nn.Module, ...]:
        return ()

    def __call__(self, tensors: dict[str, wp.array]) -> None:
        input = tensors[self.input]
        target = self.shape if isinstance(self.shape, tuple) else tuple(int(i) for i in tensors[self.shape])
        try:
            shape = tuple(np.broadcast_shapes(tuple(input.shape), target))
        except ValueError as exc:
            raise ValueError(
                f"OnnxRuntime Expand: input shape {tuple(input.shape)} is not broadcastable to {target}"
            ) from exc
        if shape == tuple(input.shape):
            tensors[self.node.outputs[0]] = input
            return
        # the copy from the broadcast view would not accumulate the gradients over the broadcast dimensions
        if self.requires_grad:
            raise NotImplementedError("OnnxRuntime Expand: broadcasting is not supported with gradients")
        output = self.cache.get((shape, input.dtype), lambda: wp.empty(shape, dtype=input.dtype, device=input.device))
        wp.copy(output, _broadcast_view(input, shape))
        tensors[self.node.outputs[0]] = output


@dataclass(eq=False, kw_only=True)
class _GatherOperation(_CachedOperation):
    """Gather the entries of a runtime array along an axis at constant, host or runtime indices.

    Host indices (computed from the input shapes, e.g. ``x[:, x.shape[1] - 1]``) are read on the host, as constant
    indices. A scalar constant or host index selects a view (copied into a cached array only if it is not contiguous).
    Other indices are gathered by a kernel into a cached array (constant and host indices are uploaded once per
    value); negative indices count from the end of the axis (runtime indices are not range-checked).
    """

    node: _Node
    input: str
    indices: _Operand  # constant indices, or name of the host value or runtime array holding them
    axis: int
    requires_grad: bool
    host: bool = False  # whether the indices are a host value

    @property
    def modules(self) -> tuple[nn.Module, ...]:
        return ()

    @functools.cached_property
    def _view_cache(self) -> cache.CacheGroup:
        # contiguous copies of the non-contiguous views selected by a scalar index, by shape
        return self.cache.group("view")

    @functools.cached_property
    def _input_cache(self) -> cache.CacheGroup:
        # contiguous copies of the non-contiguous inputs, by shape
        return self.cache.group("input")

    @functools.cached_property
    def _indices_cache(self) -> cache.CacheGroup:
        # uploaded constant (single entry) or host (per value) indices
        return self.cache.group("indices")

    def _buffer(
        self, group: cache.CacheGroup, shape: tuple[int, ...], like: wp.array, key: Hashable | None = None
    ) -> wp.array:
        # array of the given shape, cached in the group by its shape (or by the given key)
        return group.get(
            shape if key is None else key,
            lambda: wp.empty(shape, dtype=like.dtype, device=like.device, requires_grad=self.requires_grad),
        )

    def __call__(self, tensors: dict[str, wp.array]) -> None:
        input = tensors[self.input]
        shape = tuple(input.shape)
        if not -len(shape) <= self.axis < len(shape):
            raise ValueError(f"OnnxRuntime Gather: axis {self.axis} is out of range for input shape {shape}")
        axis = self.axis % len(shape)
        values = tensors[self.indices] if self.host else self.indices
        constant = isinstance(values, np.ndarray)
        if self.host and not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"OnnxRuntime Gather: indices must be integers, got {values.dtype}")
        if constant and np.any((values < -shape[axis]) | (values >= shape[axis])):
            raise ValueError(
                f"OnnxRuntime Gather: indices {values.tolist()} are out of range for axis {axis} of shape {shape}"
            )
        if constant and values.ndim == 0:
            output_shape = shape[:axis] + shape[axis + 1 :]
            if not output_shape:
                raise NotImplementedError(f"OnnxRuntime Gather: scalar (0D) outputs are not supported, got {shape}")
            index = int(values) % shape[axis]
            key = [slice(None)] * len(shape)
            key[axis] = slice(index, index + 1)
            output = input[tuple(key)]
            if not output.is_contiguous:
                output = copy(output, self._buffer(self._view_cache, tuple(output.shape), input))
            tensors[self.node.outputs[0]] = output.reshape(output_shape)
            return
        if constant:
            # host indices are uploaded once per value (so that a prepared runtime remains capturable)
            key = (values.dtype.str, values.shape, values.tobytes()) if self.host else "constant"
            indices = self._indices_cache.get(
                key, lambda: wp.array(np.ravel(values).astype(np.int64), device=input.device)
            )
            index_shape = tuple(values.shape)
        else:
            runtime_indices = tensors[self.indices]
            index_shape = tuple(runtime_indices.shape)
            indices = runtime_indices.reshape((math.prod(index_shape),))
        if not input.is_contiguous:
            input = copy(input, self._buffer(self._input_cache, shape, input))
        outer, inner = math.prod(shape[:axis]), math.prod(shape[axis + 1 :])
        count = math.prod(index_shape)
        # the gathered outputs are in the default group, by input and index shapes
        output = self._buffer(self.cache, (outer, count, inner), input, key=(shape, index_shape))
        wp.launch(
            gather_axis,
            dim=(outer, count, inner),
            inputs=[input.reshape((outer, shape[axis], inner)), indices],
            outputs=[output],
            device=input.device,
        )
        output_shape = shape[:axis] + index_shape + shape[axis + 1 :]
        if not output_shape:
            raise NotImplementedError(f"OnnxRuntime Gather: scalar (0D) outputs are not supported, got {shape}")
        tensors[self.node.outputs[0]] = output.reshape(output_shape)


@dataclass(eq=False, kw_only=True)
class _ElementwiseOperation(_CachedOperation):
    """Call element-wise modules with multidirectional (NumPy-style) broadcasting of their operands.

    Element-wise modules require 1D to 3D operands with the same shape and data type. Therefore, operands are
    broadcast into cached arrays (once per shape for constants, which are also converted to the data type of the
    runtime operands, and at every call for runtime arrays), and arrays with more than 3 dimensions are processed
    as flat views.

    Unary and binary operators are executed by a single module. Variadic operators (e.g. ``Max``) with N operands
    are executed by a chain of N - 1 binary modules, which fold the operands from left to right. Each module owns
    its (cached) output array, so no module reads the array it writes.
    """

    node: _Node
    chain: tuple[nn.Module, ...]
    operands: tuple[_Operand, ...]
    # operands with a fixed data type (e.g. the Boolean condition of Where), by index; the others share one
    fixed_dtypes: dict[int, type] = field(default_factory=dict)

    @property
    def modules(self) -> tuple[nn.Module, ...]:
        return self.chain

    def __call__(self, tensors: dict[str, wp.array]) -> None:
        # fast path for unary operators (e.g. activations) with up to 3D inputs, which need neither broadcasting,
        # nor dtype checks, nor flattening
        if len(self.operands) == 1:
            input = tensors[self.operands[0]]
            if input.ndim <= 3:
                tensors[self.node.outputs[0]] = self.chain[0](input)
                return
        values = tuple(tensors[operand] if isinstance(operand, str) else operand for operand in self.operands)
        for index, fixed in self.fixed_dtypes.items():
            if isinstance(values[index], wp.array) and values[index].dtype != fixed:
                raise NotImplementedError(
                    f"OnnxRuntime {self.node.op_type}: operand {index} must be {fixed.__name__}, "
                    f"got {values[index].dtype.__name__}"
                )
        shared = [value for index, value in enumerate(values) if index not in self.fixed_dtypes]
        dtypes = {value.dtype for value in shared if isinstance(value, wp.array)}
        if not dtypes:
            # only the fixed operands are runtime arrays: the others take the data type of their constants
            dtypes = {wp.dtype_from_numpy(np.result_type(*shared))}
        if len(dtypes) > 1:
            names = ", ".join(sorted(dtype.__name__ for dtype in dtypes))
            raise NotImplementedError(
                f"OnnxRuntime {self.node.op_type}: runtime operands with different dtypes ({names}) are not supported"
            )
        (dtype,) = dtypes
        shapes = tuple(tuple(value.shape) for value in values)
        try:
            shape = tuple(np.broadcast_shapes(*shapes))
        except ValueError as exc:
            raise ValueError(f"OnnxRuntime {self.node.op_type}: operand shapes {shapes} are not broadcastable") from exc
        arrays = tuple(
            self._broadcast(index, value, shape, self.fixed_dtypes.get(index, dtype))
            for index, value in enumerate(values)
        )
        if len(shape) > 3:
            arrays = tuple(array.reshape((math.prod(shape),)) for array in arrays)
        if len(arrays) == 1 or len(self.chain) == 1:
            output = self.chain[0](*arrays)
        else:
            output = arrays[0]
            for module, array in zip(self.chain, arrays[1:]):
                output = module(output, array)
        tensors[self.node.outputs[0]] = output.reshape(shape) if len(shape) > 3 else output

    def _broadcast(self, index: int, value: wp.array | np.ndarray, shape: tuple[int, ...], dtype: type) -> wp.array:
        if isinstance(value, wp.array) and tuple(value.shape) == shape:
            return value
        key = (index, shape, dtype)
        if isinstance(value, np.ndarray):
            return self.cache.get(
                key,
                lambda: wp.array(
                    np.broadcast_to(value, shape).astype(wp.dtype_to_numpy(dtype)),
                    dtype=dtype,
                    device=self.chain[0].device,
                ),
            )
        # the copy from the broadcast view would not accumulate the gradients over the broadcast dimensions
        if self.chain[0].requires_grad:
            raise NotImplementedError(
                f"OnnxRuntime {self.node.op_type}: broadcasting runtime operands is not supported with gradients"
            )
        output = self.cache.get(key, lambda: wp.empty(shape, dtype=dtype, device=self.chain[0].device))
        wp.copy(output, _broadcast_view(value, shape))
        return output


@dataclass(eq=False, kw_only=True)
class _RecurrentOperation(_CachedOperation):
    """Execute an ONNX ``RNN``, ``GRU`` or ``LSTM`` node with a single-layer, sequence-first recurrent module.

    The module reads the input sequence ``X`` in its ONNX layout ``(seq_length, batch_size, input_size)``, and its
    output sequence ``(seq_length, batch_size, num_directions * hidden_size)`` is returned as a view with the ONNX
    layout of ``Y`` ``(seq_length, num_directions, batch_size, hidden_size)``, without conversion, when:

    - the direction is ``forward`` (the memory layouts match),
    - the direction is ``reverse`` and there is a single time step (reversing it is a no-op), or
    - the direction is ``bidirectional`` and there is a single batch element (the memory layouts match).

    Otherwise, the sequences are converted by differentiable kernels: the ``reverse`` direction is executed by the
    forward module on the time-reversed input sequence, and its output sequence is reversed back (if ``Y`` is
    requested), and the ``bidirectional`` output sequence (if ``Y`` is requested) is interleaved. The final states (``Y_h`` and, for LSTM, ``Y_c``) are the ones
    returned by the module.
    """

    node: _Node
    module: nn.Module
    flip: bool  # whether the sequence is processed in reverse order by a unidirectional module
    input: str
    initial_states: tuple[str | None, ...]  # initial_h (and initial_c, for LSTM)

    @property
    def modules(self) -> tuple[nn.Module, ...]:
        return (self.module,)

    def _allocate_arrays(
        self, seq_length: int, batch_size: int, state_shape: tuple[int, int, int]
    ) -> tuple[wp.array | None, wp.array | None, tuple[wp.array, ...]]:
        """Allocate the reversed input (only if reversed), converted output sequence (only if the ONNX output ``Y``
        is requested and converted) and default (zero) initial states arrays.

        The reversed input and output sequence arrays are allocated (rather than ``None``) only for the conversions to
        perform (see the class docstring).
        """
        module = self.module
        num_directions, _, hidden_size = state_shape
        reverse = self.flip and seq_length > 1
        convert = bool(self.node.outputs[0]) and (reverse or (num_directions == 2 and batch_size > 1))
        arguments = {"dtype": wp.float32, "device": module.device}
        grad = {"requires_grad": module.requires_grad}
        input = None
        if reverse:
            input = wp.empty((seq_length, batch_size, module.input_size), **arguments, **grad)
        sequence = None
        if convert:
            sequence = wp.empty((seq_length, num_directions, batch_size, hidden_size), **arguments, **grad)
        zeros = tuple(wp.zeros(state_shape, **arguments) for _ in self.initial_states)
        return input, sequence, zeros

    def __call__(self, tensors: dict[str, wp.array]) -> None:
        module = self.module
        input = tensors[self.input]
        input_size, hidden_size = module.input_size, module.hidden_size
        if input.ndim != 3 or input.shape[2] != input_size:
            raise ValueError(
                f"OnnxRuntime {self.node.op_type}: expected an input with shape "
                f"(seq_length, batch_size, {input_size}), got {tuple(input.shape)}"
            )
        seq_length, batch_size = input.shape[:2]
        num_directions = 2 if module.bidirectional else 1
        state_shape = (num_directions, batch_size, hidden_size)
        initial_states = tuple(None if name is None else tensors[name] for name in self.initial_states)
        for name, initial_state in zip(self.initial_states, initial_states):
            if initial_state is not None and tuple(initial_state.shape) != state_shape:
                raise ValueError(
                    f"OnnxRuntime {self.node.op_type}: initial state '{name}' must have shape {state_shape}, "
                    f"got {tuple(initial_state.shape)}"
                )
        # cache the reversed input and converted output sequence (only if needed) and default (zero) initial states
        reversed_input, sequence, zeros = self.cache.get(
            (seq_length, batch_size), lambda: self._allocate_arrays(seq_length, batch_size, state_shape)
        )
        reverse = reversed_input is not None
        if reverse:
            wp.launch(
                reverse_sequence,
                dim=tuple(input.shape),
                inputs=[input],
                outputs=[reversed_input],
                device=module.device,
            )
            input = reversed_input
        hidden = None
        if any(state is not None for state in initial_states):
            hidden = tuple(zero if state is None else state for state, zero in zip(initial_states, zeros))
            hidden = hidden if len(hidden) > 1 else hidden[0]
        output, final_states = module(input, hidden)
        if not isinstance(final_states, tuple):
            final_states = (final_states,)
        if sequence is not None:
            wp.launch(
                to_onnx_sequence,
                dim=tuple(sequence.shape),
                inputs=[output, int(reverse)],
                outputs=[sequence],
                device=module.device,
            )
        elif self.node.outputs[0]:
            # the module's output sequence has the memory layout of the ONNX one
            sequence = output.reshape((seq_length, num_directions, batch_size, hidden_size))
        for name, array in zip(self.node.outputs, (sequence, *final_states)):
            if name:
                tensors[name] = array


# Compiler factories


def _elementwise_operation(
    node: _Node, context: CompilationContext, chain: tuple[nn.Module, ...], arity: int
) -> _ElementwiseOperation:
    """Create an element-wise operation executed by a chain of modules, whose operands are the first ``arity``
    node inputs."""
    _check_outputs(node, 1)
    operands = tuple(context.operand(node, index) for index in range(arity))
    return _ElementwiseOperation(node=node, chain=chain, operands=operands)


def _elementwise(
    module_type: type[nn.Module],
    *,
    arity: int = 1,
    differentiable: bool = True,
    attributes: dict[str, tuple[str, Any]] | None = None,
    **arguments: Any,
) -> _Compiler:
    """Create a compiler for an element-wise operator executed by a module of the given type.

    :param module_type: The module type.
    :param arity: The number of operands.
    :param differentiable: Whether the module type accepts the ``requires_grad`` constructor argument.
    :param attributes: Constructor arguments taken from the node attributes, mapped to the ONNX attribute names
        and default values: ``{argument: (attribute, default)}``.
    :param arguments: Fixed constructor arguments.
    """
    attributes = attributes or {}

    def compile(node: _Node, context: CompilationContext) -> _Operation:
        values = _attributes(node, **dict(attributes.values()))
        kwargs = {argument: values[name] for argument, (name, _) in attributes.items()} | arguments
        if differentiable:
            kwargs["requires_grad"] = context.requires_grad
        return _elementwise_operation(node, context, (module_type(**kwargs),), arity)

    return compile


def _variadic(module_type: type[nn.Module]) -> _Compiler:
    """Create a compiler for a variadic element-wise operator (e.g. ``Max``) executed by binary modules.

    :param module_type: The binary module type, which is applied to fold the operands from left to right.
    """

    def compile(node: _Node, context: CompilationContext) -> _Operation:
        _attributes(node)
        if len(node.inputs) == 1:
            return _compile_identity(node, context)
        chain = tuple(module_type(requires_grad=context.requires_grad) for _ in node.inputs[1:])
        return _elementwise_operation(node, context, chain, len(node.inputs))

    return compile


# Operator compilers (sorted by ONNX operator name)


def _compile_pool(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``AveragePool``/``MaxPool`` node with a 1D or 2D kernel into a pooling module."""
    common = {
        "auto_pad": "NOTSET",
        "ceil_mode": 0,
        "dilations": None,
        "kernel_shape": None,
        "pads": None,
        "strides": None,
    }
    if node.op_type == "MaxPool":
        _check_outputs(node, 1)
        attributes = _attributes(node, **common, storage_order=0)  # the storage order only affects the indices
    else:
        attributes = _attributes(node, **common, count_include_pad=0)
    spatial_dims = _spatial_dims(node, tuple(attributes["kernel_shape"]))
    arguments = {
        "kernel_size": tuple(attributes["kernel_shape"]),
        "stride": tuple(attributes["strides"] or (1,) * spatial_dims),
        "padding": _padding(node, attributes["auto_pad"], attributes["pads"], spatial_dims),
        "ceil_mode": bool(attributes["ceil_mode"]),
        "requires_grad": context.requires_grad,
    }
    dilation = tuple(attributes["dilations"] or (1,) * spatial_dims)
    if node.op_type == "MaxPool":
        module = (nn.MaxPool1D if spatial_dims == 1 else nn.MaxPool2D)(**arguments, dilation=dilation)
    else:
        if any(d != 1 for d in dilation):
            raise NotImplementedError(f"OnnxRuntime AveragePool: dilations are not supported, got {dilation}")
        count_include_pad = bool(attributes["count_include_pad"])
        module = (nn.AvgPool1D if spatial_dims == 1 else nn.AvgPool2D)(**arguments, count_include_pad=count_include_pad)
    return _ModuleOperation(node=node, module=module, inputs=(context.tensor(node, 0),))


def _compile_batch_norm(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``BatchNormalization`` node (inference mode) into a :class:`BatchNorm` module."""
    _check_outputs(node, 1)
    attributes = _attributes(node, epsilon=1e-5, momentum=0.9, spatial=1, training_mode=0)
    if attributes["training_mode"] or not attributes["spatial"]:
        raise NotImplementedError("OnnxRuntime BatchNormalization: only spatial inference mode is supported")
    scale, bias, mean, var = (context.constant(node, index) for index in range(1, 5))
    module = nn.BatchNorm(
        scale.shape[0], eps=attributes["epsilon"], initialize_parameters=False, requires_grad=context.requires_grad
    )
    _load_state(module, weight=scale, bias=bias, running_mean=mean, running_var=var)
    return _ModuleOperation(node=node, module=module.eval(), inputs=(context.tensor(node, 0),))


# ONNX TensorProto data types supported by Cast
_ONNX_DTYPES = {
    1: wp.float32,
    2: wp.uint8,
    3: wp.int8,
    4: wp.uint16,
    5: wp.int16,
    6: wp.int32,
    7: wp.int64,
    9: wp.bool,
    10: wp.float16,
    11: wp.float64,
    12: wp.uint32,
    13: wp.uint64,
}


def _compile_cast(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``Cast`` node into a :class:`Cast` module."""
    attributes = _attributes(node, to=None, saturate=1)
    if attributes["to"] not in _ONNX_DTYPES:
        raise NotImplementedError(f"OnnxRuntime Cast: unsupported target data type {attributes['to']}")
    return _elementwise_operation(node, context, (nn.Cast(_ONNX_DTYPES[attributes["to"]]),), 1)


def _compile_clip(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``Clip`` node, whose bounds are attributes (opset < 11) or constant inputs."""
    if context.opset < 11:
        bounds = tuple(_attributes(node, min=None, max=None).values())
    else:
        _attributes(node)
        bounds = tuple(context.constant(node, index, required=False) for index in (1, 2))
    min_val, max_val = (None if bound is None else float(np.asarray(bound).item()) for bound in bounds)
    return _elementwise_operation(node, context, (nn.Clip(min_val, max_val, requires_grad=context.requires_grad),), 1)


def _compile_concat(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``Concat`` node into a :class:`Concatenate` module.

    The ``axis`` attribute is required, except before opset 4, where it defaults to 1. Since the runtime arrays are
    contiguous, the inputs (of any number of dimensions) are concatenated along their last dimension as 2D views
    with shape ``(prod(shape[:axis]), prod(shape[axis:]))``, or as 1D views if there is a single row
    (e.g. if ``axis`` is 0).
    """
    axis = int(_attributes(node, axis=1 if context.opset < 4 else None)["axis"])
    module = nn.Concatenate(dim=-1, requires_grad=context.requires_grad)

    def forward(*inputs: wp.array) -> wp.array:
        shapes = tuple(tuple(input.shape) for input in inputs)
        ndim = len(shapes[0])
        if not -ndim <= axis < ndim:
            raise ValueError(f"OnnxRuntime Concat: axis {axis} is out of range for input shapes {shapes}")
        dim = axis % ndim
        if any(
            len(shape) != ndim or shape[:dim] + shape[dim + 1 :] != shapes[0][:dim] + shapes[0][dim + 1 :]
            for shape in shapes
        ):
            raise ValueError(f"OnnxRuntime Concat: input shapes {shapes} differ outside axis {dim}")
        dtypes = {input.dtype for input in inputs}
        if len(dtypes) > 1:
            names = ", ".join(sorted(dtype.__name__ for dtype in dtypes))
            raise NotImplementedError(f"OnnxRuntime Concat: inputs with different dtypes ({names}) are not supported")
        rows = math.prod(shapes[0][:dim])
        views = tuple(
            input.reshape((math.prod(shape),) if rows == 1 else (rows, math.prod(shape[dim:])))
            for input, shape in zip(inputs, shapes)
        )
        return module(*views).reshape(shapes[0][:dim] + (sum(shape[dim] for shape in shapes),) + shapes[0][dim + 1 :])

    inputs = tuple(context.tensor(node, index) for index in range(len(node.inputs)))
    return _ModuleOperation(node=node, module=module, inputs=inputs, forward=forward)


def _compile_conv(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``Conv`` node with a 1D or 2D kernel into a :class:`Conv1D`/:class:`Conv2D` module."""
    attributes = _attributes(
        node, auto_pad="NOTSET", dilations=None, group=1, kernel_shape=None, pads=None, strides=None
    )
    weight = context.constant(node, 1)
    bias = context.constant(node, 2, required=False)
    spatial_dims = _spatial_dims(node, weight.shape[2:])
    if attributes["kernel_shape"] is not None and tuple(attributes["kernel_shape"]) != weight.shape[2:]:
        raise ValueError(
            f"OnnxRuntime Conv: kernel_shape {attributes['kernel_shape']} does not match weight shape {weight.shape}"
        )
    groups = attributes["group"]
    in_channels = weight.shape[1] * groups
    module_type = nn.Conv1D if spatial_dims == 1 else nn.Conv2D
    module = module_type(
        in_channels,
        weight.shape[0],
        tuple(weight.shape[2:]),
        stride=tuple(attributes["strides"] or (1,) * spatial_dims),
        padding=_padding(node, attributes["auto_pad"], attributes["pads"], spatial_dims),
        dilation=tuple(attributes["dilations"] or (1,) * spatial_dims),
        groups=groups,
        bias=bias is not None,
        initialize_parameters=False,
        requires_grad=context.requires_grad,
    )
    if bias is None:
        _load_state(module, weight=weight)
    else:
        _load_state(module, weight=weight, bias=np.reshape(bias, (-1, 1)))

    def forward(input: wp.array) -> wp.array:
        if input.ndim != spatial_dims + 2 or input.shape[1] != in_channels:
            raise ValueError(
                f"OnnxRuntime Conv: expected an input with shape (batch_size, {in_channels}, *spatial) "
                f"with {spatial_dims} spatial dimension(s), got {tuple(input.shape)}"
            )
        return module(input)

    return _ModuleOperation(node=node, module=module, inputs=(context.tensor(node, 0),), forward=forward)


def _compile_dropout(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``Dropout`` node (inference mode) into a :class:`Dropout` module in evaluation mode."""
    _check_outputs(node, 1)
    if context.opset < 12:
        ratio = _attributes(node, ratio=0.5, is_test=1)["ratio"]
    else:
        _attributes(node, seed=0)
        ratio = context.constant(node, 1, required=False)
        training_mode = context.constant(node, 2, required=False)
        if training_mode is not None and training_mode.item():
            raise NotImplementedError("OnnxRuntime Dropout: training mode is not supported")
    p = 0.5 if ratio is None else float(np.asarray(ratio).item())
    return _ModuleOperation(
        node=node, module=nn.Dropout(p, requires_grad=context.requires_grad).eval(), inputs=(context.tensor(node, 0),)
    )


def _compile_expand(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``Expand`` node, whose target shape is a constant or a host value, into a broadcast copy."""
    _attributes(node)
    shape = context.value(node, 1)
    if isinstance(shape, np.ndarray):
        shape = tuple(int(i) for i in np.ravel(shape))
    return _ExpandOperation(node=node, input=context.tensor(node, 0), shape=shape, requires_grad=context.requires_grad)


def _compile_flatten(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``Flatten`` node, which flattens the input into 2D, into a :class:`Flatten` module."""
    axis = _attributes(node, axis=1)["axis"]
    module = nn.Flatten(start_dim=axis)

    def forward(input: wp.array) -> wp.array:
        shape = tuple(input.shape)
        start = axis + len(shape) if axis < 0 else axis
        output_shape = (math.prod(shape[:start]), math.prod(shape[start:]))
        # the module flattens the dimensions from axis onward, and the leading ones are flattened by the reshape
        output = input if start == len(shape) else module(input)
        return output.reshape(output_shape)

    return _ModuleOperation(node=node, module=module, inputs=(context.tensor(node, 0),), forward=forward)


def _compile_linear(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``Gemm`` (Y = alpha * A @ B + beta * C) or ``MatMul`` node with a constant ``B``.

    ``MatMul`` inputs with more (or less) than 2 dimensions are flattened into a batch of rows.
    """
    if node.op_type == "Gemm":
        attributes = _attributes(node, alpha=1.0, beta=1.0, transA=0, transB=0)
        if attributes["transA"]:
            raise NotImplementedError("OnnxRuntime Gemm: transA is not supported")
        bias = context.constant(node, 2, required=False)
    else:
        attributes = {"alpha": 1.0, "beta": 1.0, "transB": 0}
        _attributes(node)
        bias = None
    weight = context.constant(node, 1)
    if weight.ndim != 2:
        raise NotImplementedError(f"OnnxRuntime {node.op_type}: B must be 2D, got shape {weight.shape}")
    weight = attributes["alpha"] * (weight if attributes["transB"] else weight.T)
    out_features, in_features = weight.shape

    module = nn.Linear(
        in_features,
        out_features,
        bias=bias is not None,
        initialize_parameters=False,
        requires_grad=context.requires_grad,
    )
    if bias is None:
        _load_state(module, weight=weight)
    else:
        try:
            bias = np.broadcast_to(bias, (1, out_features)).reshape(out_features, 1)
        except ValueError as exc:
            raise NotImplementedError(
                f"OnnxRuntime Gemm: C must be broadcastable to (1, {out_features}), got shape {np.shape(bias)}"
            ) from exc
        _load_state(module, weight=weight, bias=attributes["beta"] * bias)

    def forward(input: wp.array) -> wp.array:
        shape = tuple(input.shape)
        if shape[-1] != in_features:
            raise ValueError(f"OnnxRuntime {node.op_type}: expected {in_features} input features, got shape {shape}")
        if len(shape) == 2:
            return module(input)
        rows = math.prod(shape[:-1])
        return module(input.reshape((rows, in_features))).reshape(shape[:-1] + (out_features,))

    return _ModuleOperation(node=node, module=module, inputs=(context.tensor(node, 0),), forward=forward)


def _compile_gather(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``Gather`` node, whose indices are a constant, a host value (read on the host, e.g. an index
    computed from the input shapes) or a runtime array.

    A scalar constant or host index selects a view; other indices are gathered by a kernel.
    """
    axis = _attributes(node, axis=0)["axis"]
    _check_outputs(node, 1)
    host = context.input_name(node, 1) in context.host_values
    indices = context.input_name(node, 1) if host else context.operand(node, 1, elementwise=False)
    if isinstance(indices, np.ndarray) and not np.issubdtype(indices.dtype, np.integer):
        raise ValueError(f"OnnxRuntime Gather: indices must be integers, got {indices.dtype}")
    return _GatherOperation(
        node=node,
        input=context.tensor(node, 0),
        indices=indices,
        axis=int(axis),
        requires_grad=context.requires_grad,
        host=host,
    )


def _compile_global_pool(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``GlobalAveragePool``/``GlobalMaxPool`` node into a global pooling module."""
    _attributes(node)
    module_type = nn.GlobalAvgPool if node.op_type == "GlobalAveragePool" else nn.GlobalMaxPool
    return _ModuleOperation(
        node=node, module=module_type(requires_grad=context.requires_grad), inputs=(context.tensor(node, 0),)
    )


def _compile_group_norm(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``GroupNormalization`` node into a :class:`GroupNorm` module.

    The ONNX checker rejects the deprecated opset 18 version (with per-group scale and bias), so the scale and bias
    are per-channel.
    """
    attributes = _attributes(node, epsilon=1e-5, num_groups=None, stash_type=1)
    scale, bias = context.constant(node, 1), context.constant(node, 2)
    module = nn.GroupNorm(
        attributes["num_groups"],
        scale.shape[0],
        eps=attributes["epsilon"],
        initialize_parameters=False,
        requires_grad=context.requires_grad,
    )
    _load_state(module, weight=scale, bias=bias)
    return _ModuleOperation(node=node, module=module, inputs=(context.tensor(node, 0),))


# ONNX gate order and default activations, and the gate indices in PyTorch (and Warp-NN) order
_RECURRENT_LAYERS: dict[str, tuple[type[nn.Module], tuple[str, ...], tuple[int, ...]]] = {
    "RNN": (nn.RNN, ("tanh",), (0,)),  # (h)
    "GRU": (nn.GRU, ("sigmoid", "tanh"), (1, 0, 2)),  # (z, r, h) -> (r, z, n)
    "LSTM": (nn.LSTM, ("sigmoid", "tanh", "tanh"), (0, 2, 3, 1)),  # (i, o, f, c) -> (i, f, g, o)
}
_DIRECTIONS = {"forward": (False,), "reverse": (True,), "bidirectional": (False, True)}


def _compile_recurrent(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``RNN``/``GRU``/``LSTM`` node into a single-layer :class:`RNN`/:class:`GRU`/:class:`LSTM` module.

    Only the default activations are supported, and the GRU requires ``linear_before_reset = 1`` (as exported by
    PyTorch). The sequence lengths and the LSTM peepholes are not supported.
    """
    module_type, activations, gate_order = _RECURRENT_LAYERS[node.op_type]
    extra = {"GRU": {"linear_before_reset": 0}, "LSTM": {"input_forget": 0}}.get(node.op_type, {})
    attributes = _attributes(
        node,
        activation_alpha=None,
        activation_beta=None,
        activations=None,
        clip=None,
        direction="forward",
        hidden_size=None,
        layout=0,
        **extra,
    )
    if attributes["direction"] not in _DIRECTIONS:
        raise ValueError(f"OnnxRuntime {node.op_type}: invalid direction '{attributes['direction']}'")
    reverse = _DIRECTIONS[attributes["direction"]]
    unsupported = {
        "activation_alpha/activation_beta": attributes["activation_alpha"] or attributes["activation_beta"],
        "clip": attributes["clip"] is not None,
        "layout = 1": attributes["layout"],
        "non-default activations": attributes["activations"] is not None
        and tuple(a.lower() for a in attributes["activations"]) != activations * len(reverse),
        "linear_before_reset = 0": node.op_type == "GRU" and not attributes["linear_before_reset"],
        "input_forget": attributes.get("input_forget"),
        "sequence_lens": context.input_name(node, 4),
        "peepholes (P)": node.op_type == "LSTM" and context.input_name(node, 7),
    }
    if features := [name for name, used in unsupported.items() if used]:
        raise NotImplementedError(f"OnnxRuntime {node.op_type}: {', '.join(features)} not supported")

    weight_ih, weight_hh = context.constant(node, 1), context.constant(node, 2)
    bias = context.constant(node, 3, required=False)
    hidden_size = weight_hh.shape[-1]
    if weight_ih.shape[0] != len(reverse):
        raise ValueError(f"OnnxRuntime {node.op_type}: W has {weight_ih.shape[0]} directions, expected {len(reverse)}")
    if attributes["hidden_size"] not in (None, hidden_size):
        raise ValueError(f"OnnxRuntime {node.op_type}: hidden_size {attributes['hidden_size']} does not match R")

    def reorder(array: np.ndarray) -> np.ndarray:
        return np.concatenate([array[i * hidden_size : (i + 1) * hidden_size] for i in gate_order])

    module = module_type(
        weight_ih.shape[-1],
        hidden_size,
        bidirectional=len(reverse) == 2,
        batch_first=False,
        bias=bias is not None,
        initialize_parameters=False,
        requires_grad=context.requires_grad,
    )
    state = {}
    for d in range(len(reverse)):
        suffix = "_reverse" if d else ""
        state |= {f"weight_ih_l0{suffix}": reorder(weight_ih[d]), f"weight_hh_l0{suffix}": reorder(weight_hh[d])}
        if bias is not None:
            bias_ih, bias_hh = np.split(bias[d], 2)
            state |= {
                f"bias_ih_l0{suffix}": reorder(bias_ih)[:, None],
                f"bias_hh_l0{suffix}": reorder(bias_hh)[:, None],
            }
    _load_state(module, **state)

    initial_states = (context.tensor(node, 5, required=False),)
    if node.op_type == "LSTM":
        initial_states += (context.tensor(node, 6, required=False),)
    return _RecurrentOperation(
        node=node, module=module, flip=reverse == (True,), input=context.tensor(node, 0), initial_states=initial_states
    )


def _compile_identity(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``Identity`` node into an :class:`Identity` module."""
    _attributes(node)
    return _ModuleOperation(
        node=node, module=nn.Identity(requires_grad=context.requires_grad), inputs=(context.tensor(node, 0),)
    )


def _compile_instance_norm(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``InstanceNormalization`` node into an :class:`InstanceNorm` module."""
    attributes = _attributes(node, epsilon=1e-5)
    scale, bias = context.constant(node, 1), context.constant(node, 2)
    module = nn.InstanceNorm(
        scale.shape[0],
        eps=attributes["epsilon"],
        affine=True,
        initialize_parameters=False,
        requires_grad=context.requires_grad,
    )
    _load_state(module, weight=scale, bias=bias)
    return _ModuleOperation(node=node, module=module, inputs=(context.tensor(node, 0),))


def _compile_trailing_norm(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``LayerNormalization``/``RMSNormalization`` node into a :class:`LayerNorm`/:class:`RMSNorm`.

    The normalized shape is given by the scale, whose shape must match the input dimensions from ``axis`` onward.
    """
    _check_outputs(node, 1)
    attributes = _attributes(node, axis=-1, epsilon=1e-5, stash_type=1)
    scale = context.constant(node, 1)
    if scale.ndim == 0:
        raise NotImplementedError(f"OnnxRuntime {node.op_type}: scalar scales are not supported")
    normalized_shape = scale.shape
    if node.op_type == "LayerNormalization":
        bias = context.constant(node, 2, required=False)
        module = nn.LayerNorm(
            normalized_shape,
            eps=attributes["epsilon"],
            bias=bias is not None,
            initialize_parameters=False,
            requires_grad=context.requires_grad,
        )
        _load_state(module, weight=scale, **({} if bias is None else {"bias": bias}))
    else:
        module = nn.RMSNorm(
            normalized_shape,
            eps=attributes["epsilon"],
            initialize_parameters=False,
            requires_grad=context.requires_grad,
        )
        _load_state(module, weight=scale)

    def forward(input: wp.array) -> wp.array:
        axis = attributes["axis"] % input.ndim if -input.ndim <= attributes["axis"] < input.ndim else None
        if axis is None or input.ndim - axis != len(normalized_shape):
            raise ValueError(
                f"OnnxRuntime {node.op_type}: the scale shape {normalized_shape} must match the input dimensions "
                f"from axis {attributes['axis']} onward, got input shape {tuple(input.shape)}"
            )
        return module(input)

    return _ModuleOperation(node=node, module=module, inputs=(context.tensor(node, 0),), forward=forward)


_REDUCTIONS = {
    "ReduceMax": nn.ReduceMax,
    "ReduceMean": nn.ReduceMean,
    "ReduceMin": nn.ReduceMin,
    "ReduceSum": nn.ReduceSum,
}


def _compile_reduce(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``ReduceMax``/``ReduceMean``/``ReduceMin``/``ReduceSum`` node, whose axes are an attribute
    (before opset 18, or 13 for ``ReduceSum``) or a constant input, into a reduction module.

    No axes reduce all the dimensions, unless ``noop_with_empty_axes`` is set (then the input is returned as is).
    """
    if context.opset >= (13 if node.op_type == "ReduceSum" else 18):
        attributes = _attributes(node, keepdims=1, noop_with_empty_axes=0)
        axes = context.constant(node, 1, required=False)
    else:
        attributes = _attributes(node, axes=None, keepdims=1) | {"noop_with_empty_axes": 0}
        axes = attributes["axes"]
    axes = None if axes is None or np.size(axes) == 0 else tuple(int(axis) for axis in np.ravel(axes))
    if axes is None and attributes["noop_with_empty_axes"]:
        return _ModuleOperation(
            node=node, module=nn.Identity(requires_grad=context.requires_grad), inputs=(context.tensor(node, 0),)
        )
    module = _REDUCTIONS[node.op_type](axes, keepdims=bool(attributes["keepdims"]))
    return _ModuleOperation(node=node, module=module, inputs=(context.tensor(node, 0),))


def _compile_reshape(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``Reshape`` node, whose target shape is an attribute (opset < 5), a constant input or a host
    value (checked at runtime), into a view.

    A 0 in the target shape keeps the input dimension at the same index (unless ``allowzero`` is set), and a -1 is
    inferred from the input size.
    """
    if context.opset < 5:
        target = _attributes(node, shape=None)["shape"]
        allowzero = 0
    else:
        allowzero = _attributes(node, allowzero=0)["allowzero"]
        target = context.value(node, 1)

    def check(value: Any) -> tuple[int, ...]:
        target = tuple(int(i) for i in np.ravel(value))
        if target.count(-1) > 1:
            raise ValueError(f"OnnxRuntime Reshape: at most one dimension can be -1, got {target}")
        if allowzero and 0 in target:
            raise NotImplementedError(f"OnnxRuntime Reshape: empty outputs are not supported, got {target}")
        if not target:
            raise NotImplementedError("OnnxRuntime Reshape: scalar (0D) outputs are not supported")
        return target

    def output_shape(shape: tuple[int, ...], target: tuple[int, ...]) -> tuple[int, ...]:
        if not allowzero and any(size == 0 and i >= len(shape) for i, size in enumerate(target)):
            raise ValueError(f"OnnxRuntime Reshape: target shape {target} copies a missing dimension of {shape}")
        dims = [shape[i] if size == 0 and not allowzero else size for i, size in enumerate(target)]
        size = math.prod(shape)
        if -1 in dims:
            known = math.prod(dim for dim in dims if dim != -1)
            if known == 0 or size % known:
                raise ValueError(f"OnnxRuntime Reshape: cannot reshape input shape {shape} into {target}")
            dims[dims.index(-1)] = size // known
        if math.prod(dims) != size:
            raise ValueError(f"OnnxRuntime Reshape: cannot reshape input shape {shape} into {target}")
        return tuple(dims)

    input = context.tensor(node, 0)
    if isinstance(target, str):
        return _ReshapeOperation(
            node=node,
            input=input,
            output_shape=lambda shape, value: output_shape(shape, check(value)),
            arguments=(target,),
        )
    target = check(target)
    return _ReshapeOperation(node=node, input=input, output_shape=lambda shape: output_shape(shape, target))


def _compile_slice(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``Slice`` node, whose bounds are attributes (opset < 10) or constant inputs, into a view.

    The view is copied into a cached array if it is not contiguous. Only positive steps are supported.
    """
    if context.opset < 10:
        attributes = _attributes(node, starts=None, ends=None, axes=None)
        starts, ends, axes, steps = attributes["starts"], attributes["ends"], attributes["axes"], None
    else:
        _attributes(node)
        starts, ends = context.constant(node, 1), context.constant(node, 2)
        axes, steps = context.constant(node, 3, required=False), context.constant(node, 4, required=False)
    starts, ends = tuple(int(i) for i in np.ravel(starts)), tuple(int(i) for i in np.ravel(ends))
    axes = tuple(range(len(starts))) if axes is None else tuple(int(i) for i in np.ravel(axes))
    steps = (1,) * len(starts) if steps is None else tuple(int(i) for i in np.ravel(steps))
    if not len(starts) == len(ends) == len(axes) == len(steps):
        raise ValueError("OnnxRuntime Slice: 'starts', 'ends', 'axes' and 'steps' must have the same length")
    if any(step <= 0 for step in steps):
        raise NotImplementedError(f"OnnxRuntime Slice: only positive steps are supported, got {steps}")
    return _SliceOperation(
        node=node,
        input=context.tensor(node, 0),
        starts=starts,
        ends=ends,
        axes=axes,
        steps=steps,
        requires_grad=context.requires_grad,
    )


def _compile_softmax(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``Softmax``/``LogSoftmax`` node into a :class:`Softmax`/:class:`LogSoftmax` module.

    Before opset 13, the input is coerced into 2D (the dimensions before and from ``axis`` onward).
    """
    module_type = nn.Softmax if node.op_type == "Softmax" else nn.LogSoftmax
    if context.opset >= 13:
        axis = _attributes(node, axis=-1)["axis"]
        return _ModuleOperation(
            node=node,
            module=module_type(dim=axis, requires_grad=context.requires_grad),
            inputs=(context.tensor(node, 0),),
        )
    axis = _attributes(node, axis=1)["axis"]
    module = module_type(dim=-1, requires_grad=context.requires_grad)

    def forward(input: wp.array) -> wp.array:
        shape = tuple(input.shape)
        start = axis + len(shape) if axis < 0 else axis
        view_shape = (math.prod(shape[:start]), math.prod(shape[start:]))
        return module(input.reshape(view_shape)).reshape(shape)

    return _ModuleOperation(node=node, module=module, inputs=(context.tensor(node, 0),), forward=forward)


def _compile_squeeze(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``Squeeze`` node, whose axes are an attribute (opset < 13) or a constant input, into a view.

    If no axes are given, all the dimensions of size 1 are removed. An empty axes input removes no dimensions
    (as the ONNX reference implementation does).
    """
    if context.opset < 13:
        axes = _attributes(node, axes=None)["axes"]
    else:
        _attributes(node)
        axes = context.constant(node, 1, required=False)
    axes = None if axes is None else tuple(int(axis) for axis in np.ravel(axes))

    def output_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
        if axes is None:
            squeezed = {i for i, size in enumerate(shape) if size == 1}
        else:
            if any(not -len(shape) <= axis < len(shape) for axis in axes):
                raise ValueError(f"OnnxRuntime Squeeze: axes {axes} are out of range for input shape {shape}")
            squeezed = {axis % len(shape) for axis in axes}
            if len(squeezed) != len(axes):
                raise ValueError(f"OnnxRuntime Squeeze: axes {axes} contain duplicates for input shape {shape}")
            if any(shape[axis] != 1 for axis in squeezed):
                raise ValueError(f"OnnxRuntime Squeeze: cannot squeeze axes {axes} of input shape {shape}")
        output = tuple(size for i, size in enumerate(shape) if i not in squeezed)
        if not output:
            raise NotImplementedError(f"OnnxRuntime Squeeze: scalar (0D) outputs are not supported, got {shape}")
        return output

    return _ReshapeOperation(node=node, input=context.tensor(node, 0), output_shape=output_shape)


def _compile_transpose(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``Transpose`` node into a :class:`Transpose` module.

    Without the ``perm`` attribute, the order of the dimensions is reversed.
    """
    perm = _attributes(node, perm=None)["perm"]
    module = nn.Transpose(perm, requires_grad=context.requires_grad)
    return _ModuleOperation(node=node, module=module, inputs=(context.tensor(node, 0),))


def _compile_unsqueeze(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``Unsqueeze`` node, whose axes are an attribute (opset < 13) or a constant input, into a view.

    The axes index the output dimensions; each inserts a dimension of size 1.
    """
    if context.opset < 13:
        axes = _attributes(node, axes=None)["axes"]
        if axes is None:
            raise ValueError("OnnxRuntime Unsqueeze: the 'axes' attribute is required")
    else:
        _attributes(node)
        axes = context.constant(node, 1)
    axes = tuple(int(axis) for axis in np.ravel(axes))

    def output_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
        rank = len(shape) + len(axes)
        if any(not -rank <= axis < rank for axis in axes):
            raise ValueError(f"OnnxRuntime Unsqueeze: axes {axes} are out of range for output rank {rank}")
        inserted = {axis % rank for axis in axes}
        if len(inserted) != len(axes):
            raise ValueError(f"OnnxRuntime Unsqueeze: axes {axes} contain duplicates")
        dims = iter(shape)
        return tuple(1 if i in inserted else next(dims) for i in range(rank))

    return _ReshapeOperation(node=node, input=context.tensor(node, 0), output_shape=output_shape)


def _compile_where(node: _Node, context: CompilationContext) -> _Operation:
    """Compile an ONNX ``Where`` node into a :class:`Where` module, broadcasting its operands."""
    _attributes(node)
    _check_outputs(node, 1)
    operands = tuple(context.operand(node, index) for index in range(3))
    return _ElementwiseOperation(node=node, chain=(nn.Where(),), operands=operands, fixed_dtypes={0: wp.bool})


def _reference_evaluator(onnx_node: Any, opset: int) -> Any:
    """Create an ONNX reference implementation evaluating a single node at the model's opset."""
    from onnx import TypeProto, helper
    from onnx.reference import ReferenceEvaluator

    def value_infos(names: Iterable[str]) -> list[Any]:
        return [helper.make_value_info(name, TypeProto()) for name in dict.fromkeys(names) if name]

    graph = helper.make_graph(
        [onnx_node], onnx_node.op_type, value_infos(onnx_node.input), value_infos(onnx_node.output)
    )
    return ReferenceEvaluator(helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)]))


def compile_on_host(onnx_node: Any, node: _Node, context: CompilationContext) -> _Operation | None:
    """Compile a node computed on the host (see :py:meth:`CompilationContext.on_host`).

    A node whose inputs are all constants is folded into constants. A ``Shape`` node reads the shape of a runtime
    array into a host value, and the other nodes (e.g. the computation of a target shape for ``Reshape``) are
    evaluated at runtime with the ONNX reference implementation. Host values only depend on the input shapes (no
    device data is read on the host), and device operations read them through device copies uploaded once per value.

    :return: The host operation, or None if the node was folded into constants.
    """
    inputs = [name for name in node.inputs if name]
    if node.op_type == "Shape" and inputs[0] not in context.constants and inputs[0] not in context.host_values:
        attributes = _attributes(node, start=0, end=None)
        context.host_values.add(node.outputs[0])
        return _ShapeOperation(node=node, input=inputs[0], start=attributes["start"], end=attributes["end"])
    evaluator = _reference_evaluator(onnx_node, context.opset)
    constants = {name: context.constants[name] for name in inputs if name in context.constants}
    outputs = [name for name in node.outputs if name]
    if len(constants) == len(set(inputs)):
        context.constants.update(zip(outputs, (np.asarray(value) for value in evaluator.run(None, constants))))
        return None
    context.host_values.update(outputs)
    return _HostOperation(node=node, evaluator=evaluator, constants=constants)


COMPILERS: dict[str, _Compiler] = {
    "Abs": _elementwise(nn.Abs),
    "Acos": _elementwise(nn.Acos),
    "Acosh": _elementwise(nn.Acosh),
    "Add": _elementwise(nn.Add, arity=2),
    "And": _elementwise(nn.LogicalAnd, arity=2, differentiable=False),
    "Asin": _elementwise(nn.Asin),
    "Asinh": _elementwise(nn.Asinh),
    "Atan": _elementwise(nn.Atan),
    "Atanh": _elementwise(nn.Atanh),
    "AveragePool": _compile_pool,
    "BatchNormalization": _compile_batch_norm,
    "BitwiseAnd": _elementwise(nn.BitwiseAnd, arity=2, differentiable=False),
    "BitwiseNot": _elementwise(nn.BitwiseNot, differentiable=False),
    "BitwiseOr": _elementwise(nn.BitwiseOr, arity=2, differentiable=False),
    "BitwiseXor": _elementwise(nn.BitwiseXor, arity=2, differentiable=False),
    "Cast": _compile_cast,
    "Ceil": _elementwise(nn.Ceil),
    "Celu": _elementwise(nn.CELU, attributes={"alpha": ("alpha", 1.0)}),
    "Clip": _compile_clip,
    "Concat": _compile_concat,
    "Conv": _compile_conv,
    "Cos": _elementwise(nn.Cos),
    "Cosh": _elementwise(nn.Cosh),
    "Div": _elementwise(nn.Div, arity=2),
    "Dropout": _compile_dropout,
    "Equal": _elementwise(nn.Equal, arity=2, differentiable=False),
    "Elu": _elementwise(nn.ELU, attributes={"alpha": ("alpha", 1.0)}),
    "Erf": _elementwise(nn.Erf),
    "Exp": _elementwise(nn.Exp),
    "Expand": _compile_expand,
    "Flatten": _compile_flatten,
    "Floor": _elementwise(nn.Floor),
    "Gather": _compile_gather,
    "Gelu": _elementwise(nn.GELU, attributes={"approximate": ("approximate", "none")}),
    "Gemm": _compile_linear,
    "GlobalAveragePool": _compile_global_pool,
    "GlobalMaxPool": _compile_global_pool,
    "Greater": _elementwise(nn.Greater, arity=2, differentiable=False),
    "GreaterOrEqual": _elementwise(nn.GreaterOrEqual, arity=2, differentiable=False),
    "GroupNormalization": _compile_group_norm,
    "GRU": _compile_recurrent,
    "HardSigmoid": _elementwise(nn.HardSigmoid, attributes={"alpha": ("alpha", 0.2), "beta": ("beta", 0.5)}),
    "HardSwish": _elementwise(nn.HardSwish),
    "Identity": _compile_identity,
    "InstanceNormalization": _compile_instance_norm,
    "IsInf": _elementwise(
        nn.IsInf,
        differentiable=False,
        attributes={"detect_positive": ("detect_positive", 1), "detect_negative": ("detect_negative", 1)},
    ),
    "IsNaN": _elementwise(nn.IsNaN, differentiable=False),
    "LayerNormalization": _compile_trailing_norm,
    "Less": _elementwise(nn.Less, arity=2, differentiable=False),
    "LessOrEqual": _elementwise(nn.LessOrEqual, arity=2, differentiable=False),
    "LeakyRelu": _elementwise(nn.LeakyReLU, attributes={"negative_slope": ("alpha", 0.01)}),
    "Log": _elementwise(nn.Log),
    "LogSoftmax": _compile_softmax,
    "LSTM": _compile_recurrent,
    "MatMul": _compile_linear,
    "Max": _variadic(nn.Max),
    "MaxPool": _compile_pool,
    "Min": _variadic(nn.Min),
    "Mish": _elementwise(nn.Mish),
    "Mul": _elementwise(nn.Mul, arity=2),
    "Neg": _elementwise(nn.Neg),
    "Not": _elementwise(nn.LogicalNot, differentiable=False),
    "Or": _elementwise(nn.LogicalOr, arity=2, differentiable=False),
    "Pow": _elementwise(nn.Pow, arity=2),
    "PRelu": _elementwise(nn.PReLU, arity=2),
    "Reciprocal": _elementwise(nn.Reciprocal),
    "ReduceMax": _compile_reduce,
    "ReduceMean": _compile_reduce,
    "ReduceMin": _compile_reduce,
    "ReduceSum": _compile_reduce,
    "Relu": _elementwise(nn.ReLU),
    "Reshape": _compile_reshape,
    "RMSNormalization": _compile_trailing_norm,
    "RNN": _compile_recurrent,
    "Round": _elementwise(nn.Round),
    "Selu": _elementwise(
        nn.SELU,
        attributes={"alpha": ("alpha", 1.67326319217681884765625), "scale": ("gamma", 1.05070102214813232421875)},
    ),
    "Shrink": _elementwise(nn.Shrink, attributes={"lambd": ("lambd", 0.5), "bias": ("bias", 0.0)}),
    "Sigmoid": _elementwise(nn.Sigmoid),
    "Sign": _elementwise(nn.Sign),
    "Sin": _elementwise(nn.Sin),
    "Sinh": _elementwise(nn.Sinh),
    "Slice": _compile_slice,
    "Softmax": _compile_softmax,
    "Softplus": _elementwise(nn.Softplus),
    "Softsign": _elementwise(nn.Softsign),
    "Sqrt": _elementwise(nn.Sqrt),
    "Squeeze": _compile_squeeze,
    "Sub": _elementwise(nn.Sub, arity=2),
    "Swish": _elementwise(nn.Swish, attributes={"alpha": ("alpha", 1.0)}),
    "Tan": _elementwise(nn.Tan),
    "Tanh": _elementwise(nn.Tanh),
    "ThresholdedRelu": _elementwise(nn.Threshold, attributes={"threshold": ("alpha", 1.0)}, value=0.0),
    "Transpose": _compile_transpose,
    "Unsqueeze": _compile_unsqueeze,
    "Where": _compile_where,
    "Xor": _elementwise(nn.LogicalXor, arity=2, differentiable=False),
}
