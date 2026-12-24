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

"""Base classes of the recurrent cells (:py:class:`RecurrentCell`) and layers (:py:class:`RecurrentLayer`).

The recurrent modules (RNN, GRU and LSTM) differ only in their cell kernel, the number of gates stacked in their
parameters, and the number of states (the hidden state, and the cell state of LSTMs). The cell kernels, created by
``create_kernels(config, *, include_bias, residual_dim)``, take the arrays

    ``input, *states, weight_ih, weight_hh, bias_ih, bias_hh, *output_states, *final_states``

where the (optional) final states also receive the output states (e.g. the final states of a layer, written by its
last time step).
"""

from typing import Callable

import functools

import warp as wp

from warp_nn.initializers import kaiming_uniform
from warp_nn.modules._common.gemm import reduction_chunk
from warp_nn.modules.module import Module
from warp_nn.modules.parameter import Parameter
from warp_nn.utils import AdaptationPolicy, KernelLauncher, copy, overlap, resolve_dim


_STATE_NAMES = ("hidden state", "cell state")


def step_view(array: wp.array, t: int, batch_first: bool) -> wp.array:
    """Get the ``(batch_size, features)`` view of the time step ``t`` of a sequence array, in the given layout."""
    return array[:, t] if batch_first else array[t]


def can_store_final_states(
    input: wp.array,
    steps: list[int],
    batch_first: bool,
    *,
    initial_states: tuple[wp.array, ...],
    final_states: tuple[wp.array, ...],
) -> bool:
    """Whether the kernel of the last time step of a recurrent layer can store the final states directly.

    It cannot if there is no time step, or if the kernel reads an array overlapping the final states (which the tiles
    of other blocks may still load while they are stored): the input of the last time step or, for a single time
    step, the initial states. Otherwise, the final states must be copied after the last time step.

    :param input: The layer's input sequence array.
    :param steps: The time steps of the layer's direction, in processing order.
    :param batch_first: Whether the input sequence is batch-first.
    :param initial_states: The initial states (of the layer's direction) read by the first time step.
    :param final_states: The final states (of the layer's direction) to be stored.

    :return: Whether the last time step can store the final states.
    """
    if not steps:
        return False
    reads = (step_view(input, steps[-1], batch_first), *(initial_states if len(steps) == 1 else ()))
    return not any(overlap(read, final) for read in reads for final in final_states)


class _RecurrentModule(Module):
    _num_gates: int  # the gates stacked in the rows of the parameters (e.g. 3 for GRUs)
    _num_states: int  # 1 (hidden state), or 2 (hidden and cell states, for LSTMs)

    def __init__(self, input_size: int, hidden_size: int, *, requires_grad: bool) -> None:
        """Common implementation of :py:class:`RecurrentCell` and :py:class:`RecurrentLayer`.

        :param input_size: The number of input features.
        :param hidden_size: The number of hidden features.
        :param requires_grad: Whether the parameters and the cached output arrays of the module require gradients.
        """
        super().__init__(requires_grad=requires_grad)
        self.input_size = input_size
        self.hidden_size = hidden_size
        # runtime variables
        self._output_cache = self.cache.group("output")
        self._launch_cache = self.cache.group("launch")

    def _initialize_parameters(self):
        for parameter in self.parameters():
            kaiming_uniform(parameter, mode="scale", scale=1.0 / self.hidden_size)

    def _launcher(self, batch_size: int) -> KernelLauncher:
        # the module's configuration adapted to the state shape selects the kernel
        shape = (batch_size, self.hidden_size)
        config = self.config.adapt(shape, self.device, policy=AdaptationPolicy.MATMUL)
        return KernelLauncher(
            self.kernels.select(config=config),
            dim=resolve_dim(config=config, shape=shape, tiled=True),
            device=self.device,
            block_dim=config.block_dim,
            tiled=True,
        )


class RecurrentCell(_RecurrentModule):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        *,
        create_kernels: Callable[..., wp.Kernel],
        bias: bool,
        initialize_parameters: bool,
        requires_grad: bool,
    ) -> None:
        """Base of the recurrent cells: ``states' = cell(input, states)``.

        Subclasses set the class attributes ``_num_gates`` and ``_num_states``, pass their kernel factory to the
        constructor, and call :py:meth:`_forward` in their forward pass.

        :param input_size: The number of input features.
        :param hidden_size: The number of hidden features.
        :param create_kernels: The factory of the cell kernels (see the module's documentation).
        :param bias: Whether to include a bias term.
        :param initialize_parameters: Whether to initialize the parameters with their default/initial values.
        :param requires_grad: Whether the parameters and the cached output arrays of the module require gradients.
        """
        super().__init__(input_size, hidden_size, requires_grad=requires_grad)
        # create/register parameters
        self._create_parameters(bias=bias)
        # set default/initial values
        if initialize_parameters:
            self._initialize_parameters()
        # runtime variables
        self.kernels.factory = functools.partial(
            create_kernels,
            include_bias=bias,
            residual_dim=reduction_chunk(self.config, max(input_size, hidden_size)),
        )

    def _create_parameters(self, *, bias: bool) -> None:
        """Create and register the (stacked) parameters of the cell."""
        rows = self._num_gates * self.hidden_size
        # - weights
        self.weight_ih = Parameter(
            wp.empty(shape=(rows, self.input_size), dtype=wp.float32, device=self.device),
            requires_grad=self.requires_grad,
        )
        self.weight_hh = Parameter(
            wp.empty(shape=(rows, self.hidden_size), dtype=wp.float32, device=self.device),
            requires_grad=self.requires_grad,
        )
        self.register_parameter(name="weight_ih", parameter=self.weight_ih)
        self.register_parameter(name="weight_hh", parameter=self.weight_hh)
        # - biases
        if bias:
            self.bias_ih = Parameter(
                wp.empty(shape=(rows, 1), dtype=wp.float32, device=self.device),
                requires_grad=self.requires_grad,
            )
            self.bias_hh = Parameter(
                wp.empty(shape=(rows, 1), dtype=wp.float32, device=self.device),
                requires_grad=self.requires_grad,
            )
            self.register_parameter(name="bias_ih", parameter=self.bias_ih)
            self.register_parameter(name="bias_hh", parameter=self.bias_hh)
        else:
            self.bias_ih = None
            self.bias_hh = None

    def _allocate_output(self, shape: tuple[int, int], dtype: type) -> tuple[wp.array, ...]:
        """Allocate the output state arrays."""
        return tuple(
            wp.empty(shape, dtype=dtype, device=self.device, requires_grad=self.requires_grad)
            for _ in range(self._num_states)
        )

    def _forward(self, input: wp.array, hidden: wp.array | tuple[wp.array, ...]) -> wp.array | tuple[wp.array, ...]:
        """Compute the next states of the cell.

        :param input: The input array, with shape ``(batch_size, input_size)``.
        :param hidden: The hidden state array, or a tuple of the hidden and cell state arrays (for cells with two
            states), with shape ``(batch_size, hidden_size)``.

        :return: The (cached) next state arrays, as given.
        """
        dtype = input.dtype
        shape = (input.shape[0], self.hidden_size)
        key = (shape, dtype)
        # cache launcher and output states
        launcher = self._launch_cache.get(key, lambda: self._launcher(shape[0]))
        outputs = self._output_cache.get(key, lambda: self._allocate_output(shape, dtype))
        # launch kernel (without final states)
        launcher(
            inputs=(
                input,
                *((hidden,) if self._num_states == 1 else tuple(hidden)),
                self.weight_ih.data,
                self.weight_hh.data,
                self.bias_ih.data if self.bias_ih else None,
                self.bias_hh.data if self.bias_hh else None,
            ),
            outputs=(*outputs, *(None,) * self._num_states),
        )
        return outputs[0] if self._num_states == 1 else outputs


class RecurrentLayer(_RecurrentModule):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        *,
        create_kernels: Callable[..., wp.Kernel],
        num_layers: int,
        bidirectional: bool,
        batch_first: bool,
        bias: bool,
        initialize_parameters: bool,
        requires_grad: bool,
    ) -> None:
        """Base of the multi-layer (and optionally bidirectional) recurrent layers, applying a cell over a sequence.

        Subclasses set the class attributes ``_num_gates`` and ``_num_states``, pass their kernel factory to the
        constructor, and call :py:meth:`_forward` in their forward pass.

        Each time step writes its states to their own slices of the layer's output arrays (rather than overwriting the
        same arrays), so that tapes can propagate the gradients through the sequence. Each time step of each layer and
        direction has its own launcher (see :py:class:`~warp_nn.utils.launch.KernelLauncher`), recorded once per input
        shape and bound to the same views of the module's arrays at every call.

        :param input_size: The number of input features.
        :param hidden_size: The number of hidden features.
        :param create_kernels: The factory of the cell kernels (see the module's documentation).
        :param num_layers: The number of stacked recurrent layers.
        :param bidirectional: Whether each layer processes the sequence in both directions.
        :param batch_first: Whether the input and output sequences are batch-first.
        :param bias: Whether to include a bias term.
        :param initialize_parameters: Whether to initialize the parameters with their default/initial values.
        :param requires_grad: Whether the parameters and the cached output arrays of the module require gradients.

        :raises ValueError: If the number of layers is less than 1.
        """
        super().__init__(input_size, hidden_size, requires_grad=requires_grad)
        if num_layers < 1:
            raise ValueError(f"The number of layers must be greater than or equal to 1, got {num_layers}")
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.batch_first = batch_first
        self._num_directions = 2 if bidirectional else 1
        # create/register parameters
        self._create_parameters(bias=bias)
        # set default/initial values
        if initialize_parameters:
            self._initialize_parameters()
        # runtime variables
        self.kernels.factory = functools.partial(
            create_kernels,
            include_bias=bias,
            residual_dim=reduction_chunk(self.config, max(input_size, self._num_directions * hidden_size)),
        )
        self._view_cache = self.cache.group("view")

    def _create_parameters(self, *, bias: bool) -> None:
        """Create and register the (stacked) parameters of each layer and direction."""
        # list of {"weight_ih": ..., "weight_hh": ..., "bias_ih": ..., "bias_hh": ...},
        # indexed by D * layer + direction
        self._layer_parameters = []
        rows = self._num_gates * self.hidden_size
        for layer in range(self.num_layers):
            layer_input_size = self.input_size if layer == 0 else self._num_directions * self.hidden_size
            for direction in range(self._num_directions):
                shapes = {"weight_ih": (rows, layer_input_size), "weight_hh": (rows, self.hidden_size)}
                if bias:
                    shapes |= {"bias_ih": (rows, 1), "bias_hh": (rows, 1)}
                parameters = {}
                for name, shape in shapes.items():
                    parameter = Parameter(
                        wp.empty(shape=shape, dtype=wp.float32, device=self.device),
                        requires_grad=self.requires_grad,
                    )
                    full_name = f"{name}_l{layer}{'_reverse' if direction else ''}"
                    parameters[name] = self.register_parameter(name=full_name, parameter=parameter)
                    setattr(self, full_name, parameter)
                self._layer_parameters.append(parameters)

    def _allocate_output(
        self, leading_dims: tuple[int, int], states_shape: tuple[int, int, int], dtype: type
    ) -> tuple[tuple[wp.array, ...], tuple[wp.array, ...], tuple[wp.array, ...], tuple[wp.array, ...]]:
        """Allocate the outputs (of each layer), cell states (of each layer, direction
        and time step), final states and (default) initial states arrays."""
        sequence_length = leading_dims[1] if self.batch_first else leading_dims[0]
        cell_states_shape = (states_shape[0], sequence_length, *states_shape[1:])

        def empty(shape):
            return wp.empty(shape, dtype=dtype, device=self.device, requires_grad=self.requires_grad)

        return (
            # output of each layer
            tuple(empty((*leading_dims, self._num_directions * self.hidden_size)) for _ in range(self.num_layers)),
            # cell states of each layer, direction and time step (LSTM only, empty otherwise)
            tuple(empty(cell_states_shape) for _ in range(self._num_states - 1)),
            # final states of each layer and direction
            tuple(empty(states_shape) for _ in range(self._num_states)),
            # default (zero) initial states, used when none are given
            tuple(wp.zeros(states_shape, dtype=dtype, device=self.device) for _ in range(self._num_states)),
        )

    def _launches(self, arrays: tuple, batch_size: int, sequence_length: int) -> list[tuple]:
        """Create the launches of each layer and direction (indexed by D * layer + direction).

        Each one is a tuple of the time indices of its steps (in processing order), its steps, and the views of its
        final and default initial states. Each step is a tuple of its time index, launcher, input view (None for the
        first layer, whose input is the module's input) and output state views. The views of the module's arrays are
        created once, since creating views costs more host time than the replayed launches.
        """
        outputs, cell_states, final_states, default_states = arrays
        num_directions, hidden_size = self._num_directions, self.hidden_size
        launches = []
        for layer, layer_output in enumerate(outputs):
            for direction in range(num_directions):
                index = layer * num_directions + direction
                features = slice(direction * hidden_size, (direction + 1) * hidden_size)
                times = list(reversed(range(sequence_length)) if direction else range(sequence_length))
                steps = [
                    (
                        t,
                        self._launcher(batch_size),
                        step_view(outputs[layer - 1], t, self.batch_first) if layer else None,
                        (
                            step_view(layer_output, t, self.batch_first)[:, features],
                            *(cell_state[index, t] for cell_state in cell_states),
                        ),
                    )
                    for t in times
                ]
                finals = tuple(states[index] for states in final_states)
                defaults = tuple(states[index] for states in default_states)
                launches.append((times, steps, finals, defaults))
        return launches

    def _input_views(self, input: wp.array) -> list[wp.array]:
        """The time step views of the module's input, reused while the same input array (layout) is passed.

        They keep the last input array alive until another one is passed or the module's cache is cleared.
        """
        last = self._view_cache.get("input", dict)
        grad = input.grad
        key = (input.ptr, input.shape, input.strides, input.dtype, None if grad is None else (grad.ptr, grad.strides))
        if last.get("key") != key:
            sequence_length = input.shape[1] if self.batch_first else input.shape[0]
            last.update(key=key, views=[step_view(input, t, self.batch_first) for t in range(sequence_length)])
        return last["views"]

    def _pack(self, states: tuple[wp.array, ...]) -> wp.array | tuple[wp.array, ...]:
        # the states as returned: the hidden state alone, or a tuple of the hidden and cell states
        return states[0] if self._num_states == 1 else states

    def _unpack(self, states: wp.array | tuple[wp.array, ...]) -> tuple[wp.array, ...]:
        # the states as given (see _pack), as a tuple
        if self._num_states == 1:
            return (states,)
        if not isinstance(states, tuple) or len(states) != self._num_states:
            names = " and ".join(_STATE_NAMES[: self._num_states])
            raise ValueError(f"Expected a tuple of the initial {names} arrays")
        return states

    def _forward(
        self, input: wp.array, hidden: wp.array | tuple[wp.array, ...] | None
    ) -> tuple[wp.array, wp.array | tuple[wp.array, ...]]:
        """Apply the layer to an input sequence.

        :param input: The input sequence array, with shape ``(batch_size, sequence_length, input_size)``, or
            ``(sequence_length, batch_size, input_size)`` if ``batch_first`` is false.
        :param hidden: The initial state arrays (see :py:meth:`_pack`), with shape
            ``(D * num_layers, batch_size, hidden_size)``. If None, they default to zeros.

        :return: A tuple of the (cached) output sequence array of the last layer and final state arrays.

        :raises ValueError: If the shape of the input or state arrays is not valid, or if the states of a layer with
            several states are not given as a tuple.
        """
        if input.ndim != 3 or input.shape[2] != self.input_size:
            layout = "batch_size, sequence_length" if self.batch_first else "sequence_length, batch_size"
            raise ValueError(
                f"Expected an input array with shape ({layout}, {self.input_size}), got {tuple(input.shape)}"
            )
        batch_size, sequence_length = input.shape[:2] if self.batch_first else (input.shape[1], input.shape[0])
        num_directions = self._num_directions
        states_shape = (num_directions * self.num_layers, batch_size, self.hidden_size)
        initial_states = None
        if hidden is not None:
            initial_states = self._unpack(hidden)
            for name, array in zip(_STATE_NAMES, initial_states):
                if tuple(array.shape) != states_shape:
                    raise ValueError(f"Expected a {name} array with shape {states_shape}, got {tuple(array.shape)}")
        # cache outputs (of each layer), cell states, final states and (default) initial states, and launches
        key = (tuple(input.shape), input.dtype)
        arrays = self._output_cache.get(key, lambda: self._allocate_output(input.shape[:2], states_shape, input.dtype))
        bound, launches = self._launch_cache.get(
            key, lambda: (arrays, self._launches(arrays, batch_size, sequence_length))
        )
        if bound is not arrays:
            # the output arrays were allocated again (e.g. their cache group was cleared): create the launches again
            self._launch_cache.pop(key)
            bound, launches = self._launch_cache.get(
                key, lambda: (arrays, self._launches(arrays, batch_size, sequence_length))
            )
        outputs, _, final_states, _ = arrays
        input_views = self._input_views(input)
        # launch kernels, one per layer, direction and time step
        no_final_states = (None,) * self._num_states
        for index, (times, steps, finals, defaults) in enumerate(launches):
            layer = index // num_directions
            # whole (stacked) parameters: the kernel reads each gate's rows
            parameters = self._layer_parameters[index]
            weights = (parameters["weight_ih"].data, parameters["weight_hh"].data)
            biases = (
                (parameters["bias_ih"].data, parameters["bias_hh"].data) if "bias_ih" in parameters else (None, None)
            )
            states = defaults if initial_states is None else tuple(array[index] for array in initial_states)
            # the last time step writes the final states directly, unless it is not safe (then they are copied)
            store_final = can_store_final_states(
                input if layer == 0 else outputs[layer - 1],
                times,
                self.batch_first,
                initial_states=states,
                final_states=finals,
            )
            last = len(steps) - 1
            for i, (t, launcher, step_input, output_states) in enumerate(steps):
                launcher(
                    inputs=(input_views[t] if step_input is None else step_input, *states, *weights, *biases),
                    outputs=(*output_states, *(finals if store_final and i == last else no_final_states)),
                )
                states = output_states
            if not store_final:
                for state, final in zip(states, finals):
                    copy(state, final)
        return outputs[-1], self._pack(final_states)
