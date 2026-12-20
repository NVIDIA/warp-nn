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

from warp_nn.modules._impl.recurrent_module import RecurrentLayer

from .lstm_cell import _create_kernels


class LSTM(RecurrentLayer):
    _num_gates = 4
    _num_states = 2

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        *,
        num_layers: int = 1,
        bidirectional: bool = False,
        batch_first: bool = True,
        bias: bool = True,
        initialize_parameters: bool = True,
        requires_grad: bool = True,
    ):
        r"""Apply a multi-layer Long Short-Term Memory (LSTM) to an input sequence.

        For each element in the input sequence, each layer computes

        .. math::

            \begin{array}{ll}
                i_t = \sigma(W_{ii} \, x_t + b_{ii} + W_{hi} \, h_{t-1} + b_{hi}) \\
                f_t = \sigma(W_{if} \, x_t + b_{if} + W_{hf} \, h_{t-1} + b_{hf}) \\
                g_t = \tanh(W_{ig} \, x_t + b_{ig} + W_{hg} \, h_{t-1} + b_{hg}) \\
                o_t = \sigma(W_{io} \, x_t + b_{io} + W_{ho} \, h_{t-1} + b_{ho}) \\
                c_t = f_t \odot c_{t-1} + i_t \odot g_t \\
                h_t = o_t \odot \tanh(c_t)
            \end{array}

        where :math:`h_t` and :math:`c_t` are the hidden and cell states at time :math:`t`, :math:`x_t` is the input
        at time :math:`t`
        (the output of the previous layer at time :math:`t` for the second and subsequent layers),
        :math:`h_{t-1}` and :math:`c_{t-1}` are the hidden and cell states of the layer at time :math:`t-1`
        (or the initial hidden and cell states at time :math:`0`), :math:`i_t`, :math:`f_t`, :math:`g_t` and
        :math:`o_t` are the input, forget, cell and output gates,
        :math:`\sigma` is the sigmoid function and :math:`\odot` is the element-wise product.

        If ``bidirectional`` is true, each layer also processes the sequence in reverse order (from the last element
        to the first one) with its own parameters, and the hidden states of both directions are concatenated
        (forward direction first) to form the output of the layer.

        |hr|

        Learnable parameters (where ``k`` is the layer index, and :math:`D = 2` if ``bidirectional`` is true,
        otherwise :math:`D = 1`):

        .. list-table::
            :header-rows: 1

            * -
              - Name
              - Shape
              - Description
            * - :math:`W_{ii}, W_{if}, W_{ig}, W_{io}`
              - ``weight_ih_l{k}``
              - ``(4 * hidden_size, input_size)`` for ``k = 0``, otherwise ``(4 * hidden_size, D * hidden_size)``
              - Input-to-hidden weights of the ``k``-th layer
            * - :math:`W_{hi}, W_{hf}, W_{hg}, W_{ho}`
              - ``weight_hh_l{k}``
              - ``(4 * hidden_size, hidden_size)``
              - Hidden-to-hidden weights of the ``k``-th layer
            * - :math:`b_{ii}, b_{if}, b_{ig}, b_{io}`
              - ``bias_ih_l{k}``
              - ``(4 * hidden_size, 1)``
              - Input-to-hidden bias of the ``k``-th layer. Only if ``bias`` is true
            * - :math:`b_{hi}, b_{hf}, b_{hg}, b_{ho}`
              - ``bias_hh_l{k}``
              - ``(4 * hidden_size, 1)``
              - Hidden-to-hidden bias of the ``k``-th layer. Only if ``bias`` is true

        The parameters of the reverse direction (only if ``bidirectional`` is true) are named the same,
        with the ``_reverse`` suffix (e.g. ``weight_ih_l{k}_reverse``).

        The parameters are initialized from the uniform distribution :math:`u(-k, k)`
        where :math:`k = \frac{1}{\sqrt{\text{hidden\_size}}}`.

        .. note::

            On CUDA, the backward pass (i.e. the gradient computation) of the default (32, 32) tile shape requires
            more shared memory than available on some devices. In that case, create the module with a smaller tile
            shape, e.g. within a ``warp_nn.utils.kernel_config(tile_2d=(16, 16))`` context.

        |hr|

        :param input_size: The number of input features.
        :param hidden_size: The number of hidden features.
        :param num_layers: The number of stacked recurrent layers.
        :param bidirectional: Whether each layer processes the sequence in both directions.
        :param batch_first: Whether the input and output sequences are batch-first,
            ``(batch_size, sequence_length, features)``, rather than sequence-first,
            ``(sequence_length, batch_size, features)``. The layout of the hidden and cell states is not affected.
        :param bias: Whether to include a bias term.
        :param initialize_parameters: Whether to initialize the parameters with their default/initial values.
            If false, the parameters are left as uninitialized memory, and reading them (e.g. during a forward pass)
            before loading their values (e.g. from a state dictionary) is undefined behavior.
        :param requires_grad: Whether the parameters and the cached output arrays of the module require gradients.

        :raises ValueError: If the number of layers is less than 1.
        """
        super().__init__(
            input_size,
            hidden_size,
            create_kernels=_create_kernels,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=batch_first,
            bias=bias,
            initialize_parameters=initialize_parameters,
            requires_grad=requires_grad,
        )

    def __call__(
        self, input: wp.array, hidden: tuple[wp.array, wp.array] | None = None
    ) -> tuple[wp.array, tuple[wp.array, wp.array]]:
        """Forward pass of the module.

        :param input: The input sequence array, with shape ``(batch_size, sequence_length, input_size)``,
            or ``(sequence_length, batch_size, input_size)`` if ``batch_first`` is false.
        :param hidden: A tuple of the initial hidden state and cell state arrays, both with shapes
            ``(D * num_layers, batch_size, hidden_size)``. If not given, they default to zeros.

        :return: A tuple of the output sequence array (the hidden states of the last layer for each element in the
            sequence), with shape ``(batch_size, sequence_length, D * hidden_size)``, or
            ``(sequence_length, batch_size, D * hidden_size)`` if ``batch_first`` is false, and a tuple of the final
            hidden state and cell state arrays (of each layer and direction), both with shapes
            ``(D * num_layers, batch_size, hidden_size)``.

        :raises ValueError: If the shape of the input, hidden state or cell state array is not valid,
            or if the hidden and cell states are not given as a tuple.
        """
        return self._forward(input, hidden)
