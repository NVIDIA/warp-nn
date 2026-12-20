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

from .rnn_cell import _create_kernels


class RNN(RecurrentLayer):
    _num_gates = 1
    _num_states = 1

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
        r"""Apply a multi-layer Elman's Recurrent Neural Network (RNN) to an input sequence.

        For each element in the input sequence, each layer computes

        .. math::

            h_t = \tanh(W_{ih} \, x_t + b_{ih} + W_{hh} \, h_{t-1} + b_{hh})

        where :math:`h_t` is the hidden state at time :math:`t`, :math:`x_t` is the input at time :math:`t`
        (the output of the previous layer at time :math:`t` for the second and subsequent layers),
        and :math:`h_{t-1}` is the hidden state of the layer at time :math:`t-1` (or the initial hidden state
        at time :math:`0`).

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
            * - :math:`W_{ih}`
              - ``weight_ih_l{k}``
              - ``(hidden_size, input_size)`` for ``k = 0``, otherwise ``(hidden_size, D * hidden_size)``
              - Input-to-hidden weights of the ``k``-th layer
            * - :math:`W_{hh}`
              - ``weight_hh_l{k}``
              - ``(hidden_size, hidden_size)``
              - Hidden-to-hidden weights of the ``k``-th layer
            * - :math:`b_{ih}`
              - ``bias_ih_l{k}``
              - ``(hidden_size, 1)``
              - Input-to-hidden bias of the ``k``-th layer. Only if ``bias`` is true
            * - :math:`b_{hh}`
              - ``bias_hh_l{k}``
              - ``(hidden_size, 1)``
              - Hidden-to-hidden bias of the ``k``-th layer. Only if ``bias`` is true

        The parameters of the reverse direction (only if ``bidirectional`` is true) are named the same,
        with the ``_reverse`` suffix (e.g. ``weight_ih_l{k}_reverse``).

        The parameters are initialized from the uniform distribution :math:`u(-k, k)`
        where :math:`k = \frac{1}{\sqrt{\text{hidden\_size}}}`.

        |hr|

        :param input_size: The number of input features.
        :param hidden_size: The number of hidden features.
        :param num_layers: The number of stacked recurrent layers.
        :param bidirectional: Whether each layer processes the sequence in both directions.
        :param batch_first: Whether the input and output sequences are batch-first,
            ``(batch_size, sequence_length, features)``, rather than sequence-first,
            ``(sequence_length, batch_size, features)``. The layout of the hidden state is not affected.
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

    def __call__(self, input: wp.array, hidden: wp.array | None = None) -> tuple[wp.array, wp.array]:
        """Forward pass of the module.

        :param input: The input sequence array, with shape ``(batch_size, sequence_length, input_size)``,
            or ``(sequence_length, batch_size, input_size)`` if ``batch_first`` is false.
        :param hidden: The initial hidden state array, with shape ``(D * num_layers, batch_size, hidden_size)``.
            If not given, it defaults to zeros.

        :return: A tuple of the output sequence array (the hidden states of the last layer for each element in the
            sequence), with shape ``(batch_size, sequence_length, D * hidden_size)``, or
            ``(sequence_length, batch_size, D * hidden_size)`` if ``batch_first`` is false, and the final hidden state
            array (of each layer and direction), with shape ``(D * num_layers, batch_size, hidden_size)``.

        :raises ValueError: If the shape of the input or hidden state array is not valid.
        """
        return self._forward(input, hidden)
