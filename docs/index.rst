|warp-nn|
=========

.. rst-class:: landing-tagline

    Neural Networks for |nvidia-warp|

|warp-nn| is a Warp-native Python library for building, training and running neural networks
for Physical AI: simulation, robotics, control and differentiable computing.
Models are made of Warp arrays and Warp kernels, so they sit right next to your simulation code:
no framework bridge, no host round-trips, and a whole training step can be replayed as a single CUDA graph.

.. container:: landing-buttons

    .. button-ref:: guide/basics
        :ref-type: doc
        :color: primary
        :class: sd-mr-2

        Get started

    .. button-ref:: api/index
        :ref-type: doc
        :color: secondary
        :outline:

        API reference


----

Why |warp-nn|
-------------

.. grid:: 1 2 2 3
    :gutter: 3

    .. grid-item-card:: :octicon:`code` |_2| Warp-native
        :link: guide/basics
        :link-type: doc

        Models are Warp arrays (``wp.array``) and kernels (``wp.kernel``), differentiable with ``wp.Tape`` alongside your own code.

    .. grid-item-card:: :octicon:`zap` |_2| CUDA graph-capturable
        :link: guide/cuda-graphs
        :link-type: doc

        Capture a full training step (forward, backward and optimizer) into a single CUDA graph.

    .. grid-item-card:: :octicon:`package` |_2| ONNX inference on Warp
        :link: api/runtime
        :link-type: doc

        Load an ``.onnx`` model and run it on Warp kernels, with no ``onnxruntime`` dependency.

It all comes with a PyTorch-like API (``nn.Module``, ``nn.Linear``, ``optimizers.Adam``…),
a broad set of :doc:`layers, activations, operators and optimizers <api/index>`, and readable kernels with
:ref:`tunable launch configurations <benchmark-profile>`.

Quickstart
----------

Install |warp-nn| using the next command. See :ref:`installation` for more details.

.. tab-set::

    .. tab-item:: pip

        .. code-block:: bash

            pip install warp-nn

    .. tab-item:: pip (with ONNX)

        .. code-block:: bash

            pip install "warp-nn[onnx]"

    .. tab-item:: From source

        .. code-block:: bash

            git clone https://github.com/NVIDIA/warp-nn.git
            cd warp-nn
            pip install -e .

|br|

Train an MLP, capturing the whole training step in a CUDA graph:

.. literalinclude:: snippets/quickstart.py
    :language: python
    :start-after: [quickstart-start]
    :end-before: [quickstart-end]

Explore
-------

.. grid:: 1 2 2 4
    :gutter: 3

    .. grid-item-card:: :octicon:`book` |_2| User Guide
        :link: guide/index
        :link-type: doc

        Installation, basics and key concepts.

    .. grid-item-card:: :octicon:`list-unordered` |_2| API Reference
        :link: api/index
        :link-type: doc

        Layers, activations, operators, optimizers and runtime.

    .. grid-item-card:: :octicon:`beaker` |_2| Examples
        :link: examples
        :link-type: ref

        End-to-end examples and third-party integrations.

    .. grid-item-card:: :octicon:`graph` |_2| Benchmark & Profile
        :link: benchmark-profile
        :link-type: ref

        Measure and tune kernel performance on your GPU.

Scope
-----

|warp-nn| focuses on **neural networks running inside Warp-based pipelines**.
It is not a general-purpose replacement for PyTorch, JAX or other ML frameworks.
Although the library strives to offer high-performance implementations,
they may not always outperform other highly optimized solutions for NVIDIA GPUs that use
`cuBLAS <https://developer.nvidia.com/cublas>`_ / `cuDNN <https://developer.nvidia.com/cudnn>`_.

.. admonition:: Disclaimer

    |warp-nn| is not part of the ``warp-lang`` package, and it is not maintained by the |nvidia-warp| core team.
    It is a Warp ecosystem library maintained by `@Toni-SM <https://github.com/Toni-SM>`_ /
    `NVIDIA Isaac Sim <https://github.com/isaac-sim>`_. Issues, releases, roadmap,
    and support are managed by the maintainers of this repository.

.. toctree::
    :hidden:

    guide/index
    api/index
    examples/index
