User Guide
==========

.. toctree::
    :hidden:

    installation
    basics
    cuda-graphs
    benchmark-profile/index
    changelog

This guide explains how to install |warp-nn|, build and train neural networks with it, and get the most performance
out of it. If you are new to the library, read the sections in order: each one builds on the previous ones.

.. grid:: 1 2 2 2
    :gutter: 3

    .. grid-item-card:: :octicon:`download` |_2| Installation
        :link: installation
        :link-type: doc

        Install |warp-nn| from PyPI or from source, with the optional extras (e.g. ONNX support).

    .. grid-item-card:: :octicon:`rocket` |_2| Basics
        :link: basics
        :link-type: doc

        Define a model, write a loss kernel, record the forward pass on a ``wp.Tape``, and update the parameters
        with an optimizer.

    .. grid-item-card:: :octicon:`zap` |_2| CUDA Graphs
        :link: cuda-graphs
        :link-type: doc

        Capture a whole training step into a single CUDA graph, and learn why operators are modules with persistent
        output arrays.

    .. grid-item-card:: :octicon:`graph` |_2| Benchmark & Profile
        :link: benchmark-profile/index
        :link-type: doc

        Measure the performance of the modules, and inspect their kernels on a timeline.

    .. grid-item-card:: :octicon:`history` |_2| Changelog
        :link: changelog
        :link-type: doc

        Notable changes in each release.

.. seealso::

   The :doc:`API reference <../api/index>` for every layer, activation, operator and optimizer, and the
   :ref:`examples` for end-to-end examples and third-party integrations.
