.. _cuda-graphs:

CUDA Graphs
===========

A training step launches many small kernels: the forward pass of every layer, their adjoints in the backward pass, and
the optimizer update. Launching them one by one from Python, the host overhead often outweighs the GPU work.
`CUDA graphs <https://developer.nvidia.com/blog/cuda-graphs/>`_ remove that overhead: the kernel launches are recorded
once, and the whole sequence is replayed later with a single call.

|warp-nn| is designed so that a full training step (forward, backward and optimizer) can be captured into a single
CUDA graph with Warp's :py:class:`~warp.ScopedCapture`. This section explains how, and why the library is shaped the way
it is (e.g. why operators are modules).

.. seealso::

   Warp's :py:class:`~warp.ScopedCapture` and :py:func:`~warp.capture_launch` for details on CUDA graph capture, and
   |warp-nn|'s :py:class:`~warp_nn.utils.graph.ScopedCapture`, which can be disabled (``enabled=False``).

What a CUDA graph captures
--------------------------

A CUDA graph records **kernels and the memory addresses of their arguments**, not Python code. When replayed:

* Python code is not executed: branches, loops and host-side values are frozen as they were during the capture.
* Kernels read from, and write to, the **same arrays** used during the capture. Rebinding a Python variable to a new
  array has no effect on the graph.
* Arrays referenced by the graph must stay alive (and must not be re-allocated) for as long as the graph is used.

Operations that allocate a new Warp array on every call are therefore unsafe to capture: the arrays allocated
during the capture are referenced by the graph, but nothing keeps them alive once their Python references are dropped.

Why operators are modules
-------------------------

In |warp-nn|, every operation, including element-wise arithmetic (:py:class:`~warp_nn.modules.operators.Add`,
:py:class:`~warp_nn.modules.operators.Mul`...), reductions or transpositions, is a module
(:py:class:`~warp_nn.modules.module.Module`) rather than a function applied to arrays (e.g. ``add(a, b)`` or ``a + b``).
This is what makes the forward and backward passes capturable:

* **Owned and persistent output arrays.** A module allocates its output array on the first call (for each input shape
  and data type), keeps it in its :py:attr:`~warp_nn.modules.module.Module.cache`, and writes into it on subsequent
  calls. The arrays referenced by a captured graph are therefore owned by the modules, and live as long as the model
  does (see :doc:`Cache <../api/utils/cache>`).
* **Stable gradient buffers.** The cached output arrays are allocated with ``requires_grad=True`` (for differentiable
  modules, unless disabled),
  so their gradient arrays are also persistent, and the backward pass recorded by :py:class:`~warp.Tape` can be captured
  as well.
* **Precomputed launches.** Kernels are compiled and their launches are recorded
  (:py:class:`~warp_nn.utils.launch.KernelLauncher`) on the first call, so later calls (and the capture) only bind
  the arguments and launch, with minimal host overhead.

A stateless function, instead, would need to allocate a new output array on every call (not capturable), or share
one output array per shape across all call sites (overwriting results that are still needed by later operations,
or by the backward pass).

Declare the operators used by the forward pass as sub-modules, like any other layer:

.. literalinclude:: ../snippets/cuda_graphs.py
   :start-after: [cuda-graphs-operators-start]
   :end-before: [cuda-graphs-operators-end]

.. warning::

   **Use one module instance per call site.** Because the output array belongs to the module, calling the same
   instance twice in a forward pass (with the same input shape and data type) returns the same array: the second call
   overwrites the result of the first one, and the backward pass computes wrong gradients.

   .. literalinclude:: ../snippets/cuda_graphs.py
      :start-after: [cuda-graphs-reuse-start]
      :end-before: [cuda-graphs-reuse-end]

   This applies to parameter-free modules too (activations, operators...), and to layers with parameters
   (e.g. :py:class:`~warp_nn.modules.layers.Linear`).

Capturing a training step
-------------------------

The following example captures the training step of the :doc:`Basics <basics>` section. The forward pass, the loss
computation, the backward pass and the optimizer step are moved into a function that works on static arrays.
Run the step once outside the capture (warm-up), then capture it, and replay the graph with
:py:func:`~warp.capture_launch`:

.. literalinclude:: ../snippets/cuda_graphs.py
   :start-after: [cuda-graphs-capture-start]
   :end-before: [cuda-graphs-capture-end]

To feed new data, copy it into the arrays used during the capture (e.g. with :py:meth:`~warp.array.assign` or
:py:func:`~warp.copy`) before replaying the graph. Here, ``dataset`` yields host (NumPy) arrays, and each batch is copied into
the captured arrays instead of being passed to the model:

.. literalinclude:: ../snippets/cuda_graphs.py
   :start-after: [cuda-graphs-replay-start]
   :end-before: [cuda-graphs-replay-end]

The forward pass alone (e.g. for inference or for a policy rollout inside a simulation loop) can be captured the same
way.

Optimizers and graphs
^^^^^^^^^^^^^^^^^^^^^

By default, on CUDA devices, optimizers capture their own update into a CUDA graph on the first
:py:meth:`~warp_nn.optimizers.Optimizer.step` call, and replay it afterwards. This speeds up training loops that are
not captured as a whole. When the optimizer step is part of a larger capture (as above), create the optimizer with
``disable_graph=True``.

The same applies to :py:meth:`~warp_nn.optimizers.Optimizer.clip_by_total_norm`, which also captures its own graph by
default: inside a larger capture, call it with ``disable_graph=True``, or give ``max_norm`` to the optimizer's
constructor so that :py:meth:`~warp_nn.optimizers.Optimizer.step` clips the gradients itself.

Rules and pitfalls
------------------

* **Warm up before capturing.** The first call to a module compiles its kernels, allocates its output arrays and
  records its launches. Run the captured code once before the capture.
* **Keep shapes and data types fixed.** Outputs and launches are cached per input shape and data type. A different
  batch size uses other arrays: capture one graph per shape.
* **Capture training and evaluation modes separately.** :py:meth:`~warp_nn.modules.module.Module.train` and
  :py:meth:`~warp_nn.modules.module.Module.eval` select Python-side branches (e.g. dropout launches no kernels in
  evaluation mode), so a graph replays the mode it was captured in.
* **Reuse the same input arrays.** Copy new data into the captured arrays, instead of passing new arrays to the model.
* **Pass contiguous input arrays.** Some modules (e.g. dropout, pooling, normalization and softmax) copy
  non-contiguous inputs (e.g. strided views) into temporary arrays that are not cached. Copy views into persistent
  contiguous arrays before capturing.
* **Re-capture after changes that invalidate the cache.** Moving a module to another device
  (:py:meth:`~warp_nn.modules.module.Module.to`) or clearing the cache (:py:func:`~warp_nn.utils.cache.clear`)
  releases arrays referenced by existing graphs.
* **Do not disable the cache while capturing.** With the cache disabled (:py:func:`~warp_nn.utils.cache.set_enabled`),
  modules allocate new output arrays on every call, which must not be referenced by graphs.
* **Host-side values are frozen.** Values set or passed from Python during the capture (e.g. a learning rate
  given to ``optimizer.step(lr=...)`` inside the captured function) are baked into the graph. Re-capture to change them.
* **Keep the model alive.** The graph references arrays owned by the modules: the model must outlive the graph.
