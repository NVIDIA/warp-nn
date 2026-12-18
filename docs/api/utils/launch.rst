Launch
======

Launching a kernel with :py:func:`warp.launch` (or :py:func:`warp.launch_tiled`) costs several microseconds of host
time, which dominates the calls of small kernels (e.g. element-wise modules on small batches).

In |warp-nn|, the :py:class:`~warp_nn.utils.launch.KernelLauncher` records the launch (:py:class:`warp.Launch`) once,
and replays it afterwards, binding only the arguments that changed since the previous call. Its owner decides where
to keep it: e.g. modules keep their launchers in the ``"launch"`` group of their cache (see :doc:`cache`),
per input shape and data type.

Example
-------

.. code-block:: python

    import warp as wp
    from warp_nn.utils import KernelLauncher

    @wp.kernel
    def scale_kernel(x: wp.array(dtype=float), scale: float, y: wp.array(dtype=float)):
        i = wp.tid()
        y[i] = x[i] * scale

    x = wp.ones(1024, dtype=wp.float32)
    y = wp.empty_like(x)
    launcher = KernelLauncher(scale_kernel, dim=x.shape, device=x.device)
    launcher(inputs=[x, 2.0], outputs=[y])  # recorded (and launched)
    launcher(inputs=[x, 2.0], outputs=[y])  # replayed, binding nothing
    launcher(inputs=[x, 3.0], outputs=[y])  # replayed, binding the changed scale only

API
^^^

.. autoclass:: warp_nn.utils.launch.KernelLauncher
    :members:
    :special-members: __call__
