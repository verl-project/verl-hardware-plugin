# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""FSDP2 workaround shared by every Intel XPU engine (FSDP, VeOmni, TorchTitan).

These engines wrap the model differently, but all of them end up in PyTorch's ``fully_shard``. Keep this file free of
verl, VeOmni and TorchTitan imports, so any engine can use it.
"""

from collections.abc import Iterable

from torch import nn


def force_sum_reduction_on_all_fsdp_modules(roots: Iterable[nn.Module]) -> int:
    """Make every FSDP2 module under ``roots`` reduce gradients with SUM and then divide; returns how many were set.

    oneCCL has no ``ReduceOp.AVG`` on its scheduler path. It picks that path by itself, for example when ranks share a
    GPU or with ``CCL_ENABLE_SYCL_KERNELS=0``, and AVG then raises or, on some versions, returns wrong values.

    ``fully_shard`` wraps each layer and the root separately and the setting is not recursive, so all of them need it.
    Call this after the model is wrapped.

    oneCCL does not plan to add AVG to that path, so do not wait for a fix.
    REMOVE WHEN: no supported setup reaches the scheduler path, which today includes multi-node runs with
    ``CCL_ENABLE_SYCL_KERNELS=0``. ``single_divide_on_singleton_groups`` in ``torchtitan_xpu_v04_workarounds`` then
    goes too.
    """
    count = 0
    for root in roots:
        for module in root.modules():
            if hasattr(module, "set_force_sum_reduction_for_comms"):
                module.set_force_sum_reduction_for_comms(True)
                count += 1
    return count
