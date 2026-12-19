# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""TorchTitan engine for Intel XPU devices.

verl's stock ``TorchTitanEngineWithLMHead`` is registered for ``cuda`` and ``npu`` only, so on an Intel GPU
``model_engine=torchtitan`` fails with "No engine registered for device='xpu'". This module registers a
thin subclass for ``(xpu, intel)``. Nothing in verl core is changed or patched.

What the subclass adds:

- Registration for ``device="xpu", vendor="intel"``.
- The oneCCL ReduceOp.AVG workaround that ``fsdp_xpu.py`` applies to verl's own FSDP2 engine. TorchTitan
  builds its FSDP2 wrappers inside its own ``parallelize`` functions, so ``set_force_sum_reduction_for_comms``
  has to be applied to every FSDP2 module of ``self.module`` (a list of model parts) after the stock
  ``initialize()`` has built them.
- A forward pre-hook on every TorchTitan ``FlexAttention`` module that casts q and k to v's dtype. On XPU the
  Qwen3 q/k-norm leaves q and k in fp32 while v is bf16, and FlexAttention's backward rejects mixed dtypes
  ("Backward pass with mixed query, key, and value dtype is not supported"). The hook is registered on the
  modules, so no TorchTitan code is patched.
- A startup warning when ``attn_type`` is one that cannot work off CUDA (``varlen`` needs FA2/FA3,
  ``flex_flash`` needs Hopper/Blackwell).

Pinned to the TorchTitan version that verl's ``torchtitan`` extra pins (0.3.0 at the time of writing).
"""

import logging
import os

from verl.workers.engine.base import EngineRegistry
from verl.workers.engine.torchtitan.transformer_impl import TorchTitanEngineWithLMHead

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# Attention backends of the TorchTitan engine that need a CUDA-only kernel.
_CUDA_ONLY_ATTN_TYPES = {
    "varlen": "uses FA2/FA3, which Intel XPU does not have; use attn_type=flex",
    "flex_flash": "needs Hopper/Blackwell (CUDA capability >= 9.0); use attn_type=flex",
}


def _force_sum_reduction_on_all_fsdp_modules(model_parts) -> int:
    """Enable force-sum reduction on every FSDP2 module of every model part.

    ``fully_shard`` wraps each transformer block and the root separately, and each wrapper has its own
    communication group that defaults to ``ReduceOp.AVG``, so all of them need the setting. Returns the
    number of modules changed.
    """
    count = 0
    for part in model_parts:
        for module in part.modules():
            if hasattr(module, "set_force_sum_reduction_for_comms"):
                module.set_force_sum_reduction_for_comms(True)
                count += 1
    return count


def _align_qkv_dtype_pre_hook(module, args, kwargs):
    """Cast q and k to v's dtype before a FlexAttention forward (positional q, k, v)."""
    if len(args) >= 3:
        q, k, v = args[:3]
        if q.dtype != v.dtype or k.dtype != v.dtype:
            args = (q.to(v.dtype), k.to(v.dtype), v) + tuple(args[3:])
    return args, kwargs


def _register_qkv_dtype_hooks(model_parts) -> int:
    """Register the q/k/v dtype hook on every FlexAttention module; returns how many were hooked."""
    count = 0
    for part in model_parts:
        for module in part.modules():
            if type(module).__name__ == "FlexAttention":
                module.register_forward_pre_hook(_align_qkv_dtype_pre_hook, with_kwargs=True)
                count += 1
    return count


@EngineRegistry.register(model_type="language_model", backend="torchtitan", device="xpu", vendor="intel")
class TorchTitanXPUEngineWithLMHead(TorchTitanEngineWithLMHead):
    """TorchTitan engine for Intel XPU (xccl): the stock engine plus the oneCCL AVG workaround."""

    def __init__(self, model_config, engine_config, optimizer_config, checkpoint_config):
        attn_type = getattr(engine_config, "attn_type", None)
        if attn_type in _CUDA_ONLY_ATTN_TYPES:
            logger.warning("torchtitan attn_type=%s on XPU: %s", attn_type, _CUDA_ONLY_ATTN_TYPES[attn_type])
        super().__init__(model_config, engine_config, optimizer_config, checkpoint_config)
        logger.info("TorchTitanXPUEngineWithLMHead initialized")

    def initialize(self):
        """Build the model with TorchTitan, then force sum-based gradient reduction on every FSDP2 module."""
        super().initialize()
        parts = self.module if isinstance(self.module, (list, tuple)) else [self.module]
        count = _force_sum_reduction_on_all_fsdp_modules(parts)
        logger.info("Enabled force_sum_reduction_for_comms on %d FSDP module(s) for XPU", count)
        hooked = _register_qkv_dtype_hooks(parts)
        logger.info("Registered the q/k/v dtype alignment hook on %d FlexAttention module(s)", hooked)
