# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""TorchTitan >= 0.4 engine for Intel XPU: the shared engine (``torchtitan_v04``) plus what XPU needs.

Everything Intel specific is here, in ``torchtitan_xpu_v04_workarounds`` or in ``_fsdp2_common``. Import fails on
TorchTitan 0.3.x on purpose; that is the signal for ``torchtitan_xpu.py`` (the 0.3 engine) to be the one that registers.

Use flex attention on torch 2.15. Varlen needs the XPU varlen kernel, which the torch 2.17 nightly has (it matches
Hugging Face there) and torch 2.15 does not.
"""

import logging
import os

from verl.workers.engine.base import EngineRegistry

from . import torchtitan_xpu_v04_workarounds as workarounds
from ._fsdp2_common import force_sum_reduction_on_all_fsdp_modules
from .torchtitan_v04.engine import TorchTitanV04Engine

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_UNSUPPORTED_ATTN_TYPES = {
    "varlen": "needs the XPU varlen kernel (in the torch 2.17 nightly, not in 2.15); otherwise use attn_type=flex",
    "flex_flash": "needs Hopper/Blackwell (CUDA capability >= 9.0); use attn_type=flex",
}


@EngineRegistry.register(model_type="language_model", backend="torchtitan", device="xpu", vendor="intel")
class TorchTitanXPUV04EngineWithLMHead(TorchTitanV04Engine):
    """TorchTitan >= 0.4 engine with an LM head, for Intel XPU."""

    pipeline_comm_cls = workarounds.XPUPipelineComm

    def _before_build(self) -> None:
        attn_type = self.engine_config.attn_type
        if attn_type in _UNSUPPORTED_ATTN_TYPES:
            logger.warning("torchtitan attn_type=%s on XPU: %s", attn_type, _UNSUPPORTED_ATTN_TYPES[attn_type])
        if self.engine_config.pipeline_parallel_size > 1:
            workarounds.disable_per_edge_p2p()
        workarounds.maybe_disable_flex_autotune()

    def _after_parallelize(self, model_parts) -> None:
        n_fsdp = force_sum_reduction_on_all_fsdp_modules(model_parts)
        n_attn = workarounds.register_qkv_dtype_hooks(model_parts)
        logger.info("XPU: SUM reduction on %d FSDP module(s), q/k/v dtype hook on %d attention(s)", n_fsdp, n_attn)

    def _enable_gradient_division(self, model_parts) -> None:
        super()._enable_gradient_division(model_parts)
        workarounds.single_divide_on_all_fsdp_modules(model_parts)
