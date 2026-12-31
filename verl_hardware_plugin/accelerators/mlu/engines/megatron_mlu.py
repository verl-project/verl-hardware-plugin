# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Megatron engine for Cambricon MLU devices."""

import logging
import os
import warnings
from dataclasses import replace

from verl.workers.engine.base import EngineRegistry
from verl.workers.engine.megatron.transformer_impl import MegatronEngineWithLMHead, MegatronEngineWithValueHead

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@EngineRegistry.register(model_type="language_model", backend="megatron", device="mlu", vendor="cambricon")
class MegatronMLUEngineWithLMHead(MegatronEngineWithLMHead):
    """Megatron Engine for Cambricon MLU with CNCL communication backend."""

    fixed_thd_tokens = None

    def initialize(self):
        cfg = self.engine_config
        overrides = dict(cfg.override_transformer_config)
        # Consume the plugin option before Megatron builds its TransformerConfig.
        option = "enable_thd_padding_to_max_len"
        if option in overrides:
            enabled = overrides.pop(option)
            cfg = replace(cfg, override_transformer_config=overrides)
            if enabled:
                if not cfg.use_remove_padding or cfg.dynamic_context_parallel or cfg.pad_to_length:
                    raise ValueError("Fixed THD padding requires packed inputs, static CP and bucket padding disabled")
                budget = cfg.infer_max_token_len_per_gpu if cfg.forward_only else cfg.max_token_len_per_gpu
                if (budget or 0) <= 0:
                    raise ValueError("Fixed THD padding requires a positive token budget per GPU")
                self.fixed_thd_tokens = budget * cfg.context_parallel_size
                cfg = replace(cfg, pad_to_length=True, pad_to_length_bucket=self.fixed_thd_tokens)
            self.engine_config = cfg
        super().initialize()
        logger.info("MegatronMLUEngineWithLMHead initialized for MLU")

    def forward_step(self, batch_iter, model, logits_processor_func, postprocess_micro_batch_func):
        if self.fixed_thd_tokens is None:
            return super().forward_step(batch_iter, model, logits_processor_func, postprocess_micro_batch_func)

        from verl.workers.engine.megatron.models.util import get_thd_quant_align_size, preprocess_thd_engine
        from verl.workers.engine.megatron.utils.megatron_utils import unwrap_model

        cfg = self.engine_config
        # The base forward_step reads the bucket before prepare_model_inputs.
        batch = next(batch_iter)
        ids = batch["input_ids"]
        if not ids.is_nested:
            raise ValueError("Fixed THD padding requires nested input_ids")
        cp = cfg.context_parallel_size
        layout = self._get_context_parallel_layout(unwrap_model(model))
        align = cfg.tensor_model_parallel_size * cp * (2 if cp > 1 and layout == "zigzag" else 1)
        target = self.fixed_thd_tokens
        if target % align or not 0 < ids.values().shape[0] <= target:
            raise ValueError(f"Fixed THD target {target} is incompatible with the input length or TP/CP alignment")
        quant = get_thd_quant_align_size(self.tf_config)
        window = getattr(self.tf_config, "csa_window_size", None) if layout == "contiguous" else None
        if quant or window or (align > 1 and ids.shape[0] > 1):
            # Ask verl for the actual boundaries without allocating packed tokens, labels or positions.
            _, packed, _ = preprocess_thd_engine(
                ids,
                pre_process=False,
                cp_layout=layout,
                quant_align_size=quant,
                min_local_rows=window,
                pad_to_length_bucket=target,
            )
            rows = int(packed.cu_seqlens_q_padded[-1])
            if rows != target:
                warnings.warn("THD overflow. Skipping bucket padding for this micro-batch.", stacklevel=2)
                self.engine_config = replace(cfg, pad_to_length=False)
        try:
            return super().forward_step(iter((batch,)), model, logits_processor_func, postprocess_micro_batch_func)
        finally:
            self.engine_config = cfg


@EngineRegistry.register(model_type="value_model", backend="megatron", device="mlu", vendor="cambricon")
class MegatronMLUEngineWithValueHead(MegatronEngineWithValueHead):
    """Megatron Engine for Cambricon MLU value model training."""

    def initialize(self):
        super().initialize()
        logger.info("MegatronMLUEngineWithValueHead initialized for MLU")
