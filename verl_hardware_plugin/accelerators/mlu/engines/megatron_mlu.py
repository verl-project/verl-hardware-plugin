# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Megatron engine for Cambricon MLU devices."""

import logging
import os

from verl.workers.engine.base import EngineRegistry
from verl.workers.engine.megatron.transformer_impl import MegatronEngineWithLMHead, MegatronEngineWithValueHead

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@EngineRegistry.register(model_type="language_model", backend="megatron", device="mlu", vendor="cambricon")
class MegatronMLUEngineWithLMHead(MegatronEngineWithLMHead):
    """Megatron Engine for Cambricon MLU with CNCL communication backend."""

    def initialize(self):
        super().initialize()
        tf_config = getattr(self, "tf_config", None)
        if getattr(tf_config, "overlap_moe_expert_parallel_comm", False) and not self.engine_config.forward_only:
            from verl.utils.megatron_utils import unwrap_model

            # Combined 1F1B looks up the method on the outer model before calling forward_step.
            for chunk in self.module:
                model = unwrap_model(chunk)
                lm = getattr(model, "language_model", model)
                for target in (model, lm):
                    if not callable(getattr(target, "build_schedule_plan", None)):
                        raise RuntimeError(
                            f"MLU SFT EP overlap requires {type(target).__name__}.build_schedule_plan. "
                            "Check the Megatron Core/Bridge versions or disable overlap_moe_expert_parallel_comm."
                        )
        logger.info("MegatronMLUEngineWithLMHead initialized for MLU")

    def forward_step(
        self, batch_iter, model, logits_processor_func, postprocess_micro_batch_func, return_schedule_plan=False
    ):
        if not return_schedule_plan:
            return super().forward_step(batch_iter, model, logits_processor_func, postprocess_micro_batch_func)

        try:
            from verl.models.mcore.util import get_thd_quant_align_size, postprocess_thd_engine, preprocess_thd_engine
            from verl.utils.device import get_device_id
            from verl.utils.megatron_utils import unwrap_model
            from verl.workers.utils.losses import sft_loss
        except ImportError as exc:
            raise RuntimeError(
                f"MLU SFT EP overlap could not load the required verl APIs: {exc}. "
                "Check the verl installation or disable overlap_moe_expert_parallel_comm."
            ) from exc

        cfg = self.engine_config
        if (
            getattr(logits_processor_func, "func", logits_processor_func) is not sft_loss
            or (cfg.tensor_model_parallel_size, cfg.pipeline_model_parallel_size, cfg.context_parallel_size)
            != (1, 1, 1)
            or not cfg.use_remove_padding
            or cfg.use_fused_kernels
            or cfg.dynamic_context_parallel
            or self.enable_routing_replay
            or self.model_config.mtp.enable
        ):
            raise NotImplementedError("EP overlap supports packed text SFT with TP=PP=CP=1 and the standard head")

        batch = next(batch_iter).to(get_device_id())
        inputs = self.prepare_model_inputs(batch)
        ids = inputs["input_ids"]
        if not ids.is_nested or inputs["multi_modal_inputs"]:
            raise NotImplementedError("SFT EP overlap requires packed text inputs")

        model = unwrap_model(model)
        lm = getattr(model, "language_model", model)
        packing = {
            "quant_align_size": get_thd_quant_align_size(lm.config),
            "pad_to_length_bucket": cfg.pad_to_length_bucket if cfg.pad_to_length else None,
        }
        packed_ids, packed, positions = preprocess_thd_engine(ids, **packing)
        labels = preprocess_thd_engine(ids, need_roll=True, **packing)[0]
        if lm is not model:
            from verl.models.mcore import util as mcore_util

            # CP=1 skips rotary CP slicing, so packed text needs no persistent is_thd_format override.
            if not mcore_util.accepts_packed_thd_vlm_inputs(model):
                raise NotImplementedError("SFT EP overlap requires a VLM that supports packed mRoPE")
            position_ids = batch.get("position_ids")
            if mcore_util.is_mrope_position_ids(position_ids):
                _, _, positions = mcore_util.preprocess_vlm_thd_engine(
                    model, ids, packed_ids, packed, position_ids, self.model_config.tokenizer.pad_token_id, **packing
                )
            else:
                positions = positions.unsqueeze(0).expand(3, -1, -1).contiguous()

        def loss_func(token_loss):
            log_probs = postprocess_thd_engine(-token_loss, packed, ids, ids.shape[0])
            return postprocess_micro_batch_func({"log_probs": log_probs}, data=batch)

        plan = lm.build_schedule_plan(
            input_ids=packed_ids, position_ids=positions, attention_mask=None, labels=labels, packed_seq_params=packed
        )
        return plan, loss_func


@EngineRegistry.register(model_type="value_model", backend="megatron", device="mlu", vendor="cambricon")
class MegatronMLUEngineWithValueHead(MegatronEngineWithValueHead):
    """Megatron Engine for Cambricon MLU value model training."""

    def initialize(self):
        super().initialize()
        logger.info("MegatronMLUEngineWithValueHead initialized for MLU")
