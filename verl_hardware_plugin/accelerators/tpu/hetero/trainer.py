# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""``hetero_sync``: on-policy PPO / GRPO with a GPU trainer and dedicated GPU + TPU samplers."""

import logging
import os

from omegaconf import DictConfig, open_dict

from verl.trainer.ppo.v1.trainer_base import register_trainer
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl_hardware_plugin.accelerators.tpu.hetero.server_manager import HeteroConfig, HeteroLLMServerManager
from verl_hardware_plugin.accelerators.tpu.hetero.weight_sync import HeteroWeightSyncManager

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


@register_trainer("hetero_sync")
class PPOTrainerHeteroSync(PPOTrainerSync):
    _enable_hybrid_replicas = False

    def __init__(self, config: DictConfig):
        self.hetero = HeteroConfig.from_config(config)
        with open_dict(config):
            config.trainer.v1.trainer_mode = "sync"
            ckpt = config.actor_rollout_ref.rollout.checkpoint_engine
            ckpt.backend = self.hetero.weight_sync_backend
            ckpt.custom_backend_module = "verl_hardware_plugin.accelerators.tpu.hetero.weight_sync"
        actor = config.actor_rollout_ref.actor
        if actor.ppo_mini_batch_size != config.data.train_batch_size or actor.get("ppo_epochs", 1) != 1:
            logger.warning(
                "hetero_sync: ppo_mini_batch_size=%s, train_batch_size=%s, ppo_epochs=%s: more than one optimizer "
                "step per rollout batch, so later mini-batches are slightly off-policy.",
                actor.ppo_mini_batch_size,
                config.data.train_batch_size,
                actor.get("ppo_epochs", 1),
            )
        super().__init__(config)

    def _setup(self):
        super()._setup()

        self.llm_server_manager = HeteroLLMServerManager.create(config=self.config, hetero=self.hetero)

        from verl_hardware_plugin.accelerators.tpu.hetero.fingerprint import default_fingerprint_names

        num_layers = int(self.config.actor_rollout_ref.model.get("override_config", {}).get("num_hidden_layers", 0))
        if not num_layers:
            from transformers import AutoConfig

            num_layers = AutoConfig.from_pretrained(
                self.config.actor_rollout_ref.model.path, trust_remote_code=True
            ).num_hidden_layers
        self.checkpoint_manager = HeteroWeightSyncManager(
            config=omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine),
            actor_wg=self.actor_rollout_wg,
            replicas=self.llm_server_manager.get_replicas(),
            verify=self.hetero.verify_weights,
            fingerprint_names=default_fingerprint_names(num_layers),
        )
        logger.info(
            "hetero_sync ready (%s): %d GPU replica(s), %d TPU replica(s)",
            self.hetero.weight_sync_backend,
            len(self.llm_server_manager.replicas_of("gpu")),
            len(self.llm_server_manager.replicas_of("tpu")),
        )

    def _get_n_gpus_for_throughput(self) -> int:
        h = self.hetero
        return (
            self.resource_pool_manager.get_n_gpus()
            + h.gpu.num_replicas * h.gpu.tensor_parallel_size
            + h.tpu.num_replicas * h.tpu.tensor_parallel_size
        )

    def on_init_end(self):
        self._pending_sync_metrics = self.checkpoint_manager.update_weights(self.global_steps) or {}

    def on_step_end(self):
        with marked_timer("update_weights", self.timing_raw, color="red"):
            self._pending_sync_metrics = self.checkpoint_manager.update_weights(self.global_steps) or {}

    def on_sample_end(self):
        if self.curr_step_profile:
            self._stop_rollout_profiling()
