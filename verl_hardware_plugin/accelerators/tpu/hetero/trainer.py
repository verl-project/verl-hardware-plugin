# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""``hetero_sync``: on-policy PPO / GRPO with a GPU trainer and dedicated TPU and/or GPU samplers.

Weight sync backends: ``tpu-sync`` (TPU samplers only) or ``ray-plasma-store`` (TPU and GPU samplers).
"""

import logging
import os

from omegaconf import DictConfig, open_dict

from verl.checkpoint_engine.base import CheckpointEngineManager
from verl.trainer.ppo.v1.trainer_base import register_trainer
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl_hardware_plugin.accelerators.tpu.hetero.server_manager import (
    HeteroLLMServerManager,
    ensure_rollout_nnodes,
    hetero_sampler_config,
)
from verl_hardware_plugin.accelerators.tpu.weight_sync.weight_sync_backends import (
    RAY_PLASMA_STORE_BACKEND,
    canonical_backend,
)

try:
    from verl.utils.misc.config import omega_conf_to_dataclass
except ImportError:  # verl before the verl.utils reorganization
    from verl.utils.config import omega_conf_to_dataclass

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


@register_trainer("hetero_sync")
class PPOTrainerHeteroSync(PPOTrainerSync):
    """verl's sync trainer with dedicated (not colocated) samplers.

    Like verl's ``separate_async`` trainer, ``_setup`` replaces the base class's server and checkpoint managers.
    """

    _enable_hybrid_replicas = False

    def __init__(self, config: DictConfig):
        self.samplers = hetero_sampler_config(config)
        backend = canonical_backend(config.actor_rollout_ref.rollout.checkpoint_engine.backend)
        if self.samplers.gpu.num_replicas > 0 and backend != RAY_PLASMA_STORE_BACKEND:
            raise ValueError(
                f"hetero_sync with GPU samplers (hetero.gpu.num_replicas={self.samplers.gpu.num_replicas}) needs "
                f"checkpoint_engine.backend={RAY_PLASMA_STORE_BACKEND}; GPU samplers cannot receive over {backend}"
            )
        with open_dict(config):
            # verl checks trainer_mode == "sync" downstream; this class is already selected.
            config.trainer.v1.trainer_mode = "sync"
        # Before the base class builds its (empty) server manager.
        ensure_rollout_nnodes(config)
        super().__init__(config)

    def _setup(self):
        super()._setup()
        self.llm_server_manager = HeteroLLMServerManager.create(config=self.config, samplers=self.samplers)
        # The base class forces backend=naive (colocated); use the configured backend.
        self.checkpoint_manager = CheckpointEngineManager(
            config=omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine),
            actor_wg=self.actor_rollout_wg,
            replicas=self.llm_server_manager.get_replicas(),
        )
        logger.info(
            "hetero_sync ready: %d TPU and %d GPU sampler replica(s), checkpoint engine %s",
            len(self.llm_server_manager.replicas_of("tpu")),
            len(self.llm_server_manager.replicas_of("gpu")),
            self.checkpoint_manager.backend,
        )

    def on_sample_end(self):
        # The base hook also sleeps the replicas to free colocated GPUs; dedicated samplers never sleep.
        if self.curr_step_profile:
            self._stop_rollout_profiling()
