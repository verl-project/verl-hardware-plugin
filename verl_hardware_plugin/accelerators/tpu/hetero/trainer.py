# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""``hetero_sync`` and ``hetero_async``: PPO / GRPO with a GPU trainer and dedicated TPU and/or GPU samplers.

* ``hetero_sync`` (:class:`PPOTrainerHeteroSync`): on-policy sync training subclassing ``PPOTrainerSync``.
* ``hetero_async`` (:class:`PPOTrainerHeteroAsync`): async training subclassing ``PPOTrainerSeparateAsync``,
  overlapping GPU training steps with TPU/GPU rollout generation (``parameter_sync_step``) and non-blocking
  ``return_after_d2h`` weight syncs over ``tpu-sync``.

Weight sync backends: ``tpu-sync`` (TPU samplers only) or ``ray-plasma-store`` (TPU and GPU samplers).
"""

import logging
import os

from omegaconf import DictConfig, open_dict

from verl.checkpoint_engine.base import CheckpointEngineManager
from verl.trainer.ppo.v1.trainer_base import PPOTrainer, register_trainer
from verl.trainer.ppo.v1.trainer_separate_async import HybridEngineMode, PPOTrainerSeparateAsync
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl_hardware_plugin.accelerators.tpu.hetero.server_manager import (
    HeteroLLMServerManager,
    HeteroSamplerConfig,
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


def _validate_hetero_backend(samplers: HeteroSamplerConfig, backend: str | None, mode: str) -> None:
    if samplers.gpu.num_replicas > 0 and backend != RAY_PLASMA_STORE_BACKEND:
        raise ValueError(
            f"{mode} with GPU samplers (hetero.gpu.num_replicas={samplers.gpu.num_replicas}) needs "
            f"checkpoint_engine.backend={RAY_PLASMA_STORE_BACKEND}; GPU samplers cannot receive over {backend}"
        )


@register_trainer("hetero_sync")
class PPOTrainerHeteroSync(PPOTrainerSync):
    """verl's sync trainer with dedicated (not colocated) samplers.

    Like verl's ``separate_async`` trainer, ``_setup`` replaces the base class's server and checkpoint managers.
    """

    _enable_hybrid_replicas = False

    def __init__(self, config: DictConfig):
        self.samplers = hetero_sampler_config(config)
        backend = canonical_backend(config.actor_rollout_ref.rollout.checkpoint_engine.backend)
        _validate_hetero_backend(self.samplers, backend, mode="hetero_sync")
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

    def on_step_end(self):
        super().on_step_end()
        # On-policy sync must wait for any background tpu-sync tail before the next rollout step starts.
        wait = getattr(self.checkpoint_manager, "wait_for_weight_update", None)
        if callable(wait):
            wait()

    def on_sample_end(self):
        # The base hook also sleeps the replicas to free colocated GPUs; dedicated samplers never sleep.
        if self.curr_step_profile:
            self._stop_rollout_profiling()


@register_trainer("hetero_async")
class PPOTrainerHeteroAsync(PPOTrainerSeparateAsync):
    """verl's ``separate_async`` trainer with dedicated TPU and/or GPU samplers.

    Overlaps GPU training steps with TPU/GPU rollout generation (controlled by
    ``trainer.v1.separate_async.parameter_sync_step``). With ``tpu-sync`` and ``return_after_d2h=True`` (default),
    step 1+ weight syncs return as soon as the CUDA trainer finishes D2H staging into pinned host memory, overlapping
    the H2H transfer and TPU rollout install with the next GPU training step.
    """

    _enable_hybrid_replicas = False

    def __init__(self, config: DictConfig):
        self.samplers = hetero_sampler_config(config)
        backend = canonical_backend(config.actor_rollout_ref.rollout.checkpoint_engine.backend)
        _validate_hetero_backend(self.samplers, backend, mode="hetero_async")
        separate_async_cfg = config.trainer.v1.get("separate_async", None)
        hybrid_cfg = separate_async_cfg.get("hybrid_rollout", None) if separate_async_cfg else None
        if hybrid_cfg and hybrid_cfg.get("enable_switch", False):
            raise ValueError(
                "hetero_async does not support trainer.v1.separate_async.hybrid_rollout.enable_switch=True; "
                "dedicated TPU/GPU samplers serve all rollouts"
            )
        with open_dict(config):
            # StreamingDataloaderAsync and downstream verl checks expect trainer_mode == "separate_async".
            config.trainer.v1.trainer_mode = "separate_async"
        ensure_rollout_nnodes(config)
        super().__init__(config)

    def _setup(self):
        # Bypass PPOTrainerSeparateAsync._setup's homogeneous LLMServerManager.create; run PPOTrainer._setup
        # directly and wire HeteroLLMServerManager as the standalone rollout pool.
        PPOTrainer._setup(self)
        self.standalone_server_manager = HeteroLLMServerManager.create(config=self.config, samplers=self.samplers)
        checkpoint_engine_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine)
        self.standalone_checkpoint_manager = CheckpointEngineManager(
            config=checkpoint_engine_config,
            actor_wg=self.actor_rollout_wg,
            replicas=self.standalone_server_manager.get_replicas(),
        )
        self.current_mode = HybridEngineMode.TRAINER
        logger.info(
            "hetero_async ready: %d TPU and %d GPU sampler replica(s), checkpoint engine %s, parameter_sync_step=%d",
            len(self.standalone_server_manager.replicas_of("tpu")),
            len(self.standalone_server_manager.replicas_of("gpu")),
            self.standalone_checkpoint_manager.backend,
            self.config.trainer.v1.separate_async.parameter_sync_step,
        )

    def _get_n_gpus_for_throughput(self) -> int:
        trainer_gpus = self.resource_pool_manager.get_n_gpus()
        rollout_devices = (
            self.samplers.tpu.num_replicas * self.samplers.tpu.tensor_parallel_size
            + self.samplers.gpu.num_replicas * self.samplers.gpu.tensor_parallel_size
        )
        return trainer_gpus + rollout_devices
