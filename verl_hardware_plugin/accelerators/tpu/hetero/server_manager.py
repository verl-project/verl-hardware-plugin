# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""One ``LLMServerManager`` (and one load balancer) over GPU and TPU vLLM replicas."""

import asyncio
import logging
import os
from copy import deepcopy
from dataclasses import dataclass, field

from omegaconf import DictConfig, OmegaConf, open_dict

from verl.workers.rollout.llm_server import LLMServerManager
from verl_hardware_plugin.accelerators.tpu.hetero.weight_sync import HETERO_PLASMA_BACKEND

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


@dataclass
class SamplerSpec:
    """One kind of sampler: ``num_replicas`` engines of ``tensor_parallel_size`` devices each."""

    num_replicas: int = 0
    tensor_parallel_size: int = 1
    devices_per_node: int = 0
    gpu_memory_utilization: float = 0.85
    max_num_seqs: int = 0  # 0 = keep actor_rollout_ref.rollout.max_num_seqs
    extra_rollout_overrides: dict = field(default_factory=dict)


@dataclass
class HeteroConfig:
    gpu: SamplerSpec = field(default_factory=lambda: SamplerSpec(num_replicas=2, tensor_parallel_size=1))
    tpu: SamplerSpec = field(default_factory=lambda: SamplerSpec(num_replicas=1, tensor_parallel_size=8))
    verify_weights: str = "first"  # off | first | every_step
    weight_sync_backend: str = HETERO_PLASMA_BACKEND  # hetero-plasma | hetero-raiden

    @classmethod
    def from_config(cls, config: DictConfig) -> "HeteroConfig":
        raw = OmegaConf.to_container(config.get("hetero", {}) or {}, resolve=True)
        return cls(
            gpu=SamplerSpec(**{**SamplerSpec(num_replicas=2, tensor_parallel_size=1).__dict__, **raw.get("gpu", {})}),
            tpu=SamplerSpec(**{**SamplerSpec(num_replicas=1, tensor_parallel_size=8).__dict__, **raw.get("tpu", {})}),
            verify_weights=raw.get("verify_weights", "first"),
            weight_sync_backend=raw.get("weight_sync_backend", HETERO_PLASMA_BACKEND),
        )


def sampler_rollout_config(rollout_config: DictConfig, spec: SamplerSpec) -> DictConfig:
    """A copy of ``actor_rollout_ref.rollout`` for one sampler kind."""
    cfg = deepcopy(rollout_config)
    with open_dict(cfg):
        cfg.tensor_model_parallel_size = spec.tensor_parallel_size
        cfg.data_parallel_size = 1
        cfg.pipeline_model_parallel_size = 1
        cfg.n_gpus_per_node = spec.devices_per_node or spec.tensor_parallel_size
        cfg.nnodes = 1
        cfg.gpu_memory_utilization = spec.gpu_memory_utilization
        if spec.max_num_seqs:
            cfg.max_num_seqs = spec.max_num_seqs
        for key, value in spec.extra_rollout_overrides.items():
            OmegaConf.update(cfg, key, value, force_add=True)
    return cfg


class HeteroLLMServerManager(LLMServerManager):
    """Launches GPU replicas (upstream vLLM) and TPU replicas (vllm-torchtpu) behind one global load balancer."""

    def __init__(self, config: DictConfig, hetero: HeteroConfig, **kwargs):
        self.hetero = hetero
        with open_dict(config):
            config.actor_rollout_ref.rollout.nnodes = max(1, config.actor_rollout_ref.rollout.get("nnodes", 0) or 0)
        from verl_hardware_plugin.accelerators.tpu.hetero.rollout import HeteroGPUReplica

        self.rollout_replica_class = HeteroGPUReplica
        super().__init__(config=config, worker_group=None, **kwargs)

    async def _initialize_llm_servers(self, start_rank: int = None):
        from verl_hardware_plugin.accelerators.tpu.hetero.rollout import HeteroGPUReplica, make_tpu_replica_cls

        rank = self.start_rank if start_rank is None else start_rank
        replicas = []

        gpu_cfg = sampler_rollout_config(self.rollout_config, self.hetero.gpu)
        for _ in range(self.hetero.gpu.num_replicas):
            replicas.append(
                HeteroGPUReplica(
                    replica_rank=rank,
                    config=gpu_cfg,
                    model_config=self.model_config,
                    gpus_per_node=gpu_cfg.n_gpus_per_node,
                )
            )
            rank += 1

        if self.hetero.tpu.num_replicas > 0:
            tpu_replica_cls = make_tpu_replica_cls()
            tpu_cfg = sampler_rollout_config(self.rollout_config, self.hetero.tpu)
            for _ in range(self.hetero.tpu.num_replicas):
                replicas.append(
                    tpu_replica_cls(
                        replica_rank=rank,
                        config=tpu_cfg,
                        model_config=self.model_config,
                        gpus_per_node=tpu_cfg.n_gpus_per_node,
                    )
                )
                rank += 1

        if not replicas:
            raise ValueError("hetero: no rollout replica configured (hetero.gpu.num_replicas + hetero.tpu.num_replicas)")

        await asyncio.gather(*[r.init_standalone() for r in replicas])

        self.rollout_replicas = replicas
        self.server_handles = [r.server_handle for r in replicas]
        self.server_addresses = [r.server_address for r in replicas]
        logger.info(
            "HeteroLLMServerManager: %s",
            [(r.sampler_kind, r.replica_rank, r.server_address) for r in replicas],
        )

    def replicas_of(self, kind: str):
        return [r for r in self.rollout_replicas if r.sampler_kind == kind]
