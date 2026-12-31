# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""``HeteroLLMServerManager``: one verl ``LLMServerManager`` over the TPU and GPU sampler replicas."""

import asyncio
import logging
import os
from copy import deepcopy
from dataclasses import dataclass, field

from omegaconf import DictConfig, OmegaConf, open_dict

from verl.workers.rollout.llm_server import LLMServerManager

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


@dataclass
class SamplerSpec:
    """``num_replicas`` single-host vLLM engines of ``tensor_parallel_size`` devices each."""

    num_replicas: int = 0
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.85


@dataclass
class HeteroSamplerConfig:
    """The ``hetero`` config section."""

    tpu: SamplerSpec = field(default_factory=SamplerSpec)
    gpu: SamplerSpec = field(default_factory=SamplerSpec)


def hetero_sampler_config(config: DictConfig) -> HeteroSamplerConfig:
    """``config.hetero`` merged over the defaults."""
    merged = OmegaConf.merge(OmegaConf.structured(HeteroSamplerConfig), config.get("hetero", None) or {})
    return OmegaConf.to_object(merged)


def ensure_rollout_nnodes(config: DictConfig) -> None:
    """verl asserts ``rollout.nnodes > 0`` (and ``n_gpus_per_node > 0`` in ``separate_async``) for a standalone
    rollout; each sampler kind sets its own size."""
    with open_dict(config):
        config.actor_rollout_ref.rollout.nnodes = max(1, config.actor_rollout_ref.rollout.get("nnodes", 0) or 0)
        config.actor_rollout_ref.rollout.n_gpus_per_node = max(
            1, config.actor_rollout_ref.rollout.get("n_gpus_per_node", 0) or 0
        )


def sampler_rollout_config(rollout_config: DictConfig, spec: SamplerSpec) -> DictConfig:
    """``actor_rollout_ref.rollout`` resized for one sampler kind."""
    cfg = deepcopy(rollout_config)
    with open_dict(cfg):
        cfg.tensor_model_parallel_size = spec.tensor_parallel_size
        cfg.data_parallel_size = 1
        cfg.pipeline_model_parallel_size = 1
        cfg.n_gpus_per_node = spec.tensor_parallel_size
        cfg.nnodes = 1
        cfg.gpu_memory_utilization = spec.gpu_memory_utilization
    return cfg


class HeteroLLMServerManager(LLMServerManager):
    def __init__(self, config: DictConfig, samplers: HeteroSamplerConfig, **kwargs):
        if samplers.tpu.num_replicas + samplers.gpu.num_replicas <= 0:
            raise ValueError("hetero mode needs at least one sampler: set hetero.tpu.num_replicas or hetero.gpu.*")
        self.samplers = samplers
        # Replica classes are chosen per kind in _initialize_llm_servers.
        self.rollout_replica_class = None
        ensure_rollout_nnodes(config)
        super().__init__(config=config, worker_group=None, **kwargs)

    def _sampler_kinds(self) -> list[tuple[str, type, SamplerSpec]]:
        # Imported here: the module imports vLLM.
        from verl_hardware_plugin.accelerators.tpu.hetero.rollout import GPUSamplerReplica, HeteroTPUvLLMReplica

        kinds: list[tuple[str, type, SamplerSpec]] = []
        if self.samplers.tpu.num_replicas > 0:
            kinds.append(("tpu", HeteroTPUvLLMReplica, self.samplers.tpu))
        if self.samplers.gpu.num_replicas > 0:
            kinds.append(("gpu", GPUSamplerReplica, self.samplers.gpu))
        return kinds

    async def _initialize_llm_servers(self, start_rank: int | None = None):
        rank = self.start_rank if start_rank is None else start_rank
        replicas = []
        for kind, replica_cls, spec in self._sampler_kinds():
            cfg = sampler_rollout_config(self.rollout_config, spec)
            for _ in range(spec.num_replicas):
                replica = replica_cls(
                    replica_rank=rank, config=cfg, model_config=self.model_config, gpus_per_node=cfg.n_gpus_per_node
                )
                replica.sampler_kind = kind
                replicas.append(replica)
                rank += 1
        await asyncio.gather(*[replica.init_standalone() for replica in replicas])

        endpoints = [endpoint for replica in replicas for endpoint in replica.get_request_server_endpoints()]
        self.rollout_replicas = replicas
        self.server_addresses = [address for address, _ in endpoints]
        self.server_handles = [handle for _, handle in endpoints]
        if self.rollout_config.get("prometheus", {}).get("enable", False):
            logger.warning("hetero mode does not register its rollout servers with Prometheus")
        logger.info(
            "hetero rollout servers: %s",
            [(r.sampler_kind, r.replica_rank) for r in replicas] + [("addresses", self.server_addresses)],
        )

    def replicas_of(self, kind: str) -> list:
        return [r for r in self.rollout_replicas if getattr(r, "sampler_kind", None) == kind]
