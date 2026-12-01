# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""GPU and TPU vLLM rollout replicas that coexist in one verl job driven from a CUDA host."""

import logging
import os

import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from verl.workers.rollout.replica import RolloutMode
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer, vLLMReplica
from verl_hardware_plugin.accelerators.tpu.hetero.worker_extensions import GPU_EXTENSION_CLS, TPU_EXTENSION_CLS

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

# Custom Ray resource advertised by the TPU worker node (ray start --resources='{"tpu_host": 1}').
TPU_HOST_RESOURCE = "tpu_host"


class HeteroGPUvLLMHttpServer(vLLMHttpServer):
    def _get_worker_extension_cls(self) -> str:
        return GPU_EXTENSION_CLS


class HeteroGPUReplica(vLLMReplica):
    """Upstream vLLM on CUDA, with workers supporting hetero weight sync."""

    sampler_kind = "gpu"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(HeteroGPUvLLMHttpServer)

    def _get_server_name_prefix(self) -> str:
        return "hetero_gpu_"


def tpu_actor_env() -> dict[str, str]:
    """Environment of every actor of a TPU replica (and of the vLLM processes they spawn)."""
    modules = os.environ.get("VERL_USE_EXTERNAL_MODULES", "")
    wanted = [m for m in modules.split(",") if m] or []
    if "verl_hardware_plugin" not in wanted:
        wanted.append("verl_hardware_plugin")
    libtpu_args = os.environ.get(
        "VERL_HETERO_LIBTPU_INIT_ARGS",
        "--xla_tpu_use_enhanced_launch_barrier=false --xla_tpu_bf16_emission_mode=PROMOTE_F32",
    )
    return {
        "VERL_PLATFORM": "tpu",
        "VERL_USE_EXTERNAL_MODULES": ",".join(wanted),
        "PJRT_DEVICE": "TPU",
        "VLLM_TARGET_DEVICE": "tpu",
        "VERL_TPU_VLLM_ATTN_FP32_STATS": os.environ.get("VERL_TPU_VLLM_ATTN_FP32_STATS", "1"),
        "LIBTPU_INIT_ARGS": libtpu_args,
        "CUDA_VISIBLE_DEVICES": "",
    }


def tpu_host_chip_count() -> tuple[str, float]:
    """``(node_id, TPU resource)`` of the alive Ray node that advertises ``tpu_host``."""
    hosts = [
        n
        for n in ray.nodes()
        if n.get("Alive") and n.get("Resources", {}).get(TPU_HOST_RESOURCE, 0) > 0
    ]
    if not hosts:
        raise RuntimeError(
            f"No alive Ray node advertises the '{TPU_HOST_RESOURCE}' resource: start the TPU worker with "
            f"ray start --address=<head>:6379 --resources='{{\"{TPU_HOST_RESOURCE}\": 1}}'"
        )
    if len(hosts) > 1:
        logger.warning("Several TPU hosts found; placing one TPU replica per host on the first available")
    node = hosts[0]
    return node["NodeID"], float(node["Resources"].get("TPU", 0))


def make_tpu_replica_cls():
    """Builds the TPU replica class lazily."""
    from verl.checkpoint_engine.base import CheckpointEngineWorker
    from verl_hardware_plugin.accelerators.tpu.rollout.tpu_vllm import TPUvLLMHttpServer, TPUvLLMReplica

    class HeteroTPUvLLMHttpServer(TPUvLLMHttpServer):
        def _get_worker_extension_cls(self) -> str:
            return TPU_EXTENSION_CLS

    class RemoteTPUReplica(TPUvLLMReplica):
        """vLLM + vllm-torchtpu on a remote TPU Ray node, launched from a CUDA driver."""

        sampler_kind = "tpu"

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.server_class = ray.remote(num_cpus=0)(HeteroTPUvLLMHttpServer)
            self._placement_group = None

        def _get_server_name_prefix(self) -> str:
            return "hetero_tpu_"

        async def init_standalone(self, resource_pool=None):
            assert self.nnodes == 1, "hetero MVP supports single-host TPU replicas only"
            self.rollout_mode = RolloutMode.STANDALONE
            node_id, tpu_resource = tpu_host_chip_count()
            bundles = [{"TPU": tpu_resource, TPU_HOST_RESOURCE: 0.001}] + [
                {TPU_HOST_RESOURCE: 0.001} for _ in range(self.world_size - 1)
            ]
            self._placement_group = ray.util.placement_group(
                bundles, strategy="STRICT_PACK", name=f"hetero_tpu_pg_{self.replica_rank}"
            )
            await self._placement_group.ready()

            worker_cls = ray.remote(CheckpointEngineWorker)
            env = tpu_actor_env()

            def _worker_env(rank: int) -> dict[str, str]:
                return {
                    **env,
                    "WORLD_SIZE": str(self.world_size),
                    "RANK": str(rank),
                    "LOCAL_WORLD_SIZE": str(self.world_size),
                    "LOCAL_RANK": str(rank),
                    "MASTER_ADDR": "127.0.0.1",
                    "MASTER_PORT": "29599",
                }

            self.workers = [
                worker_cls.options(
                    num_cpus=0,
                    scheduling_strategy=PlacementGroupSchedulingStrategy(
                        placement_group=self._placement_group, placement_group_bundle_index=i
                    ),
                    runtime_env={"env_vars": _worker_env(i)},
                    name=f"hetero_tpu_worker_{self.replica_rank}_{i}",
                ).remote(rollout_config=self.config, model_config=self.model_config, replica_rank=self.replica_rank)
                for i in range(self.world_size)
            ]
            logger.info(
                "TPU replica %d: %d placeholder workers on node %s (TPU resource %s)",
                self.replica_rank,
                len(self.workers),
                node_id,
                tpu_resource,
            )
            await self.launch_servers()

        def _get_server_env_vars(self, node_ids: list[str]) -> dict[str, str]:
            env = super()._get_server_env_vars(node_ids)
            env.pop("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", None)
            env.pop("NCCL_CUMEM_ENABLE", None)
            return {**env, **tpu_actor_env()}

    return RemoteTPUReplica
