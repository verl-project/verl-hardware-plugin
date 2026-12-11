# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Sampler replicas of a GPU trainer job: ``HeteroTPUvLLMReplica`` (TPU) and ``GPUSamplerReplica`` (GPU)."""

import os

import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from verl.workers.rollout.replica import RolloutMode
from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer, vLLMReplica
from verl_hardware_plugin.accelerators.tpu.hetero.worker_extensions import GPU_SAMPLER_EXTENSION_CLS
from verl_hardware_plugin.accelerators.tpu.rollout.tpu_vllm import TPUvLLMHttpServer, TPUvLLMReplica

# verl's TPU GRPO recipe flags, unless the driver sets LIBTPU_INIT_ARGS.
DEFAULT_LIBTPU_INIT_ARGS = "--xla_tpu_use_enhanced_launch_barrier=false --xla_tpu_bf16_emission_mode=PROMOTE_F32"
PLACEHOLDER_MASTER_PORT_BASE = 29600
CUDA_DRIVER_ONLY_ENV = ("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", "NCCL_CUMEM_ENABLE")


def tpu_actor_env() -> dict[str, str]:
    """Environment of a HeteroTPUvLLMReplica's actors."""
    modules = [m for m in os.environ.get("VERL_USE_EXTERNAL_MODULES", "").split(",") if m]
    if "verl_hardware_plugin" not in modules:
        modules.append("verl_hardware_plugin")
    return {
        "VERL_PLATFORM": "tpu",
        "VERL_USE_EXTERNAL_MODULES": ",".join(modules),
        "PJRT_DEVICE": "TPU",
        "VLLM_TARGET_DEVICE": "tpu",
        "VERL_TPU_VLLM_ATTN_FP32_STATS": os.environ.get("VERL_TPU_VLLM_ATTN_FP32_STATS", "1"),
        "LIBTPU_INIT_ARGS": os.environ.get("LIBTPU_INIT_ARGS", DEFAULT_LIBTPU_INIT_ARGS),
        "CUDA_VISIBLE_DEVICES": "",
    }


class HeteroTPUvLLMReplica(TPUvLLMReplica):
    """``TPUvLLMReplica`` built by a driver on verl's CUDA platform (a GPU trainer job).

    verl sizes placement groups and worker environments from the driver's platform, so this class redoes only the
    placement for TPU; everything else is ``TPUvLLMReplica``'s.
    """

    async def init_standalone(self, resource_pool=None):
        """One ``{"TPU": 1}`` bundle per rank on one host, as a TPU driver would ask for. The actors ask for no CPU,
        so TPU hosts can join Ray with ``--num-cpus=0``."""
        if resource_pool is not None:
            raise NotImplementedError("HeteroTPUvLLMReplica builds its own placement group")
        if self.nnodes != 1:
            raise NotImplementedError(
                "HeteroTPUvLLMReplica spans one TPU host: set its tensor parallel size to at most the chips of one host"
            )
        self.rollout_mode = RolloutMode.STANDALONE
        kind = "_reward" if self.is_reward_model else "_teacher" if self.is_teacher_model else ""
        self._placement_group = ray.util.placement_group(
            [{"TPU": 1} for _ in range(self.world_size)],
            strategy="STRICT_PACK",
            name=f"hetero_tpu_pg{kind}_{self.replica_rank}{self.name_suffix}",
        )
        await self._placement_group.ready()

        env = tpu_actor_env()
        worker = self.get_ray_class_with_init_args()
        self.workers = [
            worker.cls.options(
                num_cpus=0,
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=self._placement_group, placement_group_bundle_index=rank
                ),
                runtime_env={
                    "env_vars": {
                        **env,
                        # Read by verl's Worker.__init__; no process group is formed.
                        "WORLD_SIZE": str(self.world_size),
                        "RANK": str(rank),
                        "LOCAL_WORLD_SIZE": str(self.world_size),
                        "LOCAL_RANK": str(rank),
                        "MASTER_ADDR": "127.0.0.1",
                        "MASTER_PORT": str(PLACEHOLDER_MASTER_PORT_BASE + self.replica_rank),
                    }
                },
                name=f"hetero_tpu_worker{kind}_{self.replica_rank}_{rank}{self.name_suffix}",
            ).remote(*worker.args, **worker.kwargs)
            for rank in range(self.world_size)
        ]
        self.server_class = ray.remote(num_cpus=0)(TPUvLLMHttpServer)
        await self.launch_servers()

    def _get_server_env_vars(self, node_ids: list[str]) -> dict[str, str]:
        env = super()._get_server_env_vars(node_ids)
        for key in CUDA_DRIVER_ONLY_ENV:
            env.pop(key, None)
        return {**env, **tpu_actor_env()}


class GPUSamplervLLMHttpServer(vLLMHttpServer):
    def _get_worker_extension_cls(self) -> str:
        return GPU_SAMPLER_EXTENSION_CLS


class GPUSamplerReplica(vLLMReplica):
    """Upstream vLLM on the job's GPUs, with the GPU sampler worker extension."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(GPUSamplervLLMHttpServer)

    def _get_server_name_prefix(self) -> str:
        return "gpu_sampler_"
