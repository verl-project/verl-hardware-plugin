# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Pluggable weight-sync abstractions for heterogeneous GPU + TPU rollout samplers.

Separates orchestration (``HeteroWeightSyncManager``: quiesce -> publish -> per-replica
install -> KV cache invalidation -> optional fingerprint verification -> resume) from
the underlying transport (``HeteroWeightSyncBackend``):

* ``hetero-plasma`` (``HeteroPlasmaBackend``): trainer rank 0 publishes the packed HF
  state dict to the Ray object store; GPU and TPU replicas pull and install concurrently.
* ``hetero-raiden`` (``HeteroRaidenBackend``): trainer ranks stage local FSDP2 shards
  into pinned host buffers via ``TpuSyncGpuProducer`` and push directly to TPU samplers
  through ``tpu-sync`` (Raiden) with host retiling; GPU replicas in the same job can
  optionally fall back to a secondary backend.
"""

from __future__ import annotations

import abc
import asyncio
import gc
import logging
import math
import os
import time
from typing import Any

from verl.checkpoint_engine.base import CheckpointEngineManager, CheckpointEngineRegistry, auto_await

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

HETERO_PLASMA_BACKEND = "hetero-plasma"
HETERO_RAIDEN_BACKEND = "hetero-raiden"

# Worker RPCs that install published weights, per backend and sampler kind.
PLASMA_LOAD_RPC = {
    "gpu": "hetero_load_from_registry",
    "tpu": "load_weights_from_ray_registry",
}
RAIDEN_TPU_INIT_RPC = "hetero_raiden_init"
RAIDEN_TPU_LOAD_RPC = "hetero_raiden_receive_and_apply"
FINGERPRINT_RPC = "hetero_weight_fingerprint"

_HETERO_BACKEND_REGISTRY: dict[str, type[HeteroWeightSyncBackend]] = {}


def register_hetero_backend(name: str):
    """Registers a ``HeteroWeightSyncBackend`` implementation by name."""

    def _decorator(cls: type[HeteroWeightSyncBackend]) -> type[HeteroWeightSyncBackend]:
        _HETERO_BACKEND_REGISTRY[name] = cls
        return cls

    return _decorator


def create_hetero_backend(name: str, **kwargs) -> HeteroWeightSyncBackend:
    """Instantiates a registered ``HeteroWeightSyncBackend`` by name."""
    if name not in _HETERO_BACKEND_REGISTRY:
        raise ValueError(
            f"Unknown hetero weight-sync backend '{name}'. Available: {sorted(_HETERO_BACKEND_REGISTRY)}"
        )
    return _HETERO_BACKEND_REGISTRY[name](**kwargs)


def list_hetero_backends() -> list[str]:
    return sorted(_HETERO_BACKEND_REGISTRY)


class HeteroWeightSyncBackend(abc.ABC):
    """Transport-level contract for publishing trainer weights and installing them on replicas."""

    backend_name: str

    @abc.abstractmethod
    async def publish(self, actor_wg: Any, step_key: int, global_steps: int | None) -> dict[str, float]:
        """Publishes or stages trainer weights for ``step_key``."""

    @abc.abstractmethod
    async def install(self, replica: Any, step_key: int) -> dict[str, float]:
        """Installs ``step_key`` weights onto ``replica`` (GPU or TPU)."""

    async def cleanup(self, step_key: int) -> None:
        """Releases any transient transport buffers or registry entries for ``step_key``."""

    async def reference_fingerprints(self, step_key: int, names: list[str]) -> dict[str, tuple[float, float]]:
        """Returns reference ``{name: (sum, sum_sq)}`` fingerprints for optional verification."""
        return {}


@register_hetero_backend(HETERO_PLASMA_BACKEND)
class HeteroPlasmaBackend(HeteroWeightSyncBackend):
    """Ray object-store transport supporting both GPU (vLLM) and TPU (vllm-torchtpu) replicas."""

    backend_name = HETERO_PLASMA_BACKEND

    async def publish(self, actor_wg: Any, step_key: int, global_steps: int | None) -> dict[str, float]:
        from verl_hardware_plugin.accelerators.tpu.weight_sync.ray_checkpoint_engine import get_ray_weight_registry

        t0 = time.perf_counter()
        await asyncio.gather(*actor_wg.update_weights(global_steps=global_steps, mode=self.backend_name))
        registry = get_ray_weight_registry()
        if await registry.get_weights.remote(step_key) is None:
            raise RuntimeError(f"hetero weight sync: trainer published nothing for step_key={step_key}")
        return {"weight_sync/publish_s": time.perf_counter() - t0}

    async def install(self, replica: Any, step_key: int) -> dict[str, float]:
        t0 = time.perf_counter()
        result = await replica.server_handle.collective_rpc.remote(
            method=PLASMA_LOAD_RPC[replica.sampler_kind], args=(step_key,)
        )
        elapsed = time.perf_counter() - t0
        counts = result if isinstance(result, list | tuple) else [result]
        if not any(isinstance(n, int) and n > 0 for n in counts):
            raise RuntimeError(
                f"hetero weight sync: {replica.sampler_kind} replica {replica.replica_rank} loaded no tensor "
                f"for step_key={step_key} (per-worker counts: {result})"
            )
        return {f"weight_sync/{replica.sampler_kind}_load_s": elapsed}

    async def cleanup(self, step_key: int) -> None:
        from verl_hardware_plugin.accelerators.tpu.weight_sync.ray_checkpoint_engine import get_ray_weight_registry

        await get_ray_weight_registry().clear.remote()
        gc.collect()

    async def reference_fingerprints(self, step_key: int, names: list[str]) -> dict[str, tuple[float, float]]:
        from verl_hardware_plugin.accelerators.tpu.hetero.fingerprint import fingerprint_published_weights

        return await asyncio.to_thread(fingerprint_published_weights, step_key, names)


@register_hetero_backend(HETERO_RAIDEN_BACKEND)
class HeteroRaidenBackend(HeteroWeightSyncBackend):
    """GPU-trainer -> TPU-sampler weight sync over Raiden (``tpu-sync``).

    Trainer ranks stage local FSDP2 shards into pinned host memory via ``TpuSyncGpuProducer``
    and push resharded 2-D tensors directly to TPU replicas with host retiling enabled.
    When GPU replicas coexist in the same job, ``gpu_fallback`` (default: ``HeteroPlasmaBackend``)
    services them.
    """

    backend_name = HETERO_RAIDEN_BACKEND

    def __init__(self, gpu_fallback: HeteroWeightSyncBackend | None = None):
        self.gpu_fallback = gpu_fallback

    async def publish(self, actor_wg: Any, step_key: int, global_steps: int | None) -> dict[str, float]:
        t0 = time.perf_counter()
        await asyncio.gather(*actor_wg.update_weights(global_steps=global_steps, mode=self.backend_name))
        metrics = {"weight_sync/publish_s": time.perf_counter() - t0}
        if self.gpu_fallback is not None:
            fb_metrics = await self.gpu_fallback.publish(actor_wg, step_key, global_steps)
            metrics["weight_sync/gpu_fallback_publish_s"] = fb_metrics.get("weight_sync/publish_s", 0.0)
        return metrics

    async def install(self, replica: Any, step_key: int) -> dict[str, float]:
        if replica.sampler_kind == "gpu":
            if self.gpu_fallback is None:
                raise RuntimeError(
                    "hetero-raiden received a GPU replica without a gpu_fallback backend configured."
                )
            return await self.gpu_fallback.install(replica, step_key)
        t0 = time.perf_counter()
        result = await replica.server_handle.collective_rpc.remote(
            method=RAIDEN_TPU_LOAD_RPC, args=(step_key,)
        )
        elapsed = time.perf_counter() - t0
        return {
            "weight_sync/tpu_load_s": elapsed,
            "weight_sync/tpu_raiden_workers": float(len(result) if isinstance(result, list | tuple) else 1),
        }

    async def cleanup(self, step_key: int) -> None:
        if self.gpu_fallback is not None:
            await self.gpu_fallback.cleanup(step_key)


def _register_checkpoint_engines() -> None:
    from verl_hardware_plugin.accelerators.tpu.weight_sync.ray_checkpoint_engine import RayPlasmaCheckpointEngine

    if HETERO_PLASMA_BACKEND not in getattr(CheckpointEngineRegistry, "_registry", {}):

        @CheckpointEngineRegistry.register(HETERO_PLASMA_BACKEND)
        class HeteroPlasmaCheckpointEngine(RayPlasmaCheckpointEngine):
            """Trainer side of ``hetero-plasma``: identical to ``ray-plasma-store`` publisher."""

            async def receive_weights(self, global_steps: int | None = None):
                raise NotImplementedError("hetero-plasma rollout workers pull weights through a worker RPC.")

        globals()["HeteroPlasmaCheckpointEngine"] = HeteroPlasmaCheckpointEngine

    if HETERO_RAIDEN_BACKEND not in getattr(CheckpointEngineRegistry, "_registry", {}):

        @CheckpointEngineRegistry.register(HETERO_RAIDEN_BACKEND)
        class HeteroRaidenCheckpointEngine(RayPlasmaCheckpointEngine):
            """Trainer side of ``hetero-raiden`` (uses ``TpuSyncGpuProducer`` when initialized)."""

            async def receive_weights(self, global_steps: int | None = None):
                raise NotImplementedError("hetero-raiden TPU workers receive weights via tpu-sync worker RPC.")

        globals()["HeteroRaidenCheckpointEngine"] = HeteroRaidenCheckpointEngine


_register_checkpoint_engines()


def compare_fingerprints(
    reference: dict[str, tuple[float, float]],
    observed: dict[str, tuple[float, float]],
    rtol: float = 2e-2,
) -> list[str]:
    """Returns human-readable mismatches between two ``{name: (sum, sum_of_squares)}`` fingerprints."""
    problems = []
    for name, (ref_sum, ref_sq) in reference.items():
        if name not in observed:
            problems.append(f"{name}: missing on sampler")
            continue
        obs_sum, obs_sq = observed[name]
        scale = math.sqrt(max(ref_sq, 1e-12))
        if not math.isclose(obs_sq, ref_sq, rel_tol=rtol):
            problems.append(f"{name}: sum_sq {obs_sq:.6g} != {ref_sq:.6g}")
        if abs(obs_sum - ref_sum) > rtol * scale * 10:
            problems.append(f"{name}: sum {obs_sum:.6g} != {ref_sum:.6g}")
    return problems


def merge_tp_fingerprints(per_rank: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    """Merges per-TP-rank fingerprints of one replica into one fingerprint per parameter."""
    merged: dict[str, list[float]] = {}
    for rank_fp in per_rank:
        if not rank_fp:
            continue
        for name, (s, sq, replicated) in rank_fp.items():
            if name not in merged:
                merged[name] = [s, sq]
            elif not replicated:
                merged[name][0] += s
                merged[name][1] += sq
    return {k: (v[0], v[1]) for k, v in merged.items()}


class HeteroWeightSyncManager(CheckpointEngineManager):
    """Blocking (on-policy) weight sync from one trainer to GPU and TPU replicas.

    Delegates transport mechanics to a pluggable ``HeteroWeightSyncBackend`` so the
    trainer and rollout lifecycle stay independent of whether weights move via Ray
    object store (``hetero-plasma``) or Raiden/tpu-sync (``hetero-raiden``).
    """

    def __init__(
        self,
        config,
        actor_wg,
        replicas,
        verify: str = "first",
        fingerprint_names: list[str] | None = None,
        sync_backend: HeteroWeightSyncBackend | None = None,
    ):
        super().__init__(config=config, actor_wg=actor_wg, replicas=replicas)
        if sync_backend is None:
            has_gpu = any(getattr(r, "sampler_kind", "") == "gpu" for r in replicas)
            kwargs = {}
            if self.backend == HETERO_RAIDEN_BACKEND and has_gpu:
                kwargs["gpu_fallback"] = HeteroPlasmaBackend()
            sync_backend = create_hetero_backend(self.backend, **kwargs)
        self.sync_backend = sync_backend
        self.verify = verify  # "off" | "first" | "every_step"
        self.fingerprint_names = fingerprint_names or []
        self._num_updates = 0

    @auto_await
    async def sleep_replicas(self):
        return

    @auto_await
    async def wake_up_replicas(self):
        return

    @auto_await
    async def wait_for_weight_update(self):
        return

    @auto_await
    async def update_weights(self, global_steps: int | None = None):
        step_key = global_steps if global_steps is not None else 0
        metrics: dict[str, float] = {}
        t0 = time.perf_counter()

        # 1. Quiesce: no request may run across the weight swap.
        await self.abort_replicas()
        t_abort = time.perf_counter()

        # 2. Publish / stage weights from trainer via the configured backend.
        pub_metrics = await self.sync_backend.publish(self.actor_wg, step_key, global_steps)
        metrics.update(pub_metrics)
        t_publish = time.perf_counter()

        # 3. Install weights onto every GPU and TPU replica concurrently.
        install_results = await asyncio.gather(*[self.sync_backend.install(r, step_key) for r in self.replicas])
        for res in install_results:
            for k, v in res.items():
                metrics[k] = max(metrics.get(k, 0.0), v)
        t_load = time.perf_counter()

        # 4. Invalidate KV caches built with old weights and stamp the new step version.
        await asyncio.gather(
            *[r.server_handle.clear_kv_cache.remote() for r in self.replicas],
            *(
                [r.server_handle.set_global_steps.remote(global_steps) for r in self.replicas]
                if global_steps is not None
                else []
            ),
        )

        # 5. Optional weight fingerprint verification.
        if self.verify == "every_step" or (self.verify == "first" and self._num_updates == 0):
            metrics.update(await self.verify_fingerprints(step_key))

        # 6. Cleanup transient buffers and resume rollout generation.
        await self.sync_backend.cleanup(step_key)
        await self.resume_generation_replicas()
        self._num_updates += 1
        metrics.update(
            {
                "weight_sync/abort_s": t_abort - t0,
                "weight_sync/load_all_s": t_load - t_publish,
                "weight_sync/total_s": time.perf_counter() - t0,
            }
        )
        logger.info("hetero weight sync (%s) step %s: %s", self.sync_backend.backend_name, global_steps, metrics)
        return metrics

    async def verify_fingerprints(self, step_key: int) -> dict[str, float]:
        """Compares ``(sum, sum_sq)`` of selected parameters on every replica with reference weights."""
        reference = await self.sync_backend.reference_fingerprints(step_key, self.fingerprint_names)
        if not reference:
            return {}
        failures = {}
        for replica in self.replicas:
            per_rank = await replica.server_handle.collective_rpc.remote(
                method=FINGERPRINT_RPC, args=(list(reference.keys()),)
            )
            observed = merge_tp_fingerprints(per_rank if isinstance(per_rank, list) else [per_rank])
            problems = compare_fingerprints(reference, observed)
            tag = f"{replica.sampler_kind}{replica.replica_rank}"
            if problems:
                failures[tag] = problems
            else:
                logger.info("hetero weight sync verify: %s matches trainer on %d tensors", tag, len(reference))
        if failures:
            raise RuntimeError(f"hetero weight sync verify failed: {failures}")
        return {"weight_sync/verified_tensors": float(len(reference))}
