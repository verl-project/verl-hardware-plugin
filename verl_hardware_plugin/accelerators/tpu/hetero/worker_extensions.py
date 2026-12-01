# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""vLLM worker extensions for heterogeneous GPU + TPU weight sync."""

from __future__ import annotations

import base64
import gc
import logging
import os
import time

import torch

from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

GPU_EXTENSION_CLS = "verl_hardware_plugin.accelerators.tpu.hetero.worker_extensions.HeteroGPUWorkerExtension"
TPU_EXTENSION_CLS = "verl_hardware_plugin.accelerators.tpu.hetero.worker_extensions.HeteroTPUWorkerExtension"

ROW_PARALLEL_SUFFIXES = ("o_proj", "down_proj")


def _fetch_published(step_key: int):
    import ray

    from verl_hardware_plugin.accelerators.tpu.weight_sync.ray_checkpoint_engine import (
        RAY_WEIGHT_REGISTRY_ACTOR_NAME,
        RAY_WEIGHT_REGISTRY_NAMESPACE,
    )

    if not ray.is_initialized():
        ray.init(address="auto", log_to_driver=False)
    registry = ray.get_actor(RAY_WEIGHT_REGISTRY_ACTOR_NAME, namespace=RAY_WEIGHT_REGISTRY_NAMESPACE)
    ref = ray.get(registry.get_weights.remote(step_key))
    if ref is None:
        return None
    if isinstance(ref, list) and len(ref) == 1:
        ref = ref[0]
    return ray.get(ref) if isinstance(ref, ray.ObjectRef) else ref


def _vllm_model(worker):
    inst = worker.worker if getattr(worker, "worker", None) is not None else worker
    if hasattr(inst, "get_model"):
        return inst.get_model()
    return inst.model_runner.model


def _tp_size(worker) -> int:
    inst = worker.worker if getattr(worker, "worker", None) is not None else worker
    return int(inst.vllm_config.parallel_config.tensor_parallel_size)


def _tp_slice_spec(name: str, shape: tuple[int, int], tp_size: int) -> tuple[tuple[int, int], list[int]]:
    rows, cols = shape
    if any(token in name for token in ROW_PARALLEL_SUFFIXES):
        return (rows, cols // tp_size), [1, tp_size]
    return (rows // tp_size, cols), [tp_size, 1]


class _FingerprintMixin:
    def hetero_weight_fingerprint(self, names: list[str]) -> dict:
        from verl_hardware_plugin.accelerators.tpu.hetero.fingerprint import fingerprint_vllm_model

        with torch.no_grad():
            return fingerprint_vllm_model(_vllm_model(self), names, _tp_size(self))


class HeteroGPUWorkerExtension(_FingerprintMixin, vLLMColocateWorkerExtension):
    """GPU vLLM worker: installs published trainer weights via vLLM's ``load_weights``."""

    def hetero_load_from_registry(self, step_key: int) -> int:
        from verl_hardware_plugin.accelerators.tpu.hetero.fingerprint import _clean, iter_published_tensors

        t0 = time.perf_counter()
        state_dict = _fetch_published(step_key)
        if state_dict is None:
            return 0
        t_fetch = time.perf_counter() - t0

        count = 0

        def _weights():
            nonlocal count
            for name, tensor in iter_published_tensors(state_dict):
                count += 1
                yield _clean(name), tensor

        with torch.no_grad():
            _vllm_model(self).load_weights(weights=_weights())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        del state_dict
        gc.collect()
        logger.info(
            "hetero GPU worker: loaded %d tensors for step %s (fetch %.2fs, total %.2fs)",
            count,
            step_key,
            t_fetch,
            time.perf_counter() - t0,
        )
        return count


class HeteroTPUWorkerExtension(_FingerprintMixin, vLLMColocateWorkerExtension):
    """TPU (vllm-torchtpu) worker: adds fingerprinting and Raiden/tpu-sync receive hooks.

    Plasma weight install uses ``load_weights_from_ray_registry``, attached to
    ``TPUWorker`` by ``verl_hardware_plugin`` (not redefined here to avoid vLLM
    duplicate-attribute assertions).
    """

    def hetero_raiden_init(
        self,
        params: list[tuple[str, list[int]]],
        tp_size: int,
        self_ip: str,
        controller_addr: str,
        dst_job: str = "tpu_sampler",
        parallelism: int = 32,
        tiling: str = "host",
    ) -> dict:
        from tpu_sync.api.torch import weight_synchronizer as wsm
        from tpu_sync.rpc import raiden_controller, raiden_service_pb2

        rank = self.rank
        model = _vllm_model(self)
        dev = next(model.parameters()).device
        self._hetero_rx_names = []
        self._hetero_rx_tensors = []
        variables = []
        for idx, (name, shape) in enumerate(params):
            lshape, mesh = _tp_slice_spec(name, tuple(shape), tp_size)
            self._hetero_rx_names.append(name)
            self._hetero_rx_tensors.append(torch.zeros(lshape, dtype=torch.bfloat16, device=dev))
            variables.append(
                raiden_service_pb2.VariableMetadataProto(
                    name=name,
                    shape=list(shape),
                    mesh_shape=mesh,
                    layout=[1, 0],
                    item_size=2,
                    layer_idx=idx,
                    global_shard_indices=[rank],
                )
            )
        torch.accelerator.synchronize()

        self._hetero_ws = wsm.WeightSynchronizer(
            [[t] for t in self._hetero_rx_tensors],
            local_port=0,
            listener_port=0,
            parallelism=parallelism,
            unsafe_skip_buffer_lock=False,
            auto_h2d=False,
            global_shard_indices=[rank],
        )
        self._hetero_ws.test_only_set_skip_tiling([tiling == "skip"] * len(self._hetero_rx_tensors))
        self._hetero_raiden_client = raiden_controller.RaidenControllerClientFacade(
            controller_addr, name_resolver=None
        )
        self._hetero_raiden_client.register_work_unit(
            raiden_controller.RaidenId(dst_job, str(rank), "weights"),
            [f"{self_ip}:{self._hetero_ws.local_port}"],
            f"{self_ip}:{self._hetero_ws.listener_port}",
            variables=variables,
        )
        self._hetero_model_params = dict(model.named_parameters())
        self._hetero_rx_map = dict(zip(self._hetero_rx_names, self._hetero_rx_tensors, strict=True))
        return {"rank": rank, "num_tensors": len(self._hetero_rx_tensors)}

    @torch.no_grad()
    def hetero_raiden_receive_and_apply(self, uuid: int, norms_payload: list | None = None) -> dict:
        t0 = time.perf_counter()
        self._hetero_ws.wait_for_transfer_completion(uuid)
        t1 = time.perf_counter()
        self._hetero_ws.h2d()
        torch.accelerator.synchronize()
        t2 = time.perf_counter()

        mp = self._hetero_model_params
        rx = self._hetero_rx_map
        dev = next(iter(mp.values())).device

        if "model.embed_tokens.weight" in rx and "model.embed_tokens.weight" in mp:
            emb = rx["model.embed_tokens.weight"]
            mp["model.embed_tokens.weight"].data[: emb.shape[0]].copy_(emb)

        layers = sorted(
            {
                int(k.split(".")[2])
                for k in rx
                if k.startswith("model.layers.") and k.endswith(".self_attn.q_proj.weight")
            }
        )
        for idx in layers:
            p = f"model.layers.{idx}"
            q = rx[f"{p}.self_attn.q_proj.weight"]
            k = rx[f"{p}.self_attn.k_proj.weight"]
            v = rx[f"{p}.self_attn.v_proj.weight"]
            qkv_dst = mp[f"{p}.self_attn.qkv_proj.weight"].data
            qw, kw, vw = q.shape[0], k.shape[0], v.shape[0]
            if qkv_dst.shape == (q.shape[1], qw + kw + vw):
                qkv_dst[:, :qw].copy_(q.transpose(0, 1))
                qkv_dst[:, qw : qw + kw].copy_(k.transpose(0, 1))
                qkv_dst[:, qw + kw :].copy_(v.transpose(0, 1))
            else:
                qkv_dst[:qw, :].copy_(q)
                qkv_dst[qw : qw + kw, :].copy_(k)
                qkv_dst[qw + kw :, :].copy_(v)

            o = rx[f"{p}.self_attn.o_proj.weight"]
            o_dst = mp[f"{p}.self_attn.o_proj.weight"].data
            o_dst.copy_(o.transpose(0, 1) if o_dst.shape == (o.shape[1], o.shape[0]) else o)

            g = rx[f"{p}.mlp.gate_proj.weight"]
            u = rx[f"{p}.mlp.up_proj.weight"]
            gu_dst = mp[f"{p}.mlp.gate_up_proj.weight"].data
            gw, uw = g.shape[0], u.shape[0]
            if gu_dst.shape == (g.shape[1], gw + uw):
                gu_dst[:, :gw].copy_(g.transpose(0, 1))
                gu_dst[:, gw:].copy_(u.transpose(0, 1))
            else:
                gu_dst[:gw, :].copy_(g)
                gu_dst[gw:, :].copy_(u)

            d = rx[f"{p}.mlp.down_proj.weight"]
            d_dst = mp[f"{p}.mlp.down_proj.weight"].data
            d_dst.copy_(d.transpose(0, 1) if d_dst.shape == (d.shape[1], d.shape[0]) else d)

        for name, shape, b64 in norms_payload or []:
            if name in mp:
                raw = base64.b64decode(b64)
                t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape)
                mp[name].data.copy_(t.to(dev))

        torch.accelerator.synchronize()
        t3 = time.perf_counter()
        return {"rank": self.rank, "net_s": t1 - t0, "h2d_s": t2 - t1, "apply_s": t3 - t2}
