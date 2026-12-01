# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Unit tests for heterogeneous GPU + TPU sampler weight-sync abstractions."""

from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from verl_hardware_plugin.accelerators.tpu.hetero.fingerprint import (
    default_fingerprint_names,
    fingerprint_state_items,
)
from verl_hardware_plugin.accelerators.tpu.hetero.gpu_producer import select_params


def _install_verl_stubs(monkeypatch):
    """Installs minimal ``verl.checkpoint_engine.base`` stubs when ``verl`` is not installed."""
    if "verl.checkpoint_engine.base" in sys.modules:
        return
    try:
        import verl.checkpoint_engine.base  # noqa: F401
        return
    except ImportError:
        pass

    verl_mod = types.ModuleType("verl")
    ckpt_pkg = types.ModuleType("verl.checkpoint_engine")
    base_mod = types.ModuleType("verl.checkpoint_engine.base")

    class _FakeRegistry:
        _registry: dict = {}

        @classmethod
        def register(cls, name):
            def _dec(c):
                cls._registry[name] = c
                return c

            return _dec

    class _FakeManager:
        def __init__(self, config, actor_wg, replicas):
            self.config = config
            self.backend = config.backend
            self.actor_wg = actor_wg
            self.replicas = replicas
            self.events: list[str] = []

        async def abort_replicas(self):
            self.events.append("abort")

        async def resume_generation_replicas(self):
            self.events.append("resume")

    def _auto_await(fn):
        return fn

    base_mod.CheckpointEngineRegistry = _FakeRegistry
    base_mod.CheckpointEngineManager = _FakeManager
    base_mod.auto_await = _auto_await

    # Stub ray_checkpoint_engine if ray is absent.
    ray_ckpt_mod_name = "verl_hardware_plugin.accelerators.tpu.weight_sync.ray_checkpoint_engine"
    if ray_ckpt_mod_name not in sys.modules:
        ray_ckpt_mod = types.ModuleType(ray_ckpt_mod_name)
        ray_ckpt_mod.RayPlasmaCheckpointEngine = type("RayPlasmaCheckpointEngine", (), {})
        monkeypatch.setitem(sys.modules, ray_ckpt_mod_name, ray_ckpt_mod)

    monkeypatch.setitem(sys.modules, "verl", verl_mod)
    monkeypatch.setitem(sys.modules, "verl.checkpoint_engine", ckpt_pkg)
    monkeypatch.setitem(sys.modules, "verl.checkpoint_engine.base", base_mod)


def test_select_params_filters_and_sorts():
    named = [
        ("model.layers.0.mlp.down_proj.weight", torch.zeros(1024, 1024, dtype=torch.bfloat16)),
        ("model.layers.0.input_layernorm.weight", torch.zeros(1024, dtype=torch.bfloat16)),
        ("model.embed_tokens.weight", torch.zeros(2048, 512, dtype=torch.bfloat16)),
        ("model.odd.weight", torch.zeros(100, 1024, dtype=torch.bfloat16)),
    ]
    chosen, skipped = select_params(named, world=4, streams_per_rank=8, min_bytes=1 << 20)
    assert [n for n, _ in chosen] == [
        "model.embed_tokens.weight",
        "model.layers.0.mlp.down_proj.weight",
    ]
    assert set(skipped) == {"model.layers.0.input_layernorm.weight", "model.odd.weight"}


def test_fingerprints_and_merge(monkeypatch):
    _install_verl_stubs(monkeypatch)
    from verl_hardware_plugin.accelerators.tpu.hetero.weight_sync import (
        compare_fingerprints,
        merge_tp_fingerprints,
    )

    names = default_fingerprint_names(num_layers=4)
    assert "model.norm.weight" in names
    assert "model.layers.0.self_attn.o_proj.weight" in names
    assert "model.layers.3.mlp.down_proj.weight" in names

    w = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    norm = torch.ones(4, dtype=torch.bfloat16)
    ref = fingerprint_state_items([("model.layers.0.self_attn.o_proj.weight", w), ("model.norm.weight", norm)], names)

    # Simulate TP=2: o_proj sharded across 2 ranks, norm replicated on both.
    s0, sq0 = float(w[:, :2].float().sum()), float((w[:, :2].float() ** 2).sum())
    s1, sq1 = float(w[:, 2:].float().sum()), float((w[:, 2:].float() ** 2).sum())
    ns, nsq = float(norm.float().sum()), float((norm.float() ** 2).sum())
    merged = merge_tp_fingerprints(
        [
            {"model.layers.0.self_attn.o_proj.weight": (s0, sq0, False), "model.norm.weight": (ns, nsq, True)},
            {"model.layers.0.self_attn.o_proj.weight": (s1, sq1, False), "model.norm.weight": (ns, nsq, True)},
        ]
    )
    assert compare_fingerprints(ref, merged) == []
    bad = dict(merged)
    bad["model.norm.weight"] = (ns + 5.0, nsq + 10.0)
    assert compare_fingerprints(ref, bad)


def test_backend_registry_and_manager_lifecycle(monkeypatch):
    _install_verl_stubs(monkeypatch)
    from verl_hardware_plugin.accelerators.tpu.hetero.weight_sync import (
        HETERO_PLASMA_BACKEND,
        HETERO_RAIDEN_BACKEND,
        HeteroWeightSyncBackend,
        HeteroWeightSyncManager,
        create_hetero_backend,
        list_hetero_backends,
    )

    assert HETERO_PLASMA_BACKEND in list_hetero_backends()
    assert HETERO_RAIDEN_BACKEND in list_hetero_backends()
    with pytest.raises(ValueError, match="Unknown hetero weight-sync backend"):
        create_hetero_backend("does-not-exist")

    events: list[str] = []

    class _FakeRemoteFn:
        def __init__(self, tag, return_value=None):
            self.tag = tag
            self.return_value = return_value

        async def remote(self, *args, **kwargs):
            events.append(self.tag)
            return self.return_value

    def _make_replica(kind: str, rank: int):
        handle = SimpleNamespace(
            clear_kv_cache=_FakeRemoteFn(f"clear_kv:{kind}{rank}"),
            set_global_steps=_FakeRemoteFn(f"set_step:{kind}{rank}"),
            collective_rpc=_FakeRemoteFn(f"rpc:{kind}{rank}", return_value=[{"model.norm.weight": (4.0, 4.0, True)}]),
        )
        return SimpleNamespace(sampler_kind=kind, replica_rank=rank, server_handle=handle)

    class _FakeBackend(HeteroWeightSyncBackend):
        backend_name = "fake-hetero"

        async def publish(self, actor_wg, step_key, global_steps):
            events.append(f"publish:{step_key}")
            return {"weight_sync/publish_s": 0.01}

        async def install(self, replica, step_key):
            events.append(f"install:{replica.sampler_kind}{replica.replica_rank}:{step_key}")
            return {f"weight_sync/{replica.sampler_kind}_load_s": 0.02}

        async def cleanup(self, step_key):
            events.append(f"cleanup:{step_key}")

        async def reference_fingerprints(self, step_key, names):
            events.append(f"ref_fp:{step_key}")
            return {"model.norm.weight": (4.0, 4.0)}

    replicas = [_make_replica("gpu", 0), _make_replica("tpu", 1)]
    mgr = HeteroWeightSyncManager(
        config=SimpleNamespace(backend="fake-hetero"),
        actor_wg=None,
        replicas=replicas,
        verify="first",
        fingerprint_names=["model.norm.weight"],
        sync_backend=_FakeBackend(),
    )
    metrics = asyncio.run(mgr.update_weights(global_steps=7))
    assert metrics["weight_sync/verified_tensors"] == 1.0
    assert events[0] == "publish:7"
    assert "install:gpu0:7" in events
    assert "install:tpu1:7" in events
    assert "clear_kv:gpu0" in events and "clear_kv:tpu1" in events
    assert "set_step:gpu0" in events and "set_step:tpu1" in events
    assert events[-1] == "cleanup:7"
    assert mgr.events == ["abort", "resume"]
