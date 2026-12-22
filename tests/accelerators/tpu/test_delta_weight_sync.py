# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Unit tests for Phase 4 delta weight sync (``delta_sync.py``, ``ray_checkpoint_engine.py``, GPU/TPU samplers)."""

import asyncio
import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import ray
import torch
import torch.nn as nn

from verl_hardware_plugin.accelerators.tpu.weight_sync import delta_sync, ray_checkpoint_engine
from verl_hardware_plugin.accelerators.tpu.weight_sync.delta_sync import (
    DELTA_META_KEY,
    DeltaSyncOptions,
    DeltaWeightEncoder,
    check_norm_drift,
    decode_delta_entry,
    encode_tensor_delta,
    get_delta_sync_options,
    is_delta_payload,
)
from verl_hardware_plugin.accelerators.tpu.weight_sync.ray_checkpoint_engine import (
    RayPlasmaCheckpointEngine,
    get_clean_name,
    load_weights_on_worker,
)


def test_delta_sync_options_parsing_and_validation():
    opts = get_delta_sync_options(
        {
            "delta_sync": "true",
            "delta_mode": "sparse_bf16",
            "delta_threshold": "1e-4",
            "delta_topk_ratio": 0.05,
            "delta_max_density": 0.3,
            "delta_full_sync_interval": "15",
            "delta_verify_interval": 5,
            "delta_max_drift_tol": 1e-2,
            "unrelated_key": "ignored",
        }
    )
    assert opts == DeltaSyncOptions(
        delta_sync=True,
        delta_mode="sparse_bf16",
        delta_threshold=1e-4,
        delta_topk_ratio=0.05,
        delta_max_density=0.3,
        delta_full_sync_interval=15,
        delta_verify_interval=5,
        delta_max_drift_tol=1e-2,
    )
    with pytest.raises(ValueError, match="delta_mode"):
        get_delta_sync_options({"delta_mode": "invalid"})
    with pytest.raises(ValueError, match="delta_topk_ratio"):
        get_delta_sync_options({"delta_topk_ratio": 1.5})
    with pytest.raises(ValueError, match="delta_full_sync_interval"):
        get_delta_sync_options({"delta_full_sync_interval": -1})


@pytest.mark.parametrize("mode", ["sparse_bf16", "sparse_int8", "int8"])
def test_encode_decode_tensor_delta_achieves_compression_and_error_feedback(mode):
    torch.manual_seed(0)
    # 64 x 64 = 4096 bf16 elements (8192 raw bytes); 2% changed -> >5x compression for sparse modes.
    base = torch.randn(64, 64, dtype=torch.bfloat16)
    updated = base.clone()
    flat = updated.reshape(-1)
    changed_idx = torch.arange(0, 4096, 50)  # 82 elements (~2%)
    flat[changed_idx] = (flat[changed_idx].float() + 0.25).to(torch.bfloat16)

    opts = DeltaSyncOptions(delta_sync=True, delta_mode=mode, delta_max_density=0.5)
    entry, new_shadow, wire_bytes, sent_nnz = encode_tensor_delta(updated, base, opts)

    raw_bytes = base.numel() * base.element_size()
    assert entry["encoding"] == mode
    assert wire_bytes < raw_bytes
    if mode.startswith("sparse_"):
        assert raw_bytes / wire_bytes >= 5.0
        assert sent_nnz == len(changed_idx)

    decoded, is_full = decode_delta_entry(entry)
    assert not is_full and decoded is not None
    reconstructed = (base.float() + decoded.float()).to(torch.bfloat16)
    # Error feedback: trainer shadow must exactly equal sampler's reconstructed tensor.
    assert torch.equal(new_shadow, reconstructed)
    if mode == "sparse_bf16":
        assert torch.equal(reconstructed, updated)
    else:
        assert torch.allclose(reconstructed.float(), updated.float(), atol=1e-2)


def test_encode_tensor_delta_zero_for_unchanged_and_full_for_small():
    opts = DeltaSyncOptions(delta_sync=True, delta_mode="sparse_int8")
    big = torch.randn(64, 64, dtype=torch.bfloat16)
    entry, shadow, wire_bytes, nnz = encode_tensor_delta(big, big.clone(), opts)
    assert entry["encoding"] == "zero" and wire_bytes == 0 and nnz == 0
    assert decode_delta_entry(entry) == (None, False)

    small = torch.randn(64, dtype=torch.bfloat16)
    entry_s, shadow_s, _, _ = encode_tensor_delta(small + 0.1, small, opts)
    assert entry_s["encoding"] == "full"
    assert torch.equal(shadow_s, small + 0.1)


def test_delta_encoder_periodic_full_resync_and_error_feedback_over_many_steps():
    torch.manual_seed(42)
    opts = DeltaSyncOptions(
        delta_sync=True,
        delta_mode="sparse_int8",
        delta_topk_ratio=0.05,
        delta_full_sync_interval=5,
        delta_verify_interval=2,
    )
    encoder = DeltaWeightEncoder(opts)

    w = {
        "model.layers.0.mlp.down_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(64, dtype=torch.bfloat16),
    }
    sampler_w = {k: torch.zeros_like(v) for k, v in w.items()}

    full_steps = []
    for step in range(11):
        if step > 0:
            # Small RL update on 3% of weights each step.
            delta_mask = torch.rand_like(w["model.layers.0.mlp.down_proj.weight"].float()) < 0.03
            w["model.layers.0.mlp.down_proj.weight"] = (
                w["model.layers.0.mlp.down_proj.weight"].float() + delta_mask.float() * 0.02
            ).to(torch.bfloat16)
            w["model.norm.weight"] = (w["model.norm.weight"].float() + 0.001).to(torch.bfloat16)

        payload, metrics = encoder.encode(
            w.items(),
            step,
            clean_name_fn=get_clean_name,
            pack_full_fn=RayPlasmaCheckpointEngine.pack_weights_to_grouped_dict,
        )
        if not is_delta_payload(payload):
            full_steps.append(step)
            assert metrics["delta_sync/is_full_sync"] == 1.0
            for k, t in ray_checkpoint_engine.iter_published_tensors(payload):
                sampler_w[k] = t.clone()
        else:
            assert metrics["delta_sync/is_full_sync"] == 0.0
            assert metrics["delta_sync/compression_ratio"] > 2.0
            for k, entry in payload["deltas"].items():
                t, is_full = decode_delta_entry(entry)
                if t is None:
                    continue
                if is_full:
                    sampler_w[k] = t.clone()
                else:
                    sampler_w[k] = (sampler_w[k].float() + t.float()).to(sampler_w[k].dtype)

        # On every step, sampler must match trainer shadow bit-for-bit.
        for k in w:
            assert torch.equal(sampler_w[k], encoder._shadow[k])

    # Full resyncs at step 0, 5, 10 (every delta_full_sync_interval=5 steps).
    assert full_steps == [0, 5, 10]


class _FusedRolloutAttention(nn.Module):
    def __init__(self, tp_size: int = 2):
        super().__init__()
        self.qkv_proj = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
        self.qkv_proj.weight.data.zero_()
        self.qkv_proj.tp_size = tp_size
        self.qkv_proj.num_kv_head_replicas = 1
        self.qkv_proj._tpu_weight_flipped = False


class _FusedRolloutModel(nn.Module):
    def __init__(self, tp_size: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleDict({"self_attn": _FusedRolloutAttention(tp_size)})])
        self.norm = nn.LayerNorm(64, elementwise_affine=True, bias=False, dtype=torch.bfloat16)


def test_tpu_worker_applies_fused_tp_sharded_deltas_and_detects_base_mismatch():
    torch.manual_seed(7)
    # q=[64,64], k=[32,64], v=[32,64] -> fused qkv per rank (tp=2) has shape [32+16+16=64, 64].
    q = torch.randn(64, 64, dtype=torch.bfloat16)
    k = torch.randn(32, 64, dtype=torch.bfloat16)
    v = torch.randn(32, 64, dtype=torch.bfloat16)
    norm_w = torch.ones(64, dtype=torch.bfloat16)

    opts = DeltaSyncOptions(delta_sync=True, delta_mode="sparse_bf16", delta_full_sync_interval=10, delta_verify_interval=1)
    encoder = DeltaWeightEncoder(opts)

    models = [_FusedRolloutModel(tp_size=2), _FusedRolloutModel(tp_size=2)]
    states = [SimpleNamespace(), SimpleNamespace()]

    # Step 0: full sync.
    w0 = {
        "layers.0.self_attn.q_proj.weight": q,
        "layers.0.self_attn.k_proj.weight": k,
        "layers.0.self_attn.v_proj.weight": v,
        "norm.weight": norm_w,
    }
    p0, _ = encoder.encode(
        w0.items(), 0, clean_name_fn=get_clean_name, pack_full_fn=RayPlasmaCheckpointEngine.pack_weights_to_grouped_dict
    )
    for rank in (0, 1):
        load_weights_on_worker(models[rank], p0, rank=rank, target_device="cpu", worker_state=states[rank])
        assert states[rank]._delta_last_step == 0

    # Step 1: mutate only q_proj (leaving k_proj and v_proj unchanged -> "zero" siblings!).
    q1 = q.clone()
    q1[0, 0] = (q1[0, 0].float() + 1.5).to(torch.bfloat16)
    q1[40, 3] = (q1[40, 3].float() - 2.0).to(torch.bfloat16)
    norm_w1 = (norm_w.float() + 0.25).to(torch.bfloat16)
    w1 = {
        "layers.0.self_attn.q_proj.weight": q1,
        "layers.0.self_attn.k_proj.weight": k,
        "layers.0.self_attn.v_proj.weight": v,
        "norm.weight": norm_w1,
    }
    p1, m1 = encoder.encode(
        w1.items(), 1, clean_name_fn=get_clean_name, pack_full_fn=RayPlasmaCheckpointEngine.pack_weights_to_grouped_dict
    )
    assert is_delta_payload(p1)
    assert p1["deltas"]["layers.0.self_attn.k_proj.weight"]["encoding"] == "zero"
    assert m1["delta_sync/compression_ratio"] > 10.0

    for rank in (0, 1):
        res = load_weights_on_worker(models[rank], p1, rank=rank, target_device="cpu", worker_state=states[rank])
        assert isinstance(res, dict) and res["status"] == "ok"
        assert states[rank]._delta_last_step == 1

    assert torch.equal(models[0].layers[0]["self_attn"].qkv_proj.weight.data, torch.cat([q1[:32], k[:16], v[:16]], dim=0))
    assert torch.equal(models[1].layers[0]["self_attn"].qkv_proj.weight.data, torch.cat([q1[32:], k[16:], v[16:]], dim=0))
    assert torch.equal(models[0].norm.weight.data, norm_w1)

    # Stale/restarted worker with wrong base_step returns base_mismatch without mutating weights.
    stale_state = SimpleNamespace(_delta_last_step=None)
    mismatch = load_weights_on_worker(models[0], p1, rank=0, target_device="cpu", worker_state=stale_state)
    assert mismatch == {"status": "base_mismatch", "have": None, "need": 0}


def test_update_ray_weights_retries_full_resync_on_base_mismatch(monkeypatch):
    published_steps = []
    resync_calls = []
    attempt_payloads = [
        [{"status": "base_mismatch", "have": None, "need": 0}],
        [4],
    ]

    def fake_update_weights(global_steps=None, mode=None):
        published_steps.append(global_steps)
        return [{"delta_sync/compression_ratio": 10.0 if len(published_steps) == 1 else 1.0}]

    def fake_exec_ce(methods):
        resync_calls.append(methods)
        return None

    fake_registry = SimpleNamespace(
        get_weights=SimpleNamespace(remote=MagicMock(return_value="ref")),
        clear=SimpleNamespace(remote=MagicMock(side_effect=lambda: AsyncMock()())),
    )
    fake_server = SimpleNamespace(
        collective_rpc=SimpleNamespace(remote=MagicMock(side_effect=lambda **kw: AsyncMock(return_value=attempt_payloads.pop(0))())),
        clear_kv_cache=SimpleNamespace(remote=MagicMock(side_effect=lambda: AsyncMock()())),
        set_global_steps=SimpleNamespace(remote=MagicMock(side_effect=lambda *a: AsyncMock()())),
    )
    manager = SimpleNamespace(
        backend="ray-plasma-store",
        actor_wg=SimpleNamespace(
            world_size=2,
            update_weights=fake_update_weights,
            execute_checkpoint_engine=fake_exec_ce,
        ),
        replicas=[SimpleNamespace(server_handle=fake_server)],
        abort_replicas=AsyncMock(),
        resume_generation_replicas=AsyncMock(),
    )

    monkeypatch.setattr(ray, "get_actor", lambda *a, **kw: fake_registry)
    monkeypatch.setattr(ray, "get", lambda x: x)

    metrics = asyncio.run(ray_checkpoint_engine.update_ray_weights(manager, global_steps=3))
    assert published_steps == [3, 3]
    assert resync_calls == [["request_full_resync", "request_full_resync"]]
    assert metrics["delta_sync/resync_retried"] == 1.0


def test_check_norm_drift_flags_excessive_drift():
    ok, drift, worst = check_norm_drift({"a": 10.0, "b": 20.0}, {"a": 10.005, "b": 20.0}, max_rel_tol=1e-3)
    assert ok and drift == pytest.approx(5e-4) and worst == "a"

    ok2, drift2, worst2 = check_norm_drift({"a": 10.0, "b": 20.0}, {"a": 10.0, "b": 21.0}, max_rel_tol=1e-3)
    assert not ok2 and drift2 == pytest.approx(0.05) and worst2 == "b"


def test_sparse_replace_multipage_bit_exact_and_idempotent():
    torch.manual_seed(11)
    # 512 x 512 = 262,144 elements (4 pages of 65,536), exercising multi-page packed uint32 directory.
    base = torch.randn(512, 512, dtype=torch.bfloat16)
    updated = base.clone()
    flat = updated.reshape(-1)
    # Mutate entries across all 4 pages including page boundaries (0, 65535, 65536, 131071, 262143).
    changed_idx = torch.tensor([0, 17, 65535, 65536, 70000, 131071, 131072, 200000, 262143], dtype=torch.int64)
    flat[changed_idx] = (flat[changed_idx].float() + 0.5).to(torch.bfloat16)

    opts = DeltaSyncOptions(delta_sync=True, delta_mode="sparse_replace")
    entry, new_shadow, wire_bytes, sent_nnz = encode_tensor_delta(updated, base, opts, inplace_shadow=False)

    assert entry["encoding"] == "sparse_replace"
    assert "packed" in entry and "page_ends" in entry
    assert len(entry["page_ends"]) == 4
    assert sent_nnz == len(changed_idx)
    assert wire_bytes == len(changed_idx) * 4 + 4 * 4  # 4 bytes/changed element + 4-word page directory
    assert torch.equal(new_shadow, updated)

    # Apply directly in-place onto a copy of base, twice (idempotent like tpu-sync ApplySegment).
    live = base.clone()
    ray_checkpoint_engine._scatter_sparse_replace_into_buf(live, tuple(base.shape), entry, rank=0, is_flipped=False)
    assert torch.equal(live, updated)
    ray_checkpoint_engine._scatter_sparse_replace_into_buf(live, tuple(base.shape), entry, rank=0, is_flipped=False)
    assert torch.equal(live, updated)


def test_sparse_replace_fused_tp_sharded_direct_apply():
    torch.manual_seed(19)
    q = torch.randn(64, 64, dtype=torch.bfloat16)
    k = torch.randn(32, 64, dtype=torch.bfloat16)
    v = torch.randn(32, 64, dtype=torch.bfloat16)
    norm_w = torch.ones(64, dtype=torch.bfloat16)

    opts = DeltaSyncOptions(delta_sync=True, delta_mode="sparse_replace", delta_full_sync_interval=10, delta_verify_interval=1)
    encoder = DeltaWeightEncoder(opts)

    models = [_FusedRolloutModel(tp_size=2), _FusedRolloutModel(tp_size=2)]
    states = [SimpleNamespace(), SimpleNamespace()]

    w0 = {
        "layers.0.self_attn.q_proj.weight": q,
        "layers.0.self_attn.k_proj.weight": k,
        "layers.0.self_attn.v_proj.weight": v,
        "norm.weight": norm_w,
    }
    p0, _ = encoder.encode(
        w0.items(), 0, clean_name_fn=get_clean_name, pack_full_fn=RayPlasmaCheckpointEngine.pack_weights_to_grouped_dict
    )
    for rank in (0, 1):
        load_weights_on_worker(models[rank], p0, rank=rank, target_device="cpu", worker_state=states[rank])

    q1 = q.clone()
    q1[0, 5] = (q1[0, 5].float() + 1.25).to(torch.bfloat16)
    q1[45, 11] = (q1[45, 11].float() - 1.75).to(torch.bfloat16)
    v1 = v.clone()
    v1[20, 7] = (v1[20, 7].float() + 0.75).to(torch.bfloat16)
    norm_w1 = (norm_w.float() + 0.5).to(torch.bfloat16)
    w1 = {
        "layers.0.self_attn.q_proj.weight": q1,
        "layers.0.self_attn.k_proj.weight": k,
        "layers.0.self_attn.v_proj.weight": v1,
        "norm.weight": norm_w1,
    }
    p1, m1 = encoder.encode(
        w1.items(), 1, clean_name_fn=get_clean_name, pack_full_fn=RayPlasmaCheckpointEngine.pack_weights_to_grouped_dict
    )
    assert is_delta_payload(p1)
    assert p1[DELTA_META_KEY]["mode"] == "sparse_replace"
    assert p1["deltas"]["layers.0.self_attn.q_proj.weight"]["encoding"] == "sparse_replace"
    assert p1["deltas"]["layers.0.self_attn.k_proj.weight"]["encoding"] == "zero"
    assert m1["delta_sync/compression_ratio"] > 10.0

    for rank in (0, 1):
        res = load_weights_on_worker(models[rank], p1, rank=rank, target_device="cpu", worker_state=states[rank])
        assert isinstance(res, dict) and res["status"] == "ok" and res["max_rel_drift"] == 0.0

    assert torch.equal(models[0].layers[0]["self_attn"].qkv_proj.weight.data, torch.cat([q1[:32], k[:16], v1[:16]], dim=0))
    assert torch.equal(models[1].layers[0]["self_attn"].qkv_proj.weight.data, torch.cat([q1[32:], k[16:], v1[16:]], dim=0))
    assert torch.equal(models[0].norm.weight.data, norm_w1)

