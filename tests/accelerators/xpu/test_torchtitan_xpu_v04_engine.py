# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""The XPU engine for TorchTitan 0.4 (TrainingEngine API): registration and the pieces that do not need a device."""

import os
import tempfile
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torchtitan.training_engine")
pytest.importorskip("verl")

from verl.workers.engine.base import EngineRegistry  # noqa: E402
from verl_hardware_plugin.accelerators.xpu.engines import torchtitan_xpu_v04 as engine_mod  # noqa: E402


def test_registered_for_xpu_intel(monkeypatch):
    monkeypatch.setenv("VERL_ENGINE_DEVICE", "xpu")
    monkeypatch.setenv("VERL_ENGINE_VENDOR", "intel")
    cls = EngineRegistry.get_engine_cls("language_model", "torchtitan")
    assert cls is engine_mod.TorchTitanXPUV04EngineWithLMHead


def test_derive_model_from_hf_config():
    import importlib

    hf = SimpleNamespace(model_type="qwen3", hidden_size=1024, num_hidden_layers=28, vocab_size=151936)
    name, flavor = engine_mod.derive_torchtitan_name_and_flavor(hf)
    assert name == "qwen3"
    assert flavor in importlib.import_module("torchtitan.models.qwen3").MODEL_FLAVORS


def test_derive_model_rejects_unknown_architecture():
    hf = SimpleNamespace(model_type="not-a-model", hidden_size=1, num_hidden_layers=1, vocab_size=1)
    with pytest.raises(ValueError, match="Cannot derive a torchtitan model"):
        engine_mod.derive_torchtitan_name_and_flavor(hf)


def _pad_size(length, *, cp=1, tp=1, bucket=None):
    """Call the unbound padding rule with a stand-in engine."""
    fake = SimpleNamespace(
        engine_config=SimpleNamespace(pad_to_length=bucket is not None, pad_to_length_bucket=bucket),
        parallelism_context=SimpleNamespace(cp_enabled=cp > 1, cp=cp, sp_enabled=tp > 1, tp=tp),
    )
    return engine_mod.TorchTitanXPUV04Engine._get_packed_pad_size(fake, length)


def test_pad_size_is_zero_without_parallelism():
    assert _pad_size(1752) == 0


def test_pad_size_aligns_to_cp_times_flex_block():
    # the flex all-gather-KV path rejects a packed length that is not divisible by cp * 128
    padded = 1752 + _pad_size(1752, cp=2)
    assert padded % (2 * 128) == 0
    assert padded - 1752 < 2 * 128


def test_pad_size_aligns_to_tp_for_sequence_parallel():
    assert (1753 + _pad_size(1753, tp=2)) % 2 == 0


def test_pad_size_combines_cp_and_tp():
    padded = 1000 + _pad_size(1000, cp=2, tp=2)
    assert padded % 256 == 0 and padded % 2 == 0


def test_graphs_flag_matches_installed_training_config():
    import dataclasses

    from torchtitan.config import TrainingConfig

    fields = {f.name for f in dataclasses.fields(TrainingConfig)}
    assert engine_mod._graphs_flag() in fields


def _gather_vocab_worker(rank, world, init_file, out_queue):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        local = torch.full((3, 4), float(rank + 1), requires_grad=True)
        full = engine_mod._GatherVocab.apply(local, dist.group.WORLD)
        # every rank's loss is identical (replicated across TP), so each rank's weights see grad 1 per element
        weights = torch.arange(full.numel(), dtype=torch.float32).reshape(full.shape)
        (full * weights).sum().backward()
        out_queue.put((rank, full.detach().tolist(), local.grad.tolist(), weights.tolist()))
    finally:
        dist.destroy_process_group()


def test_gather_vocab_concats_forward_and_slices_backward():
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "pg")
        procs = [ctx.Process(target=_gather_vocab_worker, args=(r, 2, init_file, queue)) for r in range(2)]
        for p in procs:
            p.start()
        results = {}
        for _ in range(2):
            rank, full, grad, weights = queue.get(timeout=120)
            results[rank] = (torch.tensor(full), torch.tensor(grad), torch.tensor(weights))
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0
    for rank in (0, 1):
        full, grad, weights = results[rank]
        # forward: [T, V_local * tp], rank 0's columns first
        assert torch.equal(full[:, :4], torch.full((3, 4), 1.0))
        assert torch.equal(full[:, 4:], torch.full((3, 4), 2.0))
        # backward: each rank gets exactly its own slice of the gradient, not a tp-times-scaled sum
        assert torch.equal(grad, weights[:, rank * 4 : (rank + 1) * 4])


def _head_and_reference(calculate_entropy, temperature):
    torch.manual_seed(0)
    head = torch.nn.Linear(8, 32, bias=False)
    hidden = torch.randn(11, 8)
    labels = torch.randint(0, 32, (11,))
    weights = torch.randn(11)

    def run(fn):
        head.zero_grad()
        h = hidden.clone().requires_grad_()
        log_probs, entropy = fn(h)
        loss = (log_probs * weights).sum() + (entropy.sum() if entropy is not None else 0.0)
        loss.backward()
        return log_probs.detach(), None if entropy is None else entropy.detach(), h.grad, head.weight.grad.clone()

    chunked = engine_mod._ChunkedLogProbHead(head.forward, chunk_tokens=4)
    chunked.request = (labels, temperature, calculate_entropy)

    def reference(h):
        dist = torch.distributions.Categorical(logits=head(h) / temperature)
        return dist.log_prob(labels), dist.entropy() if calculate_entropy else None

    return run(chunked), run(reference)


@pytest.mark.parametrize("calculate_entropy", [False, True])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_chunked_head_matches_full_logits(calculate_entropy, temperature):
    got, want = _head_and_reference(calculate_entropy, temperature)
    for g, w in zip(got, want, strict=True):
        assert (g is None and w is None) or torch.allclose(g, w, atol=1e-5)


def test_chunked_head_never_builds_more_than_one_slice():
    seen = []
    head = engine_mod._ChunkedLogProbHead(lambda h: seen.append(h.shape[0]) or h, chunk_tokens=4)
    head.request = (torch.zeros(10, dtype=torch.long), 1.0, False)
    with torch.no_grad():
        log_probs, entropy = head(torch.randn(10, 6))
    assert seen == [4, 4, 2]
    assert log_probs.shape == (10,) and entropy is None


def test_chunked_head_rejects_misuse():
    head = engine_mod._ChunkedLogProbHead(lambda h: h)
    with pytest.raises(RuntimeError, match="without labels"):
        head(torch.randn(2, 3))
    head.request = (torch.zeros(3, dtype=torch.long), 1.0, False)
    with pytest.raises(ValueError, match="labels cover 3"):
        head(torch.randn(2, 3))


def test_eval_reshard_covers_nested_fsdp_modules(monkeypatch):
    import torch.distributed._composable.fsdp as fsdp_pkg

    calls = []

    class FakeFSDP(torch.nn.Module):
        def reshard(self):
            calls.append(self)

    monkeypatch.setattr(fsdp_pkg, "FSDPModule", FakeFSDP)
    root = FakeFSDP()
    root.plain = torch.nn.Linear(1, 1)
    root.inner = FakeFSDP()
    assert engine_mod._reshard_all_fsdp_modules(root) == 2
    assert calls == [root, root.inner]


def test_position_beyond_rope_cache_is_rejected():
    from tensordict import TensorDict

    engine = object.__new__(engine_mod.TorchTitanXPUV04Engine)
    engine._seq_len = 4
    ids = torch.nested.nested_tensor([torch.arange(6)], layout=torch.jagged)
    batch = TensorDict({"input_ids": ids, "position_ids": ids}, batch_size=[1])
    with pytest.raises(ValueError, match="exceeds the RoPE cache length 4"):
        engine.prepare_model_inputs(batch)


def _vocab_parallel_worker(rank, world, init_file, out_queue):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        torch.manual_seed(0)
        logits, labels = torch.randn(9, 12) * 3, torch.randint(0, 12, (9,))
        w1, w2 = torch.randn(9), torch.randn(9)
        full = logits.clone().requires_grad_()
        log_probs, entropy = engine_mod._token_logprobs_and_entropy(full, labels, 0.8, True)
        ((log_probs * w1).sum() + (entropy * w2).sum()).backward()
        local = logits.chunk(world, dim=-1)[rank].clone().requires_grad_()
        got_lp, got_ent = engine_mod._vocab_parallel_logprobs_and_entropy(local, labels, 0.8, True, dist.group.WORLD)
        ((got_lp * w1).sum() + (got_ent * w2).sum()).backward()
        diffs = [
            (got_lp - log_probs).abs().max().item(),
            (got_ent - entropy).abs().max().item(),
            (local.grad - full.grad.chunk(world, dim=-1)[rank]).abs().max().item(),
        ]
        out_queue.put(diffs)
    finally:
        dist.destroy_process_group()


def test_vocab_parallel_logprobs_match_full_vocab():
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target=_vocab_parallel_worker, args=(r, 2, os.path.join(tmp, "pg"), queue)) for r in range(2)
        ]
        for p in procs:
            p.start()
        results = [queue.get(timeout=120) for _ in procs]
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0
    assert max(max(r) for r in results) < 1e-5


def test_derive_model_tells_moe_from_dense():
    sizes = dict(hidden_size=256, num_hidden_layers=8, vocab_size=2048)
    dense = SimpleNamespace(model_type="qwen3", **sizes)
    moe = SimpleNamespace(model_type="qwen3_moe", num_experts=64, **sizes)
    assert engine_mod.derive_torchtitan_name_and_flavor(dense)[1] == "debugmodel"
    assert engine_mod.derive_torchtitan_name_and_flavor(moe)[1] == "debugmodel_moe"


def test_moe_aux_loss_is_disabled():
    import importlib

    from torchtitan.config.parallelism import ParallelismConfig

    module = importlib.import_module("torchtitan.models.qwen3")
    cfg = module.build_model_config("debugmodel_moe", parallelism=ParallelismConfig(), attn_backend="flex")
    assert engine_mod._disable_moe_aux_loss(cfg) == 8
    assert all(router.aux_loss is None for router in engine_mod._moe_router_configs(cfg))


def test_prune_keeps_only_the_newest_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda *a, **k: 0)
    engine = object.__new__(engine_mod.TorchTitanXPUV04Engine)
    engine._saved_checkpoints = []
    paths = [tmp_path / f"global_step_{i}" / f"step-{i}" for i in (1, 2, 3)]
    for path in paths:
        path.mkdir(parents=True)
        engine._prune_checkpoints(str(path), 2)
    assert [path.exists() for path in paths] == [False, True, True]


def test_save_raises_when_nothing_was_written():
    engine = object.__new__(engine_mod.TorchTitanXPUV04Engine)
    engine._is_offload_param = engine._is_offload_optimizer = False
    engine.to = lambda **kwargs: None
    engine.checkpointer = SimpleNamespace(folder=None, save=lambda curr_step: False)
    with pytest.raises(RuntimeError, match="did not write the checkpoint for step 7"):
        engine.save_checkpoint("/tmp/global_step_7/actor", global_step=7)
