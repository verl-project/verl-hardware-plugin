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
        # every rank's loss is identical (the loss is replicated across TP), so each rank's weights see grad 1 per element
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
