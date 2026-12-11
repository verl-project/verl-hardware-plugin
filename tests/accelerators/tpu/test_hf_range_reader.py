# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""CPU tests for the HF safetensors reader of torchtitan's initial load (range plans, fused-tensor split, twins)."""

import math
import os
import random

import pytest
import torch
from safetensors.torch import save_file

from tests.accelerators.tpu import hf_load_testutil as tu
from verl_hardware_plugin.accelerators.tpu.engines import hf_range_reader


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_read_item_blocks_match_slicing(tmp_path, dtype):
    tensors = {"a": torch.randn(8, 3, 5).to(dtype), "b": torch.randn(6, 4).to(dtype), "c": torch.randn(7).to(dtype)}
    path = str(tmp_path / "x.safetensors")
    save_file(tensors, path)
    header, start = hf_range_reader._header(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        cases = [
            ("a", [2, 0, 0], [4, 3, 5]),  # dim-0 block: one contiguous pread
            ("a", [0, 1, 0], [8, 2, 5]),  # not a dim-0 block: strided runs (or a covering block)
            ("b", [0, 0], [6, 4]),
            ("c", [3], [2]),
            ("a", [8, 0, 0], [0, 3, 5]),  # empty block
        ]
        for name, offsets, lengths in cases:
            got = hf_range_reader.read_item(fd, header, start, name, offsets, lengths)
            want = tensors[name][tuple(slice(o, o + n) for o, n in zip(offsets, lengths, strict=False))]
            assert got.dtype == dtype and torch.equal(got, want), (name, offsets, lengths)
    finally:
        os.close(fd)


def test_dcp_load_through_range_reader(tmp_path):
    """dcp.load() with the range reader fills a state dict exactly like the HF checkpoint (single process)."""
    import json

    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import HuggingFaceStorageReader

    tensors = {"w": torch.randn(6, 4).to(torch.bfloat16), "v": torch.randn(5).to(torch.bfloat16)}
    save_file({"w": tensors["w"]}, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file({"v": tensors["v"]}, str(tmp_path / "model-00002-of-00002.safetensors"))
    index = {
        "metadata": {},
        "weight_map": {"w": "model-00001-of-00002.safetensors", "v": "model-00002-of-00002.safetensors"},
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    state = {k: torch.zeros_like(v) for k, v in tensors.items()}
    reader = hf_range_reader.make_range_read_hf_storage_reader(HuggingFaceStorageReader, str(tmp_path), threads=4)
    dcp.load(state, storage_reader=reader, no_dist=True)
    for k, v in tensors.items():
        assert torch.equal(state[k], v), k


def test_use_threaded_hf_reader_forwards_extra_adapter_kwargs(tmp_path):
    """``_use_threaded_hf_reader`` forwards extra args/kwargs (e.g. upstream torchtitan ``thread_count``)."""
    from types import SimpleNamespace

    from torch.distributed.checkpoint import HuggingFaceStorageReader

    from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import _use_threaded_hf_reader

    seen = []

    def _orig_get_reader(path: str, from_quantized: bool = False, *, thread_count: int | None = None):
        seen.append((path, from_quantized, thread_count))
        return HuggingFaceStorageReader(path)

    checkpointer = SimpleNamespace(sd_adapter=SimpleNamespace(get_hf_storage_reader=_orig_get_reader))
    _use_threaded_hf_reader(checkpointer)
    got = checkpointer.sd_adapter.get_hf_storage_reader(str(tmp_path), False, thread_count=8)
    assert seen == [(str(tmp_path), False, 8)]
    assert type(got).__name__ == "RangeReadHFStorageReader"


def test_read_metadata_matches_torch(tmp_path):
    """The parallel-header ``read_metadata`` describes the checkpoint exactly like torch's reader."""
    from torch.distributed.checkpoint import HuggingFaceStorageReader

    tu.write_hf_checkpoint(str(tmp_path), tu.ground_truth())
    ours = hf_range_reader.make_range_read_hf_storage_reader(HuggingFaceStorageReader, str(tmp_path), 2)
    want = HuggingFaceStorageReader(str(tmp_path)).read_metadata()
    got = ours.read_metadata()
    assert got.state_dict_metadata == want.state_dict_metadata
    assert got.storage_data == want.storage_data


@pytest.mark.parametrize("request_cost", [0, 2 << 20, 1 << 40])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.int8, torch.bool])
def test_plan_box_random_boxes_match_slicing(tmp_path, request_cost, dtype, monkeypatch):
    monkeypatch.setenv(hf_range_reader.REQUEST_COST_KB_ENV, str(request_cost >> 10))
    rng = random.Random(0)
    shapes = {"t1": (37,), "t2": (9, 13), "t3": (5, 6, 7), "t4": (3, 4, 5, 6), "s": ()}
    tensors = {}
    for name, shape in shapes.items():
        t = torch.randn(shape) * 50
        tensors[name] = (t > 0) if dtype == torch.bool else t.to(dtype)
    path = str(tmp_path / "x.safetensors")
    save_file(tensors, path)
    header, start = hf_range_reader._header(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        for _ in range(200):
            name = rng.choice(list(shapes))
            shape = shapes[name]
            offsets = [rng.randrange(0, s + 1) for s in shape]
            lengths = [rng.randrange(0, s - o + 1) for s, o in zip(shape, offsets, strict=True)]
            got = hf_range_reader.read_item(fd, header, start, name, offsets, lengths)
            want = tensors[name][tuple(slice(o, o + n) for o, n in zip(offsets, lengths, strict=True))]
            assert got.dtype == want.dtype and torch.equal(got, want), (name, offsets, lengths)
            plan = hf_range_reader.plan_box(header[name], start, offsets, lengths, request_cost)
            box_bytes = math.prod(lengths) * want.element_size() if shape else want.element_size()
            if request_cost == 0:
                assert plan.buf_bytes == box_bytes  # exact runs, nothing extra
            if request_cost == 1 << 40 and box_bytes:
                assert len(plan.runs) == 1  # one covering block
    finally:
        os.close(fd)


def test_plan_box_2p4t_shapes():
    """The read plans of the 2.4T model's dominant boxes (no data needed)."""
    cost = 2 << 20
    gate_up = {"dtype": "BF16", "shape": [512, 4096, 8192], "data_offsets": [0, 512 * 4096 * 8192 * 2]}
    # w1 / w3 shard of rank (efsdp 3, ep 5) at EP=16: 32 experts x 32 rows of the gate (or up) half.
    plan = hf_range_reader.plan_box(gate_up, 1000, [160, 96, 0], [32, 32, 8192], cost)
    assert plan.block_shape is None and len(plan.runs) == 32 and plan.buf_bytes == 32 * 32 * 8192 * 2
    assert all(n == 512 << 10 for _, n, _ in plan.runs)
    assert plan.runs[1][0] - plan.runs[0][0] == 4096 * 8192 * 2  # one run per expert
    # up half: same runs shifted by 2048 rows.
    up = hf_range_reader.plan_box(gate_up, 1000, [160, 2048 + 96, 0], [32, 32, 8192], cost)
    assert [r[0] - p[0] for r, p in zip(up.runs, plan.runs, strict=True)] == [2048 * 8192 * 2] * 32
    # Hidden-dim shard of the embedding: one covering block instead of 248,320 runs of 16 bytes.
    embed = {"dtype": "BF16", "shape": [248320, 8192], "data_offsets": [0, 248320 * 8192 * 2]}
    plan = hf_range_reader.plan_box(embed, 0, [0, 8 * 7], [248320, 8], cost)
    assert len(plan.runs) == 1 and plan.block_shape == (248320, 8192)
    # Dim-0 (twin) shard: one run.
    plan = hf_range_reader.plan_box(embed, 0, [243 * 7, 0], [243, 8192], cost)
    assert plan.runs == [(243 * 7 * 8192 * 2, 243 * 8192 * 2, 0)]


def _fused_index(truth):
    index = {}
    for tensors in tu.hf_checkpoint(truth).values():
        index.update({k: {"shape": list(v.shape), "dtype": "BF16"} for k, v in tensors.items()})
    return index


def _hook_state_dict(truth):
    """The model state dict as torchtitan exposes it: fused wqkv split into wq / wk / wv by the save hook."""
    sd = {k: v for k, v in truth.items() if not k.endswith("wqkv.weight")}
    wqkv = truth["layers.0.attn.wqkv.weight"]
    sd["layers.0.attn.wq.weight"] = wqkv[: tu.Q_ROWS]
    sd["layers.0.attn.wk.weight"] = wqkv[tu.Q_ROWS : tu.Q_ROWS + tu.KV_ROWS]
    sd["layers.0.attn.wv.weight"] = wqkv[tu.Q_ROWS + tu.KV_ROWS :]
    return sd


@pytest.mark.parametrize("adapter_kind", ["toy", "real"])
def test_find_fused_parts(adapter_kind):
    adapter = tu.real_qwen35_adapter() if adapter_kind == "real" else tu.ToyQwen35Adapter()
    if adapter is None:
        pytest.skip("torchtitan's qwen3_5/state_dict_adapter.py is not available")
    truth = tu.ground_truth()
    sd = _hook_state_dict(truth)
    parts = hf_range_reader._find_fused_parts(adapter.to_hf, sd, _fused_index(truth))
    exp, att, p = "layers.0.moe.routed_experts.inner_experts.", "layers.0.attn.", tu.P
    assert parts == {
        exp + "w1_EFD": (
            p + "mlp.experts.gate_up_proj#part0",
            p + "mlp.experts.gate_up_proj",
            1,
            0,
            (tu.E, tu.F, tu.D),
        ),
        exp + "w3_EFD": (
            p + "mlp.experts.gate_up_proj#part1",
            p + "mlp.experts.gate_up_proj",
            1,
            tu.F,
            (tu.E, tu.F, tu.D),
        ),
        att + "in_proj_q.weight": (
            p + "linear_attn.in_proj_qkv.weight#part0",
            p + "linear_attn.in_proj_qkv.weight",
            0,
            0,
            (tu.KD, tu.D),
        ),
        att + "in_proj_k.weight": (
            p + "linear_attn.in_proj_qkv.weight#part1",
            p + "linear_attn.in_proj_qkv.weight",
            0,
            tu.KD,
            (tu.KD, tu.D),
        ),
        att + "in_proj_v.weight": (
            p + "linear_attn.in_proj_qkv.weight#part2",
            p + "linear_attn.in_proj_qkv.weight",
            0,
            2 * tu.KD,
            (tu.VD, tu.D),
        ),
        att + "conv_q.weight": (
            p + "linear_attn.conv1d.weight#part0",
            p + "linear_attn.conv1d.weight",
            0,
            0,
            (tu.KD, 1, 4),
        ),
        att + "conv_k.weight": (
            p + "linear_attn.conv1d.weight#part1",
            p + "linear_attn.conv1d.weight",
            0,
            tu.KD,
            (tu.KD, 1, 4),
        ),
        att + "conv_v.weight": (
            p + "linear_attn.conv1d.weight#part2",
            p + "linear_attn.conv1d.weight",
            0,
            2 * tu.KD,
            (tu.VD, 1, 4),
        ),
    }
    # A fusion that does not match the checkpoint's shape is left to the adapter.
    index = _fused_index(truth)
    index[p + "mlp.experts.gate_up_proj"]["shape"] = [tu.E, 2 * tu.F + 1, tu.D]
    assert exp + "w1_EFD" not in hf_range_reader._find_fused_parts(adapter.to_hf, sd, index)


def test_twin_placements():
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate, Shard
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
    from torch.distributed.tensor.placement_types import _StridedShard
    from torch.testing._internal.distributed.fake_pg import FakeStore

    dist.init_process_group("fake", store=FakeStore(), rank=3, world_size=16)
    try:
        dense = init_device_mesh("cpu", (16,))
        sparse = init_device_mesh("cpu", (4, 4))

        def dt(mesh, placements, shape):
            local, _ = compute_local_shape_and_global_offset(shape, mesh, placements)
            return DTensor.from_local(
                torch.empty(local, dtype=torch.bfloat16),
                mesh,
                placements,
                run_check=False,
                shape=torch.Size(shape),
                stride=torch.empty(shape, device="meta").stride(),
            )

        twin = hf_range_reader._twin_placements
        lo, hi = 1 << 20, 8 << 30
        assert twin(dt(dense, (Replicate(),), (32768, 8192)), lo, hi) == (Shard(0),)  # fused-QKV q_proj
        assert twin(dt(dense, (Replicate(),), (512, 8192)), lo, hi) == (Shard(0),)  # router
        assert twin(dt(dense, (Shard(1),), (248320, 8192)), lo, hi) == (Shard(0),)  # embedding, 1 KiB runs
        assert twin(dt(dense, (Shard(0),), (16384, 8192)), lo, hi) is None  # dense FSDP shard
        assert twin(dt(sparse, (Shard(1), Shard(0)), (512, 8192, 2048)), lo, hi) is None  # experts, 8 MiB runs
        # torchtitan's native expert layout: efsdp shards HF dim 2 (256 B / 64 B runs) -> row read on dim 1.
        assert twin(dt(sparse, (Shard(2), Shard(0)), (512, 2048, 8192)), lo, hi) == (Shard(1), Shard(0))
        assert twin(dt(sparse, (Shard(2), Shard(0)), (512, 8192, 2048)), lo, hi) == (Shard(1), Shard(0))
        assert twin(dt(sparse, (Shard(2), Shard(0)), (512, 2048, 8192)), lo, hi, row_read=False) is None
        assert twin(dt(sparse, (Shard(2), Shard(0)), (512, 2048, 8192)), lo, 512 << 20) is None  # 1 GiB gather
        assert twin(dt(dense, (Replicate(),), (128,)), lo, hi) is None  # below the minimum size
        assert twin(dt(dense, (Replicate(),), (32768, 8192)), lo, 64 << 20) is None  # above the maximum size
        assert twin(dt(dense, (_StridedShard(0, split_factor=2),), (32768, 8192)), lo, hi) is None
    finally:
        dist.destroy_process_group()


def _hf_bytes(truth):
    return sum(t.numel() * t.element_size() for f in tu.hf_checkpoint(truth).values() for t in f.values())


def _check_mp(results):
    for rank, mismatches, stats, leftover in results:
        assert not mismatches, (rank, mismatches)
        assert not leftover, (rank, leftover)
        assert stats and stats["planned_bytes"] == stats["bytes"], (rank, stats)
    return sum(stats["bytes"] for _, _, stats, _ in results)


_SPLIT_ENV = {
    hf_range_reader.SPLIT_FUSED_ENV: "1",
    hf_range_reader.SHARDED_REPLICAS_ENV: "1",
    hf_range_reader.SHARDED_REPLICAS_MIN_MB_ENV: "0",
    hf_range_reader.REQUEST_COST_KB_ENV: "0",
}


@pytest.mark.parametrize("adapter_kind", ["toy", "real"])
def test_multiprocess_load_reads_each_byte_once(tmp_path, adapter_kind):
    """4 gloo ranks, SimpleFSDP-like placements: exact values, and every checkpoint byte is read exactly once."""
    if adapter_kind == "real" and tu.real_qwen35_adapter() is None:
        pytest.skip("torchtitan's qwen3_5/state_dict_adapter.py is not available")
    truth = tu.ground_truth()
    tu.write_hf_checkpoint(str(tmp_path), truth)
    total = _check_mp(tu.run_mp_load(str(tmp_path), {**_SPLIT_ENV, "HF_TEST_ADAPTER": adapter_kind}))
    assert total == _hf_bytes(truth)


def test_multiprocess_load_old_path_reads_more(tmp_path):
    """The unsplit / untwinned path loads the same values but reads fused and replicated tensors many times."""
    truth = tu.ground_truth()
    tu.write_hf_checkpoint(str(tmp_path), truth)
    env = {**_SPLIT_ENV, hf_range_reader.SPLIT_FUSED_ENV: "0", hf_range_reader.SHARDED_REPLICAS_ENV: "0"}
    total = _check_mp(tu.run_mp_load(str(tmp_path), env))
    assert total > 2 * _hf_bytes(truth)


def test_multiprocess_load_default_knobs(tmp_path):
    truth = tu.ground_truth()
    tu.write_hf_checkpoint(str(tmp_path), truth)
    _check_mp(tu.run_mp_load(str(tmp_path), {hf_range_reader.SHARDED_REPLICAS_MIN_MB_ENV: "0"}))


@pytest.mark.parametrize("adapter_kind,redistribute", [("toy", "gather"), ("real", "gather"), ("toy", "direct")])
def test_multiprocess_native_experts_row_read(tmp_path, adapter_kind, redistribute):
    """Experts in torchtitan's native layout (efsdp shards HF dim 2): row-read twins, bit-exact, each byte read once."""
    if adapter_kind == "real" and tu.real_qwen35_adapter() is None:
        pytest.skip("torchtitan's qwen3_5/state_dict_adapter.py is not available")
    truth = tu.ground_truth()
    tu.write_hf_checkpoint(str(tmp_path), truth)
    env = {
        **_SPLIT_ENV,
        "HF_TEST_NATIVE_EXPERTS": "1",
        "HF_TEST_ADAPTER": adapter_kind,
        hf_range_reader.TWIN_REDISTRIBUTE_ENV: redistribute,
    }
    assert _check_mp(tu.run_mp_load(str(tmp_path), env)) == _hf_bytes(truth)


def test_multiprocess_native_experts_covering_blocks_match(tmp_path):
    """With the row read off, the same native-layout load reads covering blocks: same values, more bytes."""
    truth = tu.ground_truth()
    tu.write_hf_checkpoint(str(tmp_path), truth)
    env = {
        hf_range_reader.SHARDED_REPLICAS_MIN_MB_ENV: "0",
        hf_range_reader.EXPERT_ROW_READ_ENV: "0",
        "HF_TEST_NATIVE_EXPERTS": "1",
    }
    assert _check_mp(tu.run_mp_load(str(tmp_path), env)) > _hf_bytes(truth)


def test_load_context_restores_adapter_and_skips_non_hf_loads(tmp_path):
    from types import SimpleNamespace

    calls = []
    adapter = tu.ToyQwen35Adapter()

    def load(states, checkpoint_id, *, from_hf, from_quantized):
        calls.append((from_hf, from_quantized, "to_hf" in vars(adapter)))

    checkpointer = SimpleNamespace(sd_adapter=adapter, _load_checkpoint=load)
    hf_range_reader.install_fast_hf_load(checkpointer, threads=2)
    hf_range_reader.install_fast_hf_load(checkpointer, threads=2)  # installing twice does not nest the wrapper
    checkpointer._load_checkpoint({}, str(tmp_path), from_hf=False, from_quantized=False)
    checkpointer._load_checkpoint({}, str(tmp_path), from_hf=True, from_quantized=True)
    checkpointer._load_checkpoint({}, str(tmp_path), from_hf=True, from_quantized=False)
    assert calls == [(False, False, False), (True, True, False), (True, False, True)]
    assert "to_hf" not in vars(adapter) and "from_hf" not in vars(adapter)


def test_log_norms_reports_hf_boxes(tmp_path, monkeypatch, caplog):
    import json
    import logging

    monkeypatch.setenv(hf_range_reader.LOG_NORMS_ENV, "gate_up,norm.weight")
    ctx = hf_range_reader._LoadContext(str(tmp_path), 1)
    part = torch.randn(8, 4, 32).to(torch.bfloat16)
    ctx.virtual = {"g.gate_up_proj#part1": ("g.gate_up_proj", 1, 4, (8, 4, 32))}
    norm = torch.randn(32)
    with caplog.at_level(logging.WARNING, logger=hf_range_reader.__name__):
        ctx._log_norms({"g.gate_up_proj#part1": part, "model.norm.weight": norm, "other": torch.ones(3)})
    lines = [r.getMessage() for r in caplog.records if "HFNORM" in r.getMessage()]
    assert len(lines) == 2
    assert "key=g.gate_up_proj offsets=[0, 4, 0] lengths=[8, 4, 32]" in lines[0]
    assert abs(float(lines[0].rsplit("norm=", 1)[1]) - float(part.float().norm())) < 1e-3
    assert f"offsets={json.dumps([0])} lengths={json.dumps([32])}" in lines[1]


def test_header_reads_are_retried(tmp_path, monkeypatch):
    calls = []

    def flaky_header(path):
        calls.append(path)
        if len(calls) < 3:
            raise OSError(5, "Input/output error")
        return {"x": {}}, 8

    monkeypatch.setattr(hf_range_reader, "_header", flaky_header)
    monkeypatch.setattr(hf_range_reader.time, "sleep", lambda s: None)
    assert hf_range_reader._header_with_retries("f") == ({"x": {}}, 8) and len(calls) == 3
    calls.clear()
    with pytest.raises(OSError):
        hf_range_reader._header_with_retries("f", attempts=2)


def test_split_required_fails_fast_when_nothing_splits(tmp_path, monkeypatch):
    truth = tu.ground_truth()
    tu.write_hf_checkpoint(str(tmp_path), truth)
    monkeypatch.setenv(hf_range_reader.SHARDED_REPLICAS_ENV, "0")
    rename_only = lambda sd: dict(sd)  # an adapter without fusions
    ctx = hf_range_reader._LoadContext(str(tmp_path), 1)
    assert ctx.to_hf(rename_only, {"norm.weight": truth["norm.weight"]}) == {"norm.weight": truth["norm.weight"]}
    monkeypatch.setenv(hf_range_reader.SPLIT_REQUIRED_ENV, "1")
    with pytest.raises(RuntimeError, match="could be split"):
        hf_range_reader._LoadContext(str(tmp_path), 1).to_hf(rename_only, {"norm.weight": truth["norm.weight"]})
    # The fused checkpoint still splits with the flag on.
    sd = _hook_state_dict(truth)
    out = hf_range_reader._LoadContext(str(tmp_path), 1).to_hf(tu.ToyQwen35Adapter().to_hf, sd)
    assert sum(k.endswith(("#part0", "#part1", "#part2")) for k in out) == 8
