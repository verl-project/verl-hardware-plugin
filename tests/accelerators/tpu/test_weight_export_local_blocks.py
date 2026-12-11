# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""CPU tests for the memory-lean tpu-sync trainer export.

``VERL_TPU_EP_EXPORT_LOCAL_SHARDS`` / ``TrainerWeights(ep_local_shards=True)``: EP expert stacks that are not
whole-expert dim-0 blocks (torchtitan's SimpleFSDP shards 512 experts on dim 1 over ``efsdp x ep = 1,024`` ranks for
Qwen3.8-2.4T-A95B) are exported as each rank's own block of the formatted FP8 tensors instead of being all-gathered on
every rank (24 GiB of FP8 per MoE layer and rank). ``VERL_TPU_EXPORT_DENSE_LOCAL_BLOCKS`` /
``TrainerWeights(dense_local_blocks=True)``: whole-exported dense tensors become each rank's dim-0 block.

The tests check that (a) every block is bit-identical to the same block of the gathered and formatted tensor, (b) the
tpu-sync metadata the trainer registers (global shape, ``mesh_shape``, ``global_shard_indices``) reassembles the full
tensors exactly once, with tpu-sync's own n-D slice math, and (c) how many bytes each rank keeps.
"""

import functools
import itertools
import math
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

from verl_hardware_plugin.accelerators.tpu.engines import weight_export
from verl_hardware_plugin.accelerators.tpu.engines.weight_export import (
    EpLocalPlan,
    NdShard,
    TrainerWeights,
    ep_local_plan,
)
from verl_hardware_plugin.accelerators.tpu.rollout import moe_weights, qwen3_5_layout, qwen3_moe_layout
from verl_hardware_plugin.accelerators.tpu.rollout.moe_weights import (
    ExpertWireQuant,
    ep_formatted_shapes,
    format_ep_expert_weight,
)
from verl_hardware_plugin.accelerators.tpu.weight_sync.tpu_sync_checkpoint_engine import trainer_variable_sharding

FP8 = torch.float8_e4m3fn
GIB = 1 << 30
MIB = 1 << 20


# ---------------------------------------------------------------------------------------------------------------
# Helpers: tpu-sync's slice math (third_party/tpu_raiden/tpu_sync/kv_cache/nd_slice_math.py), reassembly, fake meshes.
# ---------------------------------------------------------------------------------------------------------------


@functools.cache
def _nd_slices_cached(global_shape, mesh_shape):
    return _nd_slices(global_shape, mesh_shape)


def _nd_slices(global_shape, mesh_shape):
    """tpu-sync's ``compute_nd_shard_slices``: per-dim ``(start, end)`` of every block, in row-major block order."""
    assert len(global_shape) == len(mesh_shape)
    tiles = [g // m for g, m in zip(global_shape, mesh_shape, strict=True)]
    out = []
    for coord in itertools.product(*(range(m) for m in mesh_shape)):
        out.append(
            [
                (c * t, (c + 1) * t if c < m - 1 else g)
                for c, t, m, g in zip(coord, tiles, mesh_shape, global_shape, strict=True)
            ]
        )
    return out


def _reassemble(name, entries, replicas=1):
    """Rebuilds a full tensor from every rank's ``(tensor, global_shape, sharding)``, as the tpu-sync planner places it.

    A full tensor must be the same on every rank. A block lands where ``global_shard_indices`` points into the grid
    ``mesh_shape``; every block must be held by exactly ``replicas`` ranks (with the same bytes: tpu-sync's replicated
    sources) and the blocks must tile the tensor.
    """
    shapes = {tuple(gs) for _, gs, _ in entries}
    assert len(shapes) == 1, f"{name}: ranks disagree on the global shape {shapes}"
    global_shape = list(shapes.pop())
    if "global_shard_indices" not in entries[0][2]:
        first = entries[0][0]
        for t, _, sharding in entries:
            assert "global_shard_indices" not in sharding, f"{name}: mixed full and sharded registrations"
            assert torch.equal(_bits(t), _bits(first)), f"{name}: full tensor differs between ranks"
        assert list(first.shape) == global_shape
        return first
    meshes = {tuple(s["mesh_shape"]) for _, _, s in entries}
    assert len(meshes) == 1, f"{name}: ranks disagree on mesh_shape {meshes}"
    mesh = list(meshes.pop())
    slices = _nd_slices(global_shape, mesh)
    out = entries[0][0].new_zeros(global_shape)
    held = {}
    for t, _, sharding in entries:
        (index,) = sharding["global_shard_indices"]
        bounds = slices[index]
        assert list(t.shape) == [e - s for s, e in bounds], f"{name}: block {index} has shape {tuple(t.shape)}"
        if index in held:
            assert torch.equal(_bits(held[index][0]), _bits(t)), f"{name}: holders of block {index} differ"
            held[index][1] += 1
            continue
        held[index] = [t, 1]
        region = out
        for dim, (s, e) in enumerate(bounds):
            region = region.narrow(dim, s, e - s)
        region.copy_(t)
    assert set(held) == set(range(math.prod(mesh))), f"{name}: blocks {sorted(set(range(math.prod(mesh))) - set(held))}"
    assert {n for _, n in held.values()} == {replicas}, (
        f"{name}: blocks held by {sorted({n for _, n in held.values()})}"
    )
    return out


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8) if t.dtype == FP8 else t


def _assert_bits_equal(actual, expected, label):
    assert actual.dtype == expected.dtype and tuple(actual.shape) == tuple(expected.shape), (
        f"{label}: {actual.dtype} {tuple(actual.shape)} != {expected.dtype} {tuple(expected.shape)}"
    )
    assert torch.equal(_bits(actual), _bits(expected)), label


class _GridMesh:
    """A DeviceMesh stand-in of any size at one coordinate (``ep_local_plan`` / ``fsdp_dim0_shard`` only read these)."""

    device_type = "cpu"

    def __init__(self, sizes, coordinate):
        self.sizes = tuple(sizes)
        self.ndim = len(sizes)
        self._coordinate = list(coordinate)

    def size(self, d=0):
        return self.sizes[d]

    def get_coordinate(self):
        return self._coordinate


def _grid_dtensor(local, global_shape, placements, mesh):
    meta = TensorMeta(torch.Size(global_shape), torch.empty(global_shape, device="meta").stride(), local.dtype)
    return DTensor(local, DTensorSpec(mesh, tuple(placements), tensor_meta=meta), requires_grad=False)


def _experts(e, n, k, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(e, n, k, generator=g) * 0.05
    w[:, :, 0] = 3.0  # a large entry per channel, so the per-channel scales differ from each other
    w[0, 1, :] = 0.0  # an all-zero channel (exact zero scale)
    return w.to(torch.bfloat16)


# ---------------------------------------------------------------------------------------------------------------
# (a) Formatting a rank's block == the same block of the full formatted tensor, bit for bit.
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("block_size", [None, 32])
@pytest.mark.parametrize("inter", [64, 48])  # 48: w13 halves and w2's intermediate are padded to 128
@pytest.mark.parametrize("row_parts", [1, 2, 4])
def test_format_row_blocks_are_slices_of_the_full_formatted_tensor(block_size, inter, row_parts):
    quant = ExpertWireQuant(FP8, block_size)
    hidden = 128
    gate_up = _experts(6, 2 * inter, hidden, seed=1)
    down = _experts(6, hidden, inter, seed=2)
    for kind, w in (("w13", gate_up), ("w2", down)):
        full_w, full_s = format_ep_expert_weight(w, kind, quant)
        weight_shape, scale_shape = ep_formatted_shapes(kind, w.shape, quant)
        assert tuple(full_w.shape) == weight_shape and tuple(full_s.shape) == scale_shape
        rows, cols = weight_shape[1] // row_parts, scale_shape[2] // row_parts
        for experts in (slice(0, 6), slice(2, 3), slice(3, 6)):
            for part in range(row_parts):
                # Chunk sizes that force one expert per chunk, and everything in one chunk.
                for chunk_bytes in (1, 1 << 30):
                    blk_w, blk_s = format_ep_expert_weight(
                        w[experts], kind, quant, chunk_bytes, row_parts=row_parts, row_part=part
                    )
                    label = f"{kind} experts={experts} part={part}/{row_parts} chunk={chunk_bytes}"
                    _assert_bits_equal(blk_w, full_w[experts, part * rows : (part + 1) * rows], label + " weight")
                    _assert_bits_equal(blk_s, full_s[experts, :, part * cols : (part + 1) * cols], label + " scale")
                    # Own storage: tpu-sync binds whole buffers. (A per-channel scale may be a contiguous view of
                    # its amax buffer of the same size, as before; validate_and_sanitize_tensors copies those.)
                    assert blk_w.is_contiguous() and blk_w._base is None and blk_s.is_contiguous()
                    if row_parts > 1:
                        assert blk_s._base is None


def test_format_row_blocks_without_quantization():
    w13 = _experts(4, 96, 64, seed=3)
    full, scale = format_ep_expert_weight(w13, "w13", None)
    assert scale is None
    for part in range(2):
        blk, _ = format_ep_expert_weight(w13[1:3], "w13", None, row_parts=2, row_part=part)
        _assert_bits_equal(blk, full[1:3, part * 32 : (part + 1) * 32], f"bf16 part {part}")


def test_trainer_chunk_bytes_env(monkeypatch):
    monkeypatch.delenv(moe_weights.EP_EXPORT_CHUNK_BYTES_ENV, raising=False)
    assert moe_weights.ep_export_chunk_bytes() == 1 << 30
    monkeypatch.setenv(moe_weights.EP_EXPORT_CHUNK_BYTES_ENV, str(64 << 20))
    assert moe_weights.ep_export_chunk_bytes() == 64 << 20
    monkeypatch.setenv(moe_weights.EP_EXPORT_CHUNK_BYTES_ENV, "bogus")
    assert moe_weights.ep_export_chunk_bytes() == 1 << 30
    # The default chunk of format_ep_expert_weight follows the env, bit-identically.
    quant = ExpertWireQuant(FP8, None)
    w = _experts(5, 64, 128, seed=4)
    monkeypatch.delenv(moe_weights.EP_EXPORT_CHUNK_BYTES_ENV)
    ref = format_ep_expert_weight(w, "w13", quant)
    monkeypatch.setenv(moe_weights.EP_EXPORT_CHUNK_BYTES_ENV, "1")  # one expert per chunk
    got = format_ep_expert_weight(w, "w13", quant)
    _assert_bits_equal(got[0], ref[0], "chunked weight")
    _assert_bits_equal(got[1], ref[1], "chunked scale")


# ---------------------------------------------------------------------------------------------------------------
# (b) Metadata: the blocks of all 1,024 ranks tile the Qwen3.8-2.4T tensors exactly once (real shapes, meta tensors).
# ---------------------------------------------------------------------------------------------------------------

E_24T, H_24T, I_24T, WORLD_24T = 512, 8192, 2048, 1024


def _plans_2p4t(ep, kind, quant, mode="rows"):
    """``EpLocalPlan`` of every rank of the 2.4T trainer (mesh ``(efsdp, ep)``, row-major rank = i_e * ep + i_ep)."""
    efsdp = WORLD_24T // ep
    if kind == "w13":  # the gate_up that Qwen35StateDictAdapter.to_hf's torch.cat produced: efsdp-replicated
        shape, placements = (E_24T, 2 * I_24T, H_24T), (Replicate(), Shard(0))
        local_shape = (E_24T // ep, 2 * I_24T, H_24T)
    else:  # the raw w2_EDF parameter: (Shard(1), Shard(0))
        shape, placements = (E_24T, H_24T, I_24T), (Shard(1), Shard(0))
        local_shape = (E_24T // ep, H_24T // efsdp, I_24T)
    plans = {}
    for i_e, i_ep in itertools.product(range(efsdp), range(ep)):
        local = torch.empty(local_shape, dtype=torch.bfloat16, device="meta")
        param = _grid_dtensor(local, shape, placements, _GridMesh((efsdp, ep), (i_e, i_ep)))
        assert weight_export.fsdp_dim0_shard(param) is None  # the legacy export gathers these
        plan, why = ep_local_plan(param, kind, quant, mode=mode)
        assert plan is not None, why
        plans[i_e * ep + i_ep] = plan
    return shape, plans


@pytest.mark.parametrize("ep", [16, 64])
@pytest.mark.parametrize("block_size", [None, 128])
def test_2p4t_rank_blocks_tile_every_expert_tensor_once(ep, block_size):
    quant = ExpertWireQuant(FP8, block_size)
    for kind in ("w13", "w2"):
        shape, plans = _plans_2p4t(ep, kind, quant)
        weight_shape, scale_shape = ep_formatted_shapes(kind, shape, quant)
        # Every rank formats exactly one expert and keeps half of its rows (h = R / E_l = 2 for any EP here).
        assert {(p.num_local, p.row_parts) for p in plans.values()} == {(1, 2)}
        for which, full_shape, shard_of in (
            ("weight", weight_shape, EpLocalPlan.weight_shard),
            ("scale", scale_shape, EpLocalPlan.scale_shard),
        ):
            covered = {}
            for rank, plan in plans.items():
                shard = shard_of(plan)
                assert isinstance(shard, NdShard)
                block = list(full_shape)
                block[0] = plan.num_local
                if which == "weight":
                    block[1] //= plan.row_parts
                else:
                    block[2] //= plan.row_parts
                global_shape, sharding = trainer_variable_sharding(block, shard)
                assert global_shape == list(full_shape)
                (index,) = sharding["global_shard_indices"]
                bounds = _nd_slices_cached(tuple(full_shape), tuple(sharding["mesh_shape"]))[index]
                assert [e - s for s, e in bounds] == block
                # The block is this rank's experts and rows.
                assert bounds[0] == (plan.expert_start, plan.expert_start + plan.num_local)
                assert index not in covered, f"{kind} {which}: ranks {covered.get(index)} and {rank} share {index}"
                covered[index] = rank
            assert sorted(covered) == list(range(WORLD_24T)), f"{kind} {which} not tiled"
            # Weight row blocks are full-width runs of whole (32, 128) TPU tiles: copied without re-tiling.
            if which == "weight":
                assert block[1] % 32 == 0 and block[2] % 128 == 0


@pytest.mark.parametrize("ep", [16, 64])
def test_2p4t_whole_mode_blocks_are_whole_experts_held_twice(ep):
    """Plan B (``VERL_TPU_EP_EXPORT_LOCAL_SHARDS=whole``): 1-D dim-0 blocks only, each expert held by 2 ranks."""
    quant = ExpertWireQuant(FP8, None)
    for kind in ("w13", "w2"):
        shape, plans = _plans_2p4t(ep, kind, quant, mode="whole")
        weight_shape, scale_shape = ep_formatted_shapes(kind, shape, quant)
        holders = {}
        for rank, plan in plans.items():
            assert (plan.num_local, plan.row_parts, plan.replicas) == (1, 1, 2)
            for full_shape, shard in ((weight_shape, plan.weight_shard()), (scale_shape, plan.scale_shard())):
                assert isinstance(shard, NdShard) and shard.mesh_shape == (E_24T, 1, 1)
                block = [1, *full_shape[1:]]
                global_shape, sharding = trainer_variable_sharding(block, shard)
                assert global_shape == list(full_shape)
                assert sharding["mesh_shape"] == [E_24T, 1, 1]  # one sharded dim: a plain dim-0 block
                assert sharding["global_shard_indices"] == [plan.expert_start]
            holders.setdefault(plan.expert_start, set()).add(plan.replica)
        assert sorted(holders) == list(range(E_24T)) and all(r == {0, 1} for r in holders.values())


# ---------------------------------------------------------------------------------------------------------------
# (c) Memory accounting for Qwen3.8-2.4T (92 MoE layers, FP8 experts, per-channel scales).
# ---------------------------------------------------------------------------------------------------------------


def _ep_bytes_per_layer_and_rank(ep, local, mode="rows"):
    quant = ExpertWireQuant(FP8, None)
    total = 0
    for kind in ("w13", "w2"):
        shape, plans = _plans_2p4t(ep, kind, quant, mode=mode)
        weight_shape, scale_shape = ep_formatted_shapes(kind, shape, quant)
        if not local:  # legacy: the full formatted stack on every rank
            total += math.prod(weight_shape) * 1 + math.prod(scale_shape) * 4
            continue
        per_rank = set()
        for plan in plans.values():
            w = plan.num_local * (weight_shape[1] // plan.row_parts) * weight_shape[2]
            s = plan.num_local * scale_shape[1] * (scale_shape[2] // plan.row_parts)
            per_rank.add(w * 1 + s * 4)
        assert len(per_rank) == 1  # balanced across ranks
        total += per_rank.pop()
    return total


@pytest.mark.parametrize("ep", [16, 64])
def test_2p4t_per_rank_export_memory(ep):
    layers = 92
    legacy = _ep_bytes_per_layer_and_rank(ep, local=False)
    local = _ep_bytes_per_layer_and_rank(ep, local=True)
    # Legacy: 16 GiB (w13) + 8 GiB (w2) of FP8 + scales per layer on every rank: cannot hold even 4 layers.
    assert legacy == 16 * GIB + 8 * GIB + 512 * 4096 * 4 + 512 * 8192 * 4
    # Local blocks: 1/1024 of the FP8 experts, 24 MiB + 24 KiB per layer and rank; 2.2 GiB for all 92 layers.
    assert local == (24 * GIB + 512 * 4096 * 4 + 512 * 8192 * 4) // WORLD_24T
    assert local * layers < 2.3 * GIB
    # Plan B (whole experts, 2 holders each): twice that, 4.3 GiB for all 92 layers.
    whole = _ep_bytes_per_layer_and_rank(ep, local=True, mode="whole")
    assert whole == 2 * local
    print(
        f"\n[2.4T EP={ep}] retained FP8 expert export per rank: legacy {legacy / GIB:.2f} GiB/layer "
        f"({legacy * layers / GIB:.0f} GiB for {layers} layers), local {local / MIB:.2f} MiB/layer "
        f"({local * layers / GIB:.2f} GiB for {layers} layers), whole {whole * layers / GIB:.2f} GiB for {layers}"
    )


def test_plan_rejects_layouts_it_cannot_split():
    quant = ExpertWireQuant(FP8, None)
    mesh = _GridMesh((4, 2), (1, 1))
    # Rows that do not split into whole (32-row) tiles: falls back (None, reason).
    local = torch.empty((2, 2 * 64, 48), dtype=torch.bfloat16, device="meta")
    param = _grid_dtensor(local, (4, 128, 48), (Replicate(), Shard(0)), mesh)
    plan, why = ep_local_plan(param, "w13", quant)
    assert plan is None and "32" in why
    # Experts sharded on two mesh dims (the dim-0 layout fsdp_dim0_shard already exports locally).
    from torch.distributed.tensor.placement_types import _StridedShard

    local = torch.empty((1, 128, 64), dtype=torch.bfloat16, device="meta")
    param = _grid_dtensor(local, (8, 128, 64), (_StridedShard(0, split_factor=2), Shard(0)), mesh)
    assert ep_local_plan(param, "w13", quant)[0] is None
    # 3 ranks per EP rank neither divide nor are divided by 2 local experts.
    local = torch.empty((2, 128, 64), dtype=torch.bfloat16, device="meta")
    param = _grid_dtensor(local, (4, 128, 64), (Replicate(), Shard(0)), _GridMesh((3, 2), (0, 0)))
    assert ep_local_plan(param, "w13", quant)[0] is None


def test_trainer_variable_sharding():
    assert trainer_variable_sharding([4, 8], None) == ([4, 8], {"mesh_shape": [1, 1], "sharding_spec": ["", ""]})
    assert trainer_variable_sharding([4, 8], (16, 3)) == (
        [64, 8],
        {"mesh_shape": [16, 1], "sharding_spec": ["fsdp", ""], "global_shard_indices": [3]},
    )
    assert trainer_variable_sharding([4, 8], (16, 3), shard_dim=1)[0] == [4, 128]
    shard = NdShard((512, 2, 1), 2 * 37 + 1)
    assert shard.coords() == (37, 1, 0)
    assert trainer_variable_sharding([1, 4096, 4096], shard) == (
        [512, 8192, 4096],
        {"mesh_shape": [512, 2, 1], "sharding_spec": ["fsdp", "fsdp", ""], "global_shard_indices": [75]},
    )
    with pytest.raises(ValueError):
        NdShard((2, 2), 4)
    with pytest.raises(TypeError):
        num_shards, index = shard  # an NdShard never passes for a legacy (num_shards, shard_index) pair


# ---------------------------------------------------------------------------------------------------------------
# Dense tensors exported whole -> rank blocks (fake mesh: replicated DTensors; the gathered case runs under gloo).
# ---------------------------------------------------------------------------------------------------------------


def test_dense_local_blocks_on_replicated_tensors():
    world = 4
    full_q = torch.randn(16, 128).to(torch.bfloat16)
    odd = torch.randn(6, 128).to(torch.bfloat16)
    norm = torch.randn(8).to(torch.bfloat16)
    conv = torch.randn(16, 1, 4).to(torch.bfloat16)
    narrow = torch.randn(16, 8).to(torch.bfloat16)
    outs = []
    for rank in range(world):
        mesh = _GridMesh((world,), (rank,))
        dense = {
            "model.layers.0.linear_attn.in_proj_q.weight": _grid_dtensor(
                full_q.clone(), (16, 128), (Replicate(),), mesh
            ),
            "model.layers.0.mlp.gate.weight": _grid_dtensor(odd.clone(), (6, 128), (Replicate(),), mesh),
            "model.layers.0.input_layernorm.weight": _grid_dtensor(norm.clone(), (8,), (Replicate(),), mesh),
            "model.layers.0.linear_attn.conv1d_q.weight": _grid_dtensor(conv.clone(), (16, 1, 4), (Replicate(),), mesh),
            "model.layers.0.narrow.weight": _grid_dtensor(narrow.clone(), (16, 8), (Replicate(),), mesh),
        }
        tw = TrainerWeights(dense, [], "cpu", dense_local_blocks=True, dense_block_grid=(world, rank))
        outs.append({n: (t, s) for n, t, s in tw.local_shards()})
    q = [outs[r]["model.layers.0.linear_attn.in_proj_q.weight"] for r in range(world)]
    assert [s for _, s in q] == [(world, r) for r in range(world)]
    assert torch.equal(torch.cat([t for t, _ in q]), full_q)
    assert all(t._base is None for t, _ in q)  # own storage, not views of the parameter
    for name in (
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.linear_attn.conv1d_q.weight",
        "model.layers.0.narrow.weight",
    ):
        # 6 rows, 1-D, 3-D, rows shorter than 128: still sent whole.
        assert all(outs[r][name][1] is None for r in range(world)), name
    # Off by default: the same tensors are sent whole.
    tw = TrainerWeights(
        {"w": _grid_dtensor(full_q.clone(), (16, 128), (Replicate(),), _GridMesh((world,), (1,)))}, [], "cpu"
    )
    ((_, t, s),) = list(tw.local_shards())
    assert s is None and torch.equal(t, full_q)


def test_flags_default_off_and_read_env(monkeypatch):
    for env in (weight_export.EP_EXPORT_LOCAL_SHARDS_ENV, weight_export.EXPORT_DENSE_LOCAL_BLOCKS_ENV):
        monkeypatch.delenv(env, raising=False)
    tw = TrainerWeights({}, [], "cpu")
    assert tw._ep_local is None and tw._dense_grid is None
    monkeypatch.setenv(weight_export.EP_EXPORT_LOCAL_SHARDS_ENV, "1")
    monkeypatch.setenv(weight_export.EXPORT_DENSE_LOCAL_BLOCKS_ENV, "true")
    tw = TrainerWeights({}, [], "cpu", dense_block_grid=(8, 3))
    assert tw._ep_local == "rows" and tw._dense_grid == (8, 3)
    monkeypatch.setenv(weight_export.EP_EXPORT_LOCAL_SHARDS_ENV, "whole")
    assert TrainerWeights({}, [], "cpu")._ep_local == "whole"
    monkeypatch.setenv(weight_export.EP_EXPORT_LOCAL_SHARDS_ENV, "0")
    assert TrainerWeights({}, [], "cpu")._ep_local is None
    assert TrainerWeights({}, [], "cpu", ep_local_shards=True)._ep_local == "rows"
    assert TrainerWeights({}, [], "cpu", ep_local_shards=True).may_export_nd_blocks
    assert not TrainerWeights({}, [], "cpu", ep_local_shards="whole").may_export_nd_blocks


# ---------------------------------------------------------------------------------------------------------------
# End to end under gloo (8 CPU ranks, real DTensor collectives): torchtitan's (Shard(1), Shard(0)) expert layout ->
# Qwen3.5 state-dict adapter fuse -> TrainerWeights.local_shards() -> tpu-sync metadata -> reassembled == reference.
# ---------------------------------------------------------------------------------------------------------------

QWEN35_CONFIG = SimpleNamespace(
    model_type="qwen3_5_moe_text",
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=4,
    linear_value_head_dim=4,
    moe_intermediate_size=48,
)

# (efsdp, ep, E, I, H): ranks per EP rank R = efsdp vs local experts E / ep.
GLOO_CASES = {
    "rows_split_padded": (4, 2, 4, 48, 64),  # R=4 > E_l=2: half an expert's rows per rank (2.4T-like), I padded
    "rows_split_aligned": (4, 2, 4, 128, 64),
    "whole_experts": (4, 2, 16, 64, 64),  # R=4 < E_l=8: two whole experts per rank
    "ep4": (2, 4, 8, 64, 64),  # R=2 = E_l: one whole expert per rank
    "w13_fallback": (4, 2, 4, 64, 96),  # w13 rows 96/2 not whole (32-row) tiles: gathered (legacy), w2 still local
}


def _gloo_worker(rank, world, init_file, out_file):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import distribute_tensor

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        flat = init_device_mesh("cpu", (world,), mesh_dim_names=("fsdp",))
        results = {}
        for case, (efsdp, ep, e, inter, hidden) in GLOO_CASES.items():
            mesh = init_device_mesh("cpu", (efsdp, ep), mesh_dim_names=("efsdp", "ep"))
            w1, w3 = _experts(e, inter, hidden, seed=10), _experts(e, inter, hidden, seed=11)
            w2 = _experts(e, hidden, inter, seed=12)
            dense_q = torch.randn(16, 128, generator=torch.Generator().manual_seed(13)).to(torch.bfloat16)
            embed = torch.randn(24, 128, generator=torch.Generator().manual_seed(14)).to(torch.bfloat16)
            for block_size, mode in itertools.product((None, 32), (False, "rows", "whole")):
                place = [Shard(1), Shard(0)]
                d1, d3, d2 = (distribute_tensor(t, mesh, place) for t in (w1, w3, w2))
                prefix = "model.layers.0"
                dense = {
                    # Qwen35StateDictAdapter.to_hf: gate_up = torch.cat([w1, w3], dim=-2) on the DTensors.
                    f"{prefix}.mlp.experts.gate_up_proj": torch.cat([d1, d3], dim=-2),
                    f"{prefix}.mlp.experts.down_proj": d2,
                    f"{prefix}.linear_attn.in_proj_z.weight": distribute_tensor(dense_q, flat, [Replicate()]),
                    "model.embed_tokens.weight": distribute_tensor(embed, flat, [Shard(1)]),  # gathered, 24 % 8 == 0
                    f"{prefix}.mlp.gate.weight": distribute_tensor(embed[:6], flat, [Replicate()]),  # 6 rows: whole
                }
                # Qwen3 MoE: separate gate / up / down stacks sent through expert_stack_wire.
                p1 = "model.layers.1.mlp.experts"
                slots = {
                    proj: [(f"{p1}.{i}.{proj}.weight", shape) for i in range(e)]
                    for proj, shape in (
                        ("gate_proj", (inter, hidden)),
                        ("up_proj", (inter, hidden)),
                        ("down_proj", (hidden, inter)),
                    )
                }
                stacks = [
                    (distribute_tensor(w, mesh, place), slots[proj])
                    for w, proj in ((w1, "gate_proj"), (w3, "up_proj"), (w2, "down_proj"))
                ]
                tw = TrainerWeights(
                    dense,
                    stacks,
                    "cpu",
                    expert_stack_wire=qwen3_moe_layout.expert_stack_wire_name,
                    rollout_fp8_moe=True,
                    ep_local_shards=mode,
                    dense_local_blocks=bool(mode),
                )
                tw.configure_moe_wire({"tp_size": 8, "moe_quant": ExpertWireQuant(FP8, block_size).to_dict()})
                exported = []
                for name, tensor, shard in tw.local_shards():
                    global_shape, sharding = trainer_variable_sharding(tensor.shape, shard)
                    exported.append((name, str(tensor.dtype), _bits(tensor).clone(), global_shape, sharding))
                gathered = [None] * world
                dist.all_gather_object(gathered, exported)
                if rank == 0:
                    results[(case, block_size, mode)] = gathered
        if rank == 0:
            torch.save(results, out_file)
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def gloo_results(tmp_path_factory):
    import torch.multiprocessing as mp

    tmp = tmp_path_factory.mktemp("gloo")
    out_file = str(tmp / "results.pt")
    world = 8
    mp.spawn(_gloo_worker, args=(world, str(tmp / "init"), out_file), nprocs=world, join=True)
    return torch.load(out_file, weights_only=False)


def _entries(per_rank, name):
    out = []
    for exported in per_rank:
        ((dtype, bits, global_shape, sharding),) = [(d, b, g, s) for n, d, b, g, s in exported if n == name]
        t = bits.view(FP8) if dtype == str(FP8) else bits
        out.append((t, global_shape, sharding))
    return out


@pytest.mark.parametrize("case", list(GLOO_CASES))
@pytest.mark.parametrize("block_size", [None, 32])
def test_gloo_local_export_reassembles_bit_exactly(gloo_results, case, block_size):
    efsdp, ep, e, inter, hidden = GLOO_CASES[case]
    world = efsdp * ep
    quant = ExpertWireQuant(FP8, block_size)
    w1, w3 = _experts(e, inter, hidden, seed=10), _experts(e, inter, hidden, seed=11)
    w2 = _experts(e, hidden, inter, seed=12)
    ref_w13, ref_s13 = format_ep_expert_weight(torch.cat([w1, w3], dim=1), "w13", quant)
    ref_w2, ref_s2 = format_ep_expert_weight(w2, "w2", quant)
    dense_q = torch.randn(16, 128, generator=torch.Generator().manual_seed(13)).to(torch.bfloat16)
    embed = torch.randn(24, 128, generator=torch.Generator().manual_seed(14)).to(torch.bfloat16)
    refs = {
        "w13_ep": ref_w13,
        "w13_scale_ep": ref_s13,
        "w2_ep": ref_w2,
        "w2_scale_ep": ref_s2,
    }
    for mode in (False, "rows", "whole"):
        per_rank = gloo_results[(case, block_size, mode)]
        names = [n for n, *_ in per_rank[0]]
        assert all([n for n, *_ in exported] == names for exported in per_rank)  # same tensors in the same order
        local_experts, ranks_per_ep = e // ep, efsdp
        holders = ranks_per_ep // local_experts if mode == "whole" and ranks_per_ep > local_experts else 1
        for layer in ("model.layers.0.mlp.experts", "model.layers.1.mlp.experts"):
            for suffix, ref in refs.items():
                name = f"{layer}.{suffix}"
                entries = _entries(per_rank, name)
                sharded = "global_shard_indices" in entries[0][2]
                fallback = mode == "rows" and case == "w13_fallback" and suffix.startswith("w13")
                expect_local = bool(mode) and not fallback
                assert sharded == expect_local, f"{name}: sharded={sharded}"
                label = f"{case} bs={block_size} mode={mode} {name}"
                _assert_bits_equal(_reassemble(name, entries, replicas=holders if sharded else 1), ref, label)
                if expect_local:
                    # Each rank keeps 1/world of the formatted tensor (times its holders in whole mode).
                    assert all(t.numel() * world == ref.numel() * holders for t, _, _ in entries), name
        for name, ref in (
            ("model.layers.0.linear_attn.in_proj_z.weight", dense_q),
            ("model.embed_tokens.weight", embed),
            ("model.layers.0.mlp.gate.weight", embed[:6]),
        ):
            entries = _entries(per_rank, name)
            _assert_bits_equal(_reassemble(name, entries), ref, f"{case} mode={mode} {name}")
            sliced = "global_shard_indices" in entries[0][2]
            assert sliced == (bool(mode) and name != "model.layers.0.mlp.gate.weight"), name


# ---------------------------------------------------------------------------------------------------------------
# The Qwen3.5 path (local_transform + __ep__ stash) yields the EP wire names with rank-block shards.
# ---------------------------------------------------------------------------------------------------------------


def test_qwen35_local_transform_path_yields_rank_blocks(monkeypatch):
    """With a fake (efsdp=4, ep=2) mesh at coordinate (3, 1): the efsdp-replicated gate_up after the adapter's cat."""
    e, inter, hidden = 4, 48, 64
    gate_up = _experts(e, 2 * inter, hidden, seed=21)
    mesh = _GridMesh((4, 2), (3, 1))
    local = gate_up[2:4].clone()  # EP rank 1's experts, efsdp-replicated
    param = _grid_dtensor(local, gate_up.shape, (Replicate(), Shard(0)), mesh)
    tw = TrainerWeights(
        {"model.layers.0.mlp.experts.gate_up_proj": param},
        [],
        "cpu",
        local_transform=qwen3_5_layout.make_tpu_sync_local_layout(QWEN35_CONFIG),
        rollout_fp8_moe=True,
        ep_local_shards=True,
    )
    out = {n: (t, s) for n, t, s in tw.local_shards()}
    assert set(out) == {"model.layers.0.mlp.experts.w13_ep", "model.layers.0.mlp.experts.w13_scale_ep"}
    quant = ExpertWireQuant(FP8, None)
    ref_w, ref_s = format_ep_expert_weight(gate_up, "w13", quant)
    # R = 4 ranks per EP rank, E_l = 2 experts: i_e = 3 -> expert 2 + 3 // 2 = 3, rows block 3 % 2 = 1 of 2.
    w, ws = out["model.layers.0.mlp.experts.w13_ep"]
    s, ss = out["model.layers.0.mlp.experts.w13_scale_ep"]
    assert ws == NdShard((4, 2, 1), 3 * 2 + 1) and ss == NdShard((4, 1, 2), 3 * 2 + 1)
    _assert_bits_equal(w, ref_w[3:4, 32:64], "w13 block")
    _assert_bits_equal(s, ref_s[3:4, :, ref_s.shape[2] // 2 :], "scale block")


# ---------------------------------------------------------------------------------------------------------------
# The runtime self-check (tpu_sync_api.nd_block_support) against tpu-sync's index and slice math.
# ---------------------------------------------------------------------------------------------------------------


def _fake_tpu_sync_modules(get_indices, slices_fn):
    from types import ModuleType

    def to_physical(shape, mesh, minor_to_major):  # tpu-sync's, for a row-major layout
        major_to_minor = list(reversed(minor_to_major))
        return tuple(shape[d] for d in major_to_minor), tuple(mesh[d] for d in major_to_minor)

    mods = {
        n: ModuleType(n)
        for n in (
            "tpu_sync",
            "tpu_sync.api",
            "tpu_sync.api.common",
            "tpu_sync.rpc",
            "tpu_sync.rpc.raiden_controller",
            "tpu_sync.rpc.raiden_service_pb2",
            "tpu_sync.kv_cache",
            "tpu_sync.kv_cache.nd_slice_math",
        )
    }
    mods["tpu_sync.api.common"].RaidenId = lambda **kw: SimpleNamespace(**kw)
    mods["tpu_sync.rpc.raiden_controller"]._get_global_indices = get_indices
    mods["tpu_sync.rpc.raiden_controller"].to_physical = to_physical
    mods["tpu_sync.rpc.raiden_service_pb2"].VariableMetadataProto = SimpleNamespace(
        DESCRIPTOR=SimpleNamespace(fields_by_name={"name": 1, "global_shard_indices": 8})
    )
    mods["tpu_sync.kv_cache.nd_slice_math"].compute_nd_shard_slices = slices_fn
    for name, module in mods.items():
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(mods[parent], child, module)
    return mods


def _tpu_sync_slices(global_shape, mesh_shape):
    return [
        SimpleNamespace(dimensions=[SimpleNamespace(start=s, end=e) for s, e in b])
        for b in _nd_slices(global_shape, mesh_shape)
    ]


def _tpu_sync_indices(unit, shards, mesh, layout, hosts, global_shard_indices=None, **kwargs):
    return [(j, int(g)) for j, g in enumerate(global_shard_indices)]


@pytest.mark.parametrize(
    "indices_fn, slices_fn, ok",
    [
        (_tpu_sync_indices, _tpu_sync_slices, True),
        # A planner that ignores global_shard_indices (pre-2026-09 tpu-sync): rank-0 geometry.
        (lambda *a, **k: [(0, 0)], _tpu_sync_slices, False),
        # Slices in column-major block order.
        (_tpu_sync_indices, lambda g, m: list(reversed(_tpu_sync_slices(g, m))), False),
    ],
)
def test_nd_block_support_probe(monkeypatch, indices_fn, slices_fn, ok):
    from verl_hardware_plugin.accelerators.tpu.weight_sync import tpu_sync_api

    for name, module in _fake_tpu_sync_modules(indices_fn, slices_fn).items():
        monkeypatch.setitem(sys.modules, name, module)
    supported, detail = tpu_sync_api.nd_block_support()
    assert supported is ok, detail


def test_nd_block_support_without_slice_math(monkeypatch):
    from verl_hardware_plugin.accelerators.tpu.weight_sync import tpu_sync_api

    mods = _fake_tpu_sync_modules(_tpu_sync_indices, _tpu_sync_slices)
    del mods["tpu_sync.kv_cache.nd_slice_math"]
    delattr(mods["tpu_sync.kv_cache"], "nd_slice_math")  # an older tpu-sync without the n-D slice math
    for name, module in mods.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "tpu_sync.kv_cache.nd_slice_math", None)  # import fails
    supported, detail = tpu_sync_api.nd_block_support()
    assert not supported and "cannot import" in detail


def test_parity_counts_a_replicated_block_once():
    from verl_hardware_plugin.accelerators.tpu.weight_sync import tpu_sync_parity

    posted = {}
    rendezvous = SimpleNamespace(
        set_rank_stats=SimpleNamespace(remote=lambda step, rank, stats: posted.update({rank: stats}))
    )
    block = torch.ones(2, 4)
    full = torch.ones(3)
    for rank in range(4):
        shard_info = {"dup": NdShard((2, 1), rank // 2, replica=rank % 2), "nd": NdShard((2, 2), rank)}
        named = [("dup", block), ("nd", block), ("full", full)]
        tpu_sync_parity.post_trainer_stats(rendezvous, 1, rank, rank == 0, named, shard_info)
    assert sorted(r for r, s in posted.items() if "dup" in s["per_tensor"]) == [0, 2]
    assert sorted(r for r, s in posted.items() if "full" in s["per_tensor"]) == [0]
    assert sum(s["total_numel"] for s in posted.values()) == 2 * 8 + 4 * 8 + 3
