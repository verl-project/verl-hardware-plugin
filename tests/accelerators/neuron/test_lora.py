# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""LoRA export, adapter-only NIXL payloads and rollout-side merges on CPU tensors."""

import asyncio
import importlib
import json
import re
import sys
from collections import deque
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.fx.experimental.proxy_tensor import make_fx

from verl_hardware_plugin.accelerators.neuron.engines.lora import (
    AdapterGather,
    adapter_tensors,
    disabled_adapters,
    lora_modules,
    lora_spec,
)
from verl_hardware_plugin.accelerators.neuron.engines.snapshots import restore_model_parts, save_model_parts
from verl_hardware_plugin.accelerators.neuron.rollout import worker_extension
from verl_hardware_plugin.accelerators.neuron.rollout.adapter_merge import AdapterMerge, _merge_function, adapter_bases
from verl_hardware_plugin.accelerators.neuron.rollout.worker_extension import NeuronWorkerExtension

HIDDEN, HEADS, GROUPS, HEAD_DIM, FFN, RANK, ALPHA = 8, 4, 2, 4, 12, 2, 6.0
HF_CONFIG = SimpleNamespace(
    num_attention_heads=HEADS, num_key_value_heads=GROUPS, head_dim=HEAD_DIM, hidden_size=HIDDEN
)
ATTENTION = "model.layers.0.self_attn."
MLP = "model.layers.0.mlp."


def model_config(**overrides):
    fields = dict(lora_rank=8, lora_alpha=16, target_modules="all-linear", lora={})
    fields.update(overrides)
    return SimpleNamespace(**fields)


# verl's ppo_trainer defaults fill model.lora with the Megatron LoRA fields.
VERL_DEFAULT_MEGATRON_LORA = {"type": "lora", "rank": 0, "alpha": 32, "a2a_experimental": False}


def test_lora_spec_maps_hf_projections_to_native_linears():
    assert lora_spec(model_config(lora_rank=0)) is None
    assert lora_spec(model_config(lora_rank=0, lora=VERL_DEFAULT_MEGATRON_LORA)) is None
    assert lora_spec(model_config(lora=VERL_DEFAULT_MEGATRON_LORA)).rank == 8
    spec = lora_spec(model_config())
    assert (spec.rank, spec.alpha, spec.target_modules) == (8, 16.0, ("w1", "w2", "w3", "wo", "wqkv"))
    spec = lora_spec(model_config(target_modules=["v_proj", "q_proj", "k_proj", "down_proj"]))
    assert spec.target_modules == ("w2", "wqkv")


@pytest.mark.parametrize(
    "overrides,message",
    [
        (dict(target_modules=["q_proj", "v_proj"]), "target all three"),
        (dict(target_modules=["lm_head"]), "must be among"),
        (dict(target_modules=".*proj"), "all-linear"),
        (dict(target_modules=[]), "all-linear"),
        (dict(exclude_modules="o_proj"), "exclude_modules"),
        (dict(lora_adapter_path="/adapters/run-1"), "lora_adapter_path"),
        (dict(lora_rank=0, lora_adapter_path="/adapters/run-1"), "lora_adapter_path"),
        (dict(target_parameters=["experts"]), "target_parameters"),
        (dict(lora={**VERL_DEFAULT_MEGATRON_LORA, "rank": 8}), "not model.lora"),
    ],
)
def test_lora_spec_rejects_configurations_the_native_path_cannot_honor(overrides, message):
    with pytest.raises(ValueError, match=message):
        lora_spec(model_config(**overrides))


class FakeLoRALinear(nn.Module):
    """The attributes of TorchTitan's LoRALinear that the export reads."""

    def __init__(self, in_features, out_features, generator):
        super().__init__()
        # FP32 masters of a BF16 checkpoint, as the actor loads them.
        base = torch.randn(out_features, in_features, generator=generator).bfloat16().float()
        self.weight = nn.Parameter(base, requires_grad=False)
        self.lora_a = nn.Linear(in_features, RANK, bias=False)
        self.lora_b = nn.Linear(RANK, out_features, bias=False)
        with torch.no_grad():
            self.lora_a.weight.copy_(torch.randn(RANK, in_features, generator=generator))
            self.lora_b.weight.copy_(torch.randn(out_features, RANK, generator=generator))
        self._lora_scaling = ALPHA / RANK

    def forward(self, inputs):
        return inputs @ self.weight.T + self._lora_scaling * self.lora_b(self.lora_a(inputs))


def fake_actor(seed=0):
    generator = torch.Generator().manual_seed(seed)
    fused_rows = GROUPS * (HEADS // GROUPS + 2) * HEAD_DIM
    layer = nn.Module()
    layer.attention = nn.Module()
    layer.attention.qkv_linear = nn.Module()
    layer.attention.qkv_linear.wqkv = FakeLoRALinear(HIDDEN, fused_rows, generator)
    layer.attention.wo = FakeLoRALinear(HEADS * HEAD_DIM, HIDDEN, generator)
    layer.feed_forward = nn.Module()
    layer.feed_forward.w1 = FakeLoRALinear(HIDDEN, FFN, generator)
    layer.feed_forward.w3 = FakeLoRALinear(HIDDEN, FFN, generator)
    layer.feed_forward.w2 = FakeLoRALinear(FFN, HIDDEN, generator)
    model = nn.Module()
    model.layers = nn.ModuleList([layer])
    model.norm = nn.LayerNorm(HIDDEN)
    return model


_TO_HF = {
    r"layers\.(\d+)\.attention\.qkv_linear\.w([qkv])\.weight": r"model.layers.\1.self_attn.\2_proj.weight",
    r"layers\.(\d+)\.attention\.wo\.weight": r"model.layers.\1.self_attn.o_proj.weight",
    r"layers\.(\d+)\.feed_forward\.w1\.weight": r"model.layers.\1.mlp.gate_proj.weight",
    r"layers\.(\d+)\.feed_forward\.w3\.weight": r"model.layers.\1.mlp.up_proj.weight",
    r"layers\.(\d+)\.feed_forward\.w2\.weight": r"model.layers.\1.mlp.down_proj.weight",
}


def to_hf(state_dict):
    """The renames of TorchTitan's dense Qwen3 adapter; unknown keys are dropped like the real one."""
    converted = {}
    for key, value in state_dict.items():
        for pattern, replacement in _TO_HF.items():
            if re.fullmatch(pattern, key):
                converted[re.sub(pattern, replacement, key)] = value
    return converted


def export(model_parts, hf_config=HF_CONFIG, convert=to_hf):
    """The trainer's adapter export in a single process."""
    factors = AdapterGather(model_parts, [], None, "cpu")(model_parts)
    return adapter_tensors(model_parts, factors, convert, hf_config)


def split_fused_rows(fused):
    """Independent oracle for the fused wqkv row order: (groups, q_per_group + 2, head_dim) rows."""
    rows = fused.reshape(GROUPS, HEADS // GROUPS + 2, HEAD_DIM, -1)
    queries = HEADS // GROUPS
    return {
        "q": rows[:, :queries].reshape(-1, fused.shape[-1]),
        "k": rows[:, queries].reshape(-1, fused.shape[-1]),
        "v": rows[:, queries + 1].reshape(-1, fused.shape[-1]),
    }


def hf_weights(model, merged):
    """HF-named weights of the fake actor; merged adds the bf16 adapter delta the wire carries."""
    layer = model.layers[0]

    def weight(linear):
        value = linear.weight.detach().clone()
        if merged:
            lora_b = (linear._lora_scaling * linear.lora_b.weight.detach()).bfloat16().float()
            value = value + lora_b @ linear.lora_a.weight.detach().bfloat16().float()
        return value

    fused = split_fused_rows(weight(layer.attention.qkv_linear.wqkv))
    weights = {ATTENTION + f"{kind}_proj.weight": fused[kind] for kind in "qkv"}
    weights[ATTENTION + "o_proj.weight"] = weight(layer.attention.wo)
    for name, linear in (("gate", "w1"), ("up", "w3"), ("down", "w2")):
        weights[MLP + f"{name}_proj.weight"] = weight(getattr(layer.feed_forward, linear))
    return weights


def resident_layout(weights, rank, size):
    """Independent oracle for native vLLM-Neuron TP shards (fused, transposed QKV and linears)."""
    kv_shards = min(GROUPS, size)
    kv_rank = rank // (size // kv_shards)
    query = weights[ATTENTION + "q_proj.weight"].chunk(size)[rank]
    key = weights[ATTENTION + "k_proj.weight"].chunk(kv_shards)[kv_rank]
    value = weights[ATTENTION + "v_proj.weight"].chunk(kv_shards)[kv_rank]
    layout = {
        ATTENTION + "qkv_proj_weight": torch.cat([query, key, value]).T,
        ATTENTION + "o_proj_weight": weights[ATTENTION + "o_proj.weight"].chunk(size, dim=1)[rank].T,
        "model.norm.weight": torch.ones(HIDDEN),
    }
    for name, axis in (("gate", 0), ("up", 0), ("down", 1)):
        layout[MLP + f"{name}_proj_weight"] = weights[MLP + f"{name}_proj.weight"].chunk(size, dim=axis)[rank].T
    return {name: tensor.contiguous().bfloat16() for name, tensor in layout.items()}


def test_adapter_export_uses_peft_names_folds_scale_and_splits_fused_qkv():
    model = fake_actor()
    exported = export([model])
    projections = [ATTENTION + f"{kind}_proj" for kind in "qkvo"] + [
        MLP + f"{kind}_proj" for kind in ("down", "gate", "up")
    ]
    assert list(exported) == sorted(f"{base}.lora_{factor}.weight" for base in projections for factor in "AB")
    assert all(tensor.dtype == torch.bfloat16 and tensor.is_contiguous() for tensor in exported.values())
    base, merged = hf_weights(model, merged=False), hf_weights(model, merged=True)
    for projection in projections:
        delta = exported[projection + ".lora_B.weight"].float() @ exported[projection + ".lora_A.weight"].float()
        torch.testing.assert_close(base[projection + ".weight"] + delta, merged[projection + ".weight"])
    # The three projections of the fused linear share one A.
    shared = [exported[ATTENTION + f"{kind}_proj.lora_A.weight"] for kind in "qkv"]
    assert all(torch.equal(shared[0], other) for other in shared[1:])


def test_adapter_export_rejects_a_fused_shape_that_disagrees_with_the_config():
    config = SimpleNamespace(**{**vars(HF_CONFIG), "num_key_value_heads": 1})
    with pytest.raises(ValueError, match="Fused QKV adapter shape"):
        export([fake_actor()], config)


def test_adapter_bases_recognize_only_complete_adapter_schedules():
    schedule = [
        ("model.x_proj.lora_A.weight", (RANK, 8), "bfloat16"),
        ("model.x_proj.lora_B.weight", (12, RANK), "bfloat16"),
    ]
    assert adapter_bases(schedule) == {"model.x_proj.weight": (12, 8)}
    assert adapter_bases([("model.norm.weight", (8,), "bfloat16")]) is None
    with pytest.raises(ValueError, match="cannot mix"):
        adapter_bases([*schedule, ("model.norm.weight", (8,), "bfloat16")])
    with pytest.raises(ValueError, match="needs both"):
        adapter_bases(schedule[:1])
    with pytest.raises(ValueError, match="mismatched ranks"):
        adapter_bases([schedule[0], ("model.x_proj.lora_B.weight", (12, RANK + 1), "bfloat16")])


@pytest.fixture(scope="module")
def checkpoint_engine():
    """Stub the unused HTTP dependencies while importing the real NIXL bridge."""
    stubs = {}
    for name in ("uvicorn", "fastapi"):
        try:
            importlib.import_module(name)
        except ImportError:
            stubs[name] = ModuleType(name)
            vars(stubs[name]).update(Server=object, Config=object, FastAPI=object)
    with patch.dict(sys.modules, stubs):
        yield importlib.import_module("verl_hardware_plugin.accelerators.neuron.weight_sync.checkpoint_engine")


def loopback(checkpoint_engine, schedule, inventory, tp_rank, tp_size):
    """A sender and receiver joined by an in-memory slot instead of NIXL."""
    from verl_hardware_plugin.accelerators.neuron.weight_sync.weight_layout import plan_box, plan_buckets

    payloads, sizes = deque(), []
    sender, receiver = SimpleNamespace(buffer=None), SimpleNamespace(buffer=None)

    def register(endpoint, numel):
        if endpoint.buffer is None:
            endpoint.buffer = torch.full((numel,), torch.nan, dtype=torch.bfloat16)
        assert endpoint.buffer.numel() == numel

    def push(numel):
        sizes.append(numel)
        payloads.append(sender.buffer[:numel].clone())

    def receive(apply):
        payload = payloads.popleft()
        receiver.buffer[: payload.numel()].copy_(payload)
        return apply(receiver.buffer)

    sender.register, sender.push = (lambda numel: register(sender, numel)), push
    receiver.register, receiver.receive = (lambda numel: register(receiver, numel)), receive
    buckets = plan_buckets(schedule, bucket_bytes=64)
    shapes = {name: shape for name, shape, dtype in schedule}
    engine = SimpleNamespace(
        connected=True,
        layout=None,
        buckets=buckets,
        schedule=schedule,
        endpoints={(0, tp_rank): sender},
        plans={(0, tp_rank): [plan_box(bucket, shapes, inventory, tp_rank, tp_size) for bucket in buckets]},
        peers={0: "localhost"},
        export_group=object(),
        device="cpu",
        rank=0,
    )
    engine._send_adapters = lambda weights: checkpoint_engine.NeuronNixlCheckpointEngine._send_adapters(engine, weights)
    return engine, receiver, sizes, payloads


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_adapter_only_sync_merges_into_resident_shards_without_replacing_storage(
    checkpoint_engine, monkeypatch, tp_size
):
    monkeypatch.setattr(torch.distributed, "barrier", lambda **kwargs: None)
    initial = fake_actor(seed=0)
    base = hf_weights(initial, merged=False)
    schedule = [(name, tuple(value.shape), "bfloat16") for name, value in export([initial]).items()]
    adapter_numel = sum(torch.Size(shape).numel() for name, shape, dtype in schedule)
    assert adapter_numel < sum(value.numel() for value in base.values()) / 2
    for tp_rank in range(tp_size):
        resident = resident_layout(base, tp_rank, tp_size)
        storage = {name: tensor.data_ptr() for name, tensor in resident.items()}
        resident_inventory = {name: tuple(tensor.shape) for name, tensor in resident.items()}
        merge = AdapterMerge(adapter_bases(schedule), resident, resident_inventory, tp_rank, tp_size)
        adapters = {name: torch.zeros(shape, dtype=torch.bfloat16) for name, shape, dtype in schedule}
        inventory = {name: tuple(shape) for name, shape, dtype in schedule}
        engine, receiver, sizes, payloads = loopback(checkpoint_engine, schedule, inventory, tp_rank, tp_size)
        worker = SimpleNamespace(
            _weight_sync_state=SimpleNamespace(
                endpoint=receiver, inventory=inventory, tensors=adapters, rank=tp_rank, size=tp_size, merge=merge
            )
        )
        # Two policy versions: each merge starts from the frozen base, never from the previous merge.
        for seed in (1, 2):
            actor = fake_actor(seed=0)
            for module in actor.modules():
                if isinstance(module, FakeLoRALinear):
                    with torch.no_grad():
                        module.lora_b.weight.mul_(seed)
            sizes.clear()
            exported = export([actor])
            asyncio.run(checkpoint_engine.NeuronNixlCheckpointEngine.send_weights(engine, exported.items()))
            applied = NeuronWorkerExtension.weight_sync_recv(worker, schedule, 64)
            assert not payloads
            assert sum(sizes) == adapter_numel
            assert applied == 7
            expected = resident_layout(hf_weights(actor, merged=True), tp_rank, tp_size)
            for name, tensor in resident.items():
                torch.testing.assert_close(tensor, expected[name])
                assert tensor.data_ptr() == storage[name]
            torch.testing.assert_close(resident["model.norm.weight"], torch.ones(HIDDEN, dtype=torch.bfloat16))


@pytest.mark.parametrize("tp_size", [1, 2])
def test_device_merge_is_one_static_graph_per_resident_tensor_over_a_separate_base(tp_size):
    actor = fake_actor(seed=0)
    exported = export([actor])
    schedule = [(name, tuple(value.shape), "bfloat16") for name, value in exported.items()]
    for tp_rank in range(tp_size):
        resident = resident_layout(hf_weights(actor, merged=False), tp_rank, tp_size)
        inventory = {name: tuple(tensor.shape) for name, tensor in resident.items()}
        merge = AdapterMerge(adapter_bases(schedule), resident, inventory, tp_rank, tp_size)
        expected = resident_layout(hf_weights(actor, merged=True), tp_rank, tp_size)
        assert sorted(merge.pieces) == sorted(name for name in resident if name != "model.norm.weight")
        for target, base in merge.base.items():
            # The snapshot owns its storage: merging into the resident tensor never changes it.
            assert base.untyped_storage().data_ptr() != resident[target].untyped_storage().data_ptr()
            torch.testing.assert_close(base, resident[target], rtol=0, atol=0)
            factors, geometry = merge._factors(exported, target)
            # One static ATen graph, as the Neuron backend compiles it: tracing fails on data-dependent ops.
            graph = make_fx(_merge_function(geometry))(base, factors)
            torch.testing.assert_close(graph(base, factors), expected[target])


def nested_module(parameters):
    """A module whose named_parameters() reproduces dotted native vLLM names."""
    root = nn.Module()
    for name, value in parameters.items():
        *path, leaf = name.split(".")
        owner = root
        for part in path:
            if not hasattr(owner, part):
                owner.add_module(part, nn.Module())
            owner = getattr(owner, part)
        owner.register_parameter(leaf, nn.Parameter(value, requires_grad=False))
    return root


@pytest.mark.parametrize("lora", [False, True])
def test_receiver_publishes_adapter_inventory_only_for_adapter_schedules(monkeypatch, lora):
    resident = resident_layout(hf_weights(fake_actor(), merged=False), 1, 2)
    model = nested_module(resident)
    model.rank, model.world_size = 1, 2
    published = {}
    store = SimpleNamespace(set=published.__setitem__)
    endpoint = SimpleNamespace(store=store)
    monkeypatch.setattr(torch, "device", lambda value: SimpleNamespace(type="neuron"))
    monkeypatch.setattr(worker_extension, "physical_core", lambda cores, index: 0)
    monkeypatch.setattr(worker_extension, "control_store", lambda topology: object())
    monkeypatch.setattr(worker_extension, "NixlEndpoint", lambda *args, **kwargs: endpoint)
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "0")
    worker = SimpleNamespace(device="neuron:0", rank=1, model_runner=SimpleNamespace(model=model))
    schedule = [(name, tuple(value.shape), "bfloat16") for name, value in export([fake_actor()]).items()]
    if not lora:
        schedule = [(name, tuple(value.shape), "bfloat16") for name, value in hf_weights(fake_actor(), False).items()]
    spec = {"store_host": "localhost", "store_port": 1, "rollout_tp": 2, "timeout_s": 30, "replicas": 1, "replica": 0}
    result = NeuronWorkerExtension.weight_sync_connect(worker, spec, schedule)
    inventory = {name: tuple(shape) for name, shape in json.loads(published["inventory"]).items()}
    state = worker._weight_sync_state
    if lora:
        assert inventory == {name: shape for name, shape, dtype in schedule}
        assert all(tensor.device.type == "cpu" for tensor in state.tensors.values())
        assert set(state.merge.base) == set(resident) - {"model.norm.weight"}
    else:
        assert inventory == {name: tuple(tensor.shape) for name, tensor in resident.items()}
        assert state.merge is None
    assert result["tp_rank"] == 1


def test_disabled_adapters_zero_b_for_the_reference_pass_and_restore_it():
    model = fake_actor()
    inputs = torch.randn(3, HIDDEN)
    linear = model.layers[0].feed_forward.w1
    before = linear(inputs).detach()
    with disabled_adapters([model]):
        torch.testing.assert_close(linear(inputs), inputs @ linear.weight.T)
    torch.testing.assert_close(linear(inputs).detach(), before)
    with pytest.raises(ValueError, match="no LoRA modules"):
        with disabled_adapters([nn.Linear(2, 2)]):
            pass


def test_policy_snapshots_skip_the_frozen_base():
    model = fake_actor()
    linear = model.layers[0].attention.wo
    snapshot = save_model_parts([model])
    assert all("lora_" in name or name.startswith("norm.") for name in snapshot[0])
    with torch.no_grad():
        linear.lora_a.weight.add_(1)
    restore_model_parts([model], snapshot)
    torch.testing.assert_close(linear.lora_a.weight, snapshot[0]["layers.0.attention.wo.lora_a.weight"][0])


def test_native_qwen3_lora_export_matches_torchtitan_fused_qkv_layout():
    """With TorchTitan installed, check the real converter, freezing and fused QKV split."""
    pytest.importorskip("spmd_types")
    pytest.importorskip("torchtitan.components.lora")
    from torchtitan.models import qwen3
    from torchtitan.models.common.attention import FusedQKVLinear
    from torchtitan.models.qwen3.state_dict_adapter import Qwen3StateDictAdapter

    from verl_hardware_plugin.accelerators.neuron.engines.lora import converter_config

    spec = lora_spec(model_config(lora_rank=4, lora_alpha=8))
    model_spec = qwen3.model_registry("debugmodel", attn_backend="sdpa", converters=[converter_config(spec)])
    model = model_spec.model.build()
    model.init_states()
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable and all(".lora_a." in name or ".lora_b." in name for name in trainable)
    assert not any(name.startswith("lm_head.") for name in trainable)
    with torch.no_grad():
        for module in model.modules():
            if hasattr(module, "_lora_scaling"):
                module.lora_b.weight.normal_()
    attention = model.layers["0"].attention
    hf = SimpleNamespace(
        num_attention_heads=attention.n_heads,
        num_key_value_heads=attention.n_kv_heads,
        head_dim=attention.head_dim,
        hidden_size=model_spec.model.dim,
    )
    exported = export([model], hf, Qwen3StateDictAdapter(model_spec.model, None).to_hf)
    fused = attention.qkv_linear
    assert isinstance(fused, FusedQKVLinear)
    effective = fused.wqkv.weight + fused.wqkv._lora_scaling * fused.wqkv.lora_b.weight @ fused.wqkv.lora_a.weight
    split = {"layers.0.attention.qkv_linear.wqkv.weight": effective.detach()}
    FusedQKVLinear._split_qkv_on_save(fused, split, "layers.0.attention.qkv_linear.", None)
    base = {"layers.0.attention.qkv_linear.wqkv.weight": fused.wqkv.weight.detach()}
    FusedQKVLinear._split_qkv_on_save(fused, base, "layers.0.attention.qkv_linear.", None)
    for kind in "qkv":
        name = f"layers.0.attention.qkv_linear.w{kind}.weight"
        projection = f"model.layers.0.self_attn.{kind}_proj"
        delta = exported[projection + ".lora_B.weight"].float() @ exported[projection + ".lora_A.weight"].float()
        torch.testing.assert_close(base[name] + delta, split[name], rtol=2e-2, atol=2e-2)


def _check_sharded_gather(rank, world_size, rendezvous):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

    from verl_hardware_plugin.accelerators.neuron.weight_sync import device_buckets

    # Small tiles: several per sum, most starting at a nonzero storage offset.
    device_buckets.ALL_REDUCE_TILE_BYTES = 64
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("fsdp", "tp"))
        actor = fake_actor(seed=3)
        # TorchTitan TP: colwise linears shard B rows, rowwise linears A columns; FSDP shards rows.
        for name, module in lora_modules([actor]):
            rowwise = name.endswith((".wo", ".w2"))
            for factor, tp in (
                ("lora_a", Shard(1) if rowwise else Replicate()),
                ("lora_b", Replicate() if rowwise else Shard(0)),
            ):
                linear = getattr(module, factor)
                linear.weight = nn.Parameter(distribute_tensor(linear.weight.detach(), mesh, [Shard(0), tp]))
        groups = [mesh["tp"].get_group(), mesh["fsdp"].get_group()]
        gather = AdapterGather([actor], groups, dist.group.WORLD, "cpu")
        exported = adapter_tensors([actor], gather([actor]), to_hf, HF_CONFIG)
        expected = export([fake_actor(seed=3)])
        assert exported.keys() == expected.keys()
        assert all(torch.equal(exported[name], value) for name, value in expected.items())
        # A later policy version: the cached layout must read the live shards again.
        with torch.no_grad():
            for _, module in lora_modules([actor]):
                module.lora_b.weight.add_(1)
        factors = gather([actor])
        for name, module in lora_modules([actor]):
            for factor in ("lora_a", "lora_b"):
                value = getattr(module, factor).weight
                assert isinstance(value, DTensor)
                assert torch.equal(factors[f"{name}.{factor}.weight"], value.full_tensor()), name
        with pytest.raises(ValueError, match="span every actor rank"):
            AdapterGather([actor], groups[:1], dist.group.WORLD, "cpu")
    finally:
        dist.destroy_process_group()


def test_sharded_adapters_are_gathered_bit_exactly_with_one_sum_per_mesh_axis(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_check_sharded_gather, args=(4, f"file://{tmp_path / 'rendezvous'}"), nprocs=4, join=True)
