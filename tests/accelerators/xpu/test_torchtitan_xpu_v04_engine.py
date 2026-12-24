# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""The XPU engine for TorchTitan 0.4 (TrainingEngine API): registration and the pieces that do not need a device."""

import dataclasses
import functools
import importlib
import os
import tempfile
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torchtitan.training_engine")
pytest.importorskip("verl")

from torchtitan.config.parallelism import ParallelismConfig  # noqa: E402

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


def test_short_micro_batches_are_padded_past_the_flex_decode_kernel():
    # PyTorch compiles flex attention with its decode kernel below 128 query tokens
    assert 60 + _pad_size(60) == 128 and _pad_size(128) == 0
    assert 60 + _pad_size(60, cp=2) == 256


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


def _hf_qwen3(model_type="qwen3", **sizes):
    hf = dict(
        model_type=model_type,
        hidden_size=256,
        num_hidden_layers=8,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=2048,
        intermediate_size=3072,
        tie_word_embeddings=False,
        max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6},
    )
    if model_type == "qwen3_moe":
        hf.update(moe_intermediate_size=768, num_experts=64, num_experts_per_tok=8, norm_topk_prob=True)
    hf.update(sizes)
    return SimpleNamespace(**hf)


def _canonical(obj):
    """A config as plain data; init functions compare by name and captured values, not identity."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        fields = {f.name: _canonical(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
        return type(obj).__qualname__, fields
    if isinstance(obj, dict):
        return {key: _canonical(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_canonical(value) for value in obj]
    if isinstance(obj, functools.partial):
        return "partial", _canonical(obj.func), _canonical(obj.args), _canonical(obj.keywords)
    if callable(obj):
        cells = getattr(obj, "__closure__", None) or []
        return getattr(obj, "__qualname__", type(obj).__name__), _canonical([c.cell_contents for c in cells])
    return obj


_STOCK_SIZES = {
    "debugmodel_moe": _hf_qwen3("qwen3_moe"),
    "0.6B": _hf_qwen3(hidden_size=1024, num_hidden_layers=28, vocab_size=151936, tie_word_embeddings=True),
    "30B-A3B": _hf_qwen3(
        "qwen3_moe",
        hidden_size=2048,
        num_hidden_layers=48,
        num_attention_heads=32,
        num_key_value_heads=4,
        vocab_size=151936,
        num_experts=128,
    ),
}


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("flavor", list(_STOCK_SIZES))
def test_config_from_sizes_equals_the_stock_flavor(flavor, tp):
    module = importlib.import_module("torchtitan.models.qwen3")
    parallelism = ParallelismConfig(tensor_parallel_degree=tp, enable_sequence_parallel=tp > 1)
    stock = module.build_model_config(flavor, parallelism=parallelism, seq_len=512, attn_backend="flex")
    built = engine_mod._qwen3_config_from_sizes(
        _STOCK_SIZES[flavor], parallelism=parallelism, seq_len=512, attn_type="flex"
    )
    assert _canonical(built) == _canonical(stock)


def _build(hf, max_seq_len=None):
    return engine_mod.build_torchtitan_model_config(
        hf, parallelism=ParallelismConfig(), max_seq_len=max_seq_len, attn_type="flex"
    )


def test_model_without_a_flavor_is_built_from_its_sizes():
    hf = _hf_qwen3(
        "qwen3_moe",
        hidden_size=1024,
        num_hidden_layers=3,
        vocab_size=151936,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=3072,
        tie_word_embeddings=True,
    )
    cfg, seq_len = _build(hf)
    assert seq_len == 4096  # the HF config's position limit, below the default RoPE cache
    assert (cfg.dim, len(cfg.layers), cfg.vocab_size, cfg.enable_weight_tying) == (1024, 3, 151936, True)
    routers = engine_mod._moe_router_configs(cfg)
    assert [(r.num_experts, r.top_k) for r in routers] == [(4, 2)] * 3


def test_stock_flavor_is_used_when_one_matches():
    cfg, seq_len = _build(_STOCK_SIZES["0.6B"], max_seq_len=640)
    assert seq_len == 640 and len(cfg.layers) == 28


def test_other_expert_count_or_top_k_is_not_the_flavor():
    for sizes in (dict(num_experts=16), dict(num_experts_per_tok=4)):
        hf = _hf_qwen3("qwen3_moe", **sizes)
        with pytest.raises(ValueError, match="No torchtitan flavor"):
            engine_mod.derive_torchtitan_name_and_flavor(hf)
        router = engine_mod._moe_router_configs(_build(hf)[0])[0]
        assert (router.num_experts, router.top_k) == (hf.num_experts, hf.num_experts_per_tok)


@pytest.mark.parametrize(
    "sizes, reason",
    [
        (dict(norm_topk_prob=False), "norm_topk_prob"),
        (dict(mlp_only_layers=[0]), "mlp_only_layers"),
        (dict(attention_bias=True), "attention_bias"),
        (dict(rope_parameters={"rope_type": "yarn", "rope_theta": 1e6}), "rope_type"),
        (dict(rope_parameters=None, rope_scaling={"type": "linear", "factor": 2.0}, rope_theta=1e6), "rope_type"),
    ],
)
def test_config_the_builders_cannot_express_is_rejected(sizes, reason):
    hf = _hf_qwen3("qwen3_moe", num_hidden_layers=2, **sizes)
    with pytest.raises(ValueError, match=reason):
        _build(hf)


@pytest.mark.parametrize("name", [None, "headtail", "ptrr"])
def test_cp_load_balancer_env(monkeypatch, name):
    monkeypatch.delenv("VERL_XPU_TORCHTITAN_CP_LOAD_BALANCER", raising=False)
    if name:
        monkeypatch.setenv("VERL_XPU_TORCHTITAN_CP_LOAD_BALANCER", name)
    config = engine_mod._cp_load_balancer_config()
    assert (config is None) if name is None else (config is not None)


def test_cp_load_balancer_env_rejects_unknown_name(monkeypatch):
    monkeypatch.setenv("VERL_XPU_TORCHTITAN_CP_LOAD_BALANCER", "round_robin")
    with pytest.raises(ValueError, match="expected one of"):
        engine_mod._cp_load_balancer_config()


def _spawn(worker, world=2):
    """Run ``worker(rank, world, init_file, queue)`` on gloo ranks and return what each rank queued, by rank."""
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target=worker, args=(r, world, os.path.join(tmp, "pg"), queue)) for r in range(world)]
        for p in procs:
            p.start()
        results = dict(queue.get(timeout=300) for _ in procs)
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0
    return results


def _cp_worker(rank, world, init_file, out_queue):
    """Log-probs from TorchTitan's permuted, CP-sharded inputs, restored by the engine, per load balancer."""
    import importlib

    import torch.distributed as dist
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed import parallelism_context as pc_module

    pc_module.device_type = "cpu"  # torchtitan defaults to "cuda" on a host without an accelerator
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        module = importlib.import_module("torchtitan.models.qwen3")
        length = 512
        parallelism = ParallelismConfig()
        cfg = module.build_model_config("debugmodel", parallelism=parallelism, seq_len=length, attn_backend="flex")
        cfg = engine_mod.TorchTitanXPUV04Engine._apply_context_parallel(cfg)
        parallelism.context_parallel_degree = world
        context = pc_module.ParallelismContext(
            dp_replicate=1, dp_shard=1, cp=world, tp=1, pp=1, ep=1, world_size=world, enable_sequence_parallel=False
        )
        context.build_mesh()
        with torch.device("meta"):
            model = cfg.build()
        # documents of very different lengths, so PTRR has something to balance
        lengths = [300, 20, 100, 92]
        positions = torch.cat([torch.arange(n) for n in lengths])
        results = {}
        for name in ("headtail", "ptrr"):
            os.environ["VERL_XPU_TORCHTITAN_CP_LOAD_BALANCER"] = name
            parallelism.context_parallel_load_balancer = engine_mod._cp_load_balancer_config()
            engine = object.__new__(engine_mod.TorchTitanXPUV04Engine)
            engine._seq_len = length
            engine.engine_config = SimpleNamespace(pad_to_length=False, pad_to_length_bucket=None)
            engine.parallelism_context = context
            engine.config = SimpleNamespace(parallelism=parallelism)
            engine.engine = SimpleNamespace(model_parts=[model])
            ids = torch.nested.nested_tensor(list(torch.arange(length).split(lengths)), layout=torch.jagged)
            pos = torch.nested.nested_tensor(list(positions.split(lengths)), layout=torch.jagged)
            batch = {"input_ids": ids, "position_ids": pos}
            with context.activate_spmd():
                inputs, _, output_args = engine.prepare_model_inputs(batch)
                # stand-in model: each token's "log-prob" is its own id (== original position here)
                local = inputs.float().requires_grad_()
                out = engine.prepare_model_outputs(local * 1.0, local * 2.0, output_args, batch)
            got = out["log_probs"].values()
            got.backward(torch.arange(length, dtype=torch.float32))
            results[name] = (
                torch.equal(got.detach(), torch.arange(length, dtype=torch.float32)),
                torch.equal(out["entropy"].values().detach(), 2 * torch.arange(length, dtype=torch.float32)),
                torch.equal(local.grad, inputs.float()),  # each rank gets back the grad of its own tokens
                not torch.equal(inputs, torch.arange(length).chunk(world)[rank]),  # really permuted
            )
        out_queue.put((rank, results))
    finally:
        dist.destroy_process_group()


def test_cp_load_balanced_logprobs_return_in_token_order():
    results = _spawn(_cp_worker)
    for name in ("headtail", "ptrr"):
        for rank in (0, 1):
            assert results[rank][name][:3] == (True, True, True), (name, rank)
        assert results[0][name][3] or results[1][name][3], name


def _shard_export_worker(rank, world, init_file, out_queue):
    """Rebuild every HF tensor from all ranks' shard export (and delta export) and compare with the full export."""
    import importlib

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed.fsdp import linear_param_shard_placements

    from verl.workers.engine.spec import derive_dtensor_placement, translate_flat_indices

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        module = importlib.import_module("torchtitan.models.qwen3")
        results = {}
        for flavor in ("debugmodel", "debugmodel_moe"):
            torch.manual_seed(0)
            cfg = module.build_model_config(flavor, parallelism=ParallelismConfig(), attn_backend="flex")
            with torch.device("meta"):
                model = cfg.build()
            model.to_empty(device="cpu")
            with torch.no_grad():
                for p in model.parameters():
                    p.normal_(std=0.02)
            if world == 4:  # HSDP: 2 replicas of 2 shards
                mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp_replicate", "dp_shard"))
            else:
                mesh = init_device_mesh("cpu", (world,))
            for layer in model.layers.values():
                # TorchTitan's placement for its stacked linears (w13 is cut on the matrix rows, not on w1/w3)
                fully_shard(layer, mesh=mesh, shard_placement_fn=linear_param_shard_placements(layer).get)
            fully_shard(model, mesh=mesh)

            engine = object.__new__(engine_mod.TorchTitanXPUV04Engine)
            adapter = type(model).state_dict_adapter_cls(cfg, None)
            engine.engine = SimpleNamespace(state_dict_adapter=adapter, model_parts=[model])
            engine._is_offload_param = False
            engine_mod.load_fsdp_model_to_gpu = lambda m: None
            engine_mod.get_device_id = lambda: "cpu"

            def full_export(engine=engine):
                return {name: tensor.float().clone() for name, tensor in engine.get_per_tensor_param()[0]}

            def assemble(entries, rebuilt):
                """entries: [(name, full_shape, flat indices, values)] from this rank; applied from all ranks."""
                gathered = [None] * world
                dist.all_gather_object(gathered, entries)
                writes = {}
                for name, shape, index, value in (entry for part in gathered for entry in part):
                    target = rebuilt.setdefault(name, torch.full(shape, float("nan")))
                    target.view(-1)[index.long()] = value.float()
                    writes[name] = writes.get(name, 0) + index.numel()
                return writes

            want = full_export()
            entries, sharded = [], 0
            for name, local, spec in engine.get_per_tensor_param_shard()[0]:
                place, contributes, _ = derive_dtensor_placement(spec)
                sharded += local.numel() < torch.Size(spec.full_shape).numel()
                if contributes:
                    index = translate_flat_indices(torch.arange(local.numel()), place)
                    entries.append((name, tuple(spec.full_shape), index, local.clone()))
            rebuilt = {}
            writes = assemble(entries, rebuilt)
            exact = rebuilt.keys() == want.keys() and all(torch.equal(rebuilt[n], want[n]) for n in want)
            once = all(writes[n] == want[n].numel() for n in want)

            engine.delta_pin_snapshots = False
            engine.prime_delta_snapshots()
            with torch.no_grad():
                for p in model.parameters():
                    p.to_local()[::3] += 0.5
            entries = []
            for slots, _, _, index, value, _ in engine.get_per_tensor_param_delta_shard()[0]:
                ((name, shape),) = slots
                entries.append((name, shape, index.clone(), value.float().clone()))
            assemble(entries, rebuilt)
            updated = full_export()
            delta = all(torch.equal(rebuilt[n], updated[n]) for n in updated)
            changed = any(not torch.equal(updated[n], want[n]) for n in want)
            results[flavor] = (exact, once, sharded > 0, delta, changed)
        out_queue.put((rank, results))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 3, 4])  # 3 gives uneven shards, 4 is HSDP 2x2
def test_shard_and_delta_export_rebuild_the_full_export(world):
    results = _spawn(_shard_export_worker, world)
    for rank in range(world):
        for flavor, checks in results[rank].items():
            assert checks == (True,) * 5, (rank, flavor, checks)


def _tp_export_worker(rank, world, init_file, out_queue):
    """Shard export of a model parallelized by TorchTitan itself under FSDP x TP, against the full export."""
    import importlib

    import torch.distributed as dist
    from torch.distributed.tensor import distribute_tensor
    from torch.distributed.tensor.placement_types import Shard
    from torchtitan.config import TrainingConfig
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed import parallelism_context as pc_module

    from verl.workers.engine.spec import derive_dtensor_placement, translate_flat_indices

    pc_module.device_type = "cpu"  # torchtitan defaults to "cuda" on a host without an accelerator
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        shards = world // 2
        module = importlib.import_module("torchtitan.models.qwen3")
        parallelism = ParallelismConfig(
            data_parallel_shard_degree=shards, tensor_parallel_degree=2, enable_sequence_parallel=True
        )
        cfg = module.build_model_config("debugmodel", parallelism=parallelism, attn_backend="flex")
        context = pc_module.ParallelismContext(
            dp_replicate=1, dp_shard=shards, cp=1, tp=2, pp=1, ep=1, world_size=world, enable_sequence_parallel=True
        )
        context.build_mesh()
        with context.activate_spmd(), torch.device("meta"):
            model = cfg.build()
        model = model.parallelize(
            parallelism_context=context,
            training=TrainingConfig(),
            parallelism=parallelism,
            local_compile_regions=[],
            activation_remat=None,
            dump_folder=tempfile.gettempdir(),
        )
        with context.activate_spmd():
            model.to_empty(device="cpu")
        torch.manual_seed(0)  # same full weights on every rank, each keeping its own shard of them
        with torch.no_grad():
            for _, p in sorted(model.named_parameters()):
                full = torch.randn(p.shape, dtype=p.dtype) * 0.02
                p.to_local().copy_(distribute_tensor(full, p.device_mesh, p.placements, src_data_rank=None).to_local())

        engine = object.__new__(engine_mod.TorchTitanXPUV04Engine)
        adapter = type(model).state_dict_adapter_cls(cfg, None)
        engine.engine = SimpleNamespace(state_dict_adapter=adapter, model_parts=[model])
        engine._is_offload_param = False
        engine_mod.load_fsdp_model_to_gpu = lambda m: None
        engine_mod.get_device_id = lambda: "cpu"

        want = {name: tensor.float().clone() for name, tensor in engine.get_per_tensor_param()[0]}
        entries, plain = [], True
        for name, local, spec in engine.get_per_tensor_param_shard()[0]:
            plain = plain and all(type(p) is Shard and p.dim == 0 or p.is_replicate() for p in spec.placements or ())
            place, contributes, _ = derive_dtensor_placement(spec)
            if contributes:
                index = translate_flat_indices(torch.arange(local.numel()), place)
                entries.append((name, tuple(spec.full_shape), index, local.float().clone()))
        gathered = [None] * world
        dist.all_gather_object(gathered, entries)
        rebuilt = {}
        for name, shape, index, value in (entry for part in gathered for entry in part):
            rebuilt.setdefault(name, torch.full(shape, float("nan"))).view(-1)[index.long()] = value
        exact = rebuilt.keys() == want.keys() and all(torch.equal(rebuilt[n], want[n]) for n in want)
        out_queue.put((rank, (exact, plain)))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [4, 6])  # tp 2 x shard 2, and x shard 3, where the strided shards are uneven
def test_shard_export_under_tensor_parallel_uses_only_plain_shards(world):
    results = _spawn(_tp_export_worker, world)
    assert results == {rank: (True, True) for rank in range(world)}
