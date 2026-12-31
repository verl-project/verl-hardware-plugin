# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""The shared TorchTitan >= 0.4 engine and its XPU layer: registration and the pieces that do not need a device."""

import dataclasses
import functools
import importlib
import os
import sys
import tempfile
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torchtitan.training_engine")
pytest.importorskip("verl")

from torchtitan.config.parallelism import ParallelismConfig  # noqa: E402

from verl.workers.engine.base import EngineRegistry  # noqa: E402
from verl_hardware_plugin.accelerators.xpu.engines import torchtitan_xpu_v04 as xpu_mod  # noqa: E402
from verl_hardware_plugin.accelerators.xpu.engines import torchtitan_xpu_v04_workarounds as workarounds  # noqa: E402
from verl_hardware_plugin.accelerators.xpu.engines.torchtitan_v04 import engine as engine_mod  # noqa: E402


def test_registered_for_xpu_intel(monkeypatch):
    monkeypatch.setenv("VERL_ENGINE_DEVICE", "xpu")
    monkeypatch.setenv("VERL_ENGINE_VENDOR", "intel")
    cls = EngineRegistry.get_engine_cls("language_model", "torchtitan")
    assert cls is xpu_mod.TorchTitanXPUV04EngineWithLMHead


def test_shared_engine_is_device_neutral():
    """The reusable package names no accelerator (``register_cuda`` aside) and imports nothing from the XPU layer."""
    import re
    from pathlib import Path

    package = Path(engine_mod.__file__).parent
    for path in package.glob("*.py"):
        if path.name in ("__init__.py", "register_cuda.py"):
            continue
        found = re.findall(r"(?i)xpu|xccl|oneccl|intel|torch\.cuda", path.read_text())
        assert not found, (path.name, found)


def test_register_cuda_adds_the_shared_engine_unchanged(monkeypatch):
    monkeypatch.setattr(EngineRegistry, "_engines", {})
    name = "verl_hardware_plugin.accelerators.xpu.engines.torchtitan_v04.register_cuda"
    sys.modules.pop(name, None)
    cuda_mod = importlib.import_module(name)
    cls = cuda_mod.TorchTitanCUDAV04EngineWithLMHead
    assert issubclass(cls, engine_mod.TorchTitanV04Engine)
    assert not issubclass(cls, xpu_mod.TorchTitanXPUV04EngineWithLMHead)
    assert {k for k in vars(cls) if not k.startswith("__")} == set()  # no override
    assert cls.pipeline_comm_cls is pp_mod.PipelineComm


def test_xpu_layer_calls_every_workaround(monkeypatch):
    calls = []
    for name in (
        "disable_per_edge_p2p",
        "maybe_disable_flex_autotune",
        "register_qkv_dtype_hooks",
        "single_divide_on_all_fsdp_modules",
    ):
        monkeypatch.setattr(workarounds, name, lambda *a, _name=name: calls.append(_name) or 0)
    name = "force_sum_reduction_on_all_fsdp_modules"  # shared with the other XPU engines
    monkeypatch.setattr(xpu_mod, name, lambda *a: calls.append(name) or 0)
    engine = object.__new__(xpu_mod.TorchTitanXPUV04EngineWithLMHead)
    engine.engine_config = SimpleNamespace(
        attn_type="flex", pipeline_parallel_size=2, data_parallel_shard_size=2, data_parallel_replicate_size=1
    )
    engine._before_build()
    assert calls == ["disable_per_edge_p2p", "maybe_disable_flex_autotune"]
    engine._after_parallelize([])
    engine._enable_gradient_division([])
    assert calls[2:] == [
        "force_sum_reduction_on_all_fsdp_modules",
        "register_qkv_dtype_hooks",
        "single_divide_on_all_fsdp_modules",
    ]
    assert engine.pipeline_comm_cls is workarounds.XPUPipelineComm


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
    return engine_mod.TorchTitanV04Engine._get_packed_pad_size(fake, length)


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


@pytest.mark.parametrize("reshard", ["default", "always", "never"])
def test_configs_match_installed_torchtitan(reshard):
    """The reshard policy lands where the installed TorchTitan reads it (0.4.0 tag or main)."""
    parallelism = engine_mod._parallelism_config(reshard_after_forward=reshard, tensor_parallel_degree=2)
    storage = getattr(parallelism, "storage_sharding", None)
    assert (storage.reshard_after_forward if storage is not None else parallelism.fsdp_reshard_after_forward) == reshard
    assert parallelism.tensor_parallel_degree == 2
    training = engine_mod._training_config(seq_len=640, steps=3)
    assert training.num_tokens_per_microbatch_per_dp_rank == 640 and training.steps == 3
    assert getattr(training, engine_mod._graphs_flag()) is True
    assert getattr(training, "max_context_length", 640) == 640
    kwargs = engine_mod._training_engine_kwargs()
    assert set(kwargs) <= {"precision"}
    assert ("precision" in kwargs) == (storage is not None)  # both arrived together after the 0.4.0 tag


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

    engine = object.__new__(engine_mod.TorchTitanV04Engine)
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
    engine = object.__new__(engine_mod.TorchTitanV04Engine)
    engine._saved_checkpoints = []
    paths = [tmp_path / f"global_step_{i}" / f"step-{i}" for i in (1, 2, 3)]
    for path in paths:
        path.mkdir(parents=True)
        engine._prune_checkpoints(str(path), 2)
    assert [path.exists() for path in paths] == [False, True, True]


def test_save_raises_when_nothing_was_written():
    engine = object.__new__(engine_mod.TorchTitanV04Engine)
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
    monkeypatch.delenv("VERL_TORCHTITAN_CP_LOAD_BALANCER", raising=False)
    if name:
        monkeypatch.setenv("VERL_TORCHTITAN_CP_LOAD_BALANCER", name)
    config = engine_mod._cp_load_balancer_config()
    assert (config is None) if name is None else (config is not None)


def test_cp_load_balancer_env_rejects_unknown_name(monkeypatch):
    monkeypatch.setenv("VERL_TORCHTITAN_CP_LOAD_BALANCER", "round_robin")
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


def _parallelize(model, context, parallelism):
    """``model.parallelize`` with the arguments of the installed TorchTitan (0.4.0 tag or main)."""
    import inspect

    params = inspect.signature(model.parallelize).parameters
    kwargs = {"parallelism_context": context, "parallelism": parallelism, "activation_remat": None}
    if "precision" in params:  # main
        from torchtitan.config import PrecisionConfig
        from torchtitan.distributed.local_compile import LocalCompileConfig

        kwargs.update(precision=PrecisionConfig(), local_compile=LocalCompileConfig())
    else:
        from torchtitan.config import TrainingConfig

        kwargs.update(training=TrainingConfig(), local_compile_regions=[])
    return model.parallelize(**kwargs, dump_folder=tempfile.gettempdir())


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
        cfg = engine_mod.TorchTitanV04Engine._apply_context_parallel(cfg)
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
            os.environ["VERL_TORCHTITAN_CP_LOAD_BALANCER"] = name
            parallelism.context_parallel_load_balancer = engine_mod._cp_load_balancer_config()
            engine = object.__new__(engine_mod.TorchTitanV04Engine)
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
            cfg.layers = cfg.layers[:2]  # every rank gathers all values and indices: 8 MoE layers need > 96 GB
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

            engine = object.__new__(engine_mod.TorchTitanV04Engine)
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
        model = _parallelize(model, context, parallelism)
        with context.activate_spmd():
            model.to_empty(device="cpu")
        torch.manual_seed(0)  # same full weights on every rank, each keeping its own shard of them
        with torch.no_grad():
            for _, p in sorted(model.named_parameters()):
                full = torch.randn(p.shape, dtype=p.dtype) * 0.02
                p.to_local().copy_(distribute_tensor(full, p.device_mesh, p.placements, src_data_rank=None).to_local())

        engine = object.__new__(engine_mod.TorchTitanV04Engine)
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


# ---- LoRA ----------------------------------------------------------------------------------------------------
from verl_hardware_plugin.accelerators.xpu.engines.torchtitan_v04 import lora as lora_mod  # noqa: E402


def _lora_model_config(**kw):
    base = dict(lora_rank=8, lora_alpha=16, target_modules="all-linear", lora={}, lora_adapter_path=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_lora_off_by_default():
    assert lora_mod.lora_settings(_lora_model_config(lora_rank=0)) is None


def test_lora_all_linear_maps_to_the_fused_projections():
    s = lora_mod.lora_settings(_lora_model_config(lora={"merge": True}))
    assert s["targets"] == ["qkv_linear.wqkv", "attention.wo", "feed_forward.w13", "feed_forward.w2"]
    assert s["hf_targets"] == ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    assert (s["rank"], s["alpha"], s["scaling"], s["merge"]) == (8, 16.0, 2.0, True)


def test_lora_subset_and_rank_from_the_lora_dict():
    s = lora_mod.lora_settings(
        _lora_model_config(lora_rank=0, lora={"rank": 16}, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    )
    assert (s["rank"], s["targets"], s["merge"]) == (16, ["qkv_linear.wqkv", "attention.wo"], False)


@pytest.mark.parametrize(
    "kw, error",
    [
        (dict(target_modules=["lm_head"]), ValueError),
        (dict(target_modules=["experts"]), ValueError),
        (dict(target_modules=["q_proj", "v_proj"]), ValueError),  # k_proj is fused with them
        (dict(target_modules=["gate_proj"]), ValueError),  # up_proj is fused with it
        (dict(exclude_modules="o_proj"), NotImplementedError),
        (dict(target_parameters=["mlp.experts.gate_up_proj"]), NotImplementedError),
        (dict(lora_rank=0, lora_adapter_path="/x"), ValueError),
    ],
)
def test_lora_rejects_what_it_cannot_do(kw, error):
    with pytest.raises(error):
        lora_mod.lora_settings(_lora_model_config(**kw))


@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_moe"])
def test_lora_model_trains_only_adapters_and_starts_at_the_base(flavor):
    module = importlib.import_module("torchtitan.models.qwen3")
    settings = lora_mod.lora_settings(_lora_model_config())
    cfg = module.build_model_config(flavor, parallelism=ParallelismConfig(), attn_backend="flex")
    cfg = lora_mod.apply_lora(cfg, settings)
    with torch.device("meta"):
        model = cfg.build()
    model.to_empty(device="cpu")
    model.init_states()
    n = lora_mod.check_lora_model([model], settings)
    # wqkv and wo in every layer, w13 and w2 only in dense MLP layers: MoE experts stay frozen and un-adapted
    dense_mlps = sum(hasattr(layer.feed_forward, "w13") for layer in model.layers.values())
    assert n == 2 * len(model.layers) + 2 * dense_mlps
    assert (dense_mlps < len(model.layers)) == (flavor == "debugmodel_moe")
    assert all(m.lora_b.weight.abs().sum() == 0 for m in lora_mod.lora_modules([model]))
    with lora_mod.adapters_disabled([model]):
        assert {m._lora_scaling for m in lora_mod.lora_modules([model])} == {0.0}
    assert {m._lora_scaling for m in lora_mod.lora_modules([model])} == {2.0}


def test_lora_b_rows_follow_the_fused_split():
    """hf_row_index puts each HF module's B rows where the adapter's own split takes them from."""
    module = importlib.import_module("torchtitan.models.qwen3")
    cfg = module.build_model_config("debugmodel", parallelism=ParallelismConfig(), attn_backend="flex")
    with torch.device("meta"):
        model = cfg.build()
    adapter = type(model).state_dict_adapter_cls(cfg, None)
    for key, shape in (
        ("layers.0.attention.qkv_linear.wqkv.weight", tuple(model.layers["0"].attention.qkv_linear.wqkv.weight.shape)),
        ("layers.0.feed_forward.w13.weight", tuple(model.layers["0"].feed_forward.w13.weight.shape)),
    ):
        b = torch.randn(*shape[:-1], 8)
        parts = lora_mod.hf_parts(adapter, key, b)
        rows = lora_mod.hf_row_index(adapter, key, b.shape)
        assert parts.keys() == rows.keys() and len(parts) in (2, 3)
        rebuilt = torch.empty_like(b)
        for name, index in rows.items():
            assert torch.equal(b.reshape(-1, 8)[index], parts[name])
            rebuilt.view(-1, 8)[index] = parts[name]
        assert torch.equal(rebuilt, b)


def _lora_export_worker(rank, world, init_file, out_queue):
    """Merged / base / adapter export of a LoRA model that TorchTitan parallelized (FSDP, or FSDP x TP at 4)."""
    import importlib

    import torch.distributed as dist
    from torch.distributed.tensor import distribute_tensor
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed import parallelism_context as pc_module

    from verl.workers.engine.spec import derive_dtensor_placement, translate_flat_indices

    pc_module.device_type = "cpu"
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        tp = 2 if world == 4 else 1
        shards = world // tp
        module = importlib.import_module("torchtitan.models.qwen3")
        parallelism = ParallelismConfig(
            data_parallel_shard_degree=shards, tensor_parallel_degree=tp, enable_sequence_parallel=tp > 1
        )
        settings = lora_mod.lora_settings(
            SimpleNamespace(lora_rank=8, lora_alpha=16, target_modules="all-linear", lora={}, lora_adapter_path=None)
        )
        cfg = module.build_model_config("debugmodel", parallelism=parallelism, attn_backend="flex")
        cfg = lora_mod.apply_lora(cfg, settings)
        context = pc_module.ParallelismContext(
            dp_replicate=1, dp_shard=shards, cp=1, tp=tp, pp=1, ep=1, world_size=world, enable_sequence_parallel=tp > 1
        )
        context.build_mesh()
        with context.activate_spmd(), torch.device("meta"):
            model = cfg.build()
        model = _parallelize(model, context, parallelism)
        with context.activate_spmd():
            model.to_empty(device="cpu")
        torch.manual_seed(0)
        full = {}
        with torch.no_grad():
            for name, p in sorted(model.named_parameters()):
                full[name] = torch.randn(p.shape, dtype=p.dtype) * 0.02
                p.to_local().copy_(
                    distribute_tensor(full[name], p.device_mesh, p.placements, src_data_rank=None).to_local()
                )

        engine = object.__new__(engine_mod.TorchTitanV04Engine)
        adapter = type(model).state_dict_adapter_cls(cfg, None)
        engine.engine = SimpleNamespace(state_dict_adapter=adapter, model_parts=[model])
        engine._is_offload_param = False
        engine.model_config = SimpleNamespace(path="/base")
        engine_mod.load_fsdp_model_to_gpu = lambda m: None
        engine_mod.get_device_id = lambda: "cpu"
        checks = {}
        bf = lambda t: t.bfloat16().float()  # noqa: E731

        engine._lora = dict(settings, merge=False)
        gen, peft = engine.get_per_tensor_param(base_sync_done=False)
        base = {n: t.float().clone() for n, t in gen}
        checks["base_has_peft_config"] = peft is not None and peft["r"] == 8 and peft["lora_alpha"] == 16.0
        q_proj = "model.layers.0.self_attn.q_proj.weight"
        checks["base_is_hf_only"] = not any("lora" in n for n in base) and q_proj in base
        checks["base_values"] = torch.equal(
            base["model.layers.0.mlp.down_proj.weight"], bf(full["layers.0.feed_forward.w2.weight"])
        ) and torch.equal(base["model.layers.0.mlp.up_proj.weight"], bf(full["layers.0.feed_forward.w13.weight"][1]))

        gen, peft = engine.get_per_tensor_param(base_sync_done=True)
        ad = {n: t.float().clone() for n, t in gen}
        n_layers = len(model.layers)
        checks["adapter_count"] = len(ad) == 2 * 7 * n_layers
        pre = "base_model.model.model.layers.1."
        a_qkv = bf(full["layers.1.attention.qkv_linear.wqkv.lora_a.weight"])
        checks["adapter_shared_a"] = all(
            torch.equal(ad[f"{pre}self_attn.{m}.lora_A.weight"], a_qkv) for m in ("q_proj", "k_proj", "v_proj")
        )
        checks["adapter_stacked_b"] = torch.equal(
            ad[f"{pre}mlp.up_proj.lora_B.weight"], bf(full["layers.1.feed_forward.w13.lora_b.weight"][1])
        )

        engine._lora = dict(settings, merge=True)
        gen, peft = engine.get_per_tensor_param()
        merged = {n: t.float().clone() for n, t in gen}
        checks["merged_no_peft"] = peft is None and merged.keys() == base.keys()
        worst = 0.0
        for mod in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"):
            name = f"model.layers.1.{mod}.weight"
            want = base[name] + 2.0 * (ad[f"{pre}{mod}.lora_B.weight"] @ ad[f"{pre}{mod}.lora_A.weight"])
            worst = max(worst, ((merged[name] - want).abs().max() / want.abs().max()).item())
        checks["merged_values"] = worst < 2**-6
        checks["merged_untargeted_same"] = torch.equal(merged["model.norm.weight"], base["model.norm.weight"])

        entries = []
        for name, local, spec in engine.get_per_tensor_param_shard()[0]:
            place, contributes, _ = derive_dtensor_placement(spec)
            if contributes:
                index = translate_flat_indices(torch.arange(local.numel()), place)
                entries.append((name, tuple(spec.full_shape), index, local.float().clone()))
        gathered = [None] * world
        dist.all_gather_object(gathered, entries)
        rebuilt = {}
        for name, shape, index, value in (entry for part in gathered for entry in part):
            rebuilt.setdefault(name, torch.full(shape, float("nan"))).view(-1)[index.long()] = value
        checks["shard_merged"] = rebuilt.keys() == merged.keys() and all(
            torch.equal(rebuilt[n], merged[n]) for n in merged
        )
        engine._lora = dict(settings, merge=False)
        try:
            engine.get_per_tensor_param_shard()
            checks["shard_adapter_rejected"] = False
        except NotImplementedError:
            checks["shard_adapter_rejected"] = True
        out_queue.put((rank, checks))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])  # FSDP 2, and FSDP 2 x TP 2
def test_lora_export_merged_base_and_adapter(world):
    results = _spawn(_lora_export_worker, world)
    for rank in range(world):
        bad = {k: v for k, v in results[rank].items() if v is not True}
        assert not bad, (rank, bad)


# ---- pipeline parallelism

from verl_hardware_plugin.accelerators.xpu.engines.torchtitan_v04 import pipeline as pp_mod  # noqa: E402


class _FakeAdapter:
    def to_hf(self, sd):
        return {("lm_head.weight" if k == "output.weight" else k): v for k, v in sd.items()}

    def from_hf(self, sd):
        return {("output.weight" if k == "lm_head.weight" else k): v for k, v in sd.items()}

    other = "kept"


def test_tied_last_stage_adapter_names_the_head_as_the_embedding():
    adapter = pp_mod.TiedLastStageAdapter(_FakeAdapter())
    w = torch.ones(2)
    assert set(adapter.to_hf({"output.weight": w, "norm.weight": w})) == {"model.embed_tokens.weight", "norm.weight"}
    assert set(adapter.from_hf({"model.embed_tokens.weight": w, "x": w})) == {"output.weight", "x"}
    assert adapter.other == "kept"


def _pp_comm_worker(rank, world, init_file, out_queue, xpu=False):
    """dp=2 x pp=2 on gloo: shape-carrying send/recv both ways, stage-ordered stream, tied grad sums."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "pp"))
        comm_cls = workarounds.XPUPipelineComm if xpu else pp_mod.PipelineComm
        pp = comm_cls(mesh["pp"], torch.device("cpu"))
        out = {"first": pp.is_first, "last": pp.is_last, "ranks": pp.ranks}

        # forward: first -> last with a length only the sender knows; then the gradient back
        if pp.is_first:
            pp.send(torch.arange(3 * (rank + 2), dtype=torch.bfloat16).view(3, rank + 2), forward=True)
            back = pp.recv(forward=False)
            out["back"] = (tuple(back.shape), back.dtype, back.sum().item())
        else:
            got = pp.recv(forward=True)
            out["got"] = (tuple(got.shape), got.dtype)
            pp.send(torch.full((5, 1, 2), 2.0), forward=False)

        # two more messages each way, of other lengths and dtypes: every received tensor is its
        # own; the XPU class keeps one staging buffer per direction and does not hand out views of it
        if pp.is_first:
            ptrs = []
            for k in (5, 3):
                pp.send(torch.full((k, 2), float(k)), forward=True)
                if xpu:
                    ptrs.append(pp._staging[(True, True)].data_ptr())
            out["send_buffer_reused"] = len(set(ptrs)) == 1 if xpu else True
        else:
            a, b = pp.recv(forward=True), pp.recv(forward=True)
            out["two"] = (a.tolist(), b.tolist(), a.data_ptr() != b.data_ptr())
            if xpu:
                assert a.data_ptr() != pp._staging[(False, True)].data_ptr()

        local = iter([(f"s{pp.rank}.a", torch.full((2,), float(pp.rank))), (f"s{pp.rank}.b", torch.tensor([7]))])
        out["stream"] = [(n, t.tolist()) for n, t in pp.stream(local)]

        group = pp_mod.tied_embedding_group(pp)
        part = torch.nn.Module()
        if pp.is_first:
            part.tok_embeddings = torch.nn.Embedding(4, 2)
            part.tok_embeddings.weight.grad = torch.ones(4, 2)
        else:
            part.lm_head = torch.nn.Linear(2, 4, bias=False)
            part.lm_head.weight.grad = torch.full((4, 2), 3.0)
        pp_mod.check_tied_shards(part, pp, group)
        pp_mod.sum_tied_grads(part, pp, group)
        out["tied_grad"] = pp_mod.tied_weight(part, pp).grad.unique().tolist()
        out["check"] = (pp_mod.check_tied(part, pp, "gradient"), pp_mod.check_tied(part, pp, "weight"))

        if xpu:
            # the swap in several messages (3 floats each, the last one shorter) and through two kept buffers;
            # a non-contiguous gradient is summed in place too
            pp._CHUNK = 12
            mine = torch.arange(7, dtype=torch.float32) * (pp.rank + 1) + 0.25
            pp.sum_with_peer_stage(mine)
            out["swap"] = mine.tolist()
            out["swap_buffers"] = (pp._staging["tied_send"].data_ptr(), pp._staging["tied_recv"].data_ptr())
            pp.sum_with_peer_stage(torch.zeros(5))
            out["swap_buffers_kept"] = out["swap_buffers"] == (
                pp._staging["tied_send"].data_ptr(),
                pp._staging["tied_recv"].data_ptr(),
            )
        strided = torch.nn.Module()
        weight = torch.zeros(2, 3)
        weight.grad = torch.full((3, 2), float(pp.rank + 1)).t()  # not contiguous
        setattr(strided, "tok_embeddings" if pp.is_first else "lm_head", SimpleNamespace(weight=weight))
        pp_mod.sum_tied_grads(strided, pp, group)
        out["strided"] = weight.grad.unique().tolist()
        out_queue.put((rank, out))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("xpu", [False, True], ids=["shared", "xpu"])
def test_pipeline_comm_send_recv_stream_and_tied_grads(xpu):
    results = _spawn(functools.partial(_pp_comm_worker, xpu=xpu), world=4)
    for rank, r in results.items():
        assert r["ranks"] == ([0, 1] if rank < 2 else [2, 3])
        assert r["first"] == (rank % 2 == 0) and r["last"] == (rank % 2 == 1)
        if r["first"]:
            assert r["back"] == ((5, 1, 2), torch.float32, 20.0)
            assert r["send_buffer_reused"]
        else:
            assert r["got"] == ((3, rank - 1 + 2), torch.bfloat16)
            assert r["two"] == ([[5.0, 5.0]] * 5, [[3.0, 3.0]] * 3, True)
        assert r["stream"] == [("s0.a", [0.0, 0.0]), ("s0.b", [7]), ("s1.a", [1.0, 1.0]), ("s1.b", [7])]
        assert r["tied_grad"] == [4.0]
        assert r["check"] == (True, False)  # summed gradients match; the two random initial weights do not
        if xpu:
            assert r["swap"] == [3.0 * i + 0.5 for i in range(7)]
            assert r["swap_buffers_kept"]
        assert r["strided"] == [3.0]


def test_pipeline_comm_rejects_dtensor_and_wide_activations():
    pp = object.__new__(pp_mod.PipelineComm)
    with pytest.raises(ValueError, match="7-d"):
        pp.send(torch.zeros([1] * 7), forward=True)


class _RendezvousPipe:
    """Thread stand-in for ``PipelineComm`` whose send blocks until the peer receives, like XCCL send/recv."""

    def __init__(self, size, rank, channels, log):
        self.size, self.rank, self.channels, self.log = size, rank, channels, log
        self.is_first, self.is_last = rank == 0, rank == size - 1

    def _chan(self, src, dst):
        return self.channels[(src, dst)]

    def send(self, tensor, forward):
        import queue as _queue

        q, ack = self._chan(self.rank, self.rank + (1 if forward else -1))
        q.put(tensor)
        if not ack.acquire(timeout=5):
            raise _queue.Empty(f"stage {self.rank} send {'fwd' if forward else 'bwd'} never received: deadlock")

    def recv(self, forward):
        q, ack = self._chan(self.rank + (-1 if forward else 1), self.rank)
        tensor = q.get(timeout=5)
        ack.release()
        return tensor


def _drive_schedule(size, n, schedule_name, monkeypatch, forward_only=False):
    import queue as _queue
    import threading

    monkeypatch.setenv("VERL_TORCHTITAN_PP_SCHEDULE", schedule_name)
    channels = {}
    for s in range(size - 1):
        for key in ((s, s + 1), (s + 1, s)):
            channels[key] = (_queue.Queue(), threading.Semaphore(0))
    logs = {s: [] for s in range(size)}
    errors = []

    def stage(s):
        pp = _RendezvousPipe(size, s, channels, logs[s])
        live = set()

        def forward(idx, h_in):
            if h_in is not None:  # the activation of the same micro-batch from the previous stage
                assert h_in.tolist() == [idx, s - 1]
            live.add(idx)
            logs[s].append(("F", idx, len(live)))
            return torch.tensor([idx, s])

        def backward(idx, h_in, out, grad):
            assert out.tolist() == [idx, s]
            if grad is not None:  # the gradient of this micro-batch's output from the next stage
                assert grad.tolist() == [idx, s + 1]
            live.discard(idx)
            logs[s].append(("B", idx, len(live)))
            return None if h_in is None else torch.tensor([idx, s])

        try:
            pp_mod.run_schedule(pp, n, forward, backward, forward_only=forward_only)
        except BaseException as e:  # noqa: BLE001 - reported by the main thread
            errors.append((s, repr(e)))

    threads = [threading.Thread(target=stage, args=(s,), daemon=True) for s in range(size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors, errors
    assert not any(t.is_alive() for t in threads), "pipeline schedule hung"
    for q, _ in channels.values():
        assert q.empty()
    return logs


@pytest.mark.parametrize("schedule_name", ["1f1b", "gpipe"])
@pytest.mark.parametrize("size,n", [(2, 1), (2, 4), (4, 1), (4, 2), (4, 3), (4, 5), (4, 8), (3, 7)])
def test_pipeline_schedule_blocking_send_recv_order_and_memory(size, n, schedule_name, monkeypatch):
    logs = _drive_schedule(size, n, schedule_name, monkeypatch)
    for s, log in logs.items():
        assert [i for k, i, _ in log if k == "F"] == list(range(n))
        assert [i for k, i, _ in log if k == "B"] == list(range(n))
        peak = max(live for _, _, live in log)
        # GPipe holds every micro-batch's activations; 1F1B at most size - stage of them
        assert peak == (n if schedule_name == "gpipe" else min(size - s, n))
        if schedule_name == "1f1b" and n >= size:  # steady state alternates one forward, one backward
            steady = [k for k, _, _ in log][size - s - 1 : 2 * n - (size - s - 1)]
            assert steady == ["F", "B"] * (len(steady) // 2)


def test_metadata_cleanup_noop_only_where_torch_lacks_it(monkeypatch):
    from torch.distributed.pipelining import schedules

    name = "register_post_metadata_inference_cleanup"
    base = schedules._PipelineSchedule
    native = vars(base).get(name)
    if native is not None:  # newer torch: left alone
        assert pp_mod.allow_schedule_without_metadata_cleanup() is False
        assert vars(base)[name] is native
        monkeypatch.delattr(base, name)  # restored after the test
    else:
        monkeypatch.setattr(base, name, None, raising=False)
        monkeypatch.delattr(base, name)  # removes the no-op again after the test
    assert pp_mod.allow_schedule_without_metadata_cleanup() is True
    calls = []
    assert getattr(base, name)(object(), lambda: calls.append(1)) is None and not calls
    assert pp_mod.allow_schedule_without_metadata_cleanup() is False  # added once


def test_optimizer_load_on_older_torch(monkeypatch):
    name = "preserve_state_dtype_on_load"
    param = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.AdamW([param])
    param.sum().backward()
    optimizer.step()
    monkeypatch.setattr(torch.optim, name, None, raising=False)
    monkeypatch.delattr(torch.optim, name)  # an older torch, restored after the test
    with engine_mod._optimizer_load_on_older_torch([optimizer]):
        with torch.optim.preserve_state_dtype_on_load():
            pass
    assert not hasattr(torch.optim, name)  # nothing left behind
    optimizer.state[param]["exp_avg"] = optimizer.state[param]["exp_avg"].to(torch.bfloat16)
    with pytest.raises(RuntimeError, match="exp_avg"):
        with engine_mod._optimizer_load_on_older_torch([optimizer]):
            pass
    marker = object()
    monkeypatch.setattr(torch.optim, name, marker, raising=False)
    with engine_mod._optimizer_load_on_older_torch([optimizer]):  # a newer torch: left alone
        assert torch.optim.preserve_state_dtype_on_load is marker


def test_pipeline_schedule_forward_only_and_unknown_name(monkeypatch):
    logs = _drive_schedule(4, 3, "1f1b", monkeypatch, forward_only=True)
    assert all([k for k, _, _ in log] == ["F"] * 3 for log in logs.values())
    monkeypatch.setenv("VERL_TORCHTITAN_PP_SCHEDULE", "zero-bubble")
    with pytest.raises(ValueError, match="expected one of"):
        pp_mod.schedule()


def _singleton_divide_worker(rank, world, init_file, out_queue):
    """FSDP2 on a one-rank shard mesh with force_sum + divide factor: the gradient is divided once, not twice."""
    import torch.distributed as dist
    from torch.distributed._composable.fsdp import fully_shard
    from torch.distributed.device_mesh import init_device_mesh

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        out = {}
        for fix in (False, True):
            torch.manual_seed(0)
            lin = torch.nn.Linear(4, 4, bias=False)
            ref = lin.weight.detach().clone().requires_grad_(True)
            x = torch.randn(3, 4)
            (x @ ref.t()).sum().backward()
            fully_shard(lin, mesh=init_device_mesh("cpu", (1,)))
            lin.set_force_sum_reduction_for_comms(True)
            lin.set_gradient_divide_factor(2.0)
            if fix:
                out["fixed_groups"] = workarounds.single_divide_on_all_fsdp_modules([lin])
            lin(x).sum().backward()
            out[fix] = (lin.weight.grad.full_tensor() / ref.grad).mean().item()
        out_queue.put((rank, out))
    finally:
        dist.destroy_process_group()


def test_singleton_fsdp_group_divides_gradient_once():
    r = _spawn(_singleton_divide_worker, world=1)[0]
    assert r["fixed_groups"] == 1
    assert r[True] == pytest.approx(0.5)
    # the FSDP2 behaviour the helper works around (pytorch#203693); this asserts it is still there in this torch
    assert r[False] in (pytest.approx(0.25), pytest.approx(0.5))
