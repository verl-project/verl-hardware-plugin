# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Direct TorchTitan adapter tests with CPU tensors and no accelerator runtime."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tensordict import TensorDict

pytest.importorskip("spmd_types")
pytest.importorskip("torchtitan.components.lr_scheduler")

from verl_hardware_plugin.accelerators.neuron.engines.torchtitan_neuron import (
    TorchTitanNeuronEngineWithLMHead,
    native_config_overrides,
)


def test_forward_preserves_loss_autograd_and_row_boundaries(monkeypatch):
    monkeypatch.setattr(torch, "autocast", lambda **kwargs: nullcontext())
    inputs = torch.nested.nested_tensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])], layout=torch.jagged)
    batch = TensorDict({"input_ids": inputs, "temperature": torch.ones(2)}, batch_size=[2])
    logits = torch.randn(2, 8, 7, requires_grad=True)
    captured = {}

    def forward(*, inputs, extra_inputs, extra_kwargs):
        captured.update(ids=inputs, positions=extra_inputs["positions"], kwargs=extra_kwargs)
        return logits

    engine = SimpleNamespace(
        engine_config=SimpleNamespace(max_seq_len=8, log_prob_chunk_size=0),
        seq_ladder=(8,),
        parallel_dims=SimpleNamespace(get_optional_mesh=lambda name: None),
        trainer=SimpleNamespace(device="cpu"),
        model_forward_step=forward,
        get_data_parallel_group=lambda: None,
    )

    def loss_function(model_output, data, dp_group):
        values = model_output["log_probs"].values()
        return -values[torch.tensor([0, 1, 3])].sum(), {}

    loss, output = TorchTitanNeuronEngineWithLMHead.forward_step(engine, batch, loss_function, False)
    expected = -(logits[0, 0].log_softmax(-1)[2] + logits[0, 1].log_softmax(-1)[3] + logits[1, 0].log_softmax(-1)[5])
    torch.testing.assert_close(loss, expected)
    actual_grad = torch.autograd.grad(loss, logits, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, logits)[0]
    torch.testing.assert_close(actual_grad, expected_grad)
    assert captured["kwargs"] == {"attention_masks": None}
    assert captured["ids"].shape == (2, 8)
    assert captured["positions"][1].tolist() == list(range(8))
    assert not output["model_output"]["log_probs"].requires_grad


def test_native_overrides_restore_after_failure():
    from torchtitan.models import qwen3

    from verl_hardware_plugin.accelerators.neuron.engines.torchtitan_neuron import titan_impl

    original_compile = titan_impl.CompileConfig
    original_training = titan_impl.TrainingConfig
    original_registry = qwen3.model_registry
    original_init = titan_impl.Trainer.init_distributed
    original_checkpointer = titan_impl.CheckpointManager
    dimensions = object()
    with pytest.raises(RuntimeError, match="sentinel"):
        with native_config_overrides(SimpleNamespace(tie_word_embeddings=False), parallel_dims=dimensions):
            assert titan_impl.CompileConfig(enable=True).backend == "neuron"
            assert not titan_impl.ParallelismConfig().enable_sequence_parallel
            assert titan_impl.Trainer.init_distributed(None) is dimensions
            assert not titan_impl.TrainingConfig(enable_cpu_offload=True).enable_cpu_offload
            assert not qwen3.model_registry("0.6B", attn_backend="sdpa").model.enable_weight_tying
            from verl_hardware_plugin.accelerators.neuron.engines.checkpoint import NeuronCheckpointManager

            assert titan_impl.CheckpointManager is NeuronCheckpointManager
            raise RuntimeError("sentinel")
    assert titan_impl.CompileConfig is original_compile
    assert titan_impl.TrainingConfig is original_training
    assert qwen3.model_registry is original_registry
    assert titan_impl.Trainer.init_distributed is original_init
    assert titan_impl.CheckpointManager is original_checkpointer


class _Container(torch.optim.Optimizer):
    """Like TorchTitan's OptimizersContainer: empty own state, real state in the inner optimizers."""

    def __init__(self, optimizer):
        self.optimizers = [optimizer]
        torch.optim.Optimizer.__init__(self, [p for g in optimizer.param_groups for p in g["params"]], {})

    def step(self, closure=None):
        for optimizer in self.optimizers:
            optimizer.step()


def _offload_engine(offload):
    from verl_hardware_plugin.accelerators.neuron.engines.torchtitan_neuron import TorchTitanNeuronEngineWithLMHead

    engine = object.__new__(TorchTitanNeuronEngineWithLMHead)
    module = torch.nn.Linear(4, 2)
    module(torch.ones(3, 4)).sum().backward()
    engine.module = [module]
    engine.parallel_dims = SimpleNamespace(tp=1)
    engine.optimizer = _Container(torch.optim.Adam(module.parameters()))
    engine.engine_config = SimpleNamespace(optimizer_offload=offload, forward_only=False)
    engine.config = SimpleNamespace(training=SimpleNamespace(max_norm=1.0))
    engine.trainer = SimpleNamespace(device=torch.device("cpu"))
    return engine


@pytest.mark.parametrize("offload", [False, True])
def test_optimizer_offload_moves_moments_only_around_the_step(monkeypatch, offload):
    from verl.utils import fsdp_utils
    from verl.workers.engine.torchtitan.transformer_impl import TorchTitanEngineWithLMHead
    from verl_hardware_plugin.accelerators.neuron.engines.torchtitan_neuron import TorchTitanNeuronEngineWithLMHead

    events = []
    engine = _offload_engine(offload)
    inner = engine.optimizer.optimizers[0]
    step = engine.optimizer.step
    monkeypatch.setattr(engine.optimizer, "step", lambda: (events.append("step"), step())[1])
    monkeypatch.setattr(
        fsdp_utils, "load_fsdp_optimizer", lambda optimizer, device: events.append(("load", optimizer is inner))
    )
    monkeypatch.setattr(
        fsdp_utils,
        "offload_fsdp_optimizer",
        lambda optimizer: events.append(("offload", optimizer is inner, bool(optimizer.state))),
    )
    TorchTitanNeuronEngineWithLMHead.optimizer_step(engine)
    assert events == ([("load", True), "step", ("offload", True, True)] if offload else ["step"])
    assert not engine.optimizer.state and inner.state

    calls = []
    monkeypatch.setattr(TorchTitanEngineWithLMHead, "to", lambda self, **kwargs: calls.append(kwargs))
    TorchTitanNeuronEngineWithLMHead.to(engine, "neuron", model=False, optimizer=True, grad=False)
    assert calls == [{"device": "neuron", "model": False, "optimizer": not offload, "grad": False}]


def test_native_overrides_select_sequence_parallel_and_unfused_qkv():
    from torchtitan.models import qwen3
    from torchtitan.models.common.attention import FusedQKVLinear, QKVLinear

    from verl_hardware_plugin.accelerators.neuron.engines.torchtitan_neuron import titan_impl

    original_layers = qwen3._build_qwen3_layers
    hf_config = SimpleNamespace(tie_word_embeddings=False)
    with native_config_overrides(hf_config, sequence_parallel=True, fuse_qkv=False):
        assert titan_impl.ParallelismConfig().enable_sequence_parallel
        layers = qwen3.model_registry("0.6B", attn_backend="sdpa").model.layers
        assert all(isinstance(layer.attention.qkv_linear, QKVLinear.Config) for layer in layers)
    assert qwen3._build_qwen3_layers is original_layers
    with native_config_overrides(hf_config):
        assert not titan_impl.ParallelismConfig().enable_sequence_parallel
        layers = qwen3.model_registry("0.6B", attn_backend="sdpa").model.layers
        assert all(isinstance(layer.attention.qkv_linear, FusedQKVLinear.Config) for layer in layers)


def test_forward_does_not_gather_vocabulary_logits():
    from torch.distributed.tensor import DTensor

    predictions = Mock(spec=DTensor)
    model = Mock(return_value=predictions)
    engine = SimpleNamespace(module=[model])
    inputs, positions = object(), object()
    output = TorchTitanNeuronEngineWithLMHead.model_forward_step(
        engine, inputs=inputs, extra_inputs={"positions": positions}, extra_kwargs={"attention_masks": None}
    )
    assert output is predictions
    predictions.full_tensor.assert_not_called()
    model.assert_called_once_with(inputs, positions=positions, attention_masks=None)


def test_mesh_is_reused_and_dp_rank_follows_batch_axis():
    dimensions = SimpleNamespace(world_mesh=object(), get_optional_mesh=lambda name: name, tp=1, cp=1)
    engine = SimpleNamespace(trainer=SimpleNamespace(parallel_dims=dimensions))
    TorchTitanNeuronEngineWithLMHead._init_device_mesh(engine)
    assert engine.parallel_dims is dimensions
    assert engine.device_mesh is dimensions.world_mesh
    assert TorchTitanNeuronEngineWithLMHead._get_data_parallel_mesh(engine) == "batch"


@pytest.mark.parametrize(
    "world_size,tp_size,cp_size,rank,expected",
    [(4, 2, 1, 3, [1, 3]), (4, 4, 1, 2, [2]), (8, 2, 2, 5, [1, 5]), (4, 1, 2, 2, [0, 2])],
)
def test_data_parallel_groups_exclude_model_peers(monkeypatch, world_size, tp_size, cp_size, rank, expected):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    created = []

    def new_group(ranks, backend):
        assert backend == ("neuron_batch_gloo" if cp_size > 1 else "cpu:gloo,neuron:neuron")
        created.append(ranks)
        return ranks

    monkeypatch.setattr(torch.distributed, "new_group", new_group)
    dimensions = SimpleNamespace(world_mesh=object(), tp=tp_size, cp=cp_size)
    engine = SimpleNamespace(trainer=SimpleNamespace(parallel_dims=dimensions))
    TorchTitanNeuronEngineWithLMHead._init_device_mesh(engine)
    assert TorchTitanNeuronEngineWithLMHead.get_data_parallel_group(engine) == expected
    assert len(created) == tp_size * cp_size


def test_checkpoint_retention_across_verl_step_directories(tmp_path, monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    checkpointer = SimpleNamespace(save=Mock(return_value=True))
    engine = SimpleNamespace(checkpointer=checkpointer, trainer=SimpleNamespace(step=0))
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    paths = [tmp_path / f"global_step_{step}" / "actor" for step in range(1, 5)]
    for step, target in enumerate(paths[:3], 1):
        TorchTitanNeuronEngineWithLMHead.save_checkpoint(engine, str(target), global_step=step, max_ckpt_to_keep=2)
    assert not paths[0].exists()
    assert paths[1].is_dir() and paths[2].is_dir() and unrelated.is_dir()
    checkpointer.save.return_value = False
    with pytest.raises(RuntimeError, match="did not write"):
        TorchTitanNeuronEngineWithLMHead.save_checkpoint(engine, str(paths[3]), global_step=4, max_ckpt_to_keep=2)
    assert paths[1].is_dir() and paths[2].is_dir()


def test_checkpoint_uses_requested_directory_and_checks_completion(tmp_path, monkeypatch):
    barrier = Mock()
    monkeypatch.setattr(torch.distributed, "barrier", barrier)
    checkpointer = SimpleNamespace(save=Mock(return_value=True), load=Mock(return_value=True))
    engine = SimpleNamespace(checkpointer=checkpointer, trainer=SimpleNamespace(step=0))
    target = tmp_path / "global_step_1" / "actor"
    TorchTitanNeuronEngineWithLMHead.save_checkpoint(engine, str(target), global_step=1)
    assert checkpointer.folder == str(target)
    assert checkpointer.interval == 1
    assert engine.trainer.step == 1
    checkpointer.save.assert_called_once_with(curr_step=1)
    TorchTitanNeuronEngineWithLMHead.load_checkpoint(engine, str(target))
    checkpointer.load.assert_called_once_with(step=-1)
    assert barrier.call_count == 2
    checkpointer.load.return_value = False
    with pytest.raises(RuntimeError, match="No complete"):
        TorchTitanNeuronEngineWithLMHead.load_checkpoint(engine, str(target))
    checkpointer.save.return_value = False
    with pytest.raises(RuntimeError, match="did not write"):
        TorchTitanNeuronEngineWithLMHead.save_checkpoint(engine, str(target), global_step=2)


def test_nixl_bridge_refuses_cpu_fallback(monkeypatch):
    from verl_hardware_plugin.accelerators.neuron.engines import torchtitan_neuron as engine_module
    from verl_hardware_plugin.accelerators.neuron.weight_sync.checkpoint_engine import NeuronNixlCheckpointEngine

    monkeypatch.setattr(
        engine_module, "actor_engine", lambda: SimpleNamespace(trainer=SimpleNamespace(device=torch.device("cpu")))
    )
    with pytest.raises(ValueError, match="real Trainium"):
        NeuronNixlCheckpointEngine(bucket_size=1024)


def test_weight_schedule_uses_bfloat16():
    engine = SimpleNamespace(lora=None, hf_parameters=lambda: {"model.norm.weight": torch.ones(4)})
    schedule = TorchTitanNeuronEngineWithLMHead.weight_sync_metadata(engine)
    assert schedule == [("model.norm.weight", (4,), "bfloat16")]


@pytest.mark.parametrize("cpu_threshold", [0, 8, 9])
def test_weight_export_gathers_bfloat16_without_mutating_master_weights(cpu_threshold):
    from torch.distributed.tensor import DTensor

    master = torch.tensor([[1.12345, -2.34567], [3.45678, 4.56789]], requires_grad=True)
    original = master.detach().clone()
    sharded = Mock(spec=DTensor)
    sharded.detach.return_value = sharded
    converted = Mock(spec=DTensor)
    sharded.to.return_value = converted
    converted.numel.return_value = master.numel()
    converted.element_size.return_value = 2
    converted.device = master.device
    host_sharded = Mock(spec=DTensor)
    converted.to.return_value = host_sharded
    host_sharded.full_tensor.return_value = master.detach().bfloat16()
    converted.full_tensor.return_value = master.detach().bfloat16()
    # A large FP32 gather is the failure this export must avoid.
    sharded.full_tensor.side_effect = AssertionError("FP32 weight gather exceeds runtime limits")
    engine = SimpleNamespace(
        lora=None,
        hf_parameters=lambda: {"lm_head.weight": sharded, "model.norm.weight": master},
        engine_config=SimpleNamespace(weight_sync_cpu_gather_threshold_bytes=cpu_threshold),
    )

    weights, metadata = TorchTitanNeuronEngineWithLMHead.get_per_tensor_param(engine)
    exported = dict(weights)

    assert metadata is None
    sharded.to.assert_called_once_with(dtype=torch.bfloat16)
    if cpu_threshold == 8:
        converted.to.assert_called_once_with("cpu")
        host_sharded.full_tensor.assert_called_once_with()
        converted.full_tensor.assert_not_called()
    else:
        converted.full_tensor.assert_called_once_with()
        converted.to.assert_not_called()
    for value in exported.values():
        torch.testing.assert_close(value, original.bfloat16(), rtol=0, atol=0)
        assert value.is_contiguous() and not value.requires_grad
    torch.testing.assert_close(master, original, rtol=0, atol=0)
    assert master.dtype == torch.float32 and master.requires_grad


def test_lora_converter_is_scoped_to_the_actor_model_registry():
    from torchtitan.models import qwen3

    from verl_hardware_plugin.accelerators.neuron.engines.lora import LoraSpec

    lora = LoraSpec(rank=4, alpha=8.0, target_modules=("wo", "wqkv"))
    with native_config_overrides(SimpleNamespace(tie_word_embeddings=True), lora=lora):
        model = qwen3.model_registry("debugmodel", attn_backend="sdpa").model.build()
    trainable = sorted(name for name, parameter in model.named_parameters() if parameter.requires_grad)
    assert trainable and all(name.endswith(("lora_a.weight", "lora_b.weight")) for name in trainable)
    assert {name.split(".")[-3] for name in trainable} == {"wo", "wqkv"}
    plain = qwen3.model_registry("debugmodel", attn_backend="sdpa").model.build()
    assert all(parameter.requires_grad for parameter in plain.parameters())


def test_lora_weight_sync_exports_only_adapters_and_disables_them_for_reference():
    from types import MethodType

    from verl_hardware_plugin.accelerators.neuron.engines.lora import AdapterGather, LoraSpec

    linear = torch.nn.Linear(4, 6, bias=False)
    linear.requires_grad_(False)
    linear.lora_a = torch.nn.Linear(4, 2, bias=False)
    linear.lora_b = torch.nn.Linear(2, 6, bias=False)
    linear._lora_scaling = 2.0
    model = torch.nn.Module()
    model.wo = linear

    def to_hf(state_dict):
        return {key.replace("wo.", "model.o_proj."): value for key, value in state_dict.items()}

    engine = SimpleNamespace(
        lora=LoraSpec(rank=2, alpha=4.0, target_modules=("wo",)),
        module=[model],
        adapter_gather=AdapterGather([model], [], None, "cpu"),
        checkpointer=SimpleNamespace(sd_adapter=SimpleNamespace(to_hf=to_hf)),
        model_config=SimpleNamespace(hf_config=None),
        hf_parameters=Mock(side_effect=AssertionError("LoRA sync must not export the frozen base")),
    )
    engine._adapter_tensors = MethodType(TorchTitanNeuronEngineWithLMHead._adapter_tensors, engine)
    assert TorchTitanNeuronEngineWithLMHead.weight_sync_metadata(engine) == [
        ("model.o_proj.lora_A.weight", (2, 4), "bfloat16"),
        ("model.o_proj.lora_B.weight", (6, 2), "bfloat16"),
    ]
    weights, metadata = TorchTitanNeuronEngineWithLMHead.get_per_tensor_param(engine)
    exported = dict(weights)
    assert metadata is None
    torch.testing.assert_close(exported["model.o_proj.lora_B.weight"], (2.0 * linear.lora_b.weight).bfloat16())
    with TorchTitanNeuronEngineWithLMHead.disable_adapter(engine):
        assert not linear.lora_b.weight.any()
    assert linear.lora_b.weight.any()
    engine.lora = None
    with TorchTitanNeuronEngineWithLMHead.disable_adapter(engine):
        assert linear.lora_b.weight.any()
