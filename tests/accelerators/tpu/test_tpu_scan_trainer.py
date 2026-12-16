# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""CPU tests: TorchTitan scan over layers (``compile.use_scan_layers``) in the graph-trainer engine.

* The ``engine_kwargs.tpu.graph_trainer`` / ``VERL_TPU_SCAN_*`` options reach ``TpuGraphTrainerCompileConfig`` and the
  trainer ``TPUConfig``, and a GraphSplitter recipe's settings are made scan-compatible.
* Weight export under scan: ``collect_trainer_state_dict`` of a scanned (stacked, period 4) Qwen3.5 model returns
  exactly the per-layer names and values of the unscanned model, never the ``layer_stacks.*`` parameters.
* Per-layer parameter regexes (``frozen_param_regex``) still match the stacks.

The model tests need a TorchTitan with ``graph_trainer/layer_stack.py`` (google-pytorch/torchtitan#246) and skip
otherwise.
"""

from __future__ import annotations

import copy
import dataclasses
import re
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from verl_hardware_plugin.accelerators.tpu.engines import graph_trainer_mode
from verl_hardware_plugin.accelerators.tpu.engines.scan_names import (
    collect_trainer_state_dict,
    is_scan_stack_param_name,
    scan_aware_param_name,
)
from verl_hardware_plugin.accelerators.tpu.options import TPUEngineOptions


def test_scan_aware_param_name():
    assert scan_aware_param_name("layer_stacks.p3__moe__router__gate__weight") == (
        "layer_stacks.p3.moe.router.gate.weight"
    )
    assert scan_aware_param_name("layers.3.moe.router.gate.weight") == "layers.3.moe.router.gate.weight"
    assert is_scan_stack_param_name("layer_stacks.p0__attn__A_log")
    assert is_scan_stack_param_name("model.layer_stacks.p0__attn__A_log")
    assert not is_scan_stack_param_name("layers.0.attn.A_log")
    pattern = re.compile("moe.router.gate")
    # Without the rewrite the regex silently matches no stack and the gates would train.
    assert not pattern.search("layer_stacks.p3__moe__router__gate__weight")
    assert pattern.search(scan_aware_param_name("layer_stacks.p3__moe__router__gate__weight"))


def test_collect_trainer_state_dict_refuses_leaked_stacks():
    class Leaky(torch.nn.Module):
        def state_dict(self, *a, **k):
            return {"layer_stacks.p0__w": torch.zeros(2, 3)}

    with pytest.raises(RuntimeError, match="scan layer stacks"):
        collect_trainer_state_dict([Leaky()])


def test_sanitize_scan_compile_config_replaces_graph_splitter_settings():
    cfg = {
        "use_scan_layers": True,
        "memory_policy": "tpu_selective",
        "save_regions": ("moe.routing", "attention.inner_attention"),
        "save_last_n_layers": {"gated_delta": 2},
        "graph_split": {"enabled": True, "backward_partition_mode": "fsdp_pipeline"},
        "fsdp_barrier_policy": "interleave",
        "enable_remat_barriers": True,
        "fsdp_allreduce_slice_parameter_patterns": ("experts",),
        "compile_grad_norm": True,
    }
    changes = graph_trainer_mode.sanitize_scan_compile_config(cfg, model_name="qwen3_5")
    assert cfg == {
        "use_scan_layers": True,
        "scan_period": 4,
        "memory_policy": "full",
        "save_regions": (),
        "save_last_n_layers": {},
        "fsdp_barrier_policy": "none",
        "enable_remat_barriers": False,
        "fsdp_allreduce_slice_parameter_patterns": (),
        "compile_grad_norm": True,
    }
    assert any("graph_split" in c for c in changes)
    keep = {"use_scan_layers": True, "memory_policy": "full_and_scan_offload", "scan_period": 2}
    graph_trainer_mode.sanitize_scan_compile_config(keep, model_name="qwen3_5")
    assert keep["memory_policy"] == "full_and_scan_offload" and keep["scan_period"] == 2


def test_scan_env_overrides(monkeypatch):
    monkeypatch.setenv("VERL_TPU_SCAN_LAYERS", "1")
    monkeypatch.setenv("VERL_TPU_SCAN_PERIOD", "4")
    monkeypatch.setenv("VERL_TPU_SCAN_MEMORY_POLICY", "full_and_scan_offload")
    monkeypatch.setenv("VERL_TPU_SCAN_ALLOW_EP_CP", "1")
    monkeypatch.setenv("VERL_TPU_EP_ROE_FUSED_W13_GATHER", "1")
    user_cfg, tpu_cfg = {"use_scan_layers": False}, {}
    graph_trainer_mode.apply_scan_env_overrides(user_cfg, tpu_cfg)
    assert user_cfg == {"use_scan_layers": True, "scan_period": 4, "memory_policy": "full_and_scan_offload"}
    assert tpu_cfg == {"scan_allow_ep_cp": True, "ep_roe_fused_w13_gather": True}


def _fake_torchtitan_modules():
    @dataclasses.dataclass
    class TPUConfig:
        use_simple_fsdp: bool = False
        bld_block_layout: bool = True
        scan_allow_ep_cp: bool = False
        ep_roe_fused_w13_gather: bool | None = None

    @dataclasses.dataclass
    class TpuGraphTrainerCompileConfig:
        enable: bool = True
        mode: str = "aot_fx_trace"
        memory_policy: str = "default"
        save_regions: tuple[str, ...] = ()
        save_last_n_layers: dict = dataclasses.field(default_factory=dict)
        enable_remat_barriers: bool = False
        fsdp_barrier_policy: str = "none"
        use_scan_layers: bool = False
        scan_period: int = 1
        compile_grad_norm: bool = False

    class FakeTpuGraphTrainer:
        Config = lambda **kw: SimpleNamespace(**kw)  # noqa: E731

    class PallasCrossEntropyLoss:
        @dataclasses.dataclass
        class Config:
            soft_cap: float | None = None
            output_multiplier: float = 1.0

    modules = {
        "torchtitan": SimpleNamespace(),
        "torchtitan.experiments": SimpleNamespace(),
        "torchtitan.experiments.tpu": SimpleNamespace(),
        "torchtitan.experiments.tpu.tpu_job_config": SimpleNamespace(TPUConfig=TPUConfig),
        "torchtitan.experiments.tpu.graph_trainer": SimpleNamespace(),
        "torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer": SimpleNamespace(
            TpuGraphTrainer=FakeTpuGraphTrainer
        ),
        "torchtitan.experiments.tpu.graph_trainer.config": SimpleNamespace(
            TpuGraphTrainerCompileConfig=TpuGraphTrainerCompileConfig
        ),
        "torchtitan.experiments.tpu.components": SimpleNamespace(),
        "torchtitan.experiments.tpu.components.loss": SimpleNamespace(PallasCrossEntropyLoss=PallasCrossEntropyLoss),
    }
    return modules, TPUConfig, TpuGraphTrainerCompileConfig


def test_build_graph_trainer_config_with_scan(monkeypatch):
    for env in ("VERL_TPU_SCAN_LAYERS", "VERL_TPU_SCAN_PERIOD", "VERL_TPU_SCAN_MEMORY_POLICY"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.delenv("VERL_TPU_EP_ROE_FUSED_W13_GATHER", raising=False)
    monkeypatch.setenv("VERL_TPU_SCAN_ALLOW_EP_CP", "1")
    modules, TPUConfig, CompileConfig = _fake_torchtitan_modules()
    # The S* GraphSplitter recipe's graph_trainer settings, plus scan on.
    opts = TPUEngineOptions(
        trainer_mode="graph_trainer",
        graph_trainer={
            "use_scan_layers": True,
            "memory_policy": "tpu_selective",
            "save_regions": ["moe.routing", "attention.inner_attention"],
            "save_last_n_layers": {"gated_delta": 2},
            "compile_grad_norm": True,
            "graph_split": {"enabled": True, "backward_partition_mode": "fsdp_pipeline"},
        },
    )
    kwargs = {"model_spec": SimpleNamespace(name="qwen3_5"), "parallelism": SimpleNamespace(expert_parallel_degree=8)}
    with mock.patch.dict("sys.modules", modules):
        cfg = graph_trainer_mode.build_graph_trainer_config(kwargs, opts, activation_checkpoint="full")
    assert cfg.compile == CompileConfig(
        enable=False,
        mode="aot_fx_trace",
        memory_policy="full",
        save_regions=(),
        save_last_n_layers={},
        enable_remat_barriers=False,
        fsdp_barrier_policy="none",
        use_scan_layers=True,
        scan_period=4,
        compile_grad_norm=False,  # EP > 1
    )
    assert cfg.tpu_config == TPUConfig(use_simple_fsdp=True, bld_block_layout=False, scan_allow_ep_cp=True)

    # Scan off from the environment on a scan recipe: scan_period is dropped (TorchTitan refuses it without scan).
    monkeypatch.setenv("VERL_TPU_SCAN_LAYERS", "0")
    opts_off = TPUEngineOptions(trainer_mode="graph_trainer", graph_trainer={"use_scan_layers": True, "scan_period": 4})
    with mock.patch.dict("sys.modules", modules):
        cfg_off = graph_trainer_mode.build_graph_trainer_config({}, opts_off, activation_checkpoint="full")
    assert cfg_off.compile.use_scan_layers is False and cfg_off.compile.scan_period == 1

    # Unknown TPUConfig fields are refused.
    opts_bad = TPUEngineOptions(trainer_mode="graph_trainer", graph_trainer={"tpu_config": {"nope": 1}})
    with mock.patch.dict("sys.modules", modules), pytest.raises(ValueError, match="nope"):
        graph_trainer_mode.build_graph_trainer_config({}, opts_bad, activation_checkpoint="full")


# --- Real TorchTitan: scanned Qwen3.5 exports the unscanned model's per-layer weights. ---------------------------


def _stub_missing_modules() -> None:
    """Stubs ``torch_tpu`` (TPU only) and attn-gym's GPU-only ``causal_conv1d`` when not installed.

    TorchTitan's TPU / Qwen3.5 modules import them at module import time; this test only builds the model on CPU and
    never runs its forward.
    """
    try:
        from attn_gym.linear import causal_conv1d  # noqa: F401
    except ImportError:
        try:
            import attn_gym.linear as attn_gym_linear

            attn_gym_linear.causal_conv1d = mock.MagicMock(name="causal_conv1d")
        except ImportError:
            pass
    import importlib.abc
    import importlib.machinery
    import importlib.util

    missing = []
    for root in ("torch_tpu",):
        if root in sys.modules:
            continue
        try:
            found = importlib.util.find_spec(root) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            missing.append(root)
    if not missing:
        return

    class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path, target=None):
            if any(name == r or name.startswith(r + ".") for r in missing):
                return importlib.machinery.ModuleSpec(name, self, is_package=True)
            return None

        def create_module(self, spec):
            m = mock.MagicMock(name=spec.name)
            m.__path__ = []
            m.__spec__ = spec
            m.__name__ = spec.name
            return m

        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, _Finder())


@pytest.fixture(scope="module")
def qwen35_models():
    _stub_missing_modules()
    layer_stack = pytest.importorskip("torchtitan.experiments.tpu.graph_trainer.layer_stack")
    qwen3_5_tpu = pytest.importorskip("torchtitan.experiments.tpu.qwen3_5")

    def build(*, stacked: bool):
        config = qwen3_5_tpu.model_registry("debugmodel_moe", seq_len=64).model
        config.vocab_size = 512
        config.tok_embeddings.num_embeddings = 512
        config.lm_head.out_features = 512
        # Two cycles of 3 GatedDeltaNet + 1 full attention: 8 layers, period 4.
        config.layers = config.layers + copy.deepcopy(config.layers)
        if stacked:
            config = layer_stack.with_tpu_stacked_layers(config, use_scan=True, period=4)
        torch.manual_seed(1234)
        with torch.device("cpu"):
            model = config.build()
        torch.manual_seed(1234)
        model.init_weights(buffer_device=torch.device("cpu"))
        return model

    plain = build(stacked=False)
    scanned = build(stacked=True)
    # Same values in both, independent of how each initializes its stacks.
    scanned.load_state_dict(copy.deepcopy(plain.state_dict()))
    return plain, scanned


def _local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def test_scanned_export_names_and_values_match_the_unscanned_model(qwen35_models):
    plain, scanned = qwen35_models
    live = [n for n, _ in scanned.named_parameters()]
    assert any(is_scan_stack_param_name(n) for n in live), "the scanned model has no layer stacks"
    want = collect_trainer_state_dict([plain])
    got = collect_trainer_state_dict([scanned])
    assert set(got) == set(want)
    assert not any(is_scan_stack_param_name(n) for n in got)
    for name, value in want.items():
        torch.testing.assert_close(_local(got[name]), _local(value), rtol=0, atol=0, msg=name)
    # The export keeps up with training: an update to a stack shows in the next export.
    with torch.no_grad():
        for n, p in scanned.named_parameters():
            if is_scan_stack_param_name(n) and n.endswith("p3__attn__wq__weight"):
                p.add_(1.0)
    after = collect_trainer_state_dict([scanned])
    wq = [k for k in after if re.fullmatch(r"layers\.(3|7)\.attn\.wq\.weight", k)]
    assert len(wq) == 2
    for k in wq:
        torch.testing.assert_close(_local(after[k]), _local(want[k]) + 1.0)


def test_frozen_param_regex_matches_the_scanned_router_gates(qwen35_models):
    plain, scanned = qwen35_models
    pattern = re.compile("moe.router.gate")
    plain_frozen = [n for n, _ in plain.named_parameters() if pattern.search(n)]
    scanned_frozen = [n for n, _ in scanned.named_parameters() if pattern.search(scan_aware_param_name(n))]
    assert len(plain_frozen) == 8  # one gate per layer
    # One stack per cycle position, each holding both cycles' gates.
    assert len(scanned_frozen) == 4 and all(is_scan_stack_param_name(n) for n in scanned_frozen)
    frozen_numel = sum(p.numel() for n, p in scanned.named_parameters() if n in scanned_frozen)
    assert frozen_numel == sum(p.numel() for n, p in plain.named_parameters() if n in plain_frozen)


# --- TorchTitan's discarded-token-counter override under scan --------------------------------------------------------


def test_scan_override_imports(monkeypatch):
    monkeypatch.delenv("VERL_TPU_SCAN_LAYERS", raising=False)
    override = graph_trainer_mode.SCAN_DISCARDED_TOKEN_COUNTER_OVERRIDE
    module = override.rpartition(".")[0]
    found = mock.Mock(return_value=object())
    with mock.patch.object(graph_trainer_mode.importlib.util, "find_spec", found):
        scan = TPUEngineOptions(trainer_mode="graph_trainer", graph_trainer={"use_scan_layers": True})
        assert graph_trainer_mode.scan_override_imports(scan) == [override]
        found.assert_called_with(module)
        # No scan, or the eager engine: nothing added.
        assert graph_trainer_mode.scan_override_imports(TPUEngineOptions(trainer_mode="graph_trainer")) == []
        no_scan = TPUEngineOptions(trainer_mode="graph_trainer", graph_trainer={"use_scan_layers": False})
        assert graph_trainer_mode.scan_override_imports(no_scan) == []
        assert graph_trainer_mode.scan_override_imports(TPUEngineOptions(graph_trainer={"use_scan_layers": True})) == []
        # The VERL_TPU_SCAN_LAYERS env override turns it on and off, as for the compile config.
        monkeypatch.setenv("VERL_TPU_SCAN_LAYERS", "1")
        assert graph_trainer_mode.scan_override_imports(TPUEngineOptions(trainer_mode="graph_trainer")) == [override]
        monkeypatch.setenv("VERL_TPU_SCAN_LAYERS", "0")
        assert graph_trainer_mode.scan_override_imports(scan) == []
    monkeypatch.delenv("VERL_TPU_SCAN_LAYERS")
    # A TorchTitan without the override module: skipped with a warning instead of failing the config.
    with mock.patch.object(graph_trainer_mode.importlib.util, "find_spec", return_value=None):
        assert graph_trainer_mode.scan_override_imports(scan) == []


def test_scan_override_discards_the_qwen35_router_counter():
    """Applied to the Qwen3.5 config (balancer off), the override swaps every router for a counter-discarding one."""
    _stub_missing_modules()
    qwen3_5_tpu = pytest.importorskip("torchtitan.experiments.tpu.qwen3_5")
    pytest.importorskip("torchtitan.experiments.tpu.overrides.discarded_token_counter")
    from torchtitan.config import OverrideConfig, apply_overrides

    opts = TPUEngineOptions(trainer_mode="graph_trainer", graph_trainer={"use_scan_layers": True})
    imports = graph_trainer_mode.scan_override_imports(opts)
    assert imports == [graph_trainer_mode.SCAN_DISCARDED_TOKEN_COUNTER_OVERRIDE]
    config = qwen3_5_tpu.model_registry("debugmodel_moe", seq_len=64).model
    moes = [layer.moe for layer in config.layers if getattr(layer, "moe", None) is not None]
    assert moes and all(moe.load_balance_coeff is None for moe in moes)
    apply_overrides(OverrideConfig(imports=list(imports)), config)
    moes = [layer.moe for layer in config.layers if getattr(layer, "moe", None) is not None]
    assert all("DiscardedTokenCounter" in type(moe.router).__qualname__ for moe in moes), [
        type(moe.router).__qualname__ for moe in moes
    ]
    model = config.build()
    router = next(m for m in model.modules() if "DiscardedTokenCounter" in type(m).__name__ and hasattr(m, "gate"))
    # The checkpoint keys and the buffer are unchanged; only reads of the counter get a fresh throwaway.
    assert "tokens_per_expert_E" in dict(router.named_buffers())
    assert router.tokens_per_expert_E is not router._buffers["tokens_per_expert_E"]
