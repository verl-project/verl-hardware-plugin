# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""CPU unit tests for opt-in startup compile warmup (``engine_kwargs.tpu.compile_warmup``)."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl_hardware_plugin.accelerators.tpu.engines import compile_warmup, gdn_slot_schedule
from verl_hardware_plugin.accelerators.tpu.engines import torchtitan_tpu as torchtitan_tpu_mod
from verl_hardware_plugin.accelerators.tpu.engines.compile_warmup import (
    build_synthetic_warmup_micro_batch,
    check_post_warmup_compiles,
    compile_warmup_engine,
    resolve_warmup_bucket_lens,
)
from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import TorchTitanTPUEngine
from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import TPU_PADDED_VALUES_ATTR
from verl_hardware_plugin.accelerators.tpu.options import TPUEngineOptions, get_tpu_engine_options


class TokamaxGatedDeltaKernel(torch.nn.Module):
    """Stand-in matching ``tpu_model_kernels.set_packed_document_budget`` MRO lookup."""

    def __init__(self, max_num_segments: int | None = None):
        super().__init__()
        self.max_num_segments = max_num_segments


class _TinyWarmupLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 16, *, with_kda: bool = False):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.proj = torch.nn.Linear(hidden_size, vocab_size, bias=False)
        self.register_buffer("step_counter", torch.zeros(2))
        self.kda = TokamaxGatedDeltaKernel(max_num_segments=None) if with_kda else None

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.step_counter.add_(1.0)
        return self.proj(self.embed(input_ids))


class _FakeWarmupEngine:
    """Minimal stand-in implementing the ``TorchTitanTPUEngineWithLMHead`` interface used by ``compile_warmup``."""

    def __init__(
        self,
        *,
        tpu_kwargs: dict,
        forward_only: bool = False,
        vocab_size: int = 64,
        max_seq_len: int = 16384,
        simple_fsdp_loss_scale: float | None = None,
        tpu_kernels: frozenset[str] = frozenset(),
        gdn_auto_row_slot_len: int = 0,
    ):
        self.model = _TinyWarmupLM(vocab_size=vocab_size, with_kda="kda" in tpu_kernels)
        if forward_only:
            for p in self.model.parameters():
                p.requires_grad_(False)
        self.module = [self.model]
        self.model_config = SimpleNamespace(hf_config=SimpleNamespace(vocab_size=vocab_size, hidden_size=16))
        self.engine_config = SimpleNamespace(
            engine_kwargs={"tpu": tpu_kwargs},
            forward_only=forward_only,
            max_seq_len=max_seq_len,
            pad_to_length=False,
            pad_to_length_bucket=256,
            context_parallel_size=1,
            tensor_parallel_size=1,
        )
        self._tpu_options = get_tpu_engine_options(self.engine_config)
        self._tpu_eager_mode = None
        self._tpu_kernels = tpu_kernels
        self._gdn_row_slot_len = 0
        self._gdn_auto_row_slot_len = gdn_auto_row_slot_len or int(self._tpu_options.gdn_auto_row_slot_len or 0)
        self._bin_slot_len = 0
        self._simple_fsdp_loss_scale = simple_fsdp_loss_scale
        self.trainer = SimpleNamespace(train_context=nullcontext)
        self.optimizer = None if forward_only else torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        self.zero_grad_calls = 0
        self.optimizer_step_calls = 0
        self.forward_calls: list[dict] = []

    def optimizer_zero_grad(self) -> None:
        self.zero_grad_calls += 1
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)

    def optimizer_step(self) -> None:
        self.optimizer_step_calls += 1
        if self.optimizer is not None:
            self.optimizer.step()

    def _allow_auto_row_slot(self) -> bool:
        return self._gdn_auto_row_slot_len > 0

    def _effective_mb_slot_len(
        self,
        micro_batch: TensorDict,
        *,
        allow_auto_row_slot: bool,
        forward_only: bool,
        padded_seq_len: int | None = None,
    ) -> int:
        del forward_only, padded_seq_len
        if not allow_auto_row_slot:
            return 0
        return int(tu.get_non_tensor_data(micro_batch, gdn_slot_schedule.MB_SLOT_LEN_KEY, 0) or 0)

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only: bool, loss_scalars=None):
        del loss_scalars
        padded_len = int(tu.get_non_tensor_data(micro_batch, "tpu_padded_seq_len", 0))
        tokens = micro_batch["input_ids"].values()
        if tokens.shape[0] < padded_len:
            pad = torch.zeros(padded_len - tokens.shape[0], dtype=tokens.dtype)
            padded_tokens = torch.cat([tokens, pad], dim=0)
        else:
            padded_tokens = tokens[:padded_len]

        offs = [int(x) for x in micro_batch["input_ids"].offsets().tolist()]
        seq_lens = [b - a for a, b in zip(offs[:-1], offs[1:], strict=True)]
        self.forward_calls.append(
            {
                "padded_len": padded_len,
                "seq_lens": seq_lens,
                "forward_only": forward_only,
                "grad_enabled": torch.is_grad_enabled(),
                "training": self.model.training,
                "has_loss_fn": loss_function is not None,
                "mb_slot_len": int(tu.get_non_tensor_data(micro_batch, gdn_slot_schedule.MB_SLOT_LEN_KEY, 0) or 0),
                "kda_budget": self.model.kda.max_num_segments if self.model.kda is not None else None,
            }
        )

        logits = self.model(padded_tokens)
        log_probs_padded = torch.log_softmax(logits.float(), dim=-1).gather(-1, padded_tokens.unsqueeze(-1)).squeeze(-1)
        orig_len = int(tokens.shape[0])
        jagged = torch.nested.nested_tensor_from_jagged(
            log_probs_padded.detach()[:orig_len], micro_batch["input_ids"].offsets()
        )
        setattr(jagged, TPU_PADDED_VALUES_ATTR, log_probs_padded)
        model_output = {"log_probs": jagged}

        if loss_function is not None:
            proxy = SimpleNamespace(values=lambda: log_probs_padded, is_nested=True)
            loss, metrics = loss_function(model_output={"log_probs": proxy}, data=micro_batch, dp_group=None)
        else:
            loss, metrics = torch.tensor(1.0), {}
        return loss, {"model_output": model_output, "loss": float(loss.detach().item()), "metrics": metrics}


def test_compile_warmup_disabled_by_default():
    assert TPUEngineOptions().compile_warmup is False
    engine = _FakeWarmupEngine(tpu_kwargs={"static_micro_batch_lens": [512, 1024]})
    result = compile_warmup_engine(engine)
    assert result["status"] == "skipped"
    assert engine.forward_calls == []
    assert engine.zero_grad_calls == 0
    assert engine.optimizer_step_calls == 0


def test_compile_warmup_multi_bucket_actor_warms_fwd_bwd_and_fwd_only_with_state_invariance(caplog):
    torch.manual_seed(42)
    engine = _FakeWarmupEngine(
        tpu_kwargs={"compile_warmup": True, "static_micro_batch_lens": [1024, 512, 1024]},
        forward_only=False,
        simple_fsdp_loss_scale=0.5,
    )
    params_before = [p.detach().clone() for p in engine.model.parameters()]
    engine.model.eval()
    torch.manual_seed(1234)
    expected_rng_draw = torch.rand(4)
    torch.manual_seed(1234)

    with caplog.at_level(logging.INFO, logger=compile_warmup.__name__):
        result = compile_warmup_engine(engine)

    assert result["status"] == "ok"
    assert result["buckets"] == [512, 1024]
    assert result["forward_only"] is False
    assert set(result["bucket_seconds"]) == {512, 1024}
    # Actor without static_log_prob_micro_batch_len warms both fwd_bwd and fwd_only for every tier.
    assert [(c["padded_len"], c["forward_only"]) for c in engine.forward_calls] == [
        (512, False),
        (1024, False),
        (512, True),
        (1024, True),
    ]
    for c in engine.forward_calls[:2]:
        assert not c["forward_only"] and c["grad_enabled"] and c["training"] and c["has_loss_fn"]
    for c in engine.forward_calls[2:]:
        assert c["forward_only"] and not c["grad_enabled"] and not c["training"] and not c["has_loss_fn"]
    assert "[TPU compile_warmup] bucket=512 compiled in " in caplog.text
    assert "[TPU compile_warmup] bucket=1024 compiled in " in caplog.text

    # Weights, optimizer state/step counter, buffers, training mode, and RNG are strictly untouched.
    assert engine.optimizer_step_calls == 0
    assert len(engine.optimizer.state) == 0
    assert all(p.grad is None for p in engine.model.parameters())
    for before, after in zip(params_before, engine.model.parameters(), strict=True):
        assert torch.equal(before, after.detach())
    assert torch.equal(engine.model.step_counter, torch.zeros(2))
    assert engine.model.training is False
    assert torch.equal(torch.rand(4), expected_rng_draw)


def test_compile_warmup_step1_bitwise_parity_with_cold():
    torch.manual_seed(7)
    cold = _FakeWarmupEngine(tpu_kwargs={"compile_warmup": False, "static_micro_batch_lens": [512, 1024]})
    torch.manual_seed(7)
    warm = _FakeWarmupEngine(tpu_kwargs={"compile_warmup": True, "static_micro_batch_lens": [512, 1024]})

    assert compile_warmup_engine(warm)["status"] == "ok"

    mb = build_synthetic_warmup_micro_batch(512, vocab_size=64, seed=99)
    cold_loss, _ = cold.forward_step(mb, loss_function=compile_warmup._warmup_loss_fn, forward_only=False)
    cold_loss.backward()
    warm_loss, _ = warm.forward_step(mb, loss_function=compile_warmup._warmup_loss_fn, forward_only=False)
    warm_loss.backward()

    assert torch.equal(cold_loss.detach(), warm_loss.detach())
    for pc, pw in zip(cold.model.parameters(), warm.model.parameters(), strict=True):
        assert pc.grad is not None and pw.grad is not None
        assert torch.equal(pc.grad, pw.grad)


def test_compile_warmup_single_static_len_fallback_and_ref_forward_only():
    # Single static_micro_batch_len fallback for actor warms both fwd_bwd and fwd_only
    actor = _FakeWarmupEngine(tpu_kwargs={"compile_warmup": True, "static_micro_batch_len": 768}, forward_only=False)
    assert resolve_warmup_bucket_lens(actor) == (768,)
    res_actor = compile_warmup_engine(actor)
    assert res_actor["status"] == "ok" and res_actor["buckets"] == [768]
    assert [(c["padded_len"], c["forward_only"]) for c in actor.forward_calls] == [(768, False), (768, True)]

    # Reference model (forward_only=True): forward-only pass with no_grad + eval + no loss_function
    ref = _FakeWarmupEngine(
        tpu_kwargs={"compile_warmup": True, "static_micro_batch_lens": [512, 1024]},
        forward_only=True,
    )
    res_ref = compile_warmup_engine(ref)
    assert res_ref["status"] == "ok" and res_ref["forward_only"] is True
    assert [(c["padded_len"], c["forward_only"]) for c in ref.forward_calls] == [(512, True), (1024, True)]
    assert all(
        c["forward_only"] and not c["grad_enabled"] and not c["training"] and not c["has_loss_fn"]
        for c in ref.forward_calls
    )
    assert torch.equal(ref.model.step_counter, torch.zeros(2))

    # Reference model with static_log_prob_micro_batch_len overrides bucket list
    ref_lp = _FakeWarmupEngine(
        tpu_kwargs={
            "compile_warmup": True,
            "static_micro_batch_lens": [512, 1024],
            "static_log_prob_micro_batch_len": 2048,
        },
        forward_only=True,
    )
    assert resolve_warmup_bucket_lens(ref_lp) == (2048,)

    # Actor with static_log_prob_micro_batch_len warms fwd_bwd tiers and only the explicit fwd_only log-prob bucket
    actor_lp = _FakeWarmupEngine(
        tpu_kwargs={
            "compile_warmup": True,
            "static_micro_batch_lens": [512, 1024],
            "static_log_prob_micro_batch_len": 2048,
        },
        forward_only=False,
    )
    res_actor_lp = compile_warmup_engine(actor_lp)
    assert res_actor_lp["status"] == "ok"
    assert [(c["padded_len"], c["forward_only"]) for c in actor_lp.forward_calls] == [
        (512, False),
        (1024, False),
        (2048, True),
    ]


def test_compile_warmup_empty_buckets_skips_cleanly(caplog):
    engine = _FakeWarmupEngine(tpu_kwargs={"compile_warmup": True})
    assert resolve_warmup_bucket_lens(engine) == ()
    with caplog.at_level(logging.WARNING, logger=compile_warmup.__name__):
        result = compile_warmup_engine(engine)
    assert result["status"] == "skipped"
    assert "no static bucket lengths" in result["reason"]
    assert engine.forward_calls == []
    assert "[TPU compile_warmup] skipped" in caplog.text


def test_compile_warmup_kda_budget_warns_without_static_num_seqs_and_restores(caplog):
    # Without static_micro_batch_num_seqs: warns, warms with default budget 16, and restores original None.
    eng_default = _FakeWarmupEngine(
        tpu_kwargs={"compile_warmup": True, "static_micro_batch_len": 512},
        forward_only=True,
        tpu_kernels=frozenset({"kda"}),
    )
    with caplog.at_level(logging.WARNING, logger=compile_warmup.__name__):
        res_default = compile_warmup_engine(eng_default)
    assert res_default["status"] == "ok"
    assert eng_default.forward_calls[0]["kda_budget"] == 16
    assert eng_default.model.kda.max_num_segments is None
    assert "Tokamax KDA is active without engine_kwargs.tpu.static_micro_batch_num_seqs" in caplog.text

    # With static_micro_batch_num_seqs=24: uses packed_document_budget(24)=32 without warning, and restores.
    caplog.clear()
    eng_static = _FakeWarmupEngine(
        tpu_kwargs={"compile_warmup": True, "static_micro_batch_len": 512, "static_micro_batch_num_seqs": 24},
        forward_only=True,
        tpu_kernels=frozenset({"kda"}),
    )
    eng_static.model.kda.max_num_segments = 8
    with caplog.at_level(logging.WARNING, logger=compile_warmup.__name__):
        res_static = compile_warmup_engine(eng_static)
    assert res_static["status"] == "ok"
    assert eng_static.forward_calls[0]["kda_budget"] == 32
    assert eng_static.model.kda.max_num_segments == 8
    assert "Tokamax KDA is active without" not in caplog.text


def test_compile_warmup_gdn_auto_row_slot_warms_reachable_layouts():
    # bucket=512 (== auto_slot_len): ROW_SLOT and SINGLE_DOC share slot_len=512, so only row_slot + segmented run.
    # bucket=1024 (> auto_slot_len, max_seq_len=2048): row_slot (512), single_doc (1024), segmented (0) all run.
    unflatten_calls: list[int] = []

    def _fake_unflatten(seq_len: int):
        unflatten_calls.append(seq_len)
        return nullcontext()

    eng = _FakeWarmupEngine(
        tpu_kwargs={
            "compile_warmup": True,
            "gdn_auto_row_slot_len": 512,
            "static_micro_batch_lens": [512, 1024],
        },
        forward_only=True,
        max_seq_len=2048,
    )
    with mock.patch.object(gdn_slot_schedule, "unflatten_seq_len_context", side_effect=_fake_unflatten):
        res = compile_warmup_engine(eng)
    assert res["status"] == "ok"
    got = [(c["padded_len"], c["mb_slot_len"], len(c["seq_lens"])) for c in eng.forward_calls]
    assert got == [
        (512, 512, 1),  # bucket 512: row_slot
        (512, 0, 2),  # bucket 512: segmented (2 > 512//512)
        (1024, 512, 1),  # bucket 1024: row_slot
        (1024, 1024, 1),  # bucket 1024: single_doc (seq_len=513 > 512)
        (1024, 0, 3),  # bucket 1024: segmented (3 > 1024//512)
    ]
    assert unflatten_calls == [512, 512, 1024]

    # When max_seq_len <= auto_slot_len, SINGLE_DOC is unreachable and cleanly skipped.
    unflatten_calls.clear()
    eng_capped = _FakeWarmupEngine(
        tpu_kwargs={
            "compile_warmup": True,
            "gdn_auto_row_slot_len": 512,
            "static_micro_batch_len": 1024,
        },
        forward_only=True,
        max_seq_len=512,
    )
    with mock.patch.object(gdn_slot_schedule, "unflatten_seq_len_context", side_effect=_fake_unflatten):
        res_capped = compile_warmup_engine(eng_capped)
    assert res_capped["status"] == "ok"
    got_capped = [(c["padded_len"], c["mb_slot_len"], len(c["seq_lens"])) for c in eng_capped.forward_calls]
    assert got_capped == [
        (1024, 512, 1),  # row_slot
        (1024, 0, 3),  # segmented
    ]
    assert unflatten_calls == [512]


def test_post_warmup_compile_detection_warns_on_new_graphs(caplog):
    eng = _FakeWarmupEngine(tpu_kwargs={"compile_warmup": True, "static_micro_batch_len": 512}, forward_only=True)
    with mock.patch.object(compile_warmup, "dynamo_compiled_graph_count", return_value=10):
        assert compile_warmup_engine(eng)["status"] == "ok"
    assert eng._compile_warmup_baseline_graphs == 10
    assert eng._compile_warmup_checks_remaining == compile_warmup._POST_WARMUP_COMPILE_CHECKS

    # No new graphs -> silent.
    with (
        caplog.at_level(logging.WARNING, logger=compile_warmup.__name__),
        mock.patch.object(compile_warmup, "dynamo_compiled_graph_count", return_value=10),
    ):
        assert check_post_warmup_compiles(eng, forward_only=False, padded_lens=[512]) == 0
    assert "detected" not in caplog.text

    # New graph compiled -> emits warning and advances baseline.
    with (
        caplog.at_level(logging.WARNING, logger=compile_warmup.__name__),
        mock.patch.object(compile_warmup, "dynamo_compiled_graph_count", return_value=13),
    ):
        assert check_post_warmup_compiles(eng, forward_only=False, padded_lens=[512]) == 3
    assert "detected 3 new torch.compile graph(s) after warmup" in caplog.text
    assert eng._compile_warmup_baseline_graphs == 13


def test_initialize_compile_warmup_ordering_and_zero_change_when_disabled():
    events: list[str] = []

    def _make_engine(compile_warmup_enabled: bool):
        eng = object.__new__(TorchTitanTPUEngine)
        model = _TinyWarmupLM()
        eng.trainer = SimpleNamespace(
            model_parts=[model],
            checkpointer=SimpleNamespace(load=lambda: events.append("load"), states={}),
            optimizers=torch.optim.AdamW(model.parameters(), lr=1e-3),
            lr_schedulers=SimpleNamespace(),
        )
        eng.engine_config = SimpleNamespace(forward_only=False, use_torch_compile=True)
        eng._tpu_options = TPUEngineOptions(compile_warmup=compile_warmup_enabled, static_micro_batch_lens=(512,))
        eng._is_offload_param = True
        eng._is_offload_optimizer = False
        eng.parallel_dims = SimpleNamespace(tp_enabled=True)
        eng.to = lambda *args, **kwargs: events.append("to_cpu")
        eng._drop_checkpoint_state_dict_cache = lambda: events.append("drop_cache")
        eng._compile_warmup = lambda: events.append("compile_warmup") or {"status": "ok"}
        return eng

    with (
        mock.patch.object(torchtitan_tpu_mod, "tpu_synchronize"),
        mock.patch.object(torchtitan_tpu_mod, "log_gpu_memory_usage"),
        mock.patch.object(
            torchtitan_tpu_mod,
            "install_sync_dtensor_redistribute_for_tpu",
            side_effect=lambda: events.append("install_dtensor"),
        ),
    ):
        # When disabled, initialize() preserves the exact pre-existing ordering (zero behavior change).
        eng_off = _make_engine(False)
        eng_off.initialize()
        assert events == ["load", "to_cpu", "drop_cache", "install_dtensor"]

        # When enabled, drops cache and installs DTensor hook before warmup, and runs warmup before CPU offload.
        events.clear()
        eng_on = _make_engine(True)
        eng_on.initialize()
        assert events == ["load", "drop_cache", "install_dtensor", "compile_warmup", "to_cpu"]
