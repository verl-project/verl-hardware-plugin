# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Opt-in startup XLA compile warmup for ``TorchTitanTPUEngine``.

When ``engine_kwargs.tpu.compile_warmup=True``, ``TorchTitanTPUEngine.initialize()`` runs minimal synthetic packed
passes for every configured static micro-batch bucket length (``static_micro_batch_lens``, or fallback
``static_micro_batch_len`` / ``static_log_prob_micro_batch_len``) before the first training step arrives.

This precompiles the per-block ``torch.compile(backend="tpu")`` and fused log-prob XLA executables during startup,
eliminating step-1 and mid-run bucket-transition ``fwd_bwd`` / ``fwd_only`` compile stalls. (One-time Step 1 AdamW
optimizer compilation, ``calculate_entropy=True`` entropy graphs, and custom PPO loss row-bucketing graphs are not
warmed here; post-warmup Dynamo compilations emit a warning on early steps.)

State invariance guarantees:
* ``optimizer_step`` and ``lr_scheduler_step`` never run: weights, optimizer state, and step counters are untouched.
* Gradients are cleared before and after every warmup pass.
* Module buffers, Tokamax KDA ``max_num_segments`` budgets, module ``.training`` flags, ``_last_micro_batch_metrics``,
  and CPU / TPU RNG states are snapshotted and restored.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any, Optional

import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl_hardware_plugin.accelerators.tpu import device_api
from verl_hardware_plugin.accelerators.tpu.engines import gdn_slot_schedule, tpu_model_kernels
from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import (
    bucket_length,
    get_text_config,
    get_tpu_seq_bucket_size,
    spmd_no_typecheck_context,
    tpu_eager_mode_context,
)
from verl_hardware_plugin.accelerators.tpu.options import get_tpu_engine_options

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

_DEFAULT_SYNTHETIC_SEQ_LEN = 256
_DEFAULT_SEGMENTED_SEQ_LEN = 64
_POST_WARMUP_COMPILE_CHECKS = 4


def resolve_warmup_bucket_lens(engine: Any) -> tuple[int, ...]:
    """Return the deduplicated, sorted padded bucket lengths to precompile for ``engine``."""
    options = getattr(engine, "_tpu_options", None) or get_tpu_engine_options(engine.engine_config)
    bucket_size = get_tpu_seq_bucket_size(engine.engine_config)
    slot_len = int(getattr(engine, "_gdn_row_slot_len", 0) or 0)
    seq_step = math.lcm(bucket_size, slot_len) if slot_len > 0 else bucket_size
    forward_only = bool(getattr(engine.engine_config, "forward_only", False))

    if forward_only and options.static_log_prob_micro_batch_len:
        return (bucket_length(int(options.static_log_prob_micro_batch_len), seq_step),)
    if options.static_micro_batch_lens:
        return tuple(sorted({bucket_length(int(length), seq_step) for length in options.static_micro_batch_lens}))
    if options.static_micro_batch_len:
        return (bucket_length(int(options.static_micro_batch_len), seq_step),)
    return ()


def _resolve_warmup_passes(engine: Any, buckets: tuple[int, ...]) -> list[tuple[int, bool]]:
    """Return ``(bucket_len, forward_only)`` passes to precompile for ``engine``.

    * Reference engines (``forward_only=True``) warm ``buckets`` in forward-only mode.
    * Actor engines (``forward_only=False``) warm ``buckets`` in forward+backward mode and also warm forward-only
      log-prob passes (``static_log_prob_micro_batch_len`` when set, otherwise every bucket in ``buckets``), because
      ``torch.compile`` guards on grad / training mode.
    """
    options = getattr(engine, "_tpu_options", None) or get_tpu_engine_options(engine.engine_config)
    forward_only = bool(getattr(engine.engine_config, "forward_only", False))
    if forward_only:
        return [(length, True) for length in buckets]

    bucket_size = get_tpu_seq_bucket_size(engine.engine_config)
    slot_len = int(getattr(engine, "_gdn_row_slot_len", 0) or 0)
    seq_step = math.lcm(bucket_size, slot_len) if slot_len > 0 else bucket_size

    passes: list[tuple[int, bool]] = [(length, False) for length in buckets]
    if options.static_log_prob_micro_batch_len:
        lp_bucket = bucket_length(int(options.static_log_prob_micro_batch_len), seq_step)
        passes.append((lp_bucket, True))
    else:
        passes.extend((length, True) for length in buckets)
    return passes


def _vocab_size(engine: Any) -> int:
    try:
        return int(getattr(get_text_config(engine.model_config.hf_config), "vocab_size", 1000) or 1000)
    except Exception:  # noqa: BLE001 - only bounds synthetic token IDs
        return 1000


def _resolve_layout_specs(
    bucket_len: int,
    *,
    allow_auto_row_slot: bool,
    auto_slot_len: int,
    row_slot_len: int,
    bin_slot_len: int,
    max_seq_len: int,
) -> list[tuple[str, tuple[int, ...]]]:
    """Return ``(layout_label, seq_lens)`` synthetic batch shapes covering reachable GDN slot layouts."""
    limits = [_DEFAULT_SYNTHETIC_SEQ_LEN, int(bucket_len)]
    limits += [int(x) for x in (row_slot_len, bin_slot_len, max_seq_len) if x and int(x) > 0]
    default_seq = max(1, min(limits))

    if not allow_auto_row_slot or auto_slot_len <= 0:
        return [("default", (default_seq,))]

    specs: list[tuple[str, tuple[int, ...]]] = []
    # 1. ROW_SLOT: 1 short sequence <= auto_slot_len starting at position 0.
    row_seq = max(1, min(default_seq, auto_slot_len))
    specs.append(("row_slot", (row_seq,)))

    # 2. SINGLE_DOC: 1 sequence > auto_slot_len and <= bucket_len (only distinct from ROW_SLOT when
    #    bucket_len > auto_slot_len, and only reachable if max_seq_len / bin_slot_len permit a sequence that long).
    single_doc_len = auto_slot_len + 1
    if (
        bucket_len > auto_slot_len
        and single_doc_len <= bucket_len
        and (max_seq_len <= 0 or single_doc_len <= max_seq_len)
        and (bin_slot_len <= 0 or single_doc_len <= bin_slot_len)
    ):
        specs.append(("single_doc", (single_doc_len,)))

    # 3. SEGMENTED: more sequences than available row slots (n_seqs > bucket_len // auto_slot_len, n_seqs >= 2).
    n_seg_seqs = max(2, (bucket_len // auto_slot_len) + 1)
    if n_seg_seqs <= bucket_len:
        seg_limits = [_DEFAULT_SEGMENTED_SEQ_LEN, bucket_len // n_seg_seqs]
        seg_limits += [int(x) for x in (bin_slot_len, max_seq_len) if x and int(x) > 0]
        seg_seq_len = max(1, min(seg_limits))
        specs.append(("segmented", (seg_seq_len,) * n_seg_seqs))

    return specs


def build_synthetic_warmup_micro_batch(
    bucket_len: int,
    *,
    vocab_size: int = 1000,
    row_slot_len: int = 0,
    bin_slot_len: int = 0,
    max_seq_len: int = 0,
    seq_lens: Optional[Sequence[int]] = None,
    temperature: float = 1.0,
    calculate_entropy: bool = False,
    static_response_len: int = 0,
    seed: int = 0,
) -> TensorDict:
    """Build a minimal packed synthetic micro-batch padded to ``bucket_len`` tokens."""
    if int(bucket_len) <= 0:
        raise ValueError(f"bucket_len must be positive, got {bucket_len!r}")
    if seq_lens is not None:
        resolved_seq_lens = [int(x) for x in seq_lens]
        if not resolved_seq_lens or any(x <= 0 for x in resolved_seq_lens):
            raise ValueError(f"seq_lens must contain positive ints, got {seq_lens!r}")
        if sum(resolved_seq_lens) > int(bucket_len):
            raise ValueError(f"sum(seq_lens)={sum(resolved_seq_lens)} exceeds bucket_len={bucket_len}")
    else:
        limits = [_DEFAULT_SYNTHETIC_SEQ_LEN, int(bucket_len)]
        limits += [int(x) for x in (row_slot_len, bin_slot_len, max_seq_len) if x and int(x) > 0]
        resolved_seq_lens = [max(1, min(limits))]

    total_tokens = sum(resolved_seq_lens)
    gen = torch.Generator().manual_seed(seed)
    high = max(2, min(int(vocab_size), 32000))
    tokens = torch.randint(0, high, (total_tokens,), generator=gen, dtype=torch.int64)
    positions = torch.cat([torch.arange(length, dtype=torch.int64) for length in resolved_seq_lens])
    loss_mask = torch.ones(total_tokens, dtype=torch.int64)
    offset_vals = [0]
    for length in resolved_seq_lens:
        offset_vals.append(offset_vals[-1] + length)
    offsets = torch.tensor(offset_vals, dtype=torch.int64)

    micro_batch = TensorDict(
        {
            "input_ids": torch.nested.nested_tensor_from_jagged(tokens, offsets),
            "position_ids": torch.nested.nested_tensor_from_jagged(positions, offsets),
            "loss_mask": torch.nested.nested_tensor_from_jagged(loss_mask, offsets),
        },
        batch_size=[len(resolved_seq_lens)],
    )
    tu.assign_non_tensor_data(micro_batch, "use_remove_padding", True)
    tu.assign_non_tensor_data(micro_batch, "tpu_padded_seq_len", int(bucket_len))
    tu.assign_non_tensor_data(micro_batch, "temperature", float(temperature))
    tu.assign_non_tensor_data(micro_batch, "calculate_entropy", bool(calculate_entropy))
    if static_response_len > 0:
        tu.assign_non_tensor_data(micro_batch, "tpu_max_response_len", int(static_response_len))
    return micro_batch


def _warmup_loss_fn(
    model_output: dict[str, Any],
    data: Any,
    dp_group: Any = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Minimal differentiable scalar loss over padded log-probs to trigger the full backward graph."""
    del data, dp_group
    log_probs = model_output["log_probs"]
    values = log_probs.values() if getattr(log_probs, "is_nested", False) else log_probs
    return -values.float().mean(), {}


def _snapshot_buffers(modules: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    saved: list[tuple[torch.Tensor, torch.Tensor]] = []
    for module in modules or ():
        for buf in module.buffers():
            saved.append((buf, buf.detach().clone()))
    return saved


@torch.no_grad()
def _restore_buffers(saved: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    for buf, value in saved:
        buf.copy_(value)


def _snapshot_kda_budgets(modules: Any) -> list[tuple[Any, Any]]:
    """Snapshot ``max_num_segments`` on any Tokamax GatedDeltaNet kernels so warmup leaves them unchanged."""
    saved: list[tuple[Any, Any]] = []
    for model in modules or ():
        if not isinstance(model, torch.nn.Module):
            continue
        for module in model.modules():
            is_kernel = any(c.__name__ == "TokamaxGatedDeltaKernel" for c in type(module).__mro__)
            if is_kernel and hasattr(module, "max_num_segments"):
                saved.append((module, module.max_num_segments))
    return saved


def _restore_kda_budgets(saved: list[tuple[Any, Any]]) -> None:
    for module, budget in saved:
        module.max_num_segments = budget


def _save_rng_state() -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    tpu_state = device_api.get_rng_state() if device_api.is_runtime_initialized() else None
    return torch.get_rng_state(), tpu_state


def _restore_rng_state(state: tuple[torch.Tensor, Optional[torch.Tensor]]) -> None:
    cpu_state, tpu_state = state
    torch.set_rng_state(cpu_state)
    if tpu_state is not None:
        device_api.set_rng_state(tpu_state)


def _clear_grads(engine: Any) -> None:
    if getattr(engine, "optimizer", None) is not None and callable(getattr(engine, "optimizer_zero_grad", None)):
        engine.optimizer_zero_grad()
    for module in getattr(engine, "module", None) or ():
        for param in module.parameters():
            param.grad = None


def dynamo_compiled_graph_count() -> int:
    """Return the process-wide count of unique ``torch.compile`` Dynamo graphs compiled so far."""
    try:
        from torch._dynamo import utils as dynamo_utils

        counters = dynamo_utils.counters
        stats = counters.get("stats", {})
        if "unique_graphs" in stats:
            return int(stats["unique_graphs"])
        frames = counters.get("frames", {})
        return int(frames.get("ok", 0))
    except Exception:  # noqa: BLE001
        return 0


def check_post_warmup_compiles(
    engine: Any,
    *,
    forward_only: bool,
    padded_lens: Sequence[Any],
) -> int:
    """Warn if new ``torch.compile`` graphs were compiled during an early real step after ``compile_warmup``."""
    remaining = int(getattr(engine, "_compile_warmup_checks_remaining", 0) or 0)
    if remaining <= 0:
        return 0
    engine._compile_warmup_checks_remaining = remaining - 1
    current = dynamo_compiled_graph_count()
    baseline = int(getattr(engine, "_compile_warmup_baseline_graphs", current))
    delta = max(0, current - baseline)
    if delta > 0:
        engine._compile_warmup_baseline_graphs = current
        logger.warning(
            "[TPU compile_warmup] detected %d new torch.compile graph(s) after warmup during forward_backward_batch "
            "(forward_only=%s, padded_lens=%s). Common causes: unconfigured static_micro_batch_num_seqs with KDA, "
            "calculate_entropy=True, PPO loss_row_bucketing shape changes, or micro-batch lengths exceeding "
            "configured static_micro_batch_lens.",
            delta,
            forward_only,
            list(padded_lens),
        )
    return delta


def compile_warmup_engine(engine: Any) -> dict[str, Any]:
    """Precompile every configured static micro-batch bucket on ``engine`` during startup.

    Runs forward + backward and forward-only passes for actor engines (``forward_only=False``; using
    ``static_log_prob_micro_batch_len`` for forward-only when set, otherwise every configured bucket) and
    forward-only passes for reference engines (``forward_only=True``). With ``gdn_auto_row_slot_len``, warms every
    distinct reachable GDN layout (``row_slot``, ``single_doc``, ``segmented``). Leaves parameters, optimizer state,
    module buffers, KDA document budgets, training flags, and RNG state unchanged.
    """
    options = getattr(engine, "_tpu_options", None) or get_tpu_engine_options(engine.engine_config)
    if not options.compile_warmup:
        return {"status": "skipped", "reason": "compile_warmup is off", "buckets": [], "bucket_seconds": {}}

    buckets = resolve_warmup_bucket_lens(engine)
    if not buckets:
        logger.warning(
            "[TPU compile_warmup] skipped: compile_warmup=True but neither static_micro_batch_lens nor "
            "static_micro_batch_len is configured"
        )
        return {
            "status": "skipped",
            "reason": "no static bucket lengths configured",
            "buckets": [],
            "bucket_seconds": {},
        }

    forward_only = bool(getattr(engine.engine_config, "forward_only", False))
    row_slot_len = int(getattr(engine, "_gdn_row_slot_len", 0) or 0)
    bin_slot_len = int(getattr(engine, "_bin_slot_len", 0) or 0)
    max_seq_len = int(getattr(engine.engine_config, "max_seq_len", 0) or 0)
    static_response_len = int(options.static_max_response_len or 0)
    vocab_size = _vocab_size(engine)

    passes = _resolve_warmup_passes(engine, buckets)

    modules = list(getattr(engine, "module", None) or ())
    saved_training = [m.training for m in modules]
    saved_buffers = _snapshot_buffers(modules)
    saved_kda_budgets = _snapshot_kda_budgets(modules)
    saved_rng = _save_rng_state()
    has_last_metrics = "_last_micro_batch_metrics" in vars(engine)
    saved_last_metrics = getattr(engine, "_last_micro_batch_metrics", None)

    allow_auto_row_slot = bool(
        callable(getattr(engine, "_allow_auto_row_slot", None)) and engine._allow_auto_row_slot()
    )
    auto_slot_len = int(getattr(engine, "_gdn_auto_row_slot_len", 0) or 0)
    layout_specs_by_bucket = {
        bucket_len: _resolve_layout_specs(
            bucket_len,
            allow_auto_row_slot=allow_auto_row_slot,
            auto_slot_len=auto_slot_len,
            row_slot_len=row_slot_len,
            bin_slot_len=bin_slot_len,
            max_seq_len=max_seq_len,
        )
        for bucket_len in {length for length, _ in passes}
    }

    if "kda" in getattr(engine, "_tpu_kernels", ()) and not row_slot_len:
        max_warmup_seqs = max(
            (len(seq_lens) for specs in layout_specs_by_bucket.values() for _, seq_lens in specs),
            default=1,
        )
        if options.static_micro_batch_num_seqs:
            kda_budget = tpu_model_kernels.packed_document_budget(
                max(int(options.static_micro_batch_num_seqs), max_warmup_seqs)
            )
        else:
            kda_budget = tpu_model_kernels.packed_document_budget(max_warmup_seqs)
            logger.warning(
                "[TPU compile_warmup] Tokamax KDA is active without engine_kwargs.tpu.static_micro_batch_num_seqs; "
                "warming with default packed_document_budget=%d (max_num_segments). Real segmented micro-batches "
                "packing >= %d sequences will raise max_num_segments and recompile GatedDeltaNet layers.",
                kda_budget,
                kda_budget,
            )
        tpu_model_kernels.set_packed_document_budget(modules, kda_budget)

    row_ctx: Any = gdn_slot_schedule.unflatten_seq_len_context(row_slot_len) if row_slot_len > 0 else nullcontext()
    train_context_fn = getattr(getattr(engine, "trainer", None), "train_context", None)

    t_total = time.perf_counter()
    bucket_seconds: dict[int, float] = {}
    pass_details: list[dict[str, Any]] = []
    try:
        for bucket_len, pass_forward_only in passes:
            mode_label = "fwd_only" if pass_forward_only else "fwd_bwd"
            layout_specs = layout_specs_by_bucket[bucket_len]
            for layout_label, seq_lens in layout_specs:
                for m in modules:
                    m.eval() if pass_forward_only else m.train()
                if not pass_forward_only:
                    _clear_grads(engine)

                micro_batch = build_synthetic_warmup_micro_batch(
                    bucket_len,
                    vocab_size=vocab_size,
                    row_slot_len=row_slot_len,
                    bin_slot_len=bin_slot_len,
                    max_seq_len=max_seq_len,
                    seq_lens=seq_lens,
                    static_response_len=static_response_len,
                )
                if allow_auto_row_slot:
                    gdn_slot_schedule.plan_micro_batch_gdn_slots(
                        [micro_batch],
                        auto_slot_len=auto_slot_len,
                        forward_only=pass_forward_only,
                        allow_row_slot=True,
                        allow_single_doc=True,
                    )
                mb_slot_len = (
                    engine._effective_mb_slot_len(
                        micro_batch,
                        allow_auto_row_slot=allow_auto_row_slot,
                        forward_only=pass_forward_only,
                        padded_seq_len=bucket_len,
                    )
                    if allow_auto_row_slot and callable(getattr(engine, "_effective_mb_slot_len", None))
                    else 0
                )
                mb_row_ctx: Any = (
                    gdn_slot_schedule.unflatten_seq_len_context(mb_slot_len) if mb_slot_len > 0 else nullcontext()
                )
                trainer_ctx: Any = train_context_fn() if callable(train_context_fn) else nullcontext()
                grad_ctx: Any = torch.no_grad() if pass_forward_only else nullcontext()

                t0 = time.perf_counter()
                with (
                    tpu_eager_mode_context(getattr(engine, "_tpu_eager_mode", None)),
                    row_ctx,
                    trainer_ctx,
                    grad_ctx,
                    mb_row_ctx,
                ):
                    loss, _ = engine.forward_step(
                        micro_batch,
                        loss_function=None if pass_forward_only else _warmup_loss_fn,
                        forward_only=pass_forward_only,
                    )
                    if not pass_forward_only:
                        with spmd_no_typecheck_context():
                            loss_scale = getattr(engine, "_simple_fsdp_loss_scale", None)
                            if loss_scale is not None:
                                loss = loss * loss_scale
                            device_api.tpu_synchronize(loss, wait=False)
                            loss.backward()
                            del loss
                            device_api.tpu_synchronize(wait=True)
                    else:
                        del loss
                        device_api.tpu_synchronize(wait=True)
                if not pass_forward_only:
                    _clear_grads(engine)
                elapsed = time.perf_counter() - t0
                bucket_seconds[bucket_len] = round(bucket_seconds.get(bucket_len, 0.0) + elapsed, 3)
                detail: dict[str, Any] = {"bucket": bucket_len, "mode": mode_label, "seconds": round(elapsed, 3)}
                if allow_auto_row_slot:
                    detail["layout"] = layout_label
                    detail["mb_slot_len"] = mb_slot_len
                pass_details.append(detail)
                logger.info(
                    "[TPU compile_warmup] bucket=%d compiled in %.2fs (mode=%s, layout=%s)",
                    bucket_len,
                    elapsed,
                    mode_label,
                    layout_label,
                )
    finally:
        if not forward_only:
            _clear_grads(engine)
        _restore_buffers(saved_buffers)
        _restore_kda_budgets(saved_kda_budgets)
        for m, was_training in zip(modules, saved_training, strict=True):
            m.train(was_training)
        if has_last_metrics:
            engine._last_micro_batch_metrics = saved_last_metrics
        elif "_last_micro_batch_metrics" in vars(engine):
            delattr(engine, "_last_micro_batch_metrics")
        _restore_rng_state(saved_rng)
        device_api.tpu_synchronize(wait=True)

    engine._compile_warmup_baseline_graphs = dynamo_compiled_graph_count()
    engine._compile_warmup_checks_remaining = _POST_WARMUP_COMPILE_CHECKS

    total_seconds = round(time.perf_counter() - t_total, 3)
    logger.info(
        "[TPU compile_warmup] completed %d pass(es) across buckets=%s in %.2fs",
        len(pass_details),
        list(buckets),
        total_seconds,
    )
    return {
        "status": "ok",
        "buckets": list(buckets),
        "bucket_seconds": bucket_seconds,
        "passes": pass_details,
        "total_seconds": total_seconds,
        "forward_only": forward_only,
    }
