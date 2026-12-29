# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""The model-specific direct ``tpu-sync`` installs into vLLM, as one table the worker extension walks.

By default ``tpu_sync_worker_extension`` installs every received tensor with the dense path's rules (TP-sharded
copies, fused q/k/v and gate/up) and sends hybrid or MoE models through vLLM's checkpoint loaders (slow: every rank
all-gathers every tensor). A ``DirectInstallLayout`` lets one model family receive and write its special tensors
(GatedDeltaNet projections, expert stacks, ...) straight into vLLM's parameters instead. The extension asks the
layouts of ``direct_install_layouts()`` in order and uses the first that can install into the live vLLM model; it
names no model itself.

To add a model: write ``rollout/<model>_layout.py`` with a module-level ``LAYOUT = DirectInstallLayout(...)`` (thin
adapters to the signatures below) and add it to ``direct_install_layouts()``.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable, Iterator, NamedTuple, Optional

import torch

# Unscaled floating-point parameter dtypes that ``copy_into`` may write directly; quantized dtypes (FP8, int8, FP4)
# carry separate scale tensors and would be silently corrupted by an unscaled ``copy_``.
UNQUANTIZED_PARAM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
UNQUANTIZED_LINEAR_METHODS = (
    "UnquantizedLinearMethod",
    "VllmUnquantizedLinearMethod",
    "UnquantizedEmbeddingMethod",
)
QUANTIZED_WEIGHT_ATTRS = ("weight_scale", "weight_scale_inv", "weight_packed", "qweight")

# ``(sharding_spec, local_shape)`` of a tensor on one TP rank, e.g. ``(["tp", ""], [rows // tp, cols])``.
ShardingRule = tuple[list[str], list[int]]
# ``(vllm_model, global_shapes, hf_text_config, tp_size, worker_rank, allow_quantized_moe=True) -> (plan, "")`` or
# ``(None, reason)``. ``allow_quantized_moe=False`` (``engine_kwargs.tpu-sync.direct_install_quantized_moe``) refuses
# quantized experts, so vLLM's loaders install them.
PlanFn = Callable[..., tuple[Optional[Any], str]]
# ``(staging, model_sd, find_model_key, copy_into, plan, check) -> staging names used``.
# ``copy_into(vllm_key, tensor)`` copies a tensor in vLLM's checkpoint layout (and runs the parity check);
# ``check``, if not None, is the exact parity check for regions written without ``copy_into``.
InstallFn = Callable[..., set[str]]
WeightsIterator = Iterator[tuple[str, torch.Tensor]]


@dataclass(frozen=True)
class DirectInstallLayout:
    """The direct install of one model family (see the module docstring)."""

    name: str  # logged as ``install mode <name> direct``
    plan: PlanFn  # checks the live vLLM model and the trainer's tensors once, on the first sync
    # ``(name, global_shape, tp_size, plan) -> ShardingRule`` of a model-specific tensor, or None for the dense path's
    # rules; ``plan`` is what ``plan`` returned (e.g. whether vLLM holds whole experts or slices of every expert)
    sharding_rule: Callable[[str, list[int], int, Any], Optional[ShardingRule]]
    install: InstallFn  # writes the model-specific tensors, every sync; the dense path installs the rest
    # vLLM parameters fused from several trainer tensors, in addition to the dense path's: (fused suffix, sources).
    fused_targets: tuple[tuple[str, tuple[str, ...]], ...] = ()
    # TODO(tpu): Remove once tpu-sync stages in host DRAM and H2Ds directly into vLLM weights.
    # Optional ``(plan, model_sd, find_model_key, global_shapes) -> {wire_name: vllm_weight}`` for tensors bound
    # straight to WeightSynchronizer with no HBM staging copy (e.g. Qwen3.5 397B experts under rollout_expert_parallel).
    zero_copy_targets: Optional[Callable[..., dict[str, torch.Tensor]]] = None
    # vLLM-loader fallback (no layout planned): ``(weights, hf_text_config) -> weights`` back in HF's checkpoint
    # layout, undoing how the trainer sends this model's tensors over tpu-sync.
    loader_weights: Optional[Callable[[WeightsIterator, Any], WeightsIterator]] = None
    # vLLM-loader fallback: ``(global_shapes, hf_text_config, *, global_dtypes=None) -> error`` ("" when
    # ``loader_weights`` can undo them).
    loader_error: Optional[Callable[..., str]] = None


class LayoutSelection(NamedTuple):
    """What ``select_layout`` chose."""

    layout: Optional[DirectInstallLayout]  # None: no layout plans (dense path or vLLM's loaders)
    plan: Any  # ``layout.plan``'s plan, passed to ``layout.install``
    reasons: list[str]  # why the layouts tried before ``layout`` (all of them if None) refused


def _accepts_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kwarg in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def direct_install_layouts() -> tuple[DirectInstallLayout, ...]:
    """Every direct-install layout, in priority order (the first that plans is used)."""
    # Imported here: every layout module imports this one for ``DirectInstallLayout``.
    from verl_hardware_plugin.accelerators.tpu.rollout import qwen3_5_layout, qwen3_moe_layout

    return (qwen3_5_layout.LAYOUT, qwen3_moe_layout.LAYOUT)


def select_layout(
    vllm_model: Any,
    global_shapes: dict[str, list[int]],
    hf_text_config: Any,
    tp_size: int,
    worker_rank: int,
    layouts: Optional[tuple[DirectInstallLayout, ...]] = None,
    allow_quantized_moe: bool = True,
    global_dtypes: Optional[Mapping[str, str]] = None,
    ep_size: Optional[int] = None,
    ep_rank: Optional[int] = None,
) -> LayoutSelection:
    """The first of ``layouts`` (default ``direct_install_layouts()``) that can install into ``vllm_model``."""
    reasons: list[str] = []
    for layout in direct_install_layouts() if layouts is None else layouts:
        extra: dict[str, Any] = {}
        if global_dtypes is not None and _accepts_kwarg(layout.plan, "global_dtypes"):
            extra["global_dtypes"] = global_dtypes
        if ep_size is not None and _accepts_kwarg(layout.plan, "ep_size"):
            extra["ep_size"] = ep_size
        if ep_rank is not None and _accepts_kwarg(layout.plan, "ep_rank"):
            extra["ep_rank"] = ep_rank
        plan, reason = layout.plan(
            vllm_model,
            global_shapes,
            hf_text_config,
            tp_size,
            worker_rank,
            allow_quantized_moe=allow_quantized_moe,
            **extra,
        )
        if plan is not None:
            return LayoutSelection(layout, plan, reasons)
        reasons.append(reason)
    return LayoutSelection(None, None, reasons)


def loader_weights(
    weights: WeightsIterator, hf_text_config: Any, layouts: Optional[tuple[DirectInstallLayout, ...]] = None
) -> WeightsIterator:
    """The received tensors in HF's checkpoint layout for vLLM's loaders: every layout's ``loader_weights`` applied."""
    for layout in direct_install_layouts() if layouts is None else layouts:
        if layout.loader_weights is not None:
            weights = layout.loader_weights(weights, hf_text_config)
    return weights


def loader_error(
    global_shapes: dict[str, list[int]],
    hf_text_config: Any = None,
    layouts: Optional[tuple[DirectInstallLayout, ...]] = None,
    *,
    global_dtypes: Optional[Mapping[str, str]] = None,
) -> str:
    """Why vLLM's loaders cannot take the trainer's tensors (the first layout's ``loader_error``), or ``""``."""
    for layout in direct_install_layouts() if layouts is None else layouts:
        if layout.loader_error is None:
            continue
        extra = (
            {"global_dtypes": global_dtypes}
            if global_dtypes is not None and _accepts_kwarg(layout.loader_error, "global_dtypes")
            else {}
        )
        error = layout.loader_error(global_shapes, hf_text_config, **extra)
        if error:
            return error
    return ""


def non_moe_quantized_reason(
    vllm_model: Any,
    moe_modules: Sequence[tuple[str, Any]] = (),
    allowed_quantized_modules: Sequence[tuple[str, Any]] = (),
) -> str:
    """Why ``vllm_model``'s non-expert layers cannot be written by ``copy_into`` (quantized), or ``""``.

    ``copy_into`` copies unscaled bf16 slices straight into ``model_sd[key]``: on a quantized linear or embedding
    parameter (e.g. ``VllmFp8LinearMethodTPU``'s ``float8_e4m3fn`` ``weight`` paired with ``weight_scale``) PyTorch's
    ``copy_`` silently casts the unscaled values and leaves the old scale in place. Callers that install specific
    quantized modules themselves (e.g. Qwen3.5's FP8 ``shared_expert`` linears) pass them in
    ``allowed_quantized_modules`` after validating them.
    """
    modules = list(vllm_model.named_modules()) if hasattr(vllm_model, "named_modules") else []
    moe_objs = [m for _, m in moe_modules] or [
        m for _, m in modules if hasattr(m, "w13_weight") and hasattr(m, "quant_method")
    ]
    skip_objs = [*moe_objs, *(m for _, m in allowed_quantized_modules)]
    skip_ids = {id(m) for m in skip_objs}
    skip_param_ids = {id(p) for m in skip_objs if isinstance(m, torch.nn.Module) for p in m.parameters()}
    allowed_param_keys: set[str] = set()
    for mod_name, m in allowed_quantized_modules:
        if mod_name:
            for leaf in ("weight", *QUANTIZED_WEIGHT_ATTRS):
                allowed_param_keys.add(f"{mod_name}.{leaf}")
        if not isinstance(m, torch.nn.Module):
            for attr in ("weight", *QUANTIZED_WEIGHT_ATTRS):
                t = getattr(m, attr, None)
                if isinstance(t, torch.Tensor):
                    skip_param_ids.add(id(t))
    for name, m in modules:
        if id(m) in skip_ids:
            continue
        qm = getattr(m, "quant_method", None)
        if qm is not None and hasattr(m, "weight") and type(qm).__name__ not in UNQUANTIZED_LINEAR_METHODS:
            return f"vLLM's non-expert {name or type(m).__name__} uses quantized method {type(qm).__name__}"
        for attr in QUANTIZED_WEIGHT_ATTRS:
            if isinstance(getattr(m, attr, None), torch.Tensor):
                return f"vLLM's non-expert {name or type(m).__name__} has {attr}"
    named_params = (
        vllm_model.named_parameters()
        if hasattr(vllm_model, "named_parameters")
        else vllm_model.state_dict().items()
        if hasattr(vllm_model, "state_dict")
        else ()
    )
    for key, param in named_params:
        if id(param) in skip_param_ids or key in allowed_param_keys or ".experts." in f".{key}.":
            continue
        local = param.to_local() if hasattr(param, "to_local") else param
        if isinstance(local, torch.Tensor) and local.dtype not in UNQUANTIZED_PARAM_DTYPES:
            return f"vLLM's non-expert parameter {key} has quantized dtype {local.dtype}"
    return ""
