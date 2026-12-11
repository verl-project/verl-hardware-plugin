# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""vLLM fused-MoE expert weights: the layouts of ``w13_weight`` / ``w2_weight``, how to plan them and writers for them.

Shared by the direct ``tpu-sync`` installs that write experts straight into vLLM (``qwen3_5_layout``,
``qwen3_moe_layout``). Nothing here is model-specific: callers pass each rank's expert tensors in HF's per-expert
orientation, ``gate`` / ``up`` [E, I, H] and ``down`` [E, H, I], plan the live vLLM MoE layers with
``plan_moe_layers`` and write every MoE block with ``write_experts``.

Quantized experts (``MOE_QUANTIZED_LAYOUTS``): the trainer sends bf16, and each rollout rank requantizes its own
slice with the rollout's own quantizer (``MoeRequant``) into the live quantized weights and scales. vllm-torchtpu
quantizes the TP-local shard on load too, so the result is what its ``process_weights_after_loading`` produces.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import logging
import os
import re
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any, Callable, NamedTuple, Optional

import torch

from verl_hardware_plugin.accelerators.tpu.device_api import tpu_synchronize
from verl_hardware_plugin.accelerators.tpu.rollout.direct_install import (
    QUANTIZED_WEIGHT_ATTRS,
    UNQUANTIZED_LINEAR_METHODS,
    UNQUANTIZED_PARAM_DTYPES,
    non_moe_quantized_reason,
)

# vLLM MoE methods (by class name) and their expert weight layout:
# * ``MOE_LAYOUT_TPU``: vllm-torchtpu's unquantized method, w13 [E, H, 2A] / w2 [E, A, H] (transposed; each w13 half
#   and w2's rows padded with zeros to ``A``, the next multiple of 128);
# * ``MOE_LAYOUT_VLLM``: vLLM's own unquantized method, [E, 2I, H] / [E, H, I];
# * ``MOE_LAYOUT_TPU_FP8``: vllm-torchtpu's FP8 method (``QUANTIZE_ON_LOAD_PREFIXES=experts``, or an FP8 checkpoint
#   whose non-expert layers stay unquantized): ``MOE_LAYOUT_TPU``'s layout in ``MOE_REQUANTIZE_WEIGHT_DTYPE`` (FP8
#   e4m3 by default) plus ``w*_weight_scale_inv`` scales, per output channel or per ``MOE_REQUANTIZE_BLOCK_SIZE`` block
#   of the contracting dim (``requant_shapes``). Written by requantizing the received bf16 (``write_requantized``).
MOE_LAYOUT_TPU = "tpu_transposed_padded"
MOE_LAYOUT_VLLM = "vllm"
MOE_LAYOUT_TPU_EP = "tpu_expert_parallel"  # vllm-torchtpu zero-copy EP layout (EP_EXPERT_TENSORS)
MOE_LAYOUT_TPU_EP_QUANT = "tpu_expert_parallel_quantized"  # trainer-quantized zero-copy EP + wire scales
MOE_LAYOUT_TPU_EP_FP8 = MOE_LAYOUT_TPU_EP_QUANT
MOE_LAYOUT_TPU_FP8 = "tpu_transposed_padded_fp8"
FP8_MOE_DTYPE = torch.float8_e4m3fn
MOE_LAYOUTS = {
    "VllmUnquantizedFusedMoEMethod": MOE_LAYOUT_TPU,
    "UnquantizedFusedMoEMethod": MOE_LAYOUT_VLLM,
    "VllmFp8MoEMethodTPU": MOE_LAYOUT_TPU_FP8,
}
_MOE_PAD_MULTIPLE = 128  # vllm-torchtpu's VllmUnquantizedFusedMoEMethod.process_weights_after_loading
# ``ExactParityCheck.check(name, target, received)``: called on a target region before it is overwritten.
ParityCheckFn = Callable[[str, torch.Tensor, torch.Tensor], None]

_ERROR_PREFIX = "tpu-sync direct install"
_WEIGHT_LEAVES = ("w13_weight", "w2_weight")
FUSED_MOE_DECODE_OP_ATTR = "_fused_moe_decode_op"
FUSED_MOE_DECODE_STATIC_DISPATCH_ATTR = "_fused_moe_decode_qm_static_dispatch"
FUSED_MOE_DECODE_SHARED_BUFFERS = (
    "_fmd_w1s",
    "_fmd_s1s",
    "_fmd_w2s",
    "_fmd_s2s",
    "_fmd_wg",
)
_FP8_LINEAR_METHOD = "VllmFp8LinearMethodTPU"
_WEIGHT_FLIPPED_ATTR = "_tpu_weight_flipped"
_KEEP_VLLM_LAYOUT_ATTR = "_tpu_keep_vllm_weight_layout"
_FLOAT8_DTYPES: frozenset[torch.dtype] = frozenset(
    dt
    for dt in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
        getattr(torch, "float8_e4m3fnuz", None),
        getattr(torch, "float8_e5m2fnuz", None),
    )
    if isinstance(dt, torch.dtype)
)


def moe_attr(module: Any, name: str, default: Any) -> Any:
    """``module.<name>``, else ``module.moe_config.<name>`` (vLLM keeps the EP geometry on both, version-dependent)."""
    value = getattr(module, name, None)
    if value is None:
        value = getattr(getattr(module, "moe_config", None), name, None)
    return default if value is None else value


def _module_activation(module: Any) -> str:
    """The activation string vllm-torchtpu quantized (and runs) ``module``'s experts with."""
    activation = getattr(getattr(module, "quant_method", None), "_tpu_activation_str", None)
    if activation is not None:
        return str(activation)
    activation = moe_attr(module, "activation", "silu")
    activation = getattr(activation, "value", activation)  # vLLM's MoEActivation enum
    return str(activation).lower()


def moe_parallel_mode(
    module: Any, num_experts: int, moe_intermediate_size: int, tp_size: int, tp_rank: int
) -> tuple[Optional[bool], str]:
    """``(expert_parallel, "")`` for a vLLM MoE layer that can be written directly on TP rank ``tp_rank``, else
    ``(None, reason)``.

    ``expert_parallel`` is True if the layer holds whole experts ``[r * E / tp, (r + 1) * E / tp)`` (EP over the whole
    TP group, linear placement), False if it holds slice ``r`` of every expert's intermediate dimension (no EP).
    """
    global_experts = int(moe_attr(module, "global_num_experts", 0) or 0)
    local_experts = int(moe_attr(module, "local_num_experts", 0) or 0)
    if global_experts and global_experts != num_experts:
        return None, f"{global_experts} experts, the config gives {num_experts}"
    activation = _module_activation(module)
    if (
        "swigluoai" in activation.lower()
        or getattr(module, "w13_bias", None) is not None
        or getattr(module, "w2_bias", None) is not None
    ):
        return None, f"activation {activation} / expert bias not supported"
    if tp_size == 1:
        return True, ""
    if not bool(moe_attr(module, "use_ep", False)):
        # vLLM slices every expert's intermediate dimension over TP: one dim-1 (gate / up) or dim-2 (down) block of
        # each stack per rank.
        if moe_intermediate_size % tp_size:
            return None, f"moe_intermediate_size {moe_intermediate_size} does not split over TP={tp_size}"
        if local_experts and local_experts != num_experts:
            return None, f"{local_experts} local experts without expert parallelism, the config gives {num_experts}"
        moe_tp_size, moe_tp_rank = (
            int(moe_attr(module, "tp_size", tp_size)),
            int(moe_attr(module, "tp_rank", tp_rank)),
        )
        if (moe_tp_size, moe_tp_rank) != (tp_size, tp_rank):
            return None, f"MoE TP size {moe_tp_size} / rank {moe_tp_rank}, needs the TP group ({tp_size} / {tp_rank})"
        return False, ""
    if num_experts % tp_size:
        return None, f"{num_experts} experts do not split over TP={tp_size} (expert parallelism)"
    ep_size, ep_rank = int(moe_attr(module, "ep_size", 0) or 0), int(moe_attr(module, "ep_rank", -1))
    if ep_size != tp_size or ep_rank != tp_rank:
        return (
            None,
            f"EP size {ep_size} / rank {ep_rank}, needs expert parallelism over the whole TP group "
            f"({tp_size} / {tp_rank})",
        )
    placement = str(moe_attr(module, "expert_placement_strategy", "linear"))
    if placement != "linear":
        return None, f"expert placement {placement!r}, needs 'linear'"
    if local_experts and local_experts * tp_size != num_experts:
        return (
            None,
            f"{local_experts} local experts on each of {tp_size} ranks, the config gives {num_experts} in total",
        )
    return True, ""


def expert_param(
    model_sd: dict[str, torch.Tensor],
    find_model_key: Callable[[str], Optional[str]],
    prefix: str,
    leaf: str,
    cache: dict[tuple[str, str], str],
) -> str:
    """vLLM's key of expert weight ``leaf`` (``w13_weight`` / ``w2_weight``) of the MoE block ``prefix``.

    vLLM's MoE layer keeps the expert weights in a submodule of ``mlp.experts`` (e.g. its ``MoERunner``'s
    ``routed_experts``), so the key is ``<prefix>.<submodule...>.<leaf>``; the submodule path depends on the vLLM
    version and platform, so it is looked up (once; ``cache`` keeps the result).
    """
    cached = cache.get((prefix, leaf))
    if cached is not None and cached in model_sd:
        return cached
    key = find_model_key(f"{prefix}.{leaf}")
    if key is not None:
        cache[(prefix, leaf)] = key
        return key
    # ``model.layers.3.mlp.experts`` -> any ``...(^|.)layers.3.mlp.experts.<submodules>.<leaf>`` key of vLLM.
    stem = re.escape(prefix.split("model.", 1)[-1])
    pattern = re.compile(rf"(?:^|\.){stem}\.(?:.+\.)?{re.escape(leaf)}$")
    matches = [k for k in model_sd if pattern.search(k)]
    if len(matches) != 1:
        raise RuntimeError(f"{_ERROR_PREFIX}: expected one vLLM parameter {prefix}.*.{leaf}, found {matches}")
    cache[(prefix, leaf)] = matches[0]
    return matches[0]


def _local(param: torch.Tensor) -> torch.Tensor:
    return param.to_local() if hasattr(param, "to_local") else param


def _aligned(inter: int) -> int:
    return (inter + _MOE_PAD_MULTIPLE - 1) // _MOE_PAD_MULTIPLE * _MOE_PAD_MULTIPLE


def _check_zero(region: torch.Tensor, what: str) -> None:
    if region.numel() and bool(region.ne(0).any()):
        raise RuntimeError(f"{_ERROR_PREFIX}: vllm-torchtpu's {what} padding is not zero")


def write_w13(
    param: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    layout: str,
    check_padding: bool,
    check: Optional[ParityCheckFn] = None,
    name: str = "w13_weight",
) -> None:
    """Writes rank-local ``gate`` / ``up`` [E, I_r, H] into vLLM's ``w13_weight``.

    ``MOE_LAYOUT_TPU``: vllm-torchtpu's unquantized MoE keeps it as [E, H, 2A] (transposed, each half padded with
    zeros to ``A``, the next multiple of 128). ``MOE_LAYOUT_VLLM``: vLLM's own [E, 2 I_r, H]. ``check(name,
    target, received)``, if given, sees every region before it is overwritten (``ExactParityCheck.check``).
    """
    w13 = _local(param)
    num_experts, inter, hidden = gate.shape
    if layout == MOE_LAYOUT_VLLM:
        expected: tuple[int, ...] = (num_experts, 2 * inter, hidden)
    elif layout == MOE_LAYOUT_TPU:
        expected = (num_experts, hidden, 2 * _aligned(inter))
    else:
        raise RuntimeError(f"{_ERROR_PREFIX}: unknown MoE layout {layout}")
    if tuple(w13.shape) != expected:
        raise RuntimeError(f"{_ERROR_PREFIX}: w13_weight {tuple(w13.shape)}, expected {expected} ({layout})")
    if layout == MOE_LAYOUT_VLLM:
        fused = torch.cat([gate, up], dim=1)
        if check is not None:
            check(name, w13, fused)
        w13.copy_(fused)
        return
    aligned = _aligned(inter)
    if check_padding:
        _check_zero(w13[..., inter:aligned], "w13 gate")
        _check_zero(w13[..., aligned + inter :], "w13 up")
    if check is not None:
        check(f"{name}[gate]", w13[..., :inter], gate.transpose(1, 2))
        check(f"{name}[up]", w13[..., aligned : aligned + inter], up.transpose(1, 2))
    w13[..., :inter].copy_(gate.transpose(1, 2))
    w13[..., aligned : aligned + inter].copy_(up.transpose(1, 2))


def write_w2(
    param: torch.Tensor,
    down: torch.Tensor,
    layout: str,
    check_padding: bool,
    check: Optional[ParityCheckFn] = None,
    name: str = "w2_weight",
) -> None:
    """Writes rank-local ``down`` [E, H, I_r] into ``w2_weight``: [E, A, H] (``MOE_LAYOUT_TPU``) or [E, H, I_r].

    ``check`` as in ``write_w13``.
    """
    w2 = _local(param)
    num_experts, hidden, inter = down.shape
    if layout == MOE_LAYOUT_VLLM:
        expected: tuple[int, ...] = (num_experts, hidden, inter)
    elif layout == MOE_LAYOUT_TPU:
        expected = (num_experts, _aligned(inter), hidden)
    else:
        raise RuntimeError(f"{_ERROR_PREFIX}: unknown MoE layout {layout}")
    if tuple(w2.shape) != expected:
        raise RuntimeError(f"{_ERROR_PREFIX}: w2_weight {tuple(w2.shape)}, expected {expected} ({layout})")
    if layout == MOE_LAYOUT_VLLM:
        if check is not None:
            check(name, w2, down)
        w2.copy_(down)
        return
    if check_padding:
        _check_zero(w2[:, inter:, :], "w2")
    if check is not None:
        check(name, w2[:, :inter, :], down.transpose(1, 2))
    w2[:, :inter, :].copy_(down.transpose(1, 2))


# ---------------------------------------------------------------------------------------------------------------
# Quantized experts: requantized on the rollout from the received bf16 slices.
# ---------------------------------------------------------------------------------------------------------------

# Bytes of the float32 copy of one requantization chunk (vllm-torchtpu's ``_REQUANT_CHUNK_BYTES`` when it has one).
_DEFAULT_REQUANT_CHUNK_BYTES = 1 << 30
VLLM_TORCHTPU_FP8_MODULE = "vllm_torchtpu.layers.adapter.quantization.fp8"
# Trainer side: bytes of the float32 copy of one chunk of experts that ``format_ep_expert_weight`` quantizes at a time
# (the chunk's quantization program needs a few times that in scratch). Unset keeps ``_DEFAULT_REQUANT_CHUNK_BYTES``.
EP_EXPORT_CHUNK_BYTES_ENV = "VERL_TPU_EP_EXPORT_CHUNK_BYTES"

_logger = logging.getLogger(__name__)


def ep_export_chunk_bytes() -> int:
    """The trainer-side requantization chunk size: ``VERL_TPU_EP_EXPORT_CHUNK_BYTES`` if a positive int, else 1 GiB."""
    raw = os.getenv(EP_EXPORT_CHUNK_BYTES_ENV, "").strip()
    if not raw:
        return _DEFAULT_REQUANT_CHUNK_BYTES
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        _logger.warning(
            f"{EP_EXPORT_CHUNK_BYTES_ENV}={raw!r} is not a positive int; using {_DEFAULT_REQUANT_CHUNK_BYTES} bytes"
        )
        return _DEFAULT_REQUANT_CHUNK_BYTES
    return value


@dataclasses.dataclass(frozen=True)
class MoeRequant:
    """The rollout's quantized expert format, resolved once by ``plan_moe_layers`` (not re-read on every sync).

    ``quantize_and_format(w_fp32, *, name, quant_dtype, block_size, activation) -> (weight, scale)`` is the
    rollout's own quantizer of one chunk of an expert stack: ``name="w13"`` [e, 2 I_r, H] or ``"w2"`` [e, H, I_r] in
    float32 to vLLM's live layout, weight [e, H, 2A] / [e, A, H] and scale [e, K / block_size or 1, 1, N]
    (vllm-torchtpu's ``_quantize_and_format_single_moe_weight``: padding, quantization, transpose, GMM scale layout).
    """

    quant_dtype: torch.dtype
    block_size: Optional[int]
    activation: str
    quantize_and_format: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    chunk_bytes: int = _DEFAULT_REQUANT_CHUNK_BYTES
    scale_leaves: tuple[str, str] = ("w13_weight_scale_inv", "w2_weight_scale_inv")  # vLLM's w13 / w2 scales

    def describe(self) -> str:
        scales = "per output channel" if self.block_size is None else f"per block of {self.block_size}"
        return f"{self.quant_dtype}, scales {scales}, activation {self.activation}"


def _load_vllm_torchtpu_fp8() -> tuple[Optional[tuple[Callable, Callable, int]], str]:
    """``((quantize_and_format, get_moe_quant_config, chunk_bytes), "")`` from vllm-torchtpu, else ``(None, why)``.

    TODO(tpu): these are vllm-torchtpu's private helpers (the ones its ``process_weights_after_loading`` calls).
    Switch to a public requantization entry point once vllm-torchtpu has one. Until then the plan probes them here
    (import and signature), so a renamed helper makes the rollout fall back to vLLM's loaders instead of failing
    half-way through an install.
    """
    try:
        fp8 = importlib.import_module(VLLM_TORCHTPU_FP8_MODULE)
    except Exception as e:  # not installed, or not importable in this process
        return None, f"cannot import vllm-torchtpu's FP8 MoE requantizer ({type(e).__name__}: {e})"
    quantize_and_format = getattr(fp8, "_quantize_and_format_single_moe_weight", None)
    get_config = getattr(fp8, "_get_moe_quant_config", None)
    if not callable(quantize_and_format) or not callable(get_config):
        return None, f"{VLLM_TORCHTPU_FP8_MODULE} lacks _quantize_and_format_single_moe_weight / _get_moe_quant_config"
    try:
        inspect.signature(quantize_and_format).bind(
            torch.empty(0), name="w13", quant_dtype=torch.float8_e4m3fn, block_size=None, activation="silu"
        )
        inspect.signature(get_config).bind("")
    except (TypeError, ValueError) as e:
        return None, f"vllm-torchtpu's FP8 MoE requantizer has an unexpected signature ({e})"
    raw_chunk_bytes: Any = None
    try:
        raw_chunk_bytes = getattr(getattr(fp8, "envs", None), "TPU_MOE_REQUANT_CHUNK_BYTES", None)
    except Exception as e:
        return None, f"vllm-torchtpu's TPU_MOE_REQUANT_CHUNK_BYTES is invalid ({e})"
    if raw_chunk_bytes is None:
        raw_chunk_bytes = getattr(fp8, "_REQUANT_CHUNK_BYTES", None)
    if raw_chunk_bytes is None:
        raw_chunk_bytes = _DEFAULT_REQUANT_CHUNK_BYTES
    if isinstance(raw_chunk_bytes, bool):
        return None, f"vllm-torchtpu's MoE requant chunk size {raw_chunk_bytes!r} is not a positive int"
    try:
        chunk_bytes = int(raw_chunk_bytes)
    except (TypeError, ValueError) as e:
        return None, f"vllm-torchtpu's MoE requant chunk size {raw_chunk_bytes!r} is invalid ({e})"
    if chunk_bytes <= 0:
        return None, f"vllm-torchtpu's MoE requant chunk size must be positive, got {chunk_bytes}"
    return (quantize_and_format, get_config, chunk_bytes), ""


def requant_shapes(
    requant: MoeRequant, local_experts: int, local_inter: int, hidden: int
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """``{leaf: (shape, dtype)}`` of one MoE layer's live quantized weights and scales on this rank."""
    aligned = _aligned(local_inter)
    bs = requant.block_size
    s13, s2 = requant.scale_leaves
    return {
        "w13_weight": ((local_experts, hidden, 2 * aligned), requant.quant_dtype),
        s13: ((local_experts, hidden // bs if bs else 1, 1, 2 * aligned), torch.float32),
        "w2_weight": ((local_experts, aligned, hidden), requant.quant_dtype),
        s2: ((local_experts, aligned // bs if bs else 1, 1, hidden), torch.float32),
    }


def _plan_vllm_torchtpu_fp8(
    moe_modules: list[tuple[str, Any]], local_experts: int, local_inter: int, hidden: int
) -> tuple[Optional[MoeRequant], str]:
    """``MOE_LAYOUT_TPU_FP8``: probes vllm-torchtpu's requantizer and checks every live weight and scale."""
    loaded, why = _load_vllm_torchtpu_fp8()
    if loaded is None:
        return None, why
    quantize_and_format, get_config, chunk_bytes = loaded
    try:
        _, quant_dtype, block_size = get_config("[tpu-sync direct install]: requantizing received MoE weights")
    except Exception as e:  # e.g. an unsupported MOE_REQUANTIZE_WEIGHT_DTYPE
        return None, f"vllm-torchtpu's MoE quantization config: {e}"
    if not isinstance(quant_dtype, torch.dtype):
        return None, f"vllm-torchtpu's MoE quantization dtype {quant_dtype!r} is not a torch.dtype"
    if block_size is not None and (isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0):
        return None, f"vllm-torchtpu's MOE_REQUANTIZE_BLOCK_SIZE={block_size!r} is not a positive int"
    activations = {_module_activation(m) for _, m in moe_modules}
    if len(activations) != 1:
        return None, f"vLLM's MoE layers use different activations {sorted(activations)}"
    requant = MoeRequant(quant_dtype, block_size, activations.pop(), quantize_and_format, chunk_bytes)
    aligned = _aligned(local_inter)
    if requant.block_size and (hidden % requant.block_size or aligned % requant.block_size):
        return None, (
            f"MOE_REQUANTIZE_BLOCK_SIZE={requant.block_size} does not divide the contracting dimensions "
            f"(hidden {hidden}, padded intermediate {aligned})"
        )
    for name, m in moe_modules:
        m_sd = m.state_dict() if isinstance(m, torch.nn.Module) else None
        for leaf, (shape, dtype) in requant_shapes(requant, local_experts, local_inter, hidden).items():
            t = m_sd.get(leaf) if m_sd is not None else getattr(m, leaf, None)
            if not isinstance(t, torch.Tensor):
                return None, f"vLLM's {name} has no {leaf}"
            t = _local(t)
            if tuple(t.shape) != shape or t.dtype != dtype:
                return None, (
                    f"vLLM's {name}.{leaf} is {tuple(t.shape)} {t.dtype}, requantizing gives {shape} {dtype} "
                    f"({requant.describe()})"
                )
    return requant, ""


# Quantized MoE layouts: how ``plan_moe_layers`` resolves and validates each one's ``MoeRequant``. Another quantized
# MoE method (dtype, MXFP4, ...) is one ``MOE_LAYOUTS`` entry plus a planner here; ``write_experts`` is shared.
_QUANTIZED_PLANNERS: dict[str, Callable[..., tuple[Optional[MoeRequant], str]]] = {
    MOE_LAYOUT_TPU_FP8: _plan_vllm_torchtpu_fp8,
}
MOE_QUANTIZED_LAYOUTS = frozenset(_QUANTIZED_PLANNERS)


class MoeLayerPlan(NamedTuple):
    """What ``plan_moe_layers`` found for the vLLM MoE layers."""

    layout: str  # one of ``MOE_LAYOUTS``' values
    expert_parallel: bool  # whole experts per rank (dim 0), else every expert's intermediate slice
    requant: Optional[MoeRequant]  # the quantized format, for ``MOE_QUANTIZED_LAYOUTS``


def plan_moe_layers(
    moe_modules: list[tuple[str, Any]],
    num_experts: int,
    moe_intermediate_size: int,
    hidden_size: int,
    tp_size: int,
    tp_rank: int,
    *,
    allow_quantized: bool = True,
    use_ep_at_tp1: bool = False,
    validated_fmd_moe_ids: AbstractSet[int] = frozenset(),
) -> tuple[Optional[MoeLayerPlan], str]:
    """``(MoeLayerPlan, "")`` if the vLLM MoE layers ``moe_modules`` (``(name, module)``) can be written directly,
    else ``(None, reason)``.

    Every layer must use one known MoE method (``MOE_LAYOUTS``) and one parallel mode (``moe_parallel_mode``). For a
    quantized layout the rollout's quantizer is probed and every live weight and scale is checked against what it will
    produce, so ``write_experts`` does not fail half-way through the live model. ``allow_quantized=False``
    (``engine_kwargs.tpu-sync.direct_install_quantized_moe=False``) refuses quantized layouts: vLLM's loaders then
    install them. ``use_ep_at_tp1``: at TP=1, where both modes hold every expert, report vLLM's ``use_ep``.
    """
    layouts: set[str] = set()
    modes: set[bool] = set()
    for name, m in moe_modules:
        qm = m.quant_method
        method = type(qm).__name__
        layout = MOE_LAYOUTS.get(method)
        if layout is None:
            return None, f"unsupported vLLM MoE method {method} (quantized?)"
        if layout in MOE_QUANTIZED_LAYOUTS and not allow_quantized:
            return None, (
                f"vLLM MoE method {method}: the direct install of quantized experts is off "
                "(engine_kwargs.tpu-sync.direct_install_quantized_moe=False)"
            )
        if getattr(qm, "_moe_tp_decode_op", None) is not None or (
            getattr(qm, FUSED_MOE_DECODE_OP_ATTR, None) is not None and id(m) not in validated_fmd_moe_ids
        ):
            return None, f"vLLM's {name} armed a fused shared+routed decode kernel (stages shared-expert buffers)"
        ep_mode, why = moe_parallel_mode(m, num_experts, moe_intermediate_size, tp_size, tp_rank)
        if ep_mode is None:
            return None, f"vLLM's {name}: {why}"
        layouts.add(layout)
        modes.add(bool(moe_attr(m, "use_ep", False)) if use_ep_at_tp1 and tp_size == 1 else ep_mode)
    if len(layouts) != 1:
        return None, f"vLLM MoE layouts {sorted(layouts) or 'not found'}"
    if len(modes) != 1:
        return None, "vLLM's MoE layers mix expert parallelism and TP-sliced experts"
    layout, expert_parallel = layouts.pop(), modes.pop()
    requant = None
    planner = _QUANTIZED_PLANNERS.get(layout)
    if planner is not None:
        local_experts = num_experts // tp_size if expert_parallel else num_experts
        local_inter = moe_intermediate_size if expert_parallel else moe_intermediate_size // tp_size
        requant, why = planner(moe_modules, local_experts, local_inter, hidden_size)
        if requant is None:
            return None, why
    return MoeLayerPlan(layout, expert_parallel, requant), ""


def _requantize(parts: tuple[torch.Tensor, ...], name: str, requant: MoeRequant) -> tuple[torch.Tensor, torch.Tensor]:
    """``requant.quantize_and_format`` of ``torch.cat(parts, dim=1)`` in float32, a few experts at a time.

    As vllm-torchtpu's own ``_requantize_expert_chunks``: each chunk's float32 copy is at most ``requant.chunk_bytes``
    and is materialized before the next one starts (pending lazy TPU tensors would otherwise pile up), and a single
    concatenation joins the quantized chunks (on TPU an in-place slice write rewrites the whole tensor, once per
    chunk). Experts are quantized independently, so the result is bit-identical to quantizing the whole stack.
    """
    num_experts = parts[0].shape[0]
    per_expert = max(1, sum(p[0].numel() for p in parts) * 4)
    per_chunk = max(1, requant.chunk_bytes // per_expert)
    weights, scales = [], []
    for start in range(0, num_experts, per_chunk):
        end = min(start + per_chunk, num_experts)
        chunk = parts[0][start:end] if len(parts) == 1 else torch.cat([p[start:end] for p in parts], dim=1)
        fp32 = chunk.to(torch.float32)
        del chunk
        w, s = requant.quantize_and_format(
            fp32,
            name=name,
            quant_dtype=requant.quant_dtype,
            block_size=requant.block_size,
            activation=requant.activation,
        )
        del fp32
        if per_chunk < num_experts:
            tpu_synchronize([w, s])
        weights.append(w)
        scales.append(s)
    if len(weights) == 1:
        return weights[0], scales[0]
    return torch.cat(weights, dim=0), torch.cat(scales, dim=0)


def write_requantized(
    targets: dict[str, torch.Tensor],
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    requant: MoeRequant,
    check: Optional[ParityCheckFn] = None,
    names: Optional[dict[str, str]] = None,
) -> None:
    """Requantizes rank-local ``gate`` / ``up`` [E, I_r, H] and ``down`` [E, H, I_r] with the rollout's quantizer and
    copies the results into vLLM's live ``w13_weight`` / ``w2_weight`` and scales (``targets``, by leaf).

    ``check`` (the step-0 exact parity check) compares the requantized weights and scales bit for bit with the live
    ones before overwriting them: vLLM quantized the same bf16 checkpoint with the same function on load
    (``QUANTIZE_ON_LOAD_PREFIXES``), so they must match exactly. ``names`` (by leaf) names the targets in its report.
    Each weight and its scale are materialized right after they are written, so no requantization temporaries pile up
    across layers.
    """
    names = names or {}
    s13, s2 = requant.scale_leaves
    for weight_leaf, scale_leaf, parts, name in (
        ("w13_weight", s13, (gate, up), "w13"),
        ("w2_weight", s2, (down,), "w2"),
    ):
        written = []
        for leaf, src in zip((weight_leaf, scale_leaf), _requantize(parts, name, requant), strict=True):
            target = _local(targets[leaf])
            what = names.get(leaf, leaf)
            if tuple(target.shape) != tuple(src.shape) or target.dtype != src.dtype:
                raise RuntimeError(
                    f"{_ERROR_PREFIX}: {what} is {tuple(target.shape)} {target.dtype}, the requantizer gives "
                    f"{tuple(src.shape)} {src.dtype}"
                )
            if check is not None:
                check(f"{what}[requantized]", target, src)
            target.copy_(src)
            written.append(target)
        tpu_synchronize(written)


def write_experts(
    model_sd: dict[str, torch.Tensor],
    find_model_key: Callable[[str], Optional[str]],
    prefix: str,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    layout: str,
    expert_keys: dict[tuple[str, str], str],
    check_padding: bool,
    requant: Optional[MoeRequant] = None,
    check: Optional[ParityCheckFn] = None,
) -> None:
    """Writes one MoE block's rank-local ``gate`` / ``up`` [E, I_r, H] and ``down`` [E, H, I_r] into vLLM's expert
    weights of the block ``prefix`` in the planned ``layout`` (``plan_moe_layers``): copied (``write_w13`` /
    ``write_w2``), or requantized with ``requant`` for ``MOE_QUANTIZED_LAYOUTS`` (``write_requantized``).

    ``expert_keys`` caches vLLM's resolved keys (``expert_param``); ``check`` is the exact parity check.
    """
    w13_key, w2_key = (expert_param(model_sd, find_model_key, prefix, leaf, expert_keys) for leaf in _WEIGHT_LEAVES)
    if layout in MOE_QUANTIZED_LAYOUTS:
        if requant is None:
            raise RuntimeError(f"{_ERROR_PREFIX}: quantized MoE layout {layout} planned without its format")
        keys = {"w13_weight": w13_key, "w2_weight": w2_key}
        for leaf in requant.scale_leaves:
            keys[leaf] = expert_param(model_sd, find_model_key, prefix, leaf, expert_keys)
        targets = {leaf: model_sd[key] for leaf, key in keys.items()}
        write_requantized(targets, gate, up, down, requant, check=check, names=keys)
        return
    write_w13(model_sd[w13_key], gate, up, layout, check_padding, check=check, name=w13_key)
    write_w2(model_sd[w2_key], down, layout, check_padding, check=check, name=w2_key)


# ---------------------------------------------------------------------------------------------------------------
# Zero-copy expert-parallel wire layout (bf16 or trainer-quantized, shared across Qwen3.5 and Qwen3 MoE).
# ---------------------------------------------------------------------------------------------------------------


# TODO(tpu): Remove ``rollout_expert_parallel`` / ``EP_EXPERT_TENSORS`` / ``ep_zero_copy_targets`` once tpu-sync stages
# received weights in host DRAM, linearizes/transposes on host, and H2Ds directly into vLLM weights. Standard expert
# stacks already install directly under vLLM expert parallelism (``plan.expert_parallel`` shards them on dim 0); this
# transposed wire layout exists only to avoid the HBM staging copy on large MoEs such as Qwen3.5-397B-A17B.
class EPExpertTensor(NamedTuple):
    """An expert stack sent in vLLM's expert-parallel runtime layout (``engine_kwargs.tpu.rollout_expert_parallel``)."""

    hf: str  # suffix of Qwen3.5's fused HF tensor
    ep: str  # suffix of the tpu-sync weight tensor (received zero-copy into ``leaf``)
    scale: str  # suffix of the tpu-sync FP32 scale tensor [E, K_blocks, N] when trainer-quantized
    leaf: str  # vLLM's expert weight parameter
    scale_leaf: str  # vLLM's expert scale parameter [E_r, K_blocks, 1, N]
    kind: str  # "w13" or "w2"


EP_W13 = EPExpertTensor(
    ".mlp.experts.gate_up_proj",
    ".mlp.experts.w13_ep",
    ".mlp.experts.w13_scale_ep",
    "w13_weight",
    "w13_weight_scale_inv",
    "w13",
)
EP_W2 = EPExpertTensor(
    ".mlp.experts.down_proj",
    ".mlp.experts.w2_ep",
    ".mlp.experts.w2_scale_ep",
    "w2_weight",
    "w2_weight_scale_inv",
    "w2",
)
EP_EXPERT_TENSORS: tuple[EPExpertTensor, ...] = (EP_W13, EP_W2)
EP_EXPERT_BLOCK_SUFFIXES: tuple[str, ...] = tuple(t.ep for t in EP_EXPERT_TENSORS)
EP_FP8_SCALE_SUFFIXES: tuple[str, ...] = tuple(t.scale for t in EP_EXPERT_TENSORS)

_SUPPORTED_QUANT_DTYPES: frozenset[torch.dtype] = frozenset(
    dt
    for dt in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
        getattr(torch, "float8_e4m3fnuz", None),
        getattr(torch, "float8_e5m2fnuz", None),
        torch.int8,
    )
    if isinstance(dt, torch.dtype)
)


def resolve_wire_dtype(raw: Any) -> Optional[torch.dtype]:
    """Resolves a ``torch.dtype`` or ``"torch.float8_e4m3fn"`` / ``"float32"`` wire string, else ``None``."""
    if isinstance(raw, torch.dtype):
        return raw
    if not isinstance(raw, str):
        return None
    dt = getattr(torch, raw.removeprefix("torch."), None)
    return dt if isinstance(dt, torch.dtype) else None


def _is_tpu_tensor(t: torch.Tensor) -> bool:
    return t.device.type == "tpu"


def natural_block_order(blocks: set[str] | list[str]) -> list[str]:
    return sorted(blocks, key=lambda b: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", b)])


@dataclasses.dataclass(frozen=True)
class ExpertWireQuant:
    """Trainer-side MoE wire quantization format, discovered from the rollout's ``describe_vllm_params``."""

    quant_dtype: torch.dtype = FP8_MOE_DTYPE
    block_size: Optional[int] = None  # None: one scale per output channel
    activation: str = "silu"

    def __post_init__(self) -> None:
        if not isinstance(self.quant_dtype, torch.dtype) or self.quant_dtype not in _SUPPORTED_QUANT_DTYPES:
            raise ValueError(f"unsupported quantized expert dtype {self.quant_dtype!r}")
        if self.block_size is not None and (
            isinstance(self.block_size, bool) or not isinstance(self.block_size, int) or self.block_size <= 0
        ):
            raise ValueError(f"quantized expert block_size {self.block_size!r} is not a positive int")
        if "swigluoai" in str(self.activation).lower():
            raise ValueError(f"quantized expert activation {self.activation!r} is not supported")

    def to_dict(self) -> dict[str, Any]:
        return {
            "quant_dtype": str(self.quant_dtype),
            "block_size": self.block_size,
            "activation": self.activation,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ExpertWireQuant:
        raw_dtype = d.get("quant_dtype")
        dtype = resolve_wire_dtype(str(raw_dtype)) if raw_dtype is not None else None
        if dtype is None or dtype not in _SUPPORTED_QUANT_DTYPES:
            raise ValueError(f"unknown or unsupported quantized expert dtype {raw_dtype!r}")
        raw_bs = d.get("block_size")
        if raw_bs is not None and (isinstance(raw_bs, bool) or not isinstance(raw_bs, int) or raw_bs <= 0):
            raise ValueError(f"quantized expert block_size {raw_bs!r} is not a positive int")
        raw_act = d.get("activation")
        activation = str("silu" if raw_act is None or raw_act == "" else raw_act).lower()
        if "swigluoai" in activation:
            raise ValueError(f"quantized expert activation {activation!r} is not supported")
        return cls(dtype, raw_bs, activation)

    @classmethod
    def from_description(cls, description: Optional[dict[str, Any]]) -> Optional[ExpertWireQuant]:
        """The format a rollout's ``describe_vllm_params`` reported, or ``None`` if its experts are not quantized."""
        moe_quant = (description or {}).get("moe_quant")
        return cls.from_dict(moe_quant) if isinstance(moe_quant, dict) and "quant_dtype" in moe_quant else None


def _probe_moe_quant(
    vllm_model: Any, tp_size: int = 1, tp_rank: Optional[int] = None
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """``(ExpertWireQuant.to_dict(), None)`` when ``vllm_model`` can receive trainer-quantized zero-copy EP experts,
    ``(None, None)`` when ``vllm_model`` has no quantized MoE layers, or ``(None, reason)`` when quantized MoE layers
    exist on the rollout but are ineligible for EP zero-copy direct install."""
    modules = list(vllm_model.named_modules()) if hasattr(vllm_model, "named_modules") else []
    moe_modules = [(n, m) for n, m in modules if hasattr(m, "w13_weight") and hasattr(m, "quant_method")]
    if not moe_modules:
        return None, None
    methods = [type(m.quant_method).__name__ for _, m in moe_modules]
    layouts = {MOE_LAYOUTS.get(method) for method in methods}
    has_quant_moe = any(
        MOE_LAYOUTS.get(type(m.quant_method).__name__) in MOE_QUANTIZED_LAYOUTS
        or (
            isinstance(getattr(m, "w13_weight", None), torch.Tensor)
            and _local(m.w13_weight).dtype not in UNQUANTIZED_PARAM_DTYPES
        )
        for _, m in moe_modules
    )
    if not has_quant_moe:
        return None, None
    if None in layouts or len(layouts) != 1 or not (layouts <= MOE_QUANTIZED_LAYOUTS):
        return None, f"vLLM MoE layers use unsupported or mixed methods {sorted(set(methods))}"
    shared_plans, shared_why = discover_fp8_shared_experts(vllm_model, moe_modules)
    if shared_plans is None:
        return None, shared_why
    dense_why = non_moe_quantized_reason(
        vllm_model,
        moe_modules,
        allowed_quantized_modules=allowed_fp8_shared_expert_modules(shared_plans),
    )
    if dense_why:
        return None, dense_why
    validated_fmd_ids = {id(p.moe_module) for p in shared_plans if p.fused_moe_decode_armed}
    activations: set[str] = set()
    for mod_name, m in moe_modules:
        qm = m.quant_method
        if getattr(qm, "_moe_tp_decode_op", None) is not None or (
            getattr(qm, FUSED_MOE_DECODE_OP_ATTR, None) is not None and id(m) not in validated_fmd_ids
        ):
            return None, f"vLLM's {mod_name} armed a fused shared+routed decode kernel"
        # At TP=1 the layer holds every expert whole with or without use_ep.
        if tp_size > 1 and not bool(moe_attr(m, "use_ep", False)):
            return None, f"vLLM's {mod_name} does not use expert parallelism (use_ep=False)"
        ep_size_raw = moe_attr(m, "ep_size", None)
        if tp_size > 1:
            ep_size = int(ep_size_raw or 0)
            if ep_size != tp_size:
                return None, f"vLLM's {mod_name} has ep_size={ep_size}, expected TP={tp_size}"
            if tp_rank is not None:
                ep_rank = int(moe_attr(m, "ep_rank", -1))
                if ep_rank != tp_rank:
                    return None, f"vLLM's {mod_name} has ep_rank={ep_rank}, expected TP rank {tp_rank}"
        elif ep_size_raw is not None and int(ep_size_raw) not in (0, 1):
            return None, f"vLLM's {mod_name} has ep_size={int(ep_size_raw)}, expected 1"
        placement = str(moe_attr(m, "expert_placement_strategy", "linear"))
        if placement != "linear":
            return None, f"vLLM's {mod_name} uses expert placement {placement!r}, needs 'linear'"
        global_e = int(moe_attr(m, "global_num_experts", 0) or 0)
        local_e = int(moe_attr(m, "local_num_experts", 0) or 0)
        if global_e and global_e % tp_size:
            return None, f"vLLM's {mod_name} has {global_e} experts, not divisible by TP={tp_size}"
        if global_e and local_e and local_e * tp_size != global_e:
            return None, f"vLLM's {mod_name} has {local_e} local experts * TP={tp_size} != {global_e}"
        if getattr(m, "w13_bias", None) is not None or getattr(m, "w2_bias", None) is not None:
            return None, f"vLLM's {mod_name} has expert bias (not supported)"
        act = _module_activation(m)
        if "swigluoai" in act.lower():
            return None, f"vLLM's {mod_name} uses unsupported activation {act!r}"
        activations.add(act)
    if len(activations) != 1:
        return None, f"vLLM's MoE layers use different activations {sorted(activations)}"
    activation = activations.pop()

    loaded, _ = _load_vllm_torchtpu_fp8()
    if loaded is not None:
        try:
            _, quant_dtype, raw_bs = loaded[1]("[tpu-sync]: describing the rollout's quantized MoE")
        except Exception as e:
            return None, f"vllm-torchtpu's MoE quantization config failed: {e}"
        if not isinstance(quant_dtype, torch.dtype) or quant_dtype not in _SUPPORTED_QUANT_DTYPES:
            return None, f"unsupported MoE quantization dtype {quant_dtype!r}"
        if raw_bs is not None and (isinstance(raw_bs, bool) or not isinstance(raw_bs, int) or raw_bs <= 0):
            return None, f"vllm-torchtpu's MOE_REQUANTIZE_BLOCK_SIZE={raw_bs!r} is not a positive int"
        block_size: Optional[int] = raw_bs
    else:
        # Fallback when vllm-torchtpu is not importable (e.g. CPU tests): infer and verify from live weights & scales.
        first_name, first_m = moe_modules[0]
        first_sd = first_m.state_dict() if isinstance(first_m, torch.nn.Module) else None
        w13_0 = first_sd.get("w13_weight") if first_sd is not None else getattr(first_m, "w13_weight", None)
        w2_0 = first_sd.get("w2_weight") if first_sd is not None else getattr(first_m, "w2_weight", None)
        s13_0 = (
            first_sd.get("w13_weight_scale_inv")
            if first_sd is not None
            else getattr(first_m, "w13_weight_scale_inv", None)
        )
        s2_0 = (
            first_sd.get("w2_weight_scale_inv")
            if first_sd is not None
            else getattr(first_m, "w2_weight_scale_inv", None)
        )
        if not all(isinstance(t, torch.Tensor) for t in (w13_0, w2_0, s13_0, s2_0)):
            return None, f"vLLM's {first_name} lacks quantized expert weights or scales in state_dict()"
        w13_l, w2_l = _local(w13_0), _local(w2_0)  # type: ignore[arg-type]
        s13_l, s2_l = _local(s13_0), _local(s2_0)  # type: ignore[arg-type]
        if w13_l.dtype not in _SUPPORTED_QUANT_DTYPES:
            return None, f"vLLM's {first_name}.w13_weight has unsupported dtype {w13_l.dtype}"
        if w13_l.ndim != 3 or w2_l.ndim != 3 or s13_l.ndim != 4 or s2_l.ndim != 4:
            return None, (
                f"vLLM's {first_name} has unexpected expert/scale ranks "
                f"(w13={w13_l.ndim}D, w2={w2_l.ndim}D, s13={s13_l.ndim}D, s2={s2_l.ndim}D)"
            )
        n_blocks_13 = int(s13_l.shape[1])
        n_blocks_2 = int(s2_l.shape[1])
        if n_blocks_13 < 1 or n_blocks_2 < 1:
            return None, f"vLLM's {first_name} has empty scale block dimension ({n_blocks_13}, {n_blocks_2})"
        if n_blocks_13 > 1:
            if int(w13_l.shape[1]) % n_blocks_13 != 0:
                return None, f"vLLM's {first_name} hidden {int(w13_l.shape[1])} not divisible by {n_blocks_13} blocks"
            block_size = int(w13_l.shape[1]) // n_blocks_13
        elif n_blocks_2 > 1:
            if int(w2_l.shape[1]) % n_blocks_2 != 0:
                return None, f"vLLM's {first_name} inter {int(w2_l.shape[1])} not divisible by {n_blocks_2} blocks"
            block_size = int(w2_l.shape[1]) // n_blocks_2
        else:
            block_size = None
        if block_size is not None and block_size <= 0:
            return None, f"vLLM's {first_name} inferred non-positive block_size={block_size}"
        quant_dtype = w13_l.dtype

    # Validate every MoE layer's live weights and scales against (quant_dtype, block_size) before advertising support.
    for mod_name, m in moe_modules:
        m_sd = m.state_dict() if isinstance(m, torch.nn.Module) else None
        tensors: dict[str, torch.Tensor] = {}
        for leaf in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
            t = m_sd.get(leaf) if m_sd is not None else getattr(m, leaf, None)
            if not isinstance(t, torch.Tensor):
                return None, f"vLLM's {mod_name} has no {leaf} in state_dict()"
            lt = _local(t)
            if not lt.is_contiguous():
                return None, f"vLLM's {mod_name}.{leaf} is not contiguous"
            tensors[leaf] = lt
        w13, w2 = tensors["w13_weight"], tensors["w2_weight"]
        s13, s2 = tensors["w13_weight_scale_inv"], tensors["w2_weight_scale_inv"]
        if w13.ndim != 3 or w2.ndim != 3 or s13.ndim != 4 or s2.ndim != 4:
            return None, f"vLLM's {mod_name} has invalid expert/scale tensor ranks"
        if w13.dtype != quant_dtype or w2.dtype != quant_dtype:
            return None, f"vLLM's {mod_name} expert dtype ({w13.dtype}, {w2.dtype}) != {quant_dtype}"
        if s13.dtype != torch.float32 or s2.dtype != torch.float32:
            return None, f"vLLM's {mod_name} scale dtype ({s13.dtype}, {s2.dtype}) != torch.float32"
        e_local, hidden, two_aligned = (int(d) for d in w13.shape)
        if e_local < 1 or hidden < 1 or two_aligned < 2 * _MOE_PAD_MULTIPLE or two_aligned % (2 * _MOE_PAD_MULTIPLE):
            return None, f"vLLM's {mod_name}.w13_weight has unaligned GMM shape {tuple(w13.shape)}"
        aligned = two_aligned // 2
        if tuple(w2.shape) != (e_local, aligned, hidden):
            return None, f"vLLM's {mod_name}.w2_weight is {tuple(w2.shape)}, expected {(e_local, aligned, hidden)}"
        if block_size is not None and (hidden % block_size or aligned % block_size):
            return None, (
                f"vLLM's {mod_name} dimensions (hidden={hidden}, aligned={aligned}) are not divisible by "
                f"block_size={block_size}"
            )
        exp_s13 = (e_local, hidden // block_size if block_size else 1, 1, 2 * aligned)
        exp_s2 = (e_local, aligned // block_size if block_size else 1, 1, hidden)
        if tuple(s13.shape) != exp_s13 or tuple(s2.shape) != exp_s2:
            return None, (
                f"vLLM's {mod_name} scales are {tuple(s13.shape)} / {tuple(s2.shape)}, expected {exp_s13} / {exp_s2}"
            )
    try:
        wire_quant = ExpertWireQuant(quant_dtype, block_size, activation)
    except ValueError as e:
        return None, str(e)
    return wire_quant.to_dict(), None


def describe_moe_quant(vllm_model: Any, tp_size: int = 1, tp_rank: Optional[int] = None) -> Optional[dict[str, Any]]:
    """Rollout side: ``ExpertWireQuant.to_dict()`` when all MoE layers on ``vllm_model`` are eligible for zero-copy
    trainer-quantized EP install, else ``None``."""
    moe_quant, _ = _probe_moe_quant(vllm_model, tp_size=tp_size, tp_rank=tp_rank)
    return moe_quant


def moe_quant_ineligible_reason(vllm_model: Any, tp_size: int = 1, tp_rank: Optional[int] = None) -> Optional[str]:
    """Why ``vllm_model``'s quantized MoE layers cannot receive trainer-quantized zero-copy EP weights, or ``None``."""
    _, reason = _probe_moe_quant(vllm_model, tp_size=tp_size, tp_rank=tp_rank)
    return reason


def quantize_expert_stack(weight: torch.Tensor, quant: ExpertWireQuant) -> tuple[torch.Tensor, torch.Tensor]:
    """``(q, scale)`` of ``weight`` [..., N, K] quantized over its last (contracting) dimension in format ``quant``.

    Matches vllm-torchtpu's ``quantize_tensor(w, quant_dtype, axis=-1, block_size)`` bit for bit (explicit float32
    reciprocal multiply for tie-point stability, exact zeros for all-zero blocks, half-to-even rounding for integer
    dtypes), without importing vLLM on the trainer. ``q`` is [..., N, K] in ``quant.quant_dtype``; ``scale`` is
    float32 [..., K / block_size (1 per channel), N].
    """
    dtype = quant.quant_dtype
    is_float = torch.empty((), dtype=dtype).is_floating_point()
    info: Any = torch.finfo(dtype) if is_float else torch.iinfo(dtype)
    w = weight.to(torch.float32)
    k = w.shape[-1]
    block = quant.block_size or k
    if k % block:
        raise ValueError(f"tpu-sync: contracting dimension {k} is not divisible by block_size={block}")
    blocked = w.reshape(*w.shape[:-1], k // block, block)
    dtype_max_recip = torch.tensor(1.0 / float(info.max), dtype=torch.float32, device=w.device)
    scale = blocked.abs().amax(dim=-1, keepdim=True) * dtype_max_recip
    scale_inv = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
    q = torch.clamp(blocked * scale_inv, min=float(info.min), max=float(info.max))
    if not is_float:
        q = torch.round(q)
    q = q.reshape_as(w).to(dtype)
    return q, scale.squeeze(-1).transpose(-2, -1).contiguous()


def _pad_expert_for_gmm(w: torch.Tensor, kind: str, activation: str = "silu") -> torch.Tensor:
    """vllm-torchtpu's ``_quantize_and_format_single_moe_weight`` pre-quantization alignment to 128."""
    if "swigluoai" in activation.lower():
        raise ValueError(f"activation {activation!r} is not supported")
    if kind == "w13":
        half = w.shape[1] // 2
        aligned = _aligned(half)
        if aligned != half:
            pad = w.new_zeros(w.shape[0], aligned - half, w.shape[2])
            w = torch.cat([w[:, :half, :], pad, w[:, half:, :], pad], dim=1)
    elif kind == "w2":
        inter = w.shape[2]
        aligned = _aligned(inter)
        if aligned != inter:
            w = torch.cat([w, w.new_zeros(w.shape[0], w.shape[1], aligned - inter)], dim=2)
    else:
        raise ValueError(f"unknown expert tensor kind {kind!r}")
    return w


def ep_formatted_shapes(
    kind: str, shape: Sequence[int], quant: Optional[ExpertWireQuant] = None
) -> tuple[tuple[int, int, int], Optional[tuple[int, int, int]]]:
    """Shapes of ``format_ep_expert_weight``'s ``(weight, scale)`` for an HF expert stack of ``shape``.

    ``shape`` is w13's [E, 2I, H] or w2's [E, H, I]; the weight is [E, K, N] (K: the contracting dim, padded to 128 for
    a quantized w2; N: the output channels, each w13 half padded to 128 when quantized) and the scale
    [E, K / block or 1, N] (``None`` without ``quant``).
    """
    e, n, k = (int(d) for d in shape)
    if kind not in ("w13", "w2"):
        raise ValueError(f"unknown expert tensor kind {kind!r}")
    if quant is None:
        return (e, k, n), None
    if kind == "w13":
        n_out, k_in = 2 * _aligned(n // 2), k
    else:
        n_out, k_in = n, _aligned(k)
    blocks = k_in // quant.block_size if quant.block_size else 1
    return (e, k_in, n_out), (e, blocks, n_out)


def _row_block(t: torch.Tensor, dim: int, parts: int, part: int) -> torch.Tensor:
    """Block ``part`` of ``parts`` equal blocks of ``t`` along ``dim`` (a view)."""
    size = int(t.shape[dim])
    if parts < 1 or not 0 <= part < parts or size % parts:
        raise ValueError(f"tpu-sync: dim {dim} of size {size} does not split into block {part} of {parts}")
    rows = size // parts
    return t.narrow(dim, part * rows, rows)


def format_ep_expert_weight(
    weight: torch.Tensor,
    kind: str,
    quant: Optional[ExpertWireQuant] = None,
    chunk_bytes: Optional[int] = None,
    *,
    row_parts: int = 1,
    row_part: int = 0,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Trainer side: formats ``weight`` (``kind="w13"`` [E, 2I, H] or ``"w2"`` [E, H, I]) for zero-copy EP export.

    Without ``quant``, returns ``(weight.transpose(1, 2).contiguous(), None)``. With ``quant``, pads to vllm-torchtpu's
    128-multiple GMM layout and quantizes a few experts at a time (capping float32 temporaries at ``chunk_bytes``,
    default ``ep_export_chunk_bytes()``), returning ``(q_gmm, scale)`` where ``q_gmm`` is [E, H, 2A] / [E, A, H] in
    ``quant.quant_dtype`` and ``scale`` is float32 [E, K / block_size (1 per channel), N].

    ``row_parts`` > 1 returns only block ``row_part`` of ``row_parts`` equal blocks of the formatted weight's dim 1 (the
    contracting dim: H for w13, the padded intermediate A for w2) and of the scale's dim 2 (the output channels). The
    experts are quantized whole first (each output channel's scale spans the full contracting dim), so the blocks are
    bit-identical to the same slices of the full result. Each block is a contiguous run of full-width rows of every
    expert, which tpu-sync copies without re-tiling when the block height is a multiple of the TPU tile height.
    """
    if chunk_bytes is None:
        chunk_bytes = ep_export_chunk_bytes()
    if quant is None:
        out_w = weight.transpose(-2, -1)
        if row_parts > 1:
            out_w = _row_block(out_w, 1, row_parts, row_part).clone(memory_format=torch.contiguous_format)
        else:
            out_w = out_w.contiguous()
        if _is_tpu_tensor(out_w):
            tpu_synchronize([out_w])
        return out_w, None
    num_experts = int(weight.shape[0])
    per_expert = max(1, int(weight[0].numel()) * 4)
    per_chunk = max(1, chunk_bytes // per_expert)
    weights, scales = [], []
    for start in range(0, num_experts, per_chunk):
        end = min(start + per_chunk, num_experts)
        padded = _pad_expert_for_gmm(weight[start:end].to(torch.float32), kind, quant.activation)
        q, scale = quantize_expert_stack(padded, quant)
        del padded
        q_gmm = q.transpose(1, 2)
        del q
        if row_parts > 1:
            # Copies, so neither block keeps its whole expert's buffer alive (or aliases it, for tpu-sync).
            q_gmm = _row_block(q_gmm, 1, row_parts, row_part).clone(memory_format=torch.contiguous_format)
            scale = _row_block(scale, 2, row_parts, row_part).clone(memory_format=torch.contiguous_format)
        else:
            q_gmm = q_gmm.contiguous()
        if _is_tpu_tensor(q_gmm):
            tpu_synchronize([q_gmm, scale])
        weights.append(q_gmm)
        scales.append(scale)
        del q_gmm, scale
    if len(weights) == 1:
        return weights[0], scales[0]
    cat_w = torch.cat(weights, dim=0)
    weights.clear()
    cat_s = torch.cat(scales, dim=0)
    scales.clear()
    if _is_tpu_tensor(cat_w):
        tpu_synchronize([cat_w, cat_s])
    return cat_w, cat_s


def ep_quant_loader_error(
    global_shapes: Mapping[str, list[int]],
    global_dtypes: Optional[Mapping[str, str]] = None,
) -> str:
    """Fast-fail message when trainer-quantized EP expert tensors or scales would hit vLLM's checkpoint loaders."""
    scale_names = sorted(n for n in global_shapes if n.endswith(EP_FP8_SCALE_SUFFIXES))
    if scale_names:
        return (
            f"cannot install trainer-quantized expert tensor {scale_names[0]} via vLLM's checkpoint loaders; "
            "direct install was refused"
        )
    if global_dtypes:
        for name in sorted(global_dtypes):
            if name not in global_shapes:
                continue
            dt = resolve_wire_dtype(global_dtypes[name])
            if dt is None or dt not in UNQUANTIZED_PARAM_DTYPES:
                return (
                    f"cannot install quantized wire tensor {name} ({global_dtypes[name]}) via vLLM's checkpoint "
                    "loaders; direct install was refused"
                )
    return ""


def plan_ep_moe_layers(
    moe_modules: list[tuple[str, Any]],
    global_shapes: dict[str, list[int]],
    expert_blocks: set[str] | list[str],
    num_experts: int,
    moe_intermediate_size: int,
    tp_size: int,
    tp_rank: int,
    *,
    allow_quantized: bool = True,
    global_dtypes: Optional[Mapping[str, str]] = None,
    validated_fmd_moe_ids: AbstractSet[int] = frozenset(),
) -> tuple[Optional[MoeLayerPlan], str]:
    """Rollout side: validates the zero-copy expert-parallel wire layout against ``moe_modules`` up front."""
    if not moe_modules:
        return None, "vLLM MoE layouts not found"
    ordered_blocks = natural_block_order(expert_blocks)
    if len(moe_modules) != len(ordered_blocks):
        return (
            None,
            f"vLLM has {len(moe_modules)} fused-MoE layers, the trainer sent {len(ordered_blocks)} MoE blocks",
        )
    wire_quant = any(n.endswith(EP_FP8_SCALE_SUFFIXES) for n in global_shapes)
    for block in ordered_blocks:
        req = EP_EXPERT_BLOCK_SUFFIXES + (EP_FP8_SCALE_SUFFIXES if wire_quant else ())
        missing = [sfx for sfx in req if block + sfx not in global_shapes]
        if missing:
            return None, f"{block} lacks {missing}"
    if wire_quant and not allow_quantized:
        return None, (
            "the direct install of quantized experts is off (engine_kwargs.tpu-sync.direct_install_quantized_moe=False)"
        )
    for block, (mod_name, m) in zip(ordered_blocks, moe_modules, strict=True):
        qm = m.quant_method
        method = type(qm).__name__
        layout = MOE_LAYOUTS.get(method)
        if getattr(qm, "_moe_tp_decode_op", None) is not None or (
            getattr(qm, FUSED_MOE_DECODE_OP_ATTR, None) is not None and id(m) not in validated_fmd_moe_ids
        ):
            return None, f"vLLM's {mod_name} armed a fused shared+routed decode kernel (stages shared-expert buffers)"
        # At TP=1 the layer holds every expert whole with or without use_ep.
        if tp_size > 1 and not bool(moe_attr(m, "use_ep", False)):
            return None, "the trainer sent the expert-parallel layout but vLLM does not use expert parallelism"
        if wire_quant and layout not in MOE_QUANTIZED_LAYOUTS:
            return None, (
                f"the trainer sent quantized experts (rollout_fp8_moe) but vLLM's MoE is {method}, not a supported "
                "quantized MoE method (set QUANTIZE_ON_LOAD_PREFIXES=experts on the rollout)"
            )
        if not wire_quant and method != "VllmUnquantizedFusedMoEMethod":
            hint = (
                " (set engine_kwargs.tpu.rollout_fp8_moe=True or enable describe_vllm_params auto-discovery)"
                if layout in MOE_QUANTIZED_LAYOUTS
                else ""
            )
            return None, f"expert-parallel direct install needs vllm-torchtpu's unquantized MoE, not {method}{hint}"
        ep_mode, why = moe_parallel_mode(m, num_experts, moe_intermediate_size, tp_size, tp_rank)
        if ep_mode is None:
            return None, f"vLLM's {mod_name}: {why}"
        m_sd = m.state_dict() if isinstance(m, torch.nn.Module) else None
        for ep in EP_EXPERT_TENSORS:
            w_name = f"{block}{ep.ep}"
            w_shape = global_shapes.get(w_name)
            if w_shape is None or len(w_shape) != 3:
                return None, f"missing or invalid 3-D {w_name} in global_shapes"
            if int(w_shape[0]) != num_experts:
                return None, f"{w_name} has {w_shape[0]} experts, the config gives {num_experts}"
            if w_shape[0] % tp_size:
                return None, f"{w_name} {list(w_shape)} dim 0 does not split over TP={tp_size}"
            expected_w = (w_shape[0] // tp_size, int(w_shape[1]), int(w_shape[2]))
            live_w_raw = m_sd.get(ep.leaf) if m_sd is not None else getattr(m, ep.leaf, None)
            if not isinstance(live_w_raw, torch.Tensor):
                return None, f"vLLM's {mod_name} has no {ep.leaf}"
            live_w = _local(live_w_raw)
            if not live_w.is_contiguous():
                return None, f"vLLM's {mod_name}.{ep.leaf} is not contiguous"
            if wire_quant:
                if live_w.dtype not in _SUPPORTED_QUANT_DTYPES:
                    return None, (
                        f"vLLM's {mod_name}.{ep.leaf} is {tuple(live_w.shape)} {live_w.dtype}, "
                        f"expected quantized {expected_w}"
                    )
                if global_dtypes is not None and w_name in global_dtypes:
                    w_wire_dtype = resolve_wire_dtype(global_dtypes[w_name])
                    if w_wire_dtype is None or w_wire_dtype not in _SUPPORTED_QUANT_DTYPES:
                        return None, f"{w_name} has unsupported wire dtype {global_dtypes[w_name]!r}"
                    if live_w.dtype != w_wire_dtype:
                        return None, (
                            f"vLLM's {mod_name}.{ep.leaf} has dtype {live_w.dtype}, "
                            f"trainer sent {w_wire_dtype} for {w_name}"
                        )
                if tuple(live_w.shape) != expected_w:
                    return None, (
                        f"vLLM's {mod_name}.{ep.leaf} is {tuple(live_w.shape)} {live_w.dtype}, "
                        f"expected quantized {expected_w}"
                    )
                s_name = f"{block}{ep.scale}"
                s_shape = global_shapes.get(s_name)
                if s_shape is None or len(s_shape) != 3:
                    return None, f"missing or invalid 3-D {s_name} in global_shapes"
                if int(s_shape[0]) != num_experts or s_shape[0] % tp_size:
                    return None, f"{s_name} {list(s_shape)} dim 0 does not match {num_experts} experts / TP={tp_size}"
                if global_dtypes is not None and s_name in global_dtypes:
                    s_wire_dtype = resolve_wire_dtype(global_dtypes[s_name])
                    if s_wire_dtype != torch.float32:
                        return None, f"{s_name} has wire dtype {global_dtypes[s_name]!r}, expected torch.float32"
                expected_s = (s_shape[0] // tp_size, int(s_shape[1]), 1, int(s_shape[2]))
                live_s_raw = m_sd.get(ep.scale_leaf) if m_sd is not None else getattr(m, ep.scale_leaf, None)
                if not isinstance(live_s_raw, torch.Tensor):
                    return None, f"vLLM's {mod_name} has no {ep.scale_leaf}"
                live_s = _local(live_s_raw)
                if tuple(live_s.shape) != expected_s or live_s.dtype != torch.float32 or not live_s.is_contiguous():
                    return None, (
                        f"vLLM's {mod_name}.{ep.scale_leaf} is {tuple(live_s.shape)} {live_s.dtype}, "
                        f"wire scale gives {expected_s} torch.float32"
                    )
            else:
                if global_dtypes is not None and w_name in global_dtypes:
                    w_wire_dtype = resolve_wire_dtype(global_dtypes[w_name])
                    if w_wire_dtype != torch.bfloat16:
                        return None, f"{w_name} has wire dtype {global_dtypes[w_name]!r} without expert scales"
                if tuple(live_w.shape) != expected_w or live_w.dtype != torch.bfloat16:
                    return None, (
                        f"vLLM's {mod_name}.{ep.leaf} is {tuple(live_w.shape)} {live_w.dtype}, "
                        f"the expert-parallel wire tensor {w_name} gives {expected_w} torch.bfloat16"
                    )
    return MoeLayerPlan(MOE_LAYOUT_TPU_EP_QUANT if wire_quant else MOE_LAYOUT_TPU_EP, True, None), ""


def ep_zero_copy_targets(
    moe_layout: Optional[str],
    tp_size: int,
    expert_keys: dict[tuple[str, str], str],
    model_sd: dict[str, torch.Tensor],
    find_model_key: Callable[[str], Optional[str]],
    global_shapes: dict[str, list[int]],
) -> dict[str, torch.Tensor]:
    """Rollout side: ``{wire_name: vLLM weight}`` for zero-copy expert-parallel layouts."""
    if moe_layout not in (MOE_LAYOUT_TPU_EP, MOE_LAYOUT_TPU_EP_QUANT):
        return {}
    quantized = moe_layout == MOE_LAYOUT_TPU_EP_QUANT
    targets: dict[str, torch.Tensor] = {}
    for name, shape in global_shapes.items():
        ep = next((t for t in EP_EXPERT_TENSORS if name.endswith(t.ep)), None)
        if ep is None:
            continue
        prefix = name[: -len(ep.ep)] + ".mlp.experts"
        weight = _local(model_sd[expert_param(model_sd, find_model_key, prefix, ep.leaf, expert_keys)])
        expected = (shape[0] // tp_size, *shape[1:])
        bad_dtype = (weight.dtype not in _SUPPORTED_QUANT_DTYPES) if quantized else (weight.dtype != torch.bfloat16)
        if tuple(weight.shape) != expected or bad_dtype or not weight.is_contiguous():
            want_dtype = "quantized" if quantized else "bfloat16"
            raise RuntimeError(
                f"{_ERROR_PREFIX}: vLLM's {prefix}.{ep.leaf} is {tuple(weight.shape)} {weight.dtype} "
                f"(contiguous={weight.is_contiguous()}); the expert-parallel layout needs {expected}, {want_dtype}, "
                "contiguous"
            )
        targets[name] = weight
    return targets


def ep_sharding_rule(name: str, global_shape: list[int], tp_size: int) -> Optional[tuple[list[str], list[int]]]:
    """Dim-0 TP sharding rule for ``EP_EXPERT_TENSORS`` weights and scales, else ``None``."""
    if not name.endswith(EP_EXPERT_BLOCK_SUFFIXES + EP_FP8_SCALE_SUFFIXES):
        return None
    if global_shape[0] % tp_size:
        raise RuntimeError(f"{_ERROR_PREFIX}: {name} {global_shape} dim 0 does not split over {tp_size}")
    spec = ["tp"] + [""] * (len(global_shape) - 1)
    local = [global_shape[0] // tp_size, *global_shape[1:]]
    return spec, local


def write_wire_scale(target: torch.Tensor, src: torch.Tensor, name: str, check: Optional[ParityCheckFn] = None) -> None:
    """Copies a received 3-D scale [E_r, K / block, N] into vLLM's live 4-D ``w*_weight_scale_inv``."""
    target = _local(target)
    expected = (src.shape[0], src.shape[1], 1, src.shape[2]) if src.ndim == 3 else None
    if (
        expected is None
        or tuple(target.shape) != expected
        or target.dtype != torch.float32
        or src.dtype != torch.float32
    ):
        raise RuntimeError(
            f"{_ERROR_PREFIX}: vLLM's {name} is {tuple(target.shape)} {target.dtype}, received "
            f"{tuple(src.shape)} {src.dtype} (expected vLLM's {expected} torch.float32)"
        )
    formatted = src.unsqueeze(2)
    if check is not None:
        check(name, target, formatted)
    target.copy_(formatted)


def write_ep_scales(
    staging: dict[str, torch.Tensor],
    model_sd: dict[str, torch.Tensor],
    find_model_key: Callable[[str], Optional[str]],
    expert_keys: dict[tuple[str, str], str],
    check: Optional[ParityCheckFn] = None,
) -> set[str]:
    """Installs every ``EP_EXPERT_TENSORS`` scale in ``staging`` and returns the staging names consumed."""
    consumed: set[str] = set()
    for name in list(staging):
        ep = next((t for t in EP_EXPERT_TENSORS if name.endswith(t.scale)), None)
        if ep is None:
            continue
        prefix = name[: -len(ep.scale)] + ".mlp.experts"
        key = expert_param(model_sd, find_model_key, prefix, ep.scale_leaf, expert_keys)
        write_wire_scale(model_sd[key], staging[name], key, check=check)
        consumed.add(name)
    return consumed


# ---------------------------------------------------------------------------------------------------------------
# FP8 shared_expert + vllm-torchtpu fused_moe_decode direct install.
# ---------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Fp8SharedExpertPlan:
    """Validated per-layer FP8 ``shared_expert`` (and optional ``fused_moe_decode`` buffers) layout."""

    moe_name: str
    moe_module: Any
    mlp_prefix: str  # ``<block>.mlp`` on vLLM, or ``""`` when ``experts`` is top-level
    gate_up_module_name: str
    gate_up_module: Any
    down_module_name: str
    down_module: Any
    gate_up_weight_key: str
    gate_up_scale_key: str
    down_weight_key: str
    down_scale_key: str
    hidden_size: int
    local_shared_inter: int
    fused_moe_decode_armed: bool
    has_fmd_buffers: bool
    gate_weight_key: Optional[str] = None


def _mlp_prefix_from_moe_module(mod_name: str) -> Optional[str]:
    """``<block>.mlp`` for ``<block>.mlp.experts[.routed_experts...]`` (or ``""`` for top-level ``experts``)."""
    if mod_name == "experts" or mod_name.startswith("experts."):
        return ""
    m = re.match(r"^(.*)\.experts(?:\..+)?$", mod_name)
    return m.group(1) if m is not None else None


def _join_prefix(prefix: str, leaf: str) -> str:
    return f"{prefix}.{leaf}" if prefix else leaf


_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def _is_linear_quantized(mod: Any) -> bool:
    if mod is None:
        return False
    lqm = getattr(mod, "quant_method", None)
    if lqm is not None and hasattr(mod, "weight") and type(lqm).__name__ not in UNQUANTIZED_LINEAR_METHODS:
        return True
    if any(isinstance(getattr(mod, attr, None), torch.Tensor) for attr in QUANTIZED_WEIGHT_ATTRS):
        return True
    w = getattr(mod, "weight", None)
    return isinstance(w, torch.Tensor) and _local(w).dtype not in UNQUANTIZED_PARAM_DTYPES


def allowed_fp8_shared_expert_modules(plans: Sequence[Fp8SharedExpertPlan]) -> list[tuple[str, Any]]:
    """``(name, module)`` pairs of validated FP8 ``shared_expert`` projections for ``non_moe_quantized_reason``."""
    allowed: list[tuple[str, Any]] = []
    for p in plans:
        allowed.append((p.gate_up_module_name, p.gate_up_module))
        allowed.append((p.down_module_name, p.down_module))
    return allowed


def discover_fp8_shared_experts(
    vllm_model: Any,
    moe_modules: list[tuple[str, Any]],
) -> tuple[Optional[list[Fp8SharedExpertPlan]], str]:
    """Discovers and validates per-layer FP8 ``shared_expert`` linears and ``fused_moe_decode`` buffers.

    Returns ``(plans, "")`` when every MoE layer is either unarmed with an unquantized shared expert (omitted from
    ``plans``) or has a validated per-channel K-major ``VllmFp8LinearMethodTPU`` ``shared_expert`` (and, when
    ``_fused_moe_decode_op`` is armed, either all five contiguous ``_fmd_*`` buffers matching the live parameters or
    static-dispatch mode ``_fused_moe_decode_qm_static_dispatch=True`` with no ``_fmd_*`` buffers). Returns
    ``(None, reason)`` if any layer arms an unsupported decode kernel or has invalid/partial FP8 shared-expert state.
    """
    modules_by_name = dict(vllm_model.named_modules()) if hasattr(vllm_model, "named_modules") else {}
    model_sd = vllm_model.state_dict() if hasattr(vllm_model, "state_dict") else {}
    plans: list[Fp8SharedExpertPlan] = []
    for mod_name, moe_mod in moe_modules:
        qm = getattr(moe_mod, "quant_method", None)
        if getattr(qm, "_moe_tp_decode_op", None) is not None:
            return None, f"vLLM's {mod_name} armed a fused shared+routed decode kernel (stages shared-expert buffers)"
        fmd_armed = getattr(qm, FUSED_MOE_DECODE_OP_ATTR, None) is not None
        static_dispatch = bool(getattr(qm, FUSED_MOE_DECODE_STATIC_DISPATCH_ATTR, False))
        present_fmd_bufs = {
            buf_name: getattr(moe_mod, buf_name, None)
            for buf_name in FUSED_MOE_DECODE_SHARED_BUFFERS
            if isinstance(getattr(moe_mod, buf_name, None), torch.Tensor)
        }
        if not fmd_armed and present_fmd_bufs:
            return None, (
                f"vLLM's {mod_name} has fused shared+routed decode buffers {sorted(present_fmd_bufs)} "
                f"without {FUSED_MOE_DECODE_OP_ATTR}"
            )
        mlp_prefix = _mlp_prefix_from_moe_module(mod_name)
        if mlp_prefix is None:
            if fmd_armed:
                return None, (
                    f"vLLM's {mod_name} armed a fused shared+routed decode kernel (cannot locate sibling shared_expert)"
                )
            continue

        gate_up_name = _join_prefix(mlp_prefix, "shared_expert.gate_up_proj")
        down_name = _join_prefix(mlp_prefix, "shared_expert.down_proj")
        gate_up_mod = modules_by_name.get(gate_up_name)
        down_mod = modules_by_name.get(down_name)
        gu_quant = _is_linear_quantized(gate_up_mod)
        dn_quant = _is_linear_quantized(down_mod)
        if not fmd_armed and not gu_quant and not dn_quant:
            continue
        if gate_up_mod is None or down_mod is None:
            if fmd_armed:
                return None, (
                    f"vLLM's {mod_name} armed a fused shared+routed decode kernel without {gate_up_name} / {down_name}"
                )
            return None, f"vLLM's {mlp_prefix or 'root'} has partially quantized shared_expert (missing projection)"
        if not (gu_quant and dn_quant):
            if fmd_armed:
                return None, (
                    f"vLLM's {mod_name} armed a fused shared+routed decode kernel but "
                    f"{gate_up_name} / {down_name} are not both FP8 quantized"
                )
            return None, f"vLLM's {_join_prefix(mlp_prefix, 'shared_expert')} mixes quantized and unquantized linears"

        proj_tensors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for lin_name, lin_mod in ((gate_up_name, gate_up_mod), (down_name, down_mod)):
            lqm = getattr(lin_mod, "quant_method", None)
            if type(lqm).__name__ != _FP8_LINEAR_METHOD:
                return None, (
                    f"vLLM's {lin_name} uses unsupported shared_expert quant method "
                    f"{type(lqm).__name__} (expected {_FP8_LINEAR_METHOD})"
                )
            if getattr(lin_mod, "bias", None) is not None:
                return None, f"vLLM's {lin_name} has bias (not supported for FP8 shared_expert direct install)"
            if not bool(getattr(lin_mod, _WEIGHT_FLIPPED_ATTR, False)):
                return None, f"vLLM's {lin_name} is not in K-major layout ({_WEIGHT_FLIPPED_ATTR}=False)"
            if bool(getattr(lin_mod, _KEEP_VLLM_LAYOUT_ATTR, False)):
                return None, f"vLLM's {lin_name} sets {_KEEP_VLLM_LAYOUT_ATTR}=True (not supported)"
            for attr in QUANTIZED_WEIGHT_ATTRS:
                if attr != "weight_scale" and isinstance(getattr(lin_mod, attr, None), torch.Tensor):
                    return None, f"vLLM's {lin_name} has unsupported {attr} (expected 1-D per-channel weight_scale)"
            w_raw = model_sd.get(f"{lin_name}.weight")
            s_raw = model_sd.get(f"{lin_name}.weight_scale")
            if not isinstance(w_raw, torch.Tensor) or not isinstance(s_raw, torch.Tensor):
                return None, f"vLLM's {lin_name} lacks weight or weight_scale in state_dict()"
            w_t, s_t = _local(w_raw), _local(s_raw)
            if not w_t.is_contiguous() or not s_t.is_contiguous():
                return None, f"vLLM's {lin_name} weight or weight_scale is not contiguous"
            if w_t.dtype != FP8_MOE_DTYPE or w_t.ndim != 2:
                return None, (
                    f"vLLM's {lin_name}.weight is {tuple(w_t.shape)} {w_t.dtype}, expected 2-D {FP8_MOE_DTYPE}"
                )
            if s_t.dtype != torch.float32 or s_t.ndim != 1 or tuple(s_t.shape) != (int(w_t.shape[1]),):
                return None, (
                    f"vLLM's {lin_name}.weight_scale is {tuple(s_t.shape)} {s_t.dtype}, "
                    f"expected {(int(w_t.shape[1]),)} torch.float32"
                )
            proj_tensors[lin_name] = (w_t, s_t)

        gu_w, gu_s = proj_tensors[gate_up_name]
        dn_w, dn_s = proj_tensors[down_name]
        h_gu, two_is = int(gu_w.shape[0]), int(gu_w.shape[1])
        is_dn, h_dn = int(dn_w.shape[0]), int(dn_w.shape[1])
        if h_gu < 1 or is_dn < 1 or h_gu != h_dn or two_is != 2 * is_dn:
            return None, (
                f"vLLM's {gate_up_name} {tuple(gu_w.shape)} and {down_name} {tuple(dn_w.shape)} "
                "have incompatible FP8 shared_expert dimensions"
            )
        w13_raw = getattr(moe_mod, "w13_weight", None)
        if isinstance(w13_raw, torch.Tensor):
            w13_l = _local(w13_raw)
            if w13_l.ndim == 3:
                moe_hidden = int(
                    w13_l.shape[2] if MOE_LAYOUTS.get(type(qm).__name__) == MOE_LAYOUT_VLLM else w13_l.shape[1]
                )
                if h_gu != moe_hidden:
                    return None, (f"vLLM's {gate_up_name} hidden {h_gu} != {mod_name}.w13_weight hidden {moe_hidden}")

        gate_weight_key: Optional[str] = None
        has_fmd_buffers = False
        if fmd_armed:
            gate_name = _join_prefix(mlp_prefix, "shared_expert_gate")
            gate_mod = modules_by_name.get(gate_name)
            if gate_mod is None:
                return None, (f"vLLM's {mod_name} armed a fused shared+routed decode kernel without {gate_name}")
            gqm = getattr(gate_mod, "quant_method", None)
            if gqm is not None and type(gqm).__name__ not in UNQUANTIZED_LINEAR_METHODS:
                return None, f"vLLM's {gate_name} uses quantized method {type(gqm).__name__} (must be unquantized)"
            for attr in QUANTIZED_WEIGHT_ATTRS:
                if isinstance(getattr(gate_mod, attr, None), torch.Tensor):
                    return None, f"vLLM's {gate_name} has {attr} (must be unquantized)"
            if getattr(gate_mod, "bias", None) is not None:
                return None, f"vLLM's {gate_name} has bias (not supported by fused_moe_decode)"
            if bool(getattr(gate_mod, _WEIGHT_FLIPPED_ATTR, False)):
                return None, f"vLLM's {gate_name} is transposed ({_WEIGHT_FLIPPED_ATTR}=True, expected [1, H])"
            gate_weight_key = f"{gate_name}.weight"
            gw_raw = model_sd.get(gate_weight_key)
            if not isinstance(gw_raw, torch.Tensor):
                return None, (
                    f"vLLM's {mod_name} armed a fused shared+routed decode kernel without "
                    f"{gate_weight_key} in state_dict()"
                )
            gw = _local(gw_raw)
            if not gw.is_contiguous() or gw.dtype not in UNQUANTIZED_PARAM_DTYPES or tuple(gw.shape) != (1, h_gu):
                return None, (
                    f"vLLM's {gate_weight_key} is {tuple(gw.shape)} {gw.dtype} "
                    f"(contiguous={gw.is_contiguous()}), expected {(1, h_gu)} unquantized contiguous"
                )
            if static_dispatch and not present_fmd_bufs:
                has_fmd_buffers = False
            else:
                expected_fmd = {
                    "_fmd_w1s": (tuple(gu_w.shape), gu_w.dtype),
                    "_fmd_s1s": (tuple(gu_s.shape), gu_s.dtype),
                    "_fmd_w2s": (tuple(dn_w.shape), dn_w.dtype),
                    "_fmd_s2s": (tuple(dn_s.shape), dn_s.dtype),
                    "_fmd_wg": (tuple(gw.shape), gw.dtype),
                }
                missing_bufs = [b for b in FUSED_MOE_DECODE_SHARED_BUFFERS if b not in present_fmd_bufs]
                if missing_bufs:
                    return None, (
                        f"vLLM's {mod_name} armed a fused shared+routed decode kernel but lacks buffers {missing_bufs}"
                    )
                for buf_name, (exp_shape, exp_dtype) in expected_fmd.items():
                    buf = _local(present_fmd_bufs[buf_name])
                    if not buf.is_contiguous() or tuple(buf.shape) != exp_shape or buf.dtype != exp_dtype:
                        return None, (
                            f"vLLM's {mod_name}.{buf_name} is {tuple(buf.shape)} {buf.dtype} "
                            f"(contiguous={buf.is_contiguous()}), expected {exp_shape} {exp_dtype} contiguous"
                        )
                has_fmd_buffers = True

        plans.append(
            Fp8SharedExpertPlan(
                moe_name=mod_name,
                moe_module=moe_mod,
                mlp_prefix=mlp_prefix,
                gate_up_module_name=gate_up_name,
                gate_up_module=gate_up_mod,
                down_module_name=down_name,
                down_module=down_mod,
                gate_up_weight_key=f"{gate_up_name}.weight",
                gate_up_scale_key=f"{gate_up_name}.weight_scale",
                down_weight_key=f"{down_name}.weight",
                down_scale_key=f"{down_name}.weight_scale",
                hidden_size=h_gu,
                local_shared_inter=is_dn,
                fused_moe_decode_armed=fmd_armed,
                has_fmd_buffers=has_fmd_buffers,
                gate_weight_key=gate_weight_key,
            )
        )
    return plans, ""


def plan_fp8_shared_experts(
    shared_plans: Sequence[Fp8SharedExpertPlan],
    expert_blocks: set[str] | list[str],
    moe_modules: Sequence[tuple[str, Any]],
    global_shapes: Mapping[str, Sequence[int]],
    tp_size: int,
    *,
    global_dtypes: Optional[Mapping[str, str]] = None,
    vllm_model: Any = None,
) -> tuple[Optional[dict[str, Fp8SharedExpertPlan]], str]:
    """Pairs discovered FP8 ``shared_expert`` plans with trainer blocks and validates layer alignment, TP divisibility,
    wire dtypes, and per-rank local shard shapes against live vLLM ``shared_expert`` / ``_fmd_*`` tensors up front.
    """
    if not shared_plans:
        return {}, ""
    if tp_size < 1:
        return None, f"invalid TP size {tp_size} for FP8 shared_expert direct install"
    ordered_blocks = natural_block_order(expert_blocks)
    if len(moe_modules) != len(ordered_blocks):
        return (
            None,
            f"vLLM has {len(moe_modules)} fused-MoE layers, the trainer sent {len(ordered_blocks)} MoE blocks",
        )
    block_by_moe_id = {id(m): block for block, (_, m) in zip(ordered_blocks, moe_modules, strict=True)}
    model_sd = vllm_model.state_dict() if vllm_model is not None and hasattr(vllm_model, "state_dict") else None
    planned: dict[str, Fp8SharedExpertPlan] = {}

    for sp in shared_plans:
        block = block_by_moe_id.get(id(sp.moe_module))
        if block is None:
            return None, f"vLLM's {sp.moe_name} is not in moe_modules"

        block_idx = _LAYER_IDX_RE.search(block)
        vllm_idx = _LAYER_IDX_RE.search(sp.mlp_prefix)
        moe_idx = _LAYER_IDX_RE.search(sp.moe_name)
        if sp.fused_moe_decode_armed:
            if block_idx is None or vllm_idx is None or moe_idx is None:
                return None, (
                    f"cannot verify layer alignment for fused_moe_decode between vLLM's {sp.moe_name} "
                    f"and trainer block {block} (missing layers.<N>)"
                )
            if moe_idx.group(1) != vllm_idx.group(1):
                return None, (
                    f"vLLM's {sp.moe_name} (layer {moe_idx.group(1)}) does not align with "
                    f"shared_expert prefix {sp.mlp_prefix} (layer {vllm_idx.group(1)})"
                )
        if block_idx is not None and vllm_idx is not None and block_idx.group(1) != vllm_idx.group(1):
            return None, f"vLLM's {sp.moe_name} (layer {vllm_idx.group(1)}) does not align with trainer block {block}"

        for lin_name, lin_mod in ((sp.gate_up_module_name, sp.gate_up_module), (sp.down_module_name, sp.down_module)):
            mod_tp = getattr(lin_mod, "tp_size", None)
            if mod_tp is not None and int(mod_tp) != tp_size:
                return None, f"vLLM's {lin_name} tp_size {mod_tp} != {tp_size}"

        shard_specs: list[tuple[str, Optional[int], tuple[int, int]]] = [
            (".mlp.shared_expert.gate_proj.weight", 0, (sp.local_shared_inter, sp.hidden_size)),
            (".mlp.shared_expert.up_proj.weight", 0, (sp.local_shared_inter, sp.hidden_size)),
            (".mlp.shared_expert.down_proj.weight", 1, (sp.hidden_size, sp.local_shared_inter)),
        ]
        if sp.gate_weight_key is not None:
            shard_specs.append((".mlp.shared_expert_gate.weight", None, (1, sp.hidden_size)))

        local_shapes: dict[str, tuple[int, int]] = {}
        for sfx, tp_dim, exp_local in shard_specs:
            t_name = block + sfx
            got_shape = global_shapes.get(t_name)
            if got_shape is None:
                return None, f"{block} lacks {sfx} required by FP8 shared_expert direct install"
            got = [int(d) for d in got_shape]
            if len(got) != 2:
                return None, f"{t_name} is {got}, expected 2-D tensor for FP8 shared_expert direct install"
            if global_dtypes is not None and t_name in global_dtypes:
                w_dt = resolve_wire_dtype(global_dtypes[t_name])
                if w_dt is None or w_dt not in UNQUANTIZED_PARAM_DTYPES:
                    return None, (
                        f"{t_name} has wire dtype {global_dtypes[t_name]!r}, expected unquantized float "
                        "for FP8 shared_expert direct install"
                    )
            if tp_dim is not None:
                if got[tp_dim] % tp_size != 0:
                    return None, f"{t_name} {got} dim {tp_dim} does not split evenly over TP={tp_size}"
                local = list(got)
                local[tp_dim] = got[tp_dim] // tp_size
                local_tuple = (local[0], local[1])
            else:
                local_tuple = (got[0], got[1])
            if local_tuple != exp_local:
                exp_global = list(exp_local)
                if tp_dim is not None:
                    exp_global[tp_dim] *= tp_size
                return None, (
                    f"{t_name} {got} shards to local {local_tuple} at TP={tp_size}, "
                    f"but vLLM's FP8 shared_expert gives local {exp_local} (global {exp_global})"
                )
            local_shapes[sfx] = local_tuple

        local_gate = local_shapes[".mlp.shared_expert.gate_proj.weight"]
        local_up = local_shapes[".mlp.shared_expert.up_proj.weight"]
        local_down = local_shapes[".mlp.shared_expert.down_proj.weight"]
        expected_live_shapes: list[tuple[str, Optional[str], tuple[int, ...]]] = [
            (sp.gate_up_weight_key, "_fmd_w1s", (local_gate[1], local_gate[0] + local_up[0])),
            (sp.gate_up_scale_key, "_fmd_s1s", (local_gate[0] + local_up[0],)),
            (sp.down_weight_key, "_fmd_w2s", (local_down[1], local_down[0])),
            (sp.down_scale_key, "_fmd_s2s", (local_down[0],)),
        ]
        if sp.gate_weight_key is not None:
            expected_live_shapes.append((sp.gate_weight_key, "_fmd_wg", local_shapes[".mlp.shared_expert_gate.weight"]))
        for param_key, fmd_attr, exp_shape in expected_live_shapes:
            if model_sd is not None:
                live_p = model_sd.get(param_key)
                if not isinstance(live_p, torch.Tensor) or tuple(_local(live_p).shape) != exp_shape:
                    got_live = tuple(_local(live_p).shape) if isinstance(live_p, torch.Tensor) else None
                    return None, (
                        f"vLLM's {param_key} has shape {got_live}, "
                        f"expected {exp_shape} from local shards at TP={tp_size}"
                    )
            if sp.has_fmd_buffers and fmd_attr is not None:
                live_buf = getattr(sp.moe_module, fmd_attr, None)
                if not isinstance(live_buf, torch.Tensor) or tuple(_local(live_buf).shape) != exp_shape:
                    got_buf = tuple(_local(live_buf).shape) if isinstance(live_buf, torch.Tensor) else None
                    return None, (
                        f"vLLM's {sp.moe_name}.{fmd_attr} has shape {got_buf}, "
                        f"expected {exp_shape} from local shards at TP={tp_size}"
                    )

        planned[block] = sp

    return planned, ""


def _fresh_tpu_buffer(t: torch.Tensor) -> torch.Tensor:
    """Matches ``vllm_torchtpu.utils.fresh_buffer`` so ``copy_`` onto TPU never aliases a view of another shape."""
    out = torch.clone(t, memory_format=torch.contiguous_format)
    if out.device.type == "tpu":
        if out.dtype in _FLOAT8_DTYPES:
            out = out.to(torch.bfloat16).to(out.dtype)
        else:
            out = out + 0
    return out


def quantize_fp8_linear_kmajor(
    weight: torch.Tensor,
    quant_dtype: torch.dtype = FP8_MOE_DTYPE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel FP8 quantization of a 2-D ``[n_out, n_in]`` linear weight into vllm-torchtpu's runtime
    K-major layout: ``(w_kn [n_in, n_out] in quant_dtype, scale [n_out] in float32)``.

    Matches ``VllmFp8LinearMethodTPU.process_weights_after_loading`` (``quantize_tensor(..., axis=-1,
    block_size=None)`` + 1-D scale + ``transpose(0, 1)`` + ``fresh_buffer``) bit for bit.
    """
    if weight.ndim != 2:
        raise ValueError(f"{_ERROR_PREFIX}: FP8 linear quantization expects a 2-D weight, got {tuple(weight.shape)}")
    q, scale = quantize_expert_stack(weight, ExpertWireQuant(quant_dtype, None))
    w_kn = _fresh_tpu_buffer(q.transpose(0, 1))
    s_1d = _fresh_tpu_buffer(scale.reshape(-1))
    return w_kn, s_1d


def _copy_tensor_and_fmd_buffer(
    target: torch.Tensor,
    fmd_buf: Optional[torch.Tensor],
    src: torch.Tensor,
    name: str,
    fmd_name: str,
    check: Optional[ParityCheckFn] = None,
) -> list[torch.Tensor]:
    target_l = _local(target)
    if not target_l.is_contiguous() or tuple(target_l.shape) != tuple(src.shape) or target_l.dtype != src.dtype:
        raise RuntimeError(
            f"{_ERROR_PREFIX}: vLLM's {name} is {tuple(target_l.shape)} {target_l.dtype} "
            f"(contiguous={target_l.is_contiguous()}), quantized/received source gives {tuple(src.shape)} {src.dtype}"
        )
    fmd_l = _local(fmd_buf) if fmd_buf is not None else None
    if fmd_l is not None and (
        not fmd_l.is_contiguous() or tuple(fmd_l.shape) != tuple(src.shape) or fmd_l.dtype != src.dtype
    ):
        raise RuntimeError(
            f"{_ERROR_PREFIX}: vLLM's {fmd_name} is {tuple(fmd_l.shape)} {fmd_l.dtype} "
            f"(contiguous={fmd_l.is_contiguous()}), expected {tuple(src.shape)} {src.dtype}"
        )
    if check is not None:
        check(name, target_l, src)
        if fmd_l is not None and fmd_l is not target_l:
            check(fmd_name, fmd_l, src)
    target_l.copy_(src)
    written = [target_l]
    if fmd_l is not None and fmd_l is not target_l:
        fmd_l.copy_(src)
        written.append(fmd_l)
    return written


def write_fp8_shared_expert(
    plan: Fp8SharedExpertPlan,
    model_sd: dict[str, torch.Tensor],
    find_model_key: Callable[[str], Optional[str]],
    block_prefix: str,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    gate_weight: Optional[torch.Tensor] = None,
    check: Optional[ParityCheckFn] = None,
) -> None:
    """Requantizes rank-local BF16 ``shared_expert`` weights into vLLM's K-major FP8 parameters and any armed
    ``fused_moe_decode`` ``_fmd_*`` buffers, and (when ``plan.gate_weight_key`` is set) installs ``shared_expert_gate``.
    """

    def resolve_key(planned_key: str, fallback_suffix: str) -> str:
        if planned_key in model_sd:
            return planned_key
        resolved = find_model_key(f"{block_prefix}{fallback_suffix}")
        if resolved is not None and resolved in model_sd:
            return resolved
        raise RuntimeError(f"{_ERROR_PREFIX}: vLLM has no parameter {planned_key} ({block_prefix}{fallback_suffix})")

    def fmd_buffer(buf_name: str) -> Optional[torch.Tensor]:
        if not plan.has_fmd_buffers:
            return None
        buf = getattr(plan.moe_module, buf_name, None)
        if not isinstance(buf, torch.Tensor):
            raise RuntimeError(f"{_ERROR_PREFIX}: vLLM's {plan.moe_name} lost fused_moe_decode buffer {buf_name}")
        return buf

    exp_gu_piece = (plan.local_shared_inter, plan.hidden_size)
    exp_down = (plan.hidden_size, plan.local_shared_inter)
    if tuple(gate.shape) != exp_gu_piece or tuple(up.shape) != exp_gu_piece:
        raise RuntimeError(
            f"{_ERROR_PREFIX}: {block_prefix}.mlp.shared_expert gate/up are {tuple(gate.shape)} / {tuple(up.shape)} "
            f"on this rank, expected {exp_gu_piece}"
        )
    if tuple(down.shape) != exp_down:
        raise RuntimeError(
            f"{_ERROR_PREFIX}: {block_prefix}.mlp.shared_expert.down_proj is {tuple(down.shape)} "
            f"on this rank, expected {exp_down}"
        )

    gu_w_key = resolve_key(plan.gate_up_weight_key, ".mlp.shared_expert.gate_up_proj.weight")
    gu_s_key = resolve_key(plan.gate_up_scale_key, ".mlp.shared_expert.gate_up_proj.weight_scale")
    dn_w_key = resolve_key(plan.down_weight_key, ".mlp.shared_expert.down_proj.weight")
    dn_s_key = resolve_key(plan.down_scale_key, ".mlp.shared_expert.down_proj.weight_scale")

    written: list[torch.Tensor] = []
    gu_q, gu_s = quantize_fp8_linear_kmajor(torch.cat([gate, up], dim=0))
    written.extend(
        _copy_tensor_and_fmd_buffer(
            model_sd[gu_w_key],
            fmd_buffer("_fmd_w1s"),
            gu_q,
            f"{gu_w_key}[requantized]",
            f"{plan.moe_name}._fmd_w1s[requantized]",
            check=check,
        )
    )
    written.extend(
        _copy_tensor_and_fmd_buffer(
            model_sd[gu_s_key],
            fmd_buffer("_fmd_s1s"),
            gu_s,
            f"{gu_s_key}[requantized]",
            f"{plan.moe_name}._fmd_s1s[requantized]",
            check=check,
        )
    )
    del gu_q, gu_s

    dn_q, dn_s = quantize_fp8_linear_kmajor(down)
    written.extend(
        _copy_tensor_and_fmd_buffer(
            model_sd[dn_w_key],
            fmd_buffer("_fmd_w2s"),
            dn_q,
            f"{dn_w_key}[requantized]",
            f"{plan.moe_name}._fmd_w2s[requantized]",
            check=check,
        )
    )
    written.extend(
        _copy_tensor_and_fmd_buffer(
            model_sd[dn_s_key],
            fmd_buffer("_fmd_s2s"),
            dn_s,
            f"{dn_s_key}[requantized]",
            f"{plan.moe_name}._fmd_s2s[requantized]",
            check=check,
        )
    )
    del dn_q, dn_s

    if plan.gate_weight_key is not None:
        if gate_weight is None:
            raise RuntimeError(f"{_ERROR_PREFIX}: {block_prefix} lacks .mlp.shared_expert_gate.weight")
        if tuple(gate_weight.shape) != (1, plan.hidden_size):
            raise RuntimeError(
                f"{_ERROR_PREFIX}: {block_prefix}.mlp.shared_expert_gate.weight is {tuple(gate_weight.shape)}, "
                f"expected {(1, plan.hidden_size)}"
            )
        gw_key = resolve_key(plan.gate_weight_key, ".mlp.shared_expert_gate.weight")
        gw_target = _local(model_sd[gw_key])
        gw_src = _fresh_tpu_buffer(gate_weight.to(gw_target.dtype))
        written.extend(
            _copy_tensor_and_fmd_buffer(
                model_sd[gw_key],
                fmd_buffer("_fmd_wg"),
                gw_src,
                gw_key,
                f"{plan.moe_name}._fmd_wg",
                check=check,
            )
        )

    tpu_synchronize(written)
