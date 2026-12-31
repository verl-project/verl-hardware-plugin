# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""LoRA for the TorchTitan >= 0.4 XPU engine, built on TorchTitan's own ``LoRATransform``.

TorchTitan rewrites the targeted projection configs into LoRA projections (``lora_a`` [r, in], ``lora_b`` [out, r],
output ``base + alpha / r * B(A(x))``) and freezes every other parameter, so its optimizer only sees the adapters.
Its HF loader leaves the adapters at their initial values (A Kaiming-uniform, B zero), so step 0 equals the base.

This module maps verl's LoRA settings (HF/PEFT module names) onto TorchTitan names and does the rollout side:

- ``model.lora.merge=True``: every targeted HF weight is exported as ``W + alpha / r * B @ A``; no peft config.
- otherwise (verl's default): the base weights once, then only the adapter tensors under PEFT names
  (``base_model.model.<hf module>.lora_A.weight``) together with a PEFT config dict, which vLLM loads as a LoRA.

Only dense projections are supported (attention q/k/v/o and the dense MLP). Routed MoE experts are not targeted.
TorchTitan fuses q/k/v and gate/up, so their LoRA has one A per fused group; the PEFT export repeats that A per module
and splits B, which gives exactly the same outputs.
"""

import json
import logging
import math
import os
from contextlib import contextmanager
from typing import Any, Iterator, Optional

import torch
from torch.distributed.tensor import DTensor

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# TorchTitan fuses q/k/v into one ``qkv_linear.wqkv`` and the dense MLP's gate/up into one ``feed_forward.w13``, so a
# LoRA on them has one A shared by the fused projections (B is stacked like the base weight). HF/PEFT modules of one
# fused group must therefore be targeted together. "feed_forward." keeps the routed experts out
# ("feed_forward.routed_experts.w2").
TORCHTITAN_TARGET_GROUPS = {
    "qkv_linear.wqkv": ("q_proj", "k_proj", "v_proj"),
    "attention.wo": ("o_proj",),
    "feed_forward.w13": ("gate_proj", "up_proj"),
    "feed_forward.w2": ("down_proj",),
}
HF_TARGETS = tuple(m for group in TORCHTITAN_TARGET_GROUPS.values() for m in group)

LORA_KEY_PARTS = (".lora_a.", ".lora_b.")


def lora_settings(model_config) -> Optional[dict]:
    """verl's LoRA settings in TorchTitan terms, or None when LoRA is off."""
    lora = dict(getattr(model_config, "lora", None) or {})
    rank = int(getattr(model_config, "lora_rank", 0) or lora.get("rank", 0) or 0)
    if rank <= 0:
        if getattr(model_config, "lora_adapter_path", None):
            raise ValueError("model.lora_adapter_path needs model.lora_rank > 0")
        return None
    if getattr(model_config, "target_parameters", None):
        raise NotImplementedError("model.target_parameters (LoRA on nn.Parameter) is not supported by this engine")
    if getattr(model_config, "exclude_modules", None):
        raise NotImplementedError("model.exclude_modules is not supported by this engine; list target_modules instead")
    alpha = float(getattr(model_config, "lora_alpha", None) or lora.get("alpha", 16))
    targets = getattr(model_config, "target_modules", "all-linear")
    if targets is None or targets == "all-linear":
        hf_targets = list(HF_TARGETS)
    elif isinstance(targets, str):
        hf_targets = [targets]
    else:
        hf_targets = [str(t) for t in targets]
    unknown = [t for t in hf_targets if t not in HF_TARGETS]
    if unknown:
        raise ValueError(
            f"LoRA target_modules {unknown} are not supported by the TorchTitan engine; "
            f"use 'all-linear' or a subset of {list(HF_TARGETS)}"
        )
    tt_targets = []
    for tt_name, group in TORCHTITAN_TARGET_GROUPS.items():
        chosen = [m for m in group if m in hf_targets]
        if chosen and len(chosen) != len(group):
            raise ValueError(
                f"TorchTitan fuses {list(group)} into one projection ({tt_name}); LoRA must target all of them "
                f"or none, got {chosen}"
            )
        if chosen:
            tt_targets.append(tt_name)
    return {
        "rank": rank,
        "alpha": alpha,
        "scaling": alpha / rank,
        "hf_targets": [m for m in HF_TARGETS if m in hf_targets],
        "targets": tt_targets,
        "merge": bool(lora.get("merge", False)),
        "adapter_path": getattr(model_config, "lora_adapter_path", None),
    }


def apply_lora(model_cfg, settings: dict):
    """Rewrite the TorchTitan model config with LoRA projections (after any context-parallel transform)."""
    from torchtitan.config.transform import LoRATransform
    from torchtitan.config.transform.apply import transform_model_config_

    return transform_model_config_(
        model_cfg,
        [LoRATransform(rank=settings["rank"], alpha=settings["alpha"], target_modules=list(settings["targets"]))],
    )


def lora_modules(model_parts) -> list[torch.nn.Module]:
    return [m for part in model_parts for m in part.modules() if hasattr(m, "lora_a") and hasattr(m, "_lora_scaling")]


def check_lora_model(model_parts, settings: dict) -> int:
    """Every parameter outside the adapters must be frozen, and at least one projection adapted."""
    modules = lora_modules(model_parts)
    if not modules:
        raise ValueError(f"LoRA target_modules {settings['hf_targets']} matched no projection of this model")
    for part in model_parts:
        for name, param in part.named_parameters():
            is_adapter = any(p in f".{name}" for p in LORA_KEY_PARTS)
            if param.requires_grad != is_adapter:
                raise AssertionError(f"LoRA: {name} has requires_grad={param.requires_grad}")
    return len(modules)


@contextmanager
def adapters_disabled(model_parts):
    """Run the base model: every adapter's scale is 0 inside the context (verl's ref-in-actor log-probs)."""
    modules = lora_modules(model_parts)
    saved = [m._lora_scaling for m in modules]
    try:
        for m in modules:
            m._lora_scaling = 0.0
        yield
    finally:
        for m, s in zip(modules, saved, strict=True):
            m._lora_scaling = s


def split_lora_state(params: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Pop the adapter tensors out of a TorchTitan state dict: {base weight key: (lora_a weight, lora_b weight)}."""
    lora_keys = [k for k in params if any(p in k for p in LORA_KEY_PARTS)]
    pairs: dict[str, dict[str, Any]] = {}
    for key in lora_keys:
        tensor = params.pop(key)
        for part in LORA_KEY_PARTS:
            if part in key:
                prefix, _ = key.split(part, 1)
                pairs.setdefault(prefix + ".weight", {})[part.strip(".")] = tensor
    out = {}
    for base_key, ab in pairs.items():
        if set(ab) != {"lora_a", "lora_b"}:
            raise AssertionError(f"LoRA: incomplete adapter for {base_key}: {sorted(ab)}")
        out[base_key] = (ab["lora_a"], ab["lora_b"])
    return out


def _full(t, device=None):
    if device is not None:
        t = t.to(device, non_blocking=True)
    return t.full_tensor() if isinstance(t, DTensor) else t


def merged_weight(base, lora_a, lora_b, scaling: float, device) -> torch.Tensor:
    """Full TorchTitan ``W + scaling * B @ A`` in bf16 (sum in fp32); B may be stacked ``[n, out, r]``."""
    w = _full(base, device)
    a = _full(lora_a, device).float()
    b = _full(lora_b, device).float()
    return (w.float() + scaling * torch.matmul(b, a)).to(torch.bfloat16)


def hf_parts(adapter, tt_key: str, tensor: torch.Tensor) -> dict[str, torch.Tensor]:
    """{HF name: tensor} for one full TorchTitan weight-shaped tensor (also a B, whose last dim is the rank).

    The adapter splits fused weights (wqkv -> q/k/v, w13 -> gate/up) along the output rows only, so a B splits the
    same way as its base weight.
    """
    return dict(adapter.to_hf({tt_key: tensor}))


def hf_row_index(adapter, tt_key: str, b_shape) -> dict[str, torch.Tensor]:
    """{HF name: flat row indices into ``B.reshape(-1, r)``} -- where each HF part's rows sit in the fused B."""
    rows = math.prod(b_shape[:-1])
    index = torch.arange(rows, dtype=torch.float64).reshape(*b_shape[:-1], 1)
    return {name: part.reshape(-1).long() for name, part in hf_parts(adapter, tt_key, index).items()}


def iter_adapter_tensors(adapter, lora_state, device) -> Iterator[tuple[str, torch.Tensor]]:
    """PEFT-named full adapter tensors in bf16: every HF module of a fused group gets the shared A and its B rows."""
    for base_key, (a, b) in lora_state.items():
        a_full = _full(a, device).to(torch.bfloat16)
        for hf_weight, b_part in hf_parts(adapter, base_key, _full(b, device).to(torch.bfloat16)).items():
            module = hf_weight[: -len(".weight")]
            yield f"base_model.model.{module}.lora_A.weight", a_full
            yield f"base_model.model.{module}.lora_B.weight", b_part.contiguous()


def peft_config_dict(settings: dict, base_model_path: Optional[str]) -> dict:
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": settings["rank"],
        "lora_alpha": settings["alpha"],
        "target_modules": list(settings["hf_targets"]),
        "lora_dropout": 0.0,
        "bias": "none",
        "use_rslora": False,
        "use_dora": False,
        "modules_to_save": None,
        "fan_in_fan_out": False,
        "base_model_name_or_path": base_model_path,
    }


def _peft_tensor(saved: dict, module: str, ab: str):
    for key in (
        f"base_model.model.{module}.lora_{ab}.weight",
        f"base_model.model.{module}.lora_{ab}.default.weight",
        f"{module}.lora_{ab}.weight",
    ):
        if key in saved:
            return saved[key]
    raise KeyError(f"adapter has no lora_{ab} for {module}")


def load_adapter(model_parts, adapter, settings: dict, path: str) -> int:
    """Copy a saved PEFT adapter (``adapter_model.safetensors``) into the LoRA parameters; returns tensors loaded.

    The modules of a fused group (q/k/v, gate/up) must share one A, as adapters this engine exports do; an adapter
    trained with separate A matrices cannot be represented at the same rank and is rejected.
    """
    from safetensors.torch import load_file

    cfg_path = os.path.join(path, "adapter_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        if int(cfg.get("r", settings["rank"])) != settings["rank"]:
            raise ValueError(f"adapter at {path} has r={cfg.get('r')}, model.lora_rank={settings['rank']}")
        if float(cfg.get("lora_alpha", settings["alpha"])) != settings["alpha"]:
            logger.warning(
                "adapter at %s has lora_alpha=%s, using model.lora_alpha=%s",
                path,
                cfg.get("lora_alpha"),
                settings["alpha"],
            )
    saved = load_file(os.path.join(path, "adapter_model.safetensors"))
    loaded = 0
    for part in model_parts:
        state = part.state_dict()
        for base_key, (a, b) in split_lora_state(dict(state)).items():  # FSDP2 state-dict values alias the params
            rows = hf_row_index(adapter, base_key, tuple(b.shape))
            b_full = torch.empty(tuple(b.shape), dtype=torch.float32)
            a_full = None
            for hf_weight, index in rows.items():
                module = hf_weight[: -len(".weight")]
                a_part = _peft_tensor(saved, module, "A").float()
                if a_full is None:
                    a_full = a_part
                elif not torch.equal(a_full, a_part):
                    raise NotImplementedError(
                        f"adapter at {path} has separate A matrices for the fused projections at {base_key}; "
                        "TorchTitan's fused LoRA shares one A"
                    )
                b_full.view(-1, b_full.shape[-1])[index] = _peft_tensor(saved, module, "B").float()
            _copy_full_into(a, a_full)
            _copy_full_into(b, b_full)
            loaded += 2
    return loaded


@torch.no_grad()
def _copy_full_into(param, full: torch.Tensor) -> None:
    if tuple(full.shape) != tuple(param.shape):
        raise ValueError(f"adapter tensor shape {tuple(full.shape)} != parameter shape {tuple(param.shape)}")
    if isinstance(param, DTensor):
        from torch.distributed.tensor import distribute_tensor

        local = distribute_tensor(
            full.to(param.to_local().device, param.dtype), param.device_mesh, param.placements, src_data_rank=None
        ).to_local()
        param.to_local().copy_(local)
    else:
        param.copy_(full.to(param.device, param.dtype))
