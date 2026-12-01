# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Weight fingerprints comparable across the trainer, GPU vLLM, and TPU vLLM.

A fingerprint is ``(sum, sum_of_squares)`` of a parameter in float64. Both survive
sampler layout transforms (transposition on vllm-torchtpu and tensor-parallel
sharding, where shard statistics sum across TP ranks), so they are compared on
unfused parameters: RMSNorm weights (replicated over TP) and row-parallel
projections (``o_proj``, ``down_proj``).
"""

from typing import Any

import torch


def default_fingerprint_names(num_layers: int) -> list[str]:
    """Unfused parameters of a Qwen3-style decoder at first, middle, and last layer plus final norm."""
    names = ["model.norm.weight"]
    for layer in sorted({0, num_layers // 2, num_layers - 1}):
        prefix = f"model.layers.{layer}"
        names += [
            f"{prefix}.input_layernorm.weight",
            f"{prefix}.post_attention_layernorm.weight",
            f"{prefix}.self_attn.q_norm.weight",
            f"{prefix}.self_attn.k_norm.weight",
            f"{prefix}.self_attn.o_proj.weight",
            f"{prefix}.mlp.down_proj.weight",
        ]
    return names


def _clean(name: str) -> str:
    return (
        name.replace("_fsdp_wrapped_module.", "")
        .replace("_checkpoint_wrapped_module.", "")
        .replace("module.", "")
    )


def _canonical(name: str) -> str:
    """``model.``-prefixed form of a parameter name."""
    name = _clean(name)
    return name if name.startswith("model.") or name.startswith("lm_head") else f"model.{name}"


def _stats(t: torch.Tensor) -> tuple[float, float]:
    t64 = t.detach().to(torch.float32).to(torch.float64) if t.device.type == "cpu" else t.detach().to(torch.float32)
    return float(t64.sum().item()), float((t64 * t64).sum().item())


def fingerprint_state_items(items, names: list[str]) -> dict[str, tuple[float, float]]:
    """Fingerprints ``(name, tensor)`` pairs whose canonical name is in ``names``."""
    wanted = {_canonical(n) for n in names}
    out = {}
    for name, tensor in items:
        key = _canonical(name)
        if key in wanted:
            out[key] = _stats(tensor.cpu())
    return out


def iter_published_tensors(state_dict: dict[str, Any]):
    """Yields ``(name, tensor)`` from the packed payload of ``RayPlasmaCheckpointEngine``."""
    import numpy as np

    grouped = state_dict["grouped"] if "grouped" in state_dict else {"all": state_dict}
    for group in grouped.values():
        for dtype, flat in group["flat_tensors"].items():
            flat_t = torch.from_numpy(flat) if isinstance(flat, np.ndarray) else flat
            if dtype == torch.bfloat16 and flat_t.dtype == torch.int16:
                flat_t = flat_t.view(torch.bfloat16)
            offset = 0
            for name, shape, numel in group["metadata"][dtype]:
                yield name, flat_t[offset : offset + numel].view(shape)
                offset += numel


def fingerprint_published_weights(step_key: int, names: list[str]) -> dict[str, tuple[float, float]]:
    """Fingerprints the trainer weights currently published in ``RayWeightRegistry`` under ``step_key``."""
    import ray

    from verl_hardware_plugin.accelerators.tpu.weight_sync.ray_checkpoint_engine import get_ray_weight_registry

    ref = ray.get(get_ray_weight_registry().get_weights.remote(step_key))
    if ref is None:
        return {}
    if isinstance(ref, list) and len(ref) == 1:
        ref = ref[0]
    state_dict = ray.get(ref) if isinstance(ref, ray.ObjectRef) else ref
    return fingerprint_state_items(iter_published_tensors(state_dict), names)


def fingerprint_vllm_model(model: torch.nn.Module, names: list[str], tp_size: int) -> dict[str, tuple]:
    """Per-rank fingerprint of a vLLM model: ``{canonical name: (sum, sum_sq, replicated_over_tp)}``."""
    params = {_canonical(n): p for n, p in model.named_parameters()}
    out = {}
    for name in names:
        key = _canonical(name)
        param = params.get(key)
        if param is None:
            continue
        s, sq = _stats(param.data)
        out[key] = (s, sq, tp_size == 1 or "norm" in key)
    return out
