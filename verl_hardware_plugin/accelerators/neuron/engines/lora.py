# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""LoRA adapters on the TorchTitan Neuron actor and their PEFT-named export."""

from contextlib import contextmanager
from dataclasses import dataclass
from math import prod

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from ..weight_sync.device_buckets import describe, owned_shards, sum_int32
from .snapshots import _sharded_parameters

# HF projection names verl accepts in model.target_modules, and the TorchTitan
# Qwen3 linear that holds each of them.
_NATIVE_TARGETS = {
    "q_proj": "wqkv",
    "k_proj": "wqkv",
    "v_proj": "wqkv",
    "o_proj": "wo",
    "gate_proj": "w1",
    "up_proj": "w3",
    "down_proj": "w2",
}
_QKV = {"q_proj", "k_proj", "v_proj"}


@dataclass(frozen=True)
class LoraSpec:
    rank: int
    alpha: float
    target_modules: tuple


def lora_spec(model_config):
    """Translate verl's LoRA fields to TorchTitan targets, or None without LoRA."""
    # verl fills model.lora with Megatron defaults; like verl, treat it as requested only with a rank.
    megatron_rank = int((getattr(model_config, "lora", None) or {}).get("rank", 0) or 0)
    adapter_path = getattr(model_config, "lora_adapter_path", None)
    rank = int(model_config.lora_rank)
    if rank <= 0 and megatron_rank <= 0 and not adapter_path:
        return None
    if megatron_rank > 0:
        raise ValueError(
            "Trainium LoRA uses model.lora_rank, model.lora_alpha and model.target_modules, not model.lora"
        )
    unsupported = [
        name
        for name in ("lora_adapter_path", "exclude_modules", "target_parameters")
        if getattr(model_config, name, None)
    ]
    if unsupported:
        raise ValueError(f"Trainium LoRA does not support model.{', model.'.join(unsupported)}")
    targets = model_config.target_modules
    if targets == "all-linear":
        names = set(_NATIVE_TARGETS)
    elif isinstance(targets, str) or not targets:
        raise ValueError('Trainium LoRA needs model.target_modules="all-linear" or a list of projection names')
    else:
        names = set(targets)
    unknown = sorted(names - set(_NATIVE_TARGETS))
    if unknown:
        raise ValueError(f"Trainium LoRA targets must be among {sorted(_NATIVE_TARGETS)}, got {unknown}")
    if names & _QKV and not _QKV <= names:
        raise ValueError("Trainium fuses q_proj, k_proj and v_proj into one linear; target all three or none")
    return LoraSpec(rank, float(model_config.lora_alpha), tuple(sorted({_NATIVE_TARGETS[name] for name in names})))


def converter_config(spec):
    from torchtitan.components.lora import LoRAConverter

    return LoRAConverter.Config(rank=spec.rank, alpha=spec.alpha, target_modules=list(spec.target_modules))


def _clean(name):
    return name.replace("_orig_mod.", "").replace("_checkpoint_wrapped_module.", "")


def lora_modules(model_parts):
    """Yield (native module name, module) for every TorchTitan LoRALinear."""
    for module in model_parts:
        for name, child in module.named_modules():
            if hasattr(child, "_lora_scaling"):
                yield _clean(name), child


def _factors(model_parts):
    factors = {}
    for name, module in lora_modules(model_parts):
        factors[name + ".lora_a.weight"] = module.lora_a.weight
        factors[name + ".lora_b.weight"] = module.lora_b.weight
    return dict(sorted(factors.items()))


def _write(words, offset, shard, local):
    """Place the FP32 bits of one shard in its full factor; column shards are padded to whole rows."""
    if tuple(local.shape) != shard.sizes:
        raise ValueError(f"LoRA shard shape {tuple(local.shape)} disagrees with its placement {shard.sizes}")
    source = local.detach()
    if source.storage_offset():
        source = source.clone()
    source = source.float()
    (row, column), (rows, columns), width = shard.offsets, shard.sizes, shard.shape[1]
    if columns != width:
        source = F.pad(source, (column, width - column - columns))
    words.narrow(0, offset + row * width, rows * width).copy_(source.reshape(-1).view(torch.int32))


class AdapterGather:
    """Full FP32 LoRA factors from one tiled INT32 sum per mesh axis, instead of one gather per tensor.

    As in the full-weight export, each shard box has one elected owner. Owners write the FP32 bits
    of their shards into a zeroed buffer of every full factor, so the sums only add zeros to each
    value and every rank ends with bit-exact factors. The layout is exchanged once and cached.
    """

    def __init__(self, model_parts, groups, metadata_group, device):
        local = {name: describe(value) for name, value in _factors(model_parts).items()}
        if not local:
            raise ValueError("LoRA is enabled but the actor has no LoRA modules")
        if any(len(shard.shape) != 2 for shard in local.values()):
            raise ValueError("LoRA factors must be matrices")
        if metadata_group is None:
            metadata, rank = [local], 0
        else:
            metadata = [None] * dist.get_world_size(metadata_group)
            dist.all_gather_object(metadata, local, group=metadata_group)
            rank = dist.get_rank(metadata_group)
        if prod(dist.get_world_size(group) for group in groups) != len(metadata):
            raise ValueError("The reduction groups must span every actor rank exactly once")
        self.owned = owned_shards(metadata, rank)
        self.offsets, numel = {}, 0
        for name, shard in local.items():
            self.offsets[name] = (numel, shard.shape)
            numel += prod(shard.shape)
        self.numel, self.groups, self.device = numel, groups, device

    def __call__(self, model_parts):
        factors = _factors(model_parts)
        words = torch.zeros(self.numel, dtype=torch.int32, device=self.device)
        for name, shard in self.owned.items():
            value = factors[name]
            local = value.to_local() if isinstance(value, DTensor) else value
            _write(words, self.offsets[name][0], shard, local.to(self.device))
        sum_int32(words, self.groups)
        values = words.cpu().view(torch.float32)
        return {name: values[start : start + prod(shape)].view(shape) for name, (start, shape) in self.offsets.items()}


def _projections(name, lora_b, hf_config):
    """Split a fused wqkv B into HF q/k/v rows; the shared A applies to each."""
    if not name.endswith(".wqkv"):
        yield name, lora_b
        return
    groups = hf_config.num_key_value_heads
    head_dim = getattr(hf_config, "head_dim", None) or hf_config.hidden_size // hf_config.num_attention_heads
    query = hf_config.num_attention_heads // groups * head_dim
    if lora_b.shape[0] != groups * (query + 2 * head_dim):
        raise ValueError(f"Fused QKV adapter shape disagrees with attention config for {name}")
    rows = lora_b.reshape(groups, query + 2 * head_dim, -1)
    prefix = name[: -len("wqkv")]
    yield prefix + "wq", rows[:, :query].reshape(-1, lora_b.shape[1])
    yield prefix + "wk", rows[:, query : query + head_dim].reshape(-1, lora_b.shape[1])
    yield prefix + "wv", rows[:, query + head_dim :].reshape(-1, lora_b.shape[1])


def adapter_tensors(model_parts, factors, to_hf, hf_config):
    """Full host BF16 adapters as {HF base}.lora_{A,B}.weight, with alpha/rank folded into B.

    factors maps each native factor name to its full FP32 value, as AdapterGather returns it.
    """
    exported = {}
    for name, module in lora_modules(model_parts):
        lora_a = factors[name + ".lora_a.weight"].to(torch.bfloat16)
        lora_b = factors[name + ".lora_b.weight"] * module._lora_scaling
        for native, rows in _projections(name, lora_b, hf_config):
            hf_names = list(to_hf({native + ".weight": rows}))
            if len(hf_names) != 1 or not hf_names[0].endswith(".weight"):
                raise ValueError(f"No HF name for LoRA target {native}")
            base = hf_names[0][: -len(".weight")]
            exported[base + ".lora_A.weight"] = lora_a.contiguous()
            exported[base + ".lora_B.weight"] = rows.to(torch.bfloat16).contiguous()
    if not exported:
        raise ValueError("LoRA is enabled but the actor has no LoRA modules")
    return dict(sorted(exported.items()))


@contextmanager
def disabled_adapters(model_parts):
    """Zero every LoRA B shard for verl's reference pass, without changing compiled modules."""
    saved = []
    with torch.no_grad():
        for module in model_parts:
            for name, parameter in _sharded_parameters(module).items():
                if name.endswith("lora_b.weight"):
                    local = parameter.to_local() if isinstance(parameter, DTensor) else parameter
                    saved.append((local, local.clone()))
                    local.zero_()
    if not saved:
        raise ValueError("LoRA is enabled but the actor has no LoRA modules")
    try:
        yield
    finally:
        with torch.no_grad():
            # Drop any unsharded copies of the zeroed adapters before restoring the shards.
            for module in model_parts:
                _sharded_parameters(module)
            for local, value in saved:
                local.copy_(value)
