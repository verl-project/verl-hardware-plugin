# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""TorchTitan >= 0.4 engine for Intel XPU devices (plugin-owned, no verl core change).

TorchTitan 0.4.0 replaced the ``Trainer``-owned training state with a ``TrainingEngine`` and moved or removed
the modules verl's stock ``TorchTitanEngine`` imports (``components.checkpoint``, ``components.optimizer``,
``ParallelDims``, ``CompileConfig`` and others), so the stock engine cannot even be imported against it. This
module therefore carries its own engine instead of subclassing the stock one.

Design: verl keeps its own micro-batch loop and loss callback, so this engine uses TorchTitan only to build,
parallelize, initialize and checkpoint the model (``TrainingEngine.initialize``) and to own the optimizer and
LR scheduler. It does not call ``TrainingEngine.forward_backward``. Input preparation goes through the model's
own ``preprocess_inputs`` so attention metadata and context-parallel sharding stay TorchTitan's.

A Qwen3 or Qwen3-MoE HF config that matches no TorchTitan flavor (depth-truncated, other widths or expert counts)
is built from its own sizes with TorchTitan's Qwen3 layer builders.

XPU specifics, same as the 0.3.0 engine:

- ``ReduceOp.AVG`` aborts under oneCCL, so ``set_force_sum_reduction_for_comms`` is applied to every FSDP2 module.
- Qwen3 q/k-norm leaves q and k in fp32 while v is bf16 and FlexAttention backward rejects mixed dtypes, so a
  forward pre-hook casts q/k to v's dtype.
- Use flex attention on torch 2.15. Varlen needs the XPU varlen kernel, which the torch 2.17 nightly has (it matches
  Hugging Face there) and torch 2.15 does not.
- FlexInnerAttention compiles its kernel with ``max_autotune`` and ``coordinate_descent_tuning`` enabled, which
  makes the first step take many minutes on XPU. Set ``VERL_XPU_TORCHTITAN_FLEX_AUTOTUNE=0`` to compile it
  without them.
- LoRA uses TorchTitan's ``LoRATransform`` (``torchtitan_xpu_v04_lora``). Pipeline parallelism uses TorchTitan's
  stage split with this engine's own schedule (``torchtitan_xpu_v04_pp``), also together with TP or EP.
- Context parallelism splits the packed sequence contiguously. ``VERL_XPU_TORCHTITAN_CP_LOAD_BALANCER=headtail``
  or ``ptrr`` selects TorchTitan's load balancers instead (verl has no config field for this).

Import fails on TorchTitan 0.3.x on purpose; that is the signal for ``torchtitan_xpu.py`` (the 0.3 engine) to be
the one that registers.
"""

import copy
import dataclasses
import importlib
import inspect
import logging
import math
import os
import re
import shutil
import tempfile
from contextlib import nullcontext
from typing import Any, Callable, Optional

import torch
import torch.distributed
import torch.utils.checkpoint
from tensordict import TensorDict
from torch.distributed.tensor import DTensor
from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.optim import AdamW, LRSchedulersContainer, Optim, OptimizersContainer
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig, FullActivationRematConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.training_engine import TrainingEngine

from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.distributed.determinism import enable_full_determinism
from verl.utils.distributed.device import get_device_id, get_device_name
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.seqlen_balancing import ceildiv
from verl.workers.config import CheckpointConfig, HFModelConfig, TorchtitanEngineConfig, TorchtitanOptimizerConfig
from verl.workers.engine.base import BaseEngine, BaseEngineCtx, EngineRegistry
from verl.workers.engine.fsdp.utils.fsdp_utils import (
    load_fsdp_model_to_gpu,
    load_fsdp_optimizer,
    offload_fsdp_model_to_cpu,
    offload_fsdp_optimizer,
)
from verl.workers.engine.utils import detach_tree, postprocess_batch_func, prepare_micro_batches

from . import torchtitan_xpu_v04_lora as lora_utils
from . import torchtitan_xpu_v04_pp as pp_utils

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# HF model_type -> torchtitan model package name.
_HF_MODEL_TYPE_TO_TORCHTITAN_NAME = {
    "qwen3": "qwen3",
    "qwen3_moe": "qwen3",
    "llama": "llama3",
    "deepseek_v3": "deepseek_v3",
}

# RoPE cache length used when engine.max_seq_len is unset; must cover the longest single sequence (prompt + response).
_DEFAULT_ROPE_CACHE_LEN = 8192

# Tokens per slice when the LM head turns hidden states into log-probs; bounds the live logits to [slice, vocab].
_LM_HEAD_CHUNK_TOKENS = 512

_CUDA_ONLY_ATTN_TYPES = {
    "varlen": "needs the XPU varlen kernel (in the torch 2.17 nightly, not in 2.15); otherwise use attn_type=flex",
    "flex_flash": "needs Hopper/Blackwell (CUDA capability >= 9.0); use attn_type=flex",
}


def _moe_router_configs(model_cfg) -> list:
    layers = getattr(model_cfg, "layers", [])
    routers = (getattr(getattr(layer, "feed_forward", None), "router", None) for layer in layers)
    return [router for router in routers if router is not None]


def _disable_moe_aux_loss(model_cfg) -> int:
    """Drop TorchTitan's load-balancing loss: verl's RL losses do not include one (its FSDP engine trains without
    it too), and the router raises in training mode unless the caller supplies a token denominator for it."""
    count = 0
    for router in _moe_router_configs(model_cfg):
        if getattr(router, "aux_loss", None) is not None:
            router.aux_loss = None
            count += 1
    return count


def _hf_num_experts(hf_config) -> Optional[int]:
    return getattr(hf_config, "num_experts", None) or getattr(hf_config, "n_routed_experts", None)


def _match_flavor(name: str, hf_config) -> Optional[str]:
    """The flavor of ``torchtitan.models.<name>`` with the HF config's sizes, or None."""
    module = importlib.import_module(f"torchtitan.models.{name}")
    num_experts = _hf_num_experts(hf_config)
    top_k = getattr(hf_config, "num_experts_per_tok", None)
    probe = ParallelismConfig()
    for flavor in module.MODEL_FLAVORS:
        cfg = module.build_model_config(flavor, parallelism=probe)
        n_layers = len(getattr(cfg, "layers", []))
        # debugmodel and debugmodel_moe share every size below, so the MoE-ness has to match too
        routers = _moe_router_configs(cfg)
        if (
            bool(routers) != bool(num_experts)
            or getattr(cfg, "dim", None) != hf_config.hidden_size
            or n_layers != hf_config.num_hidden_layers
            or getattr(cfg, "vocab_size", None) != hf_config.vocab_size
        ):
            continue
        # a different expert count or top-k is another model; a wrong top-k would even load and run
        if routers and (routers[0].num_experts != num_experts or top_k not in (None, routers[0].top_k)):
            continue
        return flavor
    return None


def _torchtitan_name(hf_config) -> str:
    model_type = getattr(hf_config, "model_type", None)
    name = _HF_MODEL_TYPE_TO_TORCHTITAN_NAME.get(model_type)
    if name is None:
        raise ValueError(
            f"Cannot derive a torchtitan model from HF model_type={model_type!r}. "
            f"Supported: {sorted(_HF_MODEL_TYPE_TO_TORCHTITAN_NAME)}."
        )
    return name


def derive_torchtitan_name_and_flavor(hf_config) -> tuple[str, str]:
    """Match an HF config to a TorchTitan model package and flavor by its sizes."""
    name = _torchtitan_name(hf_config)
    flavor = _match_flavor(name, hf_config)
    if flavor is not None:
        logger.info("Derived torchtitan model %s flavor %s", name, flavor)
        return name, flavor
    raise ValueError(
        f"No torchtitan flavor of '{name}' matches hidden_size={hf_config.hidden_size}, "
        f"num_hidden_layers={hf_config.num_hidden_layers}, vocab_size={hf_config.vocab_size}. "
        f"Available: {list(importlib.import_module(f'torchtitan.models.{name}').MODEL_FLAVORS)}."
    )


def _qwen3_config_from_sizes(hf_config, *, parallelism, seq_len: int, attn_type: str):
    """A Qwen3 / Qwen3-MoE model config with the HF config's sizes, made by torchtitan's own layer builders."""
    flavors = importlib.import_module("torchtitan.models.qwen3.flavors")
    is_moe = hf_config.model_type == "qwen3_moe"
    rope = getattr(hf_config, "rope_parameters", None) or getattr(hf_config, "rope_scaling", None) or {}
    theta = rope.get("rope_theta") or getattr(hf_config, "rope_theta", None)

    # what the builders hardcode; anything else would load and silently compute something different
    unsupported = {
        "rope_type": rope.get("rope_type", rope.get("type", "default")) != "default",  # "type" is the old key
        "rope_theta": theta is None,
        "attention_bias": getattr(hf_config, "attention_bias", False),
        "use_sliding_window": getattr(hf_config, "use_sliding_window", False),
        "hidden_act": getattr(hf_config, "hidden_act", "silu") != "silu",
        "rms_norm_eps": getattr(hf_config, "rms_norm_eps", flavors._EPS) != flavors._EPS,
    }
    if is_moe:
        unsupported["norm_topk_prob"] = not getattr(hf_config, "norm_topk_prob", False)
        unsupported["mlp_only_layers"] = bool(getattr(hf_config, "mlp_only_layers", None))
        unsupported["decoder_sparse_step"] = getattr(hf_config, "decoder_sparse_step", 1) != 1
    if bad := [key for key, is_bad in unsupported.items() if is_bad]:
        raise ValueError(f"Cannot build a torchtitan qwen3 model from this HF config, unsupported: {bad}")

    dim, vocab, n_layers = hf_config.hidden_size, hf_config.vocab_size, hf_config.num_hidden_layers
    head_dim = getattr(hf_config, "head_dim", None) or dim // hf_config.num_attention_heads
    tied = bool(hf_config.tie_word_embeddings)
    enable_sp = parallelism.enable_sequence_parallel
    layer_args = dict(
        n_layers=n_layers,
        dim=dim,
        n_heads=hf_config.num_attention_heads,
        n_kv_heads=hf_config.num_key_value_heads,
        head_dim=head_dim,
        attn_backend=attn_type,
        rope=flavors.CosSinRoPE.Config(dim=head_dim, max_context_length=seq_len, theta=float(theta)),
        enable_sp=enable_sp,
    )
    if is_moe:
        layers = flavors._build_qwen3_moe_layers(
            **layer_args,
            moe_hidden_dim=hf_config.moe_intermediate_size,
            num_experts=_hf_num_experts(hf_config),
            top_k=hf_config.num_experts_per_tok,
            enable_ep=parallelism.expert_parallel_degree > 1,
        )
    else:
        layers = flavors._build_qwen3_layers(**layer_args, hidden_dim=hf_config.intermediate_size)

    # the top-level modules and their sharding come from a stock flavor, resized
    base = flavors.build_model_config("debugmodel", parallelism=parallelism, seq_len=None, attn_backend=attn_type)
    return dataclasses.replace(
        base,
        max_context_length=seq_len,
        vocab_size=vocab,
        dim=dim,
        norm=dataclasses.replace(base.norm, normalized_shape=dim),
        enable_weight_tying=tied,
        tok_embeddings=dataclasses.replace(
            base.tok_embeddings,
            num_embeddings=vocab,
            embedding_dim=dim,
            param_init=flavors._EMBEDDING_SKIP_INIT if tied else flavors._EMBEDDING_INIT,
        ),
        lm_head=dataclasses.replace(base.lm_head, in_features=dim, out_features=vocab),
        layers=layers,
    )


def build_torchtitan_model_config(hf_config, *, parallelism, max_seq_len: Optional[int], attn_type: str):
    """(model config, RoPE cache length): a stock flavor when one matches, else Qwen3 built from the HF sizes."""
    name = _torchtitan_name(hf_config)
    requested = max_seq_len or _DEFAULT_ROPE_CACHE_LEN
    if name == "qwen3" and _match_flavor(name, hf_config) is None:
        seq_len = min(requested, hf_config.max_position_embeddings)
        logger.info("No torchtitan flavor matches; building qwen3 from the HF config's sizes")
        cfg = _qwen3_config_from_sizes(hf_config, parallelism=parallelism, seq_len=seq_len, attn_type=attn_type)
        return cfg, seq_len
    name, flavor = derive_torchtitan_name_and_flavor(hf_config)
    model_module = importlib.import_module(f"torchtitan.models.{name}")
    seq_len = min(requested, model_module.MODEL_FLAVORS[flavor][1])
    cfg = model_module.build_model_config(flavor, parallelism=parallelism, seq_len=seq_len, attn_backend=attn_type)
    return cfg, seq_len


def _memlog(engine, tag: str) -> None:
    """Debug aid: VERL_XPU_TORCHTITAN_MEMLOG=1 prints per-phase device memory (GB) and resets the peak counter."""
    if os.environ.get("VERL_XPU_TORCHTITAN_MEMLOG") != "1" or not hasattr(torch, "xpu"):
        return
    gb = 1 << 30
    role = "ref" if engine.engine_config.forward_only else "actor"
    free, total = torch.xpu.mem_get_info()  # the whole device, including memory outside torch's allocator
    print(
        f"[tt-mem] rank={torch.distributed.get_rank()} {role} {tag}: alloc={torch.xpu.memory_allocated() / gb:.2f} "
        f"peak={torch.xpu.max_memory_allocated() / gb:.2f} reserved={torch.xpu.memory_reserved() / gb:.2f} "
        f"device_used={(total - free) / gb:.2f}",
        flush=True,
    )
    torch.xpu.reset_peak_memory_stats()


def _force_sum_reduction_on_all_fsdp_modules(model_parts) -> int:
    """oneCCL aborts on ReduceOp.AVG: force sum-based gradient reduction on every FSDP2 module.

    REMOVE WHEN: oneCCL supports AVG (and then `_single_divide_on_singleton_groups` goes too).
    """
    count = 0
    for part in model_parts:
        for module in part.modules():
            if hasattr(module, "set_force_sum_reduction_for_comms"):
                module.set_force_sum_reduction_for_comms(True)
                count += 1
    return count


def _align_qkv_dtype_pre_hook(module, args, kwargs):
    """Cast q and k to v's dtype before a flex-attention forward (positional q, k, v)."""
    if len(args) >= 3:
        q, k, v = args[:3]
        if q.dtype != v.dtype or k.dtype != v.dtype:
            args = (q.to(v.dtype), k.to(v.dtype), v) + tuple(args[3:])
    return args, kwargs


def _register_qkv_dtype_hooks(model_parts) -> int:
    count = 0
    for part in model_parts:
        for module in part.modules():
            if type(module).__name__ == "FlexInnerAttention":
                module.register_forward_pre_hook(_align_qkv_dtype_pre_hook, with_kwargs=True)
                count += 1
    return count


def _maybe_disable_flex_autotune() -> None:
    """Recompile the flex kernel without max_autotune / coordinate descent when asked to."""
    if os.getenv("VERL_XPU_TORCHTITAN_FLEX_AUTOTUNE", "1") != "0":
        return
    from torch.nn.attention.flex_attention import flex_attention
    from torchtitan.models.common.attention import attention as attn_mod

    opts = dict(attn_mod.FlexInnerAttention.inductor_configs)
    opts["max_autotune"] = False
    opts["coordinate_descent_tuning"] = False
    try:  # main: TorchTitan's always-compiled helper (awaits async collective inputs, raised recompile limit)
        from torchtitan.distributed.local_compile import compile as tt_compile
    except ImportError:  # the 0.4.0 tag
        compiled = torch.compile(flex_attention, fullgraph=True, options=opts)
    else:
        compiled = tt_compile(flex_attention, fullgraph=True, options=opts, recompile_limit=16)
    attn_mod.FlexInnerAttention._compiled_flex_attn = compiled
    logger.info("TorchTitan flex attention compiled without max_autotune/coordinate_descent_tuning")


def enable_fsdp_gradient_division(model: torch.nn.Module, dp_size: int) -> None:
    """TorchTitan sets gradient_divide_factor=1.0; verl's loss scaling needs gradients averaged over dp ranks."""
    from torch.distributed._composable.fsdp import FSDPModule

    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.set_gradient_divide_factor(float(dp_size))
            _single_divide_on_singleton_groups(module)


def _single_divide_on_singleton_groups(module) -> int:
    """Turn off force_sum_reduction on param groups whose reduce-scatter group is one rank.

    REMOVE WHEN: the torch in use includes pytorch#203693 (the loop below then finds nothing to change).

    Before pytorch#203693 (not in torch 2.15), FSDP2 divides such a group's gradient by the divide factor twice when
    force_sum_reduction is on: once in its single-rank copy and again as the post-divide. That is what the routed
    experts hit under EP when ``dp_shard * cp == ep`` (their ``edp_shard`` axis has size 1). No reduce-scatter
    collective runs for such a group, and its all-reduce (HSDP) stays SUM, so oneCCL never sees AVG.
    """
    state = module._get_fsdp_state()
    groups = getattr(state, "_fsdp_param_groups", None)
    if groups is None:
        groups = [g] if (g := getattr(state, "_fsdp_param_group", None)) is not None else []
    count = 0
    for group in groups:
        if group.gradient_divide_factor is None or not group.force_sum_reduction_for_comms:
            continue
        try:
            size = group._reduce_scatter_process_group.size()
        except AssertionError:  # DDP-style mesh: no reduce-scatter group
            continue
        if size == 1:
            group.force_sum_reduction_for_comms = False
            count += 1
    return count


def _cp_load_balancer_config():
    """TorchTitan load balancer config named by VERL_XPU_TORCHTITAN_CP_LOAD_BALANCER, or None (contiguous)."""
    name = os.getenv("VERL_XPU_TORCHTITAN_CP_LOAD_BALANCER", "").strip().lower()
    if name in ("", "none"):
        return None
    from torchtitan.distributed import context_parallel

    balancers = {
        "headtail": context_parallel.HeadTailCPLoadBalancer,
        "ptrr": context_parallel.PTRRFlexAttentionCPLoadBalancer,
    }
    if name not in balancers:
        raise ValueError(f"VERL_XPU_TORCHTITAN_CP_LOAD_BALANCER={name!r}; expected one of {sorted(balancers)}")
    return balancers[name].Config()


def _restore_token_order(values: torch.Tensor, token_index: torch.Tensor) -> torch.Tensor:
    """``values[i]`` belongs to original position ``token_index[i]``; return them in original order."""
    return values[torch.argsort(token_index)]


def _needs_gather(param: DTensor) -> bool:
    """True when the local shard cannot be described to the consumer and must be gathered first.

    That is a cut on a dim other than 0 (not one flat range), or a strided shard (FSDP and TP both cutting
    dim 0): vLLM reads it as a plain ``Shard`` and puts it at the wrong offset, and verl rejects uneven ones.
    """
    return any(
        getattr(placement, "dim", 0) != 0 or type(placement).__name__ == "_StridedShard"
        for placement in param.placements
    )


class ContextParallelGather(torch.autograd.Function):
    """All-gather along dim 0 whose backward keeps only the local slice (see the stock engine)."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, group: torch.distributed.ProcessGroup) -> torch.Tensor:
        ctx.rank = torch.distributed.get_rank(group)
        ctx.world_size = torch.distributed.get_world_size(group)
        tensor = tensor.contiguous()
        gathered = tensor.new_empty((tensor.size(0) * ctx.world_size, *tensor.shape[1:]))
        torch.distributed.all_gather_into_tensor(gathered, tensor, group=group)
        return gathered

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output.chunk(ctx.world_size, dim=0)[ctx.rank], None


class _GatherVocab(torch.autograd.Function):
    """All-gather over the TP group along the last dim.

    The loss is replicated on every TP rank, so the backward must hand each rank only its own slice of the
    gradient. A plain differentiable all_gather would sum the replicated gradients and scale them by tp.
    """

    @staticmethod
    def forward(ctx, local_logits, group):
        world = torch.distributed.get_world_size(group)
        ctx.rank = torch.distributed.get_rank(group)
        ctx.local = local_logits.shape[-1]
        parts = [torch.empty_like(local_logits) for _ in range(world)]
        torch.distributed.all_gather(parts, local_logits.contiguous(), group=group)
        return torch.cat(parts, dim=-1)

    @staticmethod
    def backward(ctx, grad):
        return grad.narrow(-1, ctx.rank * ctx.local, ctx.local).contiguous(), None


def _token_logprobs_and_entropy(logits, labels, temperature, calculate_entropy: bool):
    """Per-token log-prob of ``labels`` (and entropy) from [T, V] logits, computed in fp32."""
    log_p = torch.log_softmax(logits.float() / temperature, dim=-1)
    log_probs = log_p.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    entropy = -(log_p.exp() * log_p).sum(-1) if calculate_entropy else None
    return log_probs, entropy


def _vocab_parallel_logprobs_and_entropy(local_logits, labels, temperature, calculate_entropy: bool, group):
    """Same as ``_token_logprobs_and_entropy`` for [T, V/tp] logits, exchanging 3 numbers per token, not V.

    Each TP rank reduces its own vocab slice to (logsumexp, logit of the label if it owns it, mean logit under its
    slice's softmax). Everything after the gather is computed identically on every rank, which is what
    ``_GatherVocab``'s slice-only backward requires.
    """
    logits = local_logits.float() / temperature
    n_local = logits.shape[-1]
    local_label = labels - torch.distributed.get_rank(group) * n_local
    owned = (local_label >= 0) & (local_label < n_local)
    picked = logits.gather(-1, local_label.clamp(0, n_local - 1).unsqueeze(-1)).squeeze(-1) * owned
    lse = torch.logsumexp(logits, dim=-1)
    mean_logit = (torch.softmax(logits, dim=-1) * logits).sum(-1) if calculate_entropy else torch.zeros_like(lse)
    stats = _GatherVocab.apply(torch.stack([lse, picked, mean_logit], dim=-1), group)
    lse, picked, mean_logit = stats.view(labels.shape[0], -1, 3).unbind(-1)
    log_z = torch.logsumexp(lse, dim=-1)
    log_probs = picked.sum(-1) - log_z
    entropy = log_z - (torch.exp(lse - log_z.unsqueeze(-1)) * mean_logit).sum(-1) if calculate_entropy else None
    return log_probs, entropy


class _ChunkedLogProbHead:
    """Replaces an LM head's ``forward`` so it returns per-token log-probs instead of the full [T, V] logits.

    The full logits dominate memory on small models (T=2048, V=152k is 1.2 GB in fp32, held several times over in
    training). TorchTitan's own trainer avoids them with ``ChunkedLossWrapper``, which owns the backward and so does
    not fit verl's loss callback. Here each slice is checkpointed instead: its logits are dropped after the forward
    and rebuilt during backward. The slicing is inside ``forward``, so FSDP's module hooks still fire exactly once.
    """

    def __init__(self, head_forward: Callable, tp_group=None, chunk_tokens: int = _LM_HEAD_CHUNK_TOKENS):
        self.head_forward = head_forward
        self.tp_group = tp_group
        self.chunk_tokens = chunk_tokens
        self.request: Optional[tuple] = None  # (labels, temperature, calculate_entropy), set for one forward

    def _slice(self, hidden, labels, temperature, calculate_entropy):
        logits = self.head_forward(hidden)
        if isinstance(logits, DTensor):
            logits = logits.full_tensor()
        elif self.tp_group is not None:
            # torchtitan 0.4 returns plain local [T, V/tp] logits under TP
            return _vocab_parallel_logprobs_and_entropy(logits, labels, temperature, calculate_entropy, self.tp_group)
        return _token_logprobs_and_entropy(logits, labels, temperature, calculate_entropy)

    def __call__(self, hidden):
        if self.request is None:
            raise RuntimeError("the LM head was called without labels; go through model_forward_step")
        labels, temperature, calculate_entropy = self.request
        if hidden.shape[0] != labels.shape[0]:
            raise ValueError(f"hidden states cover {hidden.shape[0]} tokens but labels cover {labels.shape[0]}")
        log_probs, entropies = [], []
        for start in range(0, hidden.shape[0], self.chunk_tokens):
            args = (hidden[start : start + self.chunk_tokens], labels[start : start + self.chunk_tokens])
            if torch.is_grad_enabled():
                lp, ent = torch.utils.checkpoint.checkpoint(
                    self._slice, *args, temperature, calculate_entropy, use_reentrant=False, preserve_rng_state=False
                )
            else:
                lp, ent = self._slice(*args, temperature, calculate_entropy)
            log_probs.append(lp)
            entropies.append(ent)
        return torch.cat(log_probs), (torch.cat(entropies) if calculate_entropy else None)


def _reshard_all_fsdp_modules(model: torch.nn.Module) -> int:
    """Free every unsharded parameter copy; ``FSDPModule.reshard`` only covers the module it is called on.

    TorchTitan leaves the embedding / norm / LM-head group unsharded after a forward, so after an eval pass the root
    call alone keeps those full weights on every rank.
    """
    from torch.distributed._composable.fsdp import FSDPModule

    count = 0
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.reshard()
            count += 1
    return count


_FLEX_Q_BLOCK_SIZE = 128
_SHARED_PARALLELISM_CONTEXTS: dict = {}


def _graphs_flag() -> str:
    # renamed between the 0.4.0 tag (cuda) and main (accelerator)
    names = {f.name for f in dataclasses.fields(TrainingConfig)}
    return "disable_accelerator_graphs" if "disable_accelerator_graphs" in names else "disable_cuda_graphs"


# TorchTitan after the 0.4.0 tag moved the FSDP options into a storage-sharding config, the dtypes into
# PrecisionConfig (a new TrainingEngine argument) and the context length out of TrainingConfig. These helpers build
# the configs for whichever layout is installed.


def _parallelism_config(*, reshard_after_forward: str, **kwargs) -> ParallelismConfig:
    if "storage_sharding" in {f.name for f in dataclasses.fields(ParallelismConfig)}:
        from torchtitan.distributed.storage_sharding import FullyShardConfig

        storage = FullyShardConfig(reshard_after_forward=reshard_after_forward)
        return ParallelismConfig(storage_sharding=storage, **kwargs)
    return ParallelismConfig(fsdp_reshard_after_forward=reshard_after_forward, **kwargs)


def _training_config(*, seq_len: int, steps: int) -> TrainingConfig:
    kwargs = {"num_tokens_per_microbatch_per_dp_rank": seq_len, "steps": steps, _graphs_flag(): True}
    if "max_context_length" in {f.name for f in dataclasses.fields(TrainingConfig)}:
        kwargs["max_context_length"] = seq_len  # main reads it from the model config, which already has it
    return TrainingConfig(**kwargs)


def _training_engine_kwargs() -> dict:
    """``precision`` for TrainingEngine on main; the 0.4.0 tag keeps the same defaults in TrainingConfig."""
    if "precision" not in inspect.signature(TrainingEngine.__init__).parameters:
        return {}
    from torchtitan.config import PrecisionConfig

    return {"precision": PrecisionConfig()}


class TorchTitanXPUV04Engine(BaseEngine):
    """verl engine on TorchTitan >= 0.4 ``TrainingEngine`` (FSDP2, HSDP, TP, CP, PP, LoRA; flex attention)."""

    _lora: Optional[dict] = None  # torchtitan_xpu_v04_lora.lora_settings, None without LoRA
    _pp: Optional[pp_utils.PipelineComm] = None  # set by initialize() under pipeline parallelism
    _pp_tied: bool = False
    _tied_group = None
    _lora_hf: dict = {}  # TorchTitan base weight key -> (weight, lora_a, lora_b), refreshed on every export

    def __init__(
        self,
        model_config: HFModelConfig,
        engine_config: TorchtitanEngineConfig,
        optimizer_config: TorchtitanOptimizerConfig,
        checkpoint_config: CheckpointConfig,
    ):
        super().__init__()
        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config

        if not self.model_config.use_remove_padding or not self.engine_config.use_remove_padding:
            raise ValueError("The TorchTitan engine only supports `use_remove_padding=True`.")
        self._lora = lora_utils.lora_settings(self.model_config)
        attn_type = self.engine_config.attn_type
        if attn_type in _CUDA_ONLY_ATTN_TYPES:
            logger.warning("torchtitan attn_type=%s on XPU: %s", attn_type, _CUDA_ONLY_ATTN_TYPES[attn_type])
        pp_size = self.engine_config.pipeline_parallel_size
        if pp_size > 1:
            pp_utils.disable_per_edge_p2p()
            if pp_utils.allow_schedule_without_metadata_cleanup():
                logger.info("no-op register_post_metadata_inference_cleanup for TorchTitan's unused schedule")

        _maybe_disable_flex_autotune()

        ec = self.engine_config
        reshard = ec.reshard_after_forward
        if isinstance(reshard, bool):
            reshard = "always" if reshard else "never"
        parallelism = _parallelism_config(
            reshard_after_forward=reshard,
            data_parallel_replicate_degree=ec.data_parallel_replicate_size,
            data_parallel_shard_degree=ec.data_parallel_shard_size,
            tensor_parallel_degree=ec.tensor_parallel_size,
            enable_sequence_parallel=ec.tensor_parallel_size > 1,
            context_parallel_degree=1,  # set below, after the model config exists (CP needs a transform)
            expert_parallel_degree=ec.expert_parallel_size,
            pipeline_parallel_degree=ec.pipeline_parallel_size,
            # TorchTitan builds a schedule this engine does not run (see torchtitan_xpu_v04_pp); it only has to be valid
            num_pp_microbatches=max(1, ec.pipeline_parallel_size),
        )
        # TorchTitan 0.4 keeps one RoPE cache of [seq_len, 2 * head_dim] fp32 PER LAYER. At the model's full context
        # (40960 for Qwen3) that is 1.1 GiB per model on every rank (28 layers), twice with the ref model, and it
        # is not sharded. Cap it unless the user sets engine.max_seq_len; prepare_model_inputs checks the bound.
        model_cfg, seq_len = build_torchtitan_model_config(
            self.model_config.hf_config, parallelism=parallelism, max_seq_len=ec.max_seq_len, attn_type=attn_type
        )
        _disable_moe_aux_loss(model_cfg)
        # TorchTitan rejects weight tying under PP; see torchtitan_xpu_v04_pp for how the tie is kept
        self._pp_tied = ec.pipeline_parallel_size > 1 and bool(getattr(model_cfg, "enable_weight_tying", False))
        if self._pp_tied:
            model_cfg.enable_weight_tying = False
        if ec.context_parallel_size > 1:
            model_cfg = self._apply_context_parallel(model_cfg)
            parallelism.context_parallel_degree = ec.context_parallel_size
            parallelism.context_parallel_load_balancer = _cp_load_balancer_config()
        if self._lora is not None:
            model_cfg = lora_utils.apply_lora(model_cfg, self._lora)  # after CP, which TorchTitan requires
        self._seq_len = seq_len

        if ec.pad_to_length and ec.pad_to_length_bucket > seq_len:
            raise ValueError(
                f"pad_to_length_bucket ({ec.pad_to_length_bucket}) must not exceed the RoPE cache length ({seq_len}); "
                "raise engine.max_seq_len or lower the bucket"
            )

        oc = self.optimizer_config
        total_steps = oc.total_training_steps
        warmup = oc.lr_warmup_steps
        if warmup is None or warmup <= 0:
            warmup = int(oc.lr_warmup_steps_ratio * total_steps)
        optim_cfg = Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[
                    AdamW.Config(
                        pattern=r".*",
                        lr=oc.lr,
                        eps=oc.eps,
                        betas=(oc.betas[0], oc.betas[1]),
                        weight_decay=oc.weight_decay,
                    )
                ]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=warmup, decay_type=oc.decay_type, min_lr_factor=oc.min_lr_factor
            ),
            max_norm=getattr(oc, "clip_grad", 1.0) or 1.0,
        )
        remat = {
            "selective": DefaultActivationRematConfig,
            "full": FullActivationRematConfig,
            "none": lambda: None,
        }[ec.activation_checkpoint]()

        cfg = TrainingEngine.Config(
            optim=optim_cfg,
            training=_training_config(seq_len=seq_len, steps=max(int(total_steps), 1)),
            parallelism=parallelism,
            checkpointer=CheckpointManager.Config(
                interval=1,  # verl decides when to save; the default (500) silently skips every other step
                initial_load_in_hf=True,
                initial_load_model_only=True,
                initial_load_path=model_config.path,
            ),
            activation_remat=remat,
            loss=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model_cfg)),
        )
        self.config = cfg
        self.engine = TrainingEngine(
            cfg,
            model_config=model_cfg,
            max_num_documents=None,
            **_training_engine_kwargs(),
            output_dir=os.path.join(tempfile.gettempdir(), "verl_torchtitan_v04"),
        )
        # The actor and ref engines live in one process. Each TrainingEngine builds its own device meshes,
        # and the second one then fails fully_shard's "same mesh object" check when world size > 1, so
        # engines with identical parallel degrees share the first engine's ParallelismContext.
        key = (
            ec.data_parallel_shard_size,
            ec.data_parallel_replicate_size,
            ec.tensor_parallel_size,
            ec.context_parallel_size,
            ec.pipeline_parallel_size,
            ec.expert_parallel_size,
        )
        shared = _SHARED_PARALLELISM_CONTEXTS.get(key)
        if shared is None:
            _SHARED_PARALLELISM_CONTEXTS[key] = self.engine.parallelism_context
        else:
            # on main FSDP reads its options from the context; keep this engine's (same meshes, shallow copy)
            own = getattr(self.engine.parallelism_context, "storage_sharding", None)
            if own is not None and own != shared.storage_sharding:
                shared = copy.copy(shared)
                shared.storage_sharding = own
            self.engine.parallelism_context = shared
        self.parallelism_context = self.engine.parallelism_context
        self.device = self.engine.device

        # verl only runs its per-dp-rank metric gather when get_data_parallel_group() is not None. With dp == 1
        # but world > 1 (pure CP or TP) there is no dp mesh, so hand verl a group holding just this rank.
        # new_group is collective: every rank creates every singleton group, in the same order.
        self._dp_singleton_group = None
        if (
            torch.distributed.get_world_size() > 1
            and self.get_data_parallel_size() == 1
            and self._get_data_parallel_mesh() is None
        ):
            singles = [torch.distributed.new_group([r]) for r in range(torch.distributed.get_world_size())]
            self._dp_singleton_group = singles[torch.distributed.get_rank()]

        # verl multiplies each rank's loss by the data-parallel size and expects averaged gradients; TorchTitan sums
        # them. With a shard axis FSDP does the division (applied after initialize(), which runs parallelize()).
        # Without one, FSDP2 under force_sum_reduction divides twice, so scale the loss instead.
        self._dp_division_pending = ec.data_parallel_shard_size > 1
        self._loss_scale = 1.0 if self._dp_division_pending else 1.0 / self.get_data_parallel_size()

        if ec.full_determinism:
            enable_full_determinism(seed=ec.seed)

        self._saved_checkpoints: list[str] = []
        self._is_offload_param = ec.param_offload
        self._is_offload_optimizer = ec.optimizer_offload

    @staticmethod
    def _apply_context_parallel(model_cfg):
        """Swap the flex inner attention for its all-gather-KV context-parallel version."""
        from torchtitan.config.transform import ContextParallelTransform
        from torchtitan.config.transform.apply import transform_model_config_
        from torchtitan.models.common.attention import FlexInnerAttention
        from torchtitan.models.common.attention.cp_attention import AllGatherKVFlexInnerAttention

        return transform_model_config_(
            model_cfg,
            [ContextParallelTransform(inner_attention_map={FlexInnerAttention: AllGatherKVFlexInnerAttention})],
        )

    # ---- properties / meshes -------------------------------------------------------------------------------
    @property
    def is_param_offload_enabled(self) -> bool:
        return self._is_offload_param

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return self._is_offload_optimizer

    @property
    def module(self):
        return self.engine.model_parts

    def is_mp_src_rank_with_outputs(self):
        pc = self.parallelism_context
        is_collect = True
        for axis in ("tp", "cp"):
            mesh = pc.get_optional_mesh(axis)
            if mesh is not None:
                is_collect = is_collect and (mesh.get_local_rank() == 0)
        pp_mesh = pc.get_optional_mesh("pp")
        if pp_mesh is not None:  # outputs exist on the last stage only
            is_collect = is_collect and (pp_mesh.get_local_rank() == pp_mesh.size() - 1)
        return is_collect

    def initialize(self):
        """Build, parallelize and load the model (TrainingEngine.initialize), then apply the XPU workarounds."""
        self.engine.initialize(hf_assets_path=self.model_config.path)
        self.checkpointer = self.engine.checkpointer
        parts = self.module
        self._pp = None
        if self.parallelism_context.pp_enabled:
            assert len(parts) == 1, "one pipeline stage per rank"
            self._pp = pp_utils.PipelineComm(self.parallelism_context.get_mesh("pp"), self.device)
        inner_adapter = self.checkpointer.sd_adapter
        if self._pp_tied and self._pp.is_last:
            self.checkpointer.sd_adapter = pp_utils.TiedLastStageAdapter(inner_adapter)
        try:
            self.checkpointer.load()  # initial HF weights; LoRA adapters keep their init (B = 0)
        finally:
            self.checkpointer.sd_adapter = inner_adapter
        self._tied_group = None
        if self._pp_tied:
            self._tied_group = pp_utils.tied_embedding_group(self._pp)
            if self._tied_group is not None:
                pp_utils.check_tied_shards(parts[0], self._pp, self._tied_group)
        if self._lora is not None:
            n = lora_utils.check_lora_model(parts, self._lora)
            logger.info("LoRA rank=%d alpha=%s on %d projection(s)", self._lora["rank"], self._lora["alpha"], n)
            if self._lora["adapter_path"]:
                loaded = lora_utils.load_adapter(
                    parts, self.engine.state_dict_adapter, self._lora, self._lora["adapter_path"]
                )
                logger.info("Loaded %d LoRA tensors from %s", loaded, self._lora["adapter_path"])
        logger.info(
            "Enabled force_sum_reduction_for_comms on %d FSDP module(s) for XPU",
            _force_sum_reduction_on_all_fsdp_modules(parts),
        )
        logger.info(
            "Registered the q/k/v dtype alignment hook on %d FlexAttention module(s)", _register_qkv_dtype_hooks(parts)
        )
        assert len(parts) == 1
        tp_mesh = self.parallelism_context.get_optional_mesh("tp")
        self._log_prob_head = None
        if parts[0].lm_head is not None:  # every rank without PP, the last stage with it
            self._log_prob_head = _ChunkedLogProbHead(
                parts[0].lm_head.forward, tp_group=None if tp_mesh is None else tp_mesh.get_group()
            )
            parts[0].lm_head.forward = self._log_prob_head
        if self._dp_division_pending:
            dp_size = self.get_data_parallel_size()
            for part in parts:
                enable_fsdp_gradient_division(part, dp_size)

        # verl bypasses torchtitan's trainer, so mirror what init_distributed does for autograd threading.
        torch.autograd.set_multithreading_enabled(False)

        if not self.engine_config.forward_only:
            self.optimizer = self.engine.optim.optimizers
            self.lr_scheduler = self.engine.optim.lr_schedulers
        else:
            self.optimizer = None
            self.lr_scheduler = None
        self.to(
            device="cpu",
            model=self._is_offload_param,
            optimizer=self._is_offload_optimizer,
            grad=self._is_offload_param,
        )
        _memlog(self, "after initialize")

    def train_mode(self, **kwargs):
        return _EngineCtx(self, "train", **kwargs)

    def eval_mode(self, **kwargs):
        return _EngineCtx(self, "eval", **kwargs)

    def get_data_parallel_size(self):
        return self.engine_config.data_parallel_shard_size * self.engine_config.data_parallel_replicate_size

    def _get_data_parallel_mesh(self):
        # the combined data-parallel axis is "dp" on the 0.4.0 tag and "batch" on main
        for axis in ("batch", "dp"):
            try:
                return self.parallelism_context.get_optional_mesh(axis)
            except ValueError:
                continue
        return None

    def get_data_parallel_rank(self):
        mesh = self._get_data_parallel_mesh()
        return 0 if mesh is None else mesh.get_local_rank()

    def get_data_parallel_group(self):
        mesh = self._get_data_parallel_mesh()
        if mesh is not None:
            return mesh.get_group()
        if self._dp_singleton_group is not None:
            return self._dp_singleton_group
        if torch.distributed.get_world_size() == self.get_data_parallel_size():
            return torch.distributed.group.WORLD
        return None

    def get_model_parallel_group(self):
        raise NotImplementedError

    def disable_adapter(self):
        """Base-model forward (verl computes ref log-probs on the LoRA actor this way)."""
        if self._lora is None:
            return nullcontext()
        return lora_utils.adapters_disabled(self.module)

    def get_context_parallel_group(self):
        mesh = self.parallelism_context.get_optional_mesh("cp")
        return None if mesh is None else mesh.get_group()

    def _get_packed_pad_size(self, packed_length: int) -> int:
        alignment = self.engine_config.pad_to_length_bucket if self.engine_config.pad_to_length else 1
        pc = self.parallelism_context
        if pc.cp_enabled:
            # the all-gather-KV flex CP path needs the packed length divisible by cp * the flex Q block size (128)
            alignment = math.lcm(alignment, pc.cp * _FLEX_Q_BLOCK_SIZE)
        if pc.sp_enabled:
            alignment = math.lcm(alignment, pc.tp)
        # below 128 query tokens PyTorch switches flex attention to its decode kernel, whose default tile does not
        # fit the 128-token mask blocks and fails to compile
        target = max(packed_length, _FLEX_Q_BLOCK_SIZE)
        return ceildiv(target, alignment) * alignment - packed_length

    def _gather_context_parallel(self, tensor: torch.Tensor) -> torch.Tensor:
        return ContextParallelGather.apply(tensor, self.get_context_parallel_group())

    # ---- forward / backward --------------------------------------------------------------------------------
    def forward_backward_batch(self, data: TensorDict, loss_function: Callable, forward_only=False):
        tu.assign_non_tensor(data, sp_size=self.engine_config.tensor_parallel_size)

        batch_num_tokens = data["loss_mask"].sum().to(get_device_id())
        dp_group = self.get_data_parallel_group()
        if dp_group is not None:
            torch.distributed.all_reduce(batch_num_tokens, op=torch.distributed.ReduceOp.SUM, group=dp_group)
        tu.assign_non_tensor(data, batch_num_tokens=batch_num_tokens.item())
        tu.assign_non_tensor(data, dp_size=self.get_data_parallel_size())

        micro_batches, indices = prepare_micro_batches(
            data=data, dp_group=self.get_data_parallel_group(), same_micro_num_in_dp=True
        )
        if getattr(self, "_pp", None) is not None:
            output_lst = self._pp_forward_backward(micro_batches, loss_function, forward_only)
            if not self._pp.is_last:
                return {}
            return postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)
        output_lst = []
        ctx = torch.no_grad() if forward_only else nullcontext()
        for idx, micro_batch in enumerate(micro_batches):
            with self.parallelism_context.activate_spmd(), ctx, torch.profiler.record_function(f"micro_batch{idx}"):
                loss, output = self.forward_step(micro_batch, loss_function=loss_function, forward_only=forward_only)
                if not forward_only:
                    (loss * self._loss_scale).backward()
            output_lst.append(output)
        _memlog(self, f"after forward_backward_batch(forward_only={forward_only}, n_micro={len(micro_batches)})")
        return postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)

    def _pp_forward_backward(self, micro_batches, loss_function, forward_only) -> list:
        """Run the micro-batches through this pipeline stage (schedule and communication: torchtitan_xpu_v04_pp)."""
        pp = self._pp
        output_lst: list = []

        def forward(idx, h_in):
            grad_ctx = torch.no_grad() if forward_only else nullcontext()
            with self.parallelism_context.activate_spmd(), grad_ctx, torch.profiler.record_function(f"pp_fwd{idx}"):
                micro_batch = micro_batches[idx].to(get_device_id())
                inputs, model_kwargs, output_args = self.prepare_model_inputs(micro_batch)
                if h_in is not None:
                    if not forward_only:
                        h_in.requires_grad_(True)
                    inputs = h_in
                if not pp.is_last:
                    return self.module[0](inputs, **model_kwargs)
                log_probs, entropy = self.model_forward_step(
                    inputs=inputs,
                    model_kwargs=model_kwargs,
                    labels=output_args["labels"],
                    temperature=micro_batch["temperature"],
                    calculate_entropy=tu.get_non_tensor_data(data=micro_batch, key="calculate_entropy", default=False),
                )
                model_output = self.prepare_model_outputs(log_probs, entropy, output_args, micro_batch)
                if loss_function is not None:
                    loss, metrics = loss_function(
                        model_output=model_output, data=micro_batch, dp_group=self.get_data_parallel_group()
                    )
                else:
                    assert forward_only, "forward_only must be True when loss_function is None"
                    loss, metrics = torch.tensor(1.0, device=get_device_name()), {}
                output_lst.append(
                    {"model_output": detach_tree(model_output), "loss": loss.detach().item(), "metrics": metrics}
                )
                return loss

        def backward(idx, h_in, out, grad):
            with self.parallelism_context.activate_spmd(), torch.profiler.record_function(f"pp_bwd{idx}"):
                if pp.is_last:
                    (out * self._loss_scale).backward()
                else:
                    out.backward(grad)
            return None if h_in is None else h_in.grad

        pp_utils.run_schedule(pp, len(micro_batches), forward, backward, forward_only=forward_only)
        _memlog(self, f"after pp forward_backward(forward_only={forward_only}, n_micro={len(micro_batches)})")
        return output_lst

    def prepare_model_inputs(self, micro_batch: TensorDict):
        pad_mode = tu.get_non_tensor_data(data=micro_batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)
        assert pad_mode == DatasetPadMode.NO_PADDING, f"pad_mode {pad_mode} not supported"

        input_ids = micro_batch["input_ids"].values()  # [T]
        position_ids = micro_batch["position_ids"].values()
        if position_ids.dim() != 1:
            raise NotImplementedError("multi-dimensional position ids (mrope) are not supported by this engine")
        labels = torch.roll(input_ids, shifts=-1, dims=0)
        if int(position_ids.max()) >= self._seq_len:
            raise ValueError(
                f"a sequence position ({int(position_ids.max())}) exceeds the RoPE cache length {self._seq_len}; "
                "set actor_rollout_ref.actor.torchtitan.max_seq_len (and the ref's) to at least prompt + response"
            )
        pad_size = self._get_packed_pad_size(input_ids.size(-1))
        if pad_size:
            input_ids = torch.nn.functional.pad(input_ids, (0, pad_size), value=0)
            labels = torch.nn.functional.pad(labels, (0, pad_size), value=0)
            # padding positions restart from 0 so they form their own throw-away document
            position_ids = torch.cat(
                [position_ids, torch.arange(pad_size, device=position_ids.device, dtype=position_ids.dtype)]
            )
        padding_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        if pad_size:
            padding_mask[-pad_size:] = True

        input_dict = {"input": input_ids, "labels": labels, "positions": position_ids, "padding_mask": padding_mask}
        parallelism = self.config.parallelism
        if self.parallelism_context.cp_enabled and parallelism.context_parallel_load_balancer is not None:
            # permuted and CP-sharded together with the labels, so it records where each local token came from
            input_dict["loss_kwargs"] = {"token_index": torch.arange(input_ids.size(-1), device=input_ids.device)}
        inputs, labels, model_kwargs, loss_kwargs = self.module[0].preprocess_inputs(
            input_dict,
            parallelism_context=self.parallelism_context,
            parallelism=self.config.parallelism,
            max_num_documents=None,
        )
        output_args = {"pad_size": pad_size, "labels": labels, "token_index": loss_kwargs.get("token_index")}
        return inputs, model_kwargs, output_args

    def model_forward_step(self, *, inputs, model_kwargs, labels, temperature, calculate_entropy):
        """Run the model; the LM head returns (log_probs [T], entropy [T] or None) for this rank's tokens."""
        if isinstance(temperature, torch.Tensor) and temperature.numel() > 1:
            raise NotImplementedError("per-sample temperature is not supported by the TorchTitan engine")
        self._log_prob_head.request = (labels.reshape(-1), temperature, calculate_entropy)
        try:
            return self.module[0](inputs, **model_kwargs)
        finally:
            self._log_prob_head.request = None

    def prepare_model_outputs(self, log_probs, entropy, output_args, micro_batch: TensorDict):
        calculate_entropy = entropy is not None
        cu_seqlens = micro_batch["input_ids"].offsets()
        if self.parallelism_context.cp_enabled:
            log_probs = self._gather_context_parallel(log_probs)
            if calculate_entropy:
                entropy = self._gather_context_parallel(entropy)
            if output_args.get("token_index") is not None:  # a load balancer reordered the tokens
                token_index = self._gather_context_parallel(output_args["token_index"])
                log_probs = _restore_token_order(log_probs, token_index)
                if calculate_entropy:
                    entropy = _restore_token_order(entropy, token_index)
        pad_size = output_args["pad_size"]
        if pad_size:
            log_probs = log_probs[:-pad_size]
            if calculate_entropy:
                entropy = entropy[:-pad_size]
        out = {"log_probs": torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)}
        if calculate_entropy:
            out["entropy"] = torch.nested.nested_tensor_from_jagged(entropy, cu_seqlens)
        return out

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only):
        device_name = get_device_name()
        micro_batch = micro_batch.to(get_device_id())
        inputs, model_kwargs, output_args = self.prepare_model_inputs(micro_batch)
        # no torch.autocast: torchtitan 0.4 linears reject it (inplace_wgrad_accum); FSDP mixed precision applies
        with nullcontext():
            log_probs, entropy = self.model_forward_step(
                inputs=inputs,
                model_kwargs=model_kwargs,
                labels=output_args["labels"],
                temperature=micro_batch["temperature"],
                calculate_entropy=tu.get_non_tensor_data(data=micro_batch, key="calculate_entropy", default=False),
            )
            model_output = self.prepare_model_outputs(log_probs, entropy, output_args, micro_batch)
            if loss_function is not None:
                loss, metrics = loss_function(
                    model_output=model_output, data=micro_batch, dp_group=self.get_data_parallel_group()
                )
            else:
                assert forward_only, "forward_only must be True when loss_function is None"
                loss = torch.tensor(1.0, device=device_name)
                metrics = {}
            output = {"model_output": detach_tree(model_output), "loss": loss.detach().item(), "metrics": metrics}
            return loss, output

    # ---- optimizer -----------------------------------------------------------------------------------------
    def optimizer_zero_grad(self):
        self.engine.optim.zero_grad()

    def optimizer_step(self):
        optim = self.engine.optim
        if getattr(self, "_tied_group", None) is not None:
            pp_utils.sum_tied_grads(self.module[0], self._pp, self._tied_group)
        grad_norm = optim.gradient_clipper.clip_grad_norm_(
            optim.parameters, optim.config.max_norm, parallelism_context=self.parallelism_context
        )
        if not torch.isfinite(grad_norm):
            logger.warning("grad_norm is not finite: %s", grad_norm)
            optim.zero_grad()
        else:
            optim.optimizers.step()
        if getattr(self, "_tied_group", None) is not None:
            pp_utils.check_tied(self.module[0], self._pp, "weight")
        _memlog(self, "after optimizer_step")
        return grad_norm.item()

    def lr_scheduler_step(self):
        self.lr_scheduler.step()
        sched = self.lr_scheduler.schedulers[0]
        lrs = sched.get_last_host_lrs() if hasattr(sched, "get_last_host_lrs") else sched.get_last_lr()
        return float(lrs[0])

    # ---- offload / checkpoint ------------------------------------------------------------------------------
    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        super().to(device=device, model=model, optimizer=optimizer, grad=grad)
        device_name = get_device_name()
        assert device in (device_name, "cpu")
        # TorchTitan's container keeps no state of its own; verl's offload helper has to see each inner optimizer
        optimizers = self.optimizer.optimizers if optimizer and self.optimizer is not None else []
        if device == device_name:
            if model:
                for m in self.module:
                    load_fsdp_model_to_gpu(m)
            for opt in optimizers:
                load_fsdp_optimizer(opt, get_device_id())
        else:
            if model:
                self._drop_checkpointer_cache()
                for m in self.module:
                    offload_fsdp_model_to_cpu(m)
            for opt in optimizers:
                offload_fsdp_optimizer(opt)
            if optimizers:
                # the helper copies without blocking; finish the copies before anything reads or frees them
                torch.xpu.synchronize()
                torch.xpu.empty_cache()
            _memlog(self, f"after to(cpu, model={model}, optimizer={optimizer})")

    def _drop_checkpointer_cache(self) -> None:
        """Release the checkpointer's cached state dict, which would keep the device copy of offloaded weights alive.

        ``ModelWrapper.state_dict()`` refills missing entries, so the next save rebuilds it.
        """
        model_state = self.checkpointer.states.get("model")
        if model_state is not None and hasattr(model_state, "cached_state_dict"):
            model_state.cached_state_dict = {}

    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None, **kwargs):
        self.to(
            device=get_device_name(),
            model=self._is_offload_param,
            optimizer=self._is_offload_optimizer,
            grad=self._is_offload_param,
        )
        folder = os.path.dirname(local_path)
        self.checkpointer.folder = folder
        if not self.checkpointer.save(curr_step=global_step):
            raise RuntimeError(f"TorchTitan did not write the checkpoint for step {global_step} under {folder}")
        torch.distributed.barrier()
        self._prune_checkpoints(os.path.join(folder, f"step-{global_step}"), max_ckpt_to_keep)
        self.to(
            device="cpu",
            model=self._is_offload_param,
            optimizer=self._is_offload_optimizer,
            grad=self._is_offload_param,
        )

    def _prune_checkpoints(self, new_path: str, max_ckpt_to_keep: Optional[int]) -> None:
        """Delete this run's oldest checkpoints; TorchTitan prunes inside one folder and verl uses one per step."""
        if new_path not in self._saved_checkpoints:
            self._saved_checkpoints.append(new_path)
        if not max_ckpt_to_keep or max_ckpt_to_keep <= 0:
            return
        stale = self._saved_checkpoints[:-max_ckpt_to_keep]
        self._saved_checkpoints = self._saved_checkpoints[-max_ckpt_to_keep:]
        if torch.distributed.get_rank() == 0:
            for path in stale:
                shutil.rmtree(path, ignore_errors=True)

    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=True, **kwargs):
        self.to(
            device=get_device_name(),
            model=self._is_offload_param,
            optimizer=self._is_offload_optimizer,
            grad=self._is_offload_param,
        )
        self.checkpointer.folder = os.path.dirname(local_path)
        match = re.search(r"global_step_(\d+)", local_path)
        self.checkpointer.load(step=int(match.group(1)) if match else -1)
        torch.distributed.barrier()
        self.to(
            device="cpu",
            model=self._is_offload_param,
            optimizer=self._is_offload_optimizer,
            grad=self._is_offload_param,
        )

    # ---- weight export for rollout -------------------------------------------------------------------------
    def _to_hf_named_params(self, params: dict[str, Any]) -> dict[str, Any]:
        adapter = self.engine.state_dict_adapter
        if adapter is not None:
            params = adapter.to_hf(params)
        if self._pp_tied:
            if self._pp.is_first:
                params.pop("lm_head.weight", None)  # the last stage sends its own, identical, copy
        elif "model.embed_tokens.weight" in params and "lm_head.weight" not in params:
            params["lm_head.weight"] = params["model.embed_tokens.weight"]
        return params

    def _hf_named_state(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """(HF-named dense params, expert stacks under their torchtitan names), usually as DTensors."""
        for m in self.module:
            load_fsdp_model_to_gpu(m)
        params = {}
        for m in self.module:
            params.update(m.state_dict())
        if self._is_offload_param:
            for m in self.module:
                offload_fsdp_model_to_cpu(m)
        lora_state = lora_utils.split_lora_state(params) if self._lora is not None else {}
        # to_hf names only the experts in this rank's shard, so gather each expert stack before converting it
        experts = {name: params.pop(name) for name in list(params) if ".routed_experts." in name}
        # adapted weights are converted one at a time at export (merged, or as the base for a vLLM LoRA)
        self._lora_hf = {k: (params.pop(k), a, b) for k, (a, b) in lora_state.items()}
        dense = self._to_hf_named_params(params)
        params.clear()
        return dense, experts

    def _iter_hf_experts(self, experts: dict[str, Any], device):
        """(HF name, full bf16 weight) per expert, gathering one stack at a time (the peak allocation here)."""
        for name, stack in experts.items():
            full = stack.to(device, non_blocking=True)
            if isinstance(full, DTensor):
                full = full.full_tensor()
            for hf_name, weight in self.engine.state_dict_adapter.to_hf({name: full.to(torch.bfloat16)}).items():
                yield hf_name, weight.clone()
            del full

    def _lora_mode(self, base_sync_done: bool) -> Optional[str]:
        """None (no LoRA), "merged", "base" (base weights for a LoRA rollout) or "adapter"."""
        if self._lora is None:
            return None
        if self._lora["merge"]:
            return "merged"
        return "adapter" if base_sync_done else "base"

    def _peft_config(self, mode: Optional[str]):
        if mode in ("base", "adapter"):
            return lora_utils.peft_config_dict(self._lora, self.model_config.path)
        return None

    def _iter_lora_weights(self, merged: bool, device):
        """HF weights of the adapted projections: ``W + alpha / r * B @ A`` when merged, else ``W``."""
        adapter = self.engine.state_dict_adapter
        for key, (w, a, b) in self._lora_hf.items():
            if merged:
                full = lora_utils.merged_weight(w, a, b, self._lora["scaling"], device)
            else:
                full = lora_utils._full(w, device).to(torch.bfloat16)
            yield from lora_utils.hf_parts(adapter, key, full).items()

    def get_per_tensor_param(self, layered_summon=False, base_sync_done=False, **kwargs):
        """Full HF weights. Under LoRA: merged (model.lora.merge), or the base / the adapter for a vLLM LoRA."""
        _memlog(self, "get_per_tensor_param start")
        dense, experts = self._hf_named_state()
        device = get_device_id()
        mode = self._lora_mode(base_sync_done)

        if mode == "adapter":
            dense.clear()
            experts.clear()
            lora_state = {k: (a, b) for k, (_, a, b) in self._lora_hf.items()}
            gen = lora_utils.iter_adapter_tensors(self.engine.state_dict_adapter, lora_state, device)
            if getattr(self, "_pp", None) is not None:
                gen = self._pp.stream(gen)
            return gen, self._peft_config(mode)

        def _gen():
            for name, param in dense.items():
                if isinstance(param, DTensor):
                    yield name, param.to(device, non_blocking=True).full_tensor().to(torch.bfloat16, non_blocking=True)
                else:
                    yield name, param
            yield from self._iter_lora_weights(mode == "merged", device)
            yield from self._iter_hf_experts(experts, device)

        gen = _gen()
        if getattr(self, "_pp", None) is not None:  # every rank's rollout needs every stage's weights
            gen = self._pp.stream(gen)
        return gen, self._peft_config(mode)

    def get_per_tensor_param_shard(self, **kwargs):
        """Yield ``(hf_name, local_flat_shard, ShardSpec)``, in the same order on every rank.

        Dense params stay sharded when the shard is a plain dim-0 block. The others (see ``_needs_gather``; they
        occur under TP) are gathered, since consumers take flat-contiguous blocks only. MoE experts are gathered and
        exported per HF tensor. TorchTitan's adapter itself replicates its fused QKV weight before splitting it.
        """
        from verl.workers.engine.spec import ShardSpec

        if getattr(self, "_pp", None) is not None:
            raise NotImplementedError("sharded weight export is not supported with pipeline parallelism")
        if self._lora is not None and not self._lora["merge"]:
            raise NotImplementedError(
                "sharded weight export under LoRA sends merged weights only: "
                "set actor_rollout_ref.model.lora.merge=True"
            )
        dense, experts = self._hf_named_state()
        device = get_device_id()

        def _wire(tensor):
            return tensor.to(torch.bfloat16, non_blocking=True) if tensor.is_floating_point() else tensor

        def _gen():
            for name, param in dense.items():
                param = param.to(device, non_blocking=True)
                if isinstance(param, DTensor) and _needs_gather(param):
                    param = param.full_tensor()
                local = param.to_local() if isinstance(param, DTensor) else param
                yield name, _wire(local).reshape(-1), ShardSpec.from_param(param)
            for name, weight in self._iter_lora_weights(True, device):  # merged, gathered in full
                yield name, weight.reshape(-1), ShardSpec(full_shape=tuple(weight.shape))
            for name, weight in self._iter_hf_experts(experts, device):
                yield name, weight.reshape(-1), ShardSpec(full_shape=tuple(weight.shape))

        return _gen(), None

    def get_per_tensor_param_delta_shard(self, **kwargs):
        """Changed elements since the previous export, in HF coordinates; needs ``prime_delta_snapshots`` first."""
        from verl.workers.engine.utils import _hf_entry_identity, hf_delta_export

        self._delta_shard_snap = getattr(self, "_delta_shard_snap", {})
        gen, _ = self.get_per_tensor_param_shard()
        return hf_delta_export(gen, self._delta_shard_snap, _hf_entry_identity), None


class _EngineCtx(BaseEngineCtx):
    def __init__(self, engine: TorchTitanXPUV04Engine, mode: str, **kwargs):
        super().__init__(engine=engine, mode=mode, **kwargs)

    def __enter__(self):
        super().__enter__()
        for m in self.engine.module:
            m.train() if self.mode == "train" else m.eval()

    def __exit__(self, exc_type, exc_value, traceback):
        if self.mode == "eval":
            # not only for data_parallel_shard_size > 1: FSDP also shards over the CP axis
            for m in self.engine.module:
                _reshard_all_fsdp_modules(m)
        elif self.zero_grad_on_exit or exc_type is not None:
            self.engine.optimizer_zero_grad()
        super().__exit__(exc_type, exc_value, traceback)


@EngineRegistry.register(model_type="language_model", backend="torchtitan", device="xpu", vendor="intel")
class TorchTitanXPUV04EngineWithLMHead(TorchTitanXPUV04Engine):
    """TorchTitan >= 0.4 engine with an LM head, for Intel XPU."""
