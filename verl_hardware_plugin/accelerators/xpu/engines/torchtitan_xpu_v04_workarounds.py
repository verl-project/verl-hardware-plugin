# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Workarounds the TorchTitan >= 0.4 XPU engine applies for bugs in other projects.

Everything here exists only because of a problem outside this plugin; each function says when it can be deleted.
The verl to TorchTitan glue is in ``torchtitan_xpu_v04`` and the pipeline-parallel workarounds are in
``torchtitan_xpu_v04_pp``. See ``docs/accelerators/xpu/torchtitan_engine_map.md`` for the full map.

| Function                                  | Bug                                          | Owner         | Delete when                  |
|-------------------------------------------|----------------------------------------------|---------------|------------------------------|
| ``_force_sum_reduction_on_all_fsdp_modules`` | oneCCL aborts on ``ReduceOp.AVG``          | oneCCL        | oneCCL supports AVG          |
| ``_single_divide_on_singleton_groups``    | FSDP2 divides a one-rank group twice (SUM)   | PyTorch FSDP2 | torch has pytorch#203693     |
| ``_register_qkv_dtype_hooks``             | q/k dtype differs from v in flex attention   | not investigated | not investigated          |
| ``_maybe_disable_flex_autotune``          | max-autotune makes the first step very slow  | not investigated | not investigated          |
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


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
