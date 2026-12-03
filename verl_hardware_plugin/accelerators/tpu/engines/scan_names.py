# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Parameter names under TorchTitan's scan over layers (``compile.use_scan_layers``).

With scan, ``named_parameters()`` reports one stacked ``[num_cycles, ...]`` parameter per weight kind and cycle
position under ``layer_stacks`` (``layer_stacks.p3__moe__router__gate__weight`` holds every 4th layer's
``moe.router.gate.weight``), while ``state_dict()`` / ``load_state_dict()`` keep the per-layer ``layers.<i>.*`` keys
as views onto the stacks' rows. Everything the plugin keys on per-layer names must go through ``state_dict()`` (weight
export, HF load) or these helpers (regexes over ``named_parameters()``). Kept free of verl / torchtitan imports.
"""

from __future__ import annotations

from typing import Any

# TorchTitan scan over layers (``compile.use_scan_layers``): ``named_parameters()`` reports one stacked parameter per
# weight kind (and cycle position) under this module, e.g. ``layer_stacks.p3__moe__router__gate__weight`` for every
# 4th layer's ``moe.router.gate.weight``. ``state_dict()`` still returns the per-layer ``layers.<i>.*`` keys.
SCAN_STACK_PREFIX = "layer_stacks."


def is_scan_stack_param_name(name: str) -> bool:
    """Whether ``name`` (from ``named_parameters()``) is a TorchTitan scan layer stack."""
    return name.startswith(SCAN_STACK_PREFIX) or f".{SCAN_STACK_PREFIX}" in name


def scan_aware_param_name(name: str) -> str:
    """``name`` with a scan stack's mangled per-layer FQN restored to dots, other names unchanged.

    ``layer_stacks.p3__moe__router__gate__weight`` -> ``layer_stacks.p3.moe.router.gate.weight``, so per-layer
    parameter regexes (e.g. ``frozen_param_regex=moe.router.gate``) still match the stacks that hold those layers.
    """
    head, sep, tail = name.partition(SCAN_STACK_PREFIX)
    if not sep:
        return name
    return head + sep + tail.replace("__", ".")


def collect_trainer_state_dict(modules: Any) -> dict[str, Any]:
    """The model parts' ``state_dict()`` merged, with per-layer TorchTitan names, for the weight export.

    ``state_dict()`` (not ``named_parameters()``) on purpose: under TorchTitan's scan over layers
    (``compile.use_scan_layers``) the live parameters are ``layer_stacks.*`` stacks, and only ``state_dict()`` returns
    the per-layer ``layers.<i>.*`` views onto their rows that the HF adapter and the rollout expect. Raises if a stack
    leaks into the export (a TorchTitan without the stack's state-dict hooks).
    """
    params: dict[str, Any] = {}
    for module in modules:
        params.update(module.state_dict())
    leaked = sorted(name for name in params if is_scan_stack_param_name(name))
    if leaked:
        raise RuntimeError(
            f"weight export got scan layer stacks instead of per-layer weights: {leaked[:4]}"
            f"{' ...' if len(leaked) > 4 else ''}; state_dict() must return the per-layer views"
        )
    return params
