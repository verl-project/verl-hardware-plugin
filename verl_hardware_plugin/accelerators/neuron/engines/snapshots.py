# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Per-parameter sharded policy snapshots for decoupled PPO with FSDP and TP."""

import torch
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor


def _sharded_parameters(model):
    # Forward-only passes can leave child FSDP groups unsharded, even after
    # resharding the root. Snapshots must read and restore the FP32 master shards.
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.reshard()
    return dict(model.named_parameters())


def _trainable_parameters(model):
    # A frozen LoRA base never changes between policy versions.
    return {name: parameter for name, parameter in _sharded_parameters(model).items() if parameter.requires_grad}


def save_model_parts(model_parts):
    snapshots = []
    for module in model_parts:
        snapshot = {}
        for name, parameter in _trainable_parameters(module).items():
            local = parameter.to_local() if isinstance(parameter, DTensor) else parameter
            spec = parameter._spec if isinstance(parameter, DTensor) else None
            snapshot[name] = (local.detach().to("cpu", copy=True), spec)
        snapshots.append(snapshot)
    return snapshots


@torch.no_grad()
def restore_model_parts(model_parts, snapshots):
    for module, snapshot in zip(model_parts, snapshots, strict=True):
        parameters = _trainable_parameters(module)
        if parameters.keys() != snapshot.keys():
            raise ValueError("Policy snapshot parameter names changed")
        for name, parameter in parameters.items():
            saved, spec = snapshot[name]
            current_spec = parameter._spec if isinstance(parameter, DTensor) else None
            if current_spec != spec:
                raise ValueError(f"Policy snapshot sharding changed for {name}: saved {spec}, now {current_spec}")
            local = parameter.to_local() if isinstance(parameter, DTensor) else parameter
            if local.shape != saved.shape or local.dtype != saved.dtype:
                raise ValueError(f"Policy snapshot shape or dtype changed for {name}")
            local.copy_(saved)
