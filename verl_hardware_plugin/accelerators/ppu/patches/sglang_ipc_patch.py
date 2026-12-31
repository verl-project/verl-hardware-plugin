# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""PPU runtime fixes for verl's SGLang named-tensor weight sync."""

import inspect
import logging
from functools import wraps
from importlib import import_module
from importlib.metadata import version
from types import ModuleType

import torch
import torch.distributed as dist
from packaging.version import Version

logger = logging.getLogger(__name__)


def __getattr__(name: str):
    """verl resolves this attribute only when it selects the registered adapter."""
    if name != "ServerAdapter":
        raise AttributeError(name)
    verl_version, sglang_version = Version(version("verl")), Version(version("sglang"))
    # Accept vendor local build suffixes but not prereleases, dev builds or other releases.
    if verl_version.public != "0.9.1" or sglang_version.public != "0.5.12":
        raise RuntimeError(
            "PPU SGLang IPC integration expects verl 0.9.1 with SGLang 0.5.12; "
            f"found verl {verl_version} and SGLang {sglang_version}"
        )

    from ..registration import UPSTREAM_SGLANG_MODULE

    # Keep this optional, release-specific module out of the static verl main API contract.
    rollout = import_module(UPSTREAM_SGLANG_MODULE)
    apply(rollout)
    return rollout.ServerAdapter


def _uses_name(function, name: str) -> bool:
    return name in getattr(getattr(function, "__code__", None), "co_names", ())


def apply(rollout: ModuleType) -> None:
    """Wrap only the two helpers used by verl's bucketed SGLang weight sync.

    Adapter resolution calls this after validating the verl/SGLang pair. Leave
    other SGLang callers, delta flushes and the dedicated LoRA adapter path
    alone. Do not repeat operations already present in pre-patched images.
    """
    update_bucket = rollout.sgl_update_weights
    get_buckets = rollout.get_named_tensor_buckets
    if not inspect.iscoroutinefunction(update_bucket) or not inspect.isasyncgenfunction(get_buckets):
        raise RuntimeError("Unsupported verl/SGLang bucketed weight-sync API for PPU")

    if not _uses_name(update_bucket, "barrier"):

        @wraps(update_bucket)
        async def update_with_barrier(engine, params_batch, device_mesh_key, device_mesh, load_format=None):
            result = await update_bucket(engine, params_batch, device_mesh_key, device_mesh, load_format)
            # All ranks wait for the leader's IPC request to complete before
            # exporting the next bucket. PCCL exposes this group as NCCL.
            dist.barrier(group=device_mesh[device_mesh_key].get_group())
            return result

        vars(rollout)["sgl_update_weights"] = update_with_barrier
        logger.info("Installed PPU SGLang per-bucket IPC barrier")

    if not _uses_name(rollout.ServerAdapter.update_weights, "ipc_collect") and not _uses_name(
        get_buckets, "ipc_collect"
    ):

        @wraps(get_buckets)
        async def buckets_with_ipc_collect(*args, **kwargs):
            async for bucket in get_buckets(*args, **kwargs):
                yield bucket
            # Runs only on normal exhaustion, after the final bucket barrier
            # and before ServerAdapter flushes the generation cache.
            torch.cuda.ipc_collect()

        vars(rollout)["get_named_tensor_buckets"] = buckets_with_ipc_collect
        logger.info("Installed PPU SGLang final IPC cleanup")
