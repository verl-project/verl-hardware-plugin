# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Register lazy SGLang IPC compatibility for PPU runtimes."""

import os

UPSTREAM_SGLANG_MODULE = "verl.workers.rollout.sglang_rollout.sglang_rollout"


def register_rollout() -> None:
    if os.environ.get("VERL_PLATFORM", "").strip().lower() != "ppu":
        return

    from .platform_ppu import is_ppu_runtime

    if not is_ppu_runtime():
        return

    # verl v0.9.1 exposes no public hook for get_rollout_class's adapter
    # selection. Only redirect the stock entry; leave other plugins' entries alone.
    from verl.workers.rollout.base import _ROLLOUT_REGISTRY

    key = ("sglang", "async")
    if _ROLLOUT_REGISTRY.get(key) == f"{UPSTREAM_SGLANG_MODULE}.ServerAdapter":
        _ROLLOUT_REGISTRY[key] = "verl_hardware_plugin.accelerators.ppu.patches.sglang_ipc_patch.ServerAdapter"


register_rollout()
