# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""NIXL checkpoint engine for hosts that have an Intel XPU and no CUDA.

verl's ``nixl`` engine assumes CUDA in three places: it imports ``cupy`` at module
level, defaults its transfer buckets to ``device="cuda"``, and calls
``torch.cuda.synchronize()`` while streaming buckets. On an XPU-only host the import
fails, so the ``nixl`` backend is not even registered; if it were, the first
synchronize would raise.

This module registers a subclass under the same ``nixl`` name, so an existing config
(``rollout.checkpoint_engine.backend: nixl``) works unchanged. It is registered only
when the host has an XPU and no CUDA, so a CUDA node, including the trainer node of a
CUDA-trainer / XPU-rollout run, keeps verl's own engine.

What it changes, and nothing else:

- ``device``: ``"cuda"`` (the engine default, or an explicit value in the user's
  ``engine_kwargs``) becomes ``"cpu"``, i.e. pinned host buckets that NIXL
  registers as DRAM. ``"xpu"`` is honoured when asked for explicitly. ``VERL_XPU_NIXL_DEVICE``
  (``cpu`` or ``xpu``) overrides both.
- XPU buckets are not pinned. verl passes ``pin_memory=True`` for every non-CUDA bucket, and torch
  can only pin host memory.
- ``cupy`` is replaced by an empty stand-in module while verl's module is imported, and removed
  again afterwards, so other libraries still see that ``cupy`` is missing.
- ``torch.cuda.synchronize`` inside the verl engine module is routed to
  ``torch.xpu.synchronize``.
- ``build_topology`` slices the rollout agents off first. verl's version uses negative
  offsets, which return the whole list when there is a single rollout worker.

Device-memory buckets (``device="xpu"``) need a NIXL/UCX built with Level Zero support
(``UCX --with-ze`` and ``UCX_TLS`` listing ``ze_copy``); the stock ``nixl`` wheel is
CUDA-only, which is why they are not the default.

Everything here is a no-op once verl's engine is device-agnostic: ``register()``
checks the verl source for the CUDA-only calls and skips the pieces that are no longer
needed. See ``docs/accelerators/xpu/nixl_checkpoint_engine.md``.
"""

import contextlib
import importlib
import importlib.machinery
import inspect
import logging
import os
import sys
import types
from typing import Optional

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

DEVICE_ENV = "VERL_XPU_NIXL_DEVICE"
_BACKEND = "nixl"
_CORE_MODULE = "verl.checkpoint_engine.nixl_checkpoint_engine"
_VALID_DEVICES = ("cpu", "xpu")

_registered = False


def xpu_only_host() -> bool:
    """True when torch sees an XPU and no CUDA device."""
    import torch

    xpu = getattr(torch, "xpu", None)
    try:
        return bool(xpu is not None and xpu.is_available()) and not torch.cuda.is_available()
    except Exception:  # pragma: no cover - a broken runtime is not an XPU-only host
        return False


def resolve_device(requested: Optional[str]) -> str:
    """Map the device a config asked for to one that works without CUDA."""
    override = os.getenv(DEVICE_ENV)
    if override:
        if override not in _VALID_DEVICES:
            raise ValueError(f"{DEVICE_ENV}={override!r} is not one of {_VALID_DEVICES}")
        return override
    if requested in (None, "cuda"):
        logger.info("nixl checkpoint engine: device=%r has no CUDA here, staging buckets in host memory", requested)
        return "cpu"
    return requested


class _MissingCupy(types.ModuleType):
    """Stands in for ``cupy`` so verl's module-level import succeeds.

    It behaves like an empty module: every attribute lookup raises ``AttributeError``. Raising anything
    else breaks code that walks ``sys.modules`` and reads ``__file__`` or probes with ``hasattr``
    (Ray workers do). The CUDA bucket path cannot be reached through the XPU engine, which maps
    ``device="cuda"`` to ``"cpu"``; verl's own engine would fail there with a missing ``cupy.zeros``.
    """

    def __getattr__(self, name):
        raise AttributeError(f"module 'cupy' has no attribute {name!r} (cupy is CUDA-only; this host has no CUDA)")


class _CudaShim:
    def __init__(self, real_cuda, synchronize):
        self._real = real_cuda
        self.synchronize = synchronize

    def __getattr__(self, name):
        return getattr(self._real, name)


class _TorchShim:
    """``torch`` as seen by verl's nixl module: ``cuda.synchronize`` is redirected, ``zeros`` pins host memory only."""

    def __init__(self, real_torch, synchronize):
        self._real = real_torch
        self.cuda = _CudaShim(real_torch.cuda, synchronize)

    def zeros(self, *args, device=None, pin_memory=False, **kwargs):
        pin_memory = pin_memory and self._real.device(device or "cpu").type == "cpu"
        return self._real.zeros(*args, device=device, pin_memory=pin_memory, **kwargs)

    def __getattr__(self, name):
        return getattr(self._real, name)


@contextlib.contextmanager
def _cupy_stub():
    """Provide a ``cupy`` to import for the duration of the block, unless a real one works."""
    try:
        importlib.import_module("cupy")  # find_spec() is not enough: a CUDA cupy may be installed but not loadable
    except ImportError:
        pass
    else:
        yield
        return
    stub = _MissingCupy("cupy")
    stub.__spec__ = importlib.machinery.ModuleSpec("cupy", None)  # find_spec() raises on a module without a spec
    sys.modules["cupy"] = stub
    try:
        yield
    finally:
        if sys.modules.get("cupy") is stub:
            del sys.modules["cupy"]


def _core_has_cuda_only_code(source: str) -> bool:
    return "torch.cuda.synchronize" in source or "pin_memory=True" in source


def _fixed_build_topology(actor_wg_world_size: int, rollout_world_size: int, metadata: list[dict]):
    rollout_metadata = metadata[len(metadata) - rollout_world_size :]
    actor_wg_kwargs = {
        "method": ["init_process_group"] * actor_wg_world_size,
        "rank": [0] + [-1] * (actor_wg_world_size - 1),
        "world_size": [rollout_world_size + 1] * actor_wg_world_size,
        "prev_agent_metadata": [None] * actor_wg_world_size,
        "next_agent_metadata": [rollout_metadata[0]] + [None] * (actor_wg_world_size - 1),
    }
    rollout_kwargs = {
        "method": ["init_process_group"] * rollout_world_size,
        "rank": list(range(1, rollout_world_size + 1)),
        "world_size": [rollout_world_size + 1] * rollout_world_size,
        "prev_agent_metadata": [metadata[0]] + rollout_metadata[:-1],
        "next_agent_metadata": rollout_metadata[1:] + [None],
    }
    return actor_wg_kwargs, rollout_kwargs


def build_engine_class():
    """Import verl's nixl engine and return the XPU subclass (not registered)."""
    import torch

    with _cupy_stub():
        core = importlib.import_module(_CORE_MODULE)

    if _core_has_cuda_only_code(inspect.getsource(core)):
        core.torch = _TorchShim(torch, torch.xpu.synchronize)

    class XPUNixlCheckpointEngine(core.NIXLCheckpointEngine):
        def __init__(self, *args, device: str = "cuda", **kwargs):
            device = resolve_device(device)
            if device == "xpu":
                os.environ.setdefault("UCX_MEMTYPE_CACHE", "n")
                if "ze" not in os.environ.get("UCX_TLS", ""):
                    logger.warning(
                        "nixl device='xpu' needs UCX built with Level Zero and UCX_TLS listing ze_copy; "
                        "UCX_TLS=%r. Without it NIXL cannot register XPU memory.",
                        os.environ.get("UCX_TLS"),
                    )
            super().__init__(*args, device=device, **kwargs)

        @classmethod
        def build_topology(cls, actor_wg_world_size: int, rollout_world_size: int, metadata: list[dict]):
            return _fixed_build_topology(actor_wg_world_size, rollout_world_size, metadata)

    return XPUNixlCheckpointEngine


def register() -> bool:
    """Register the XPU engine as ``nixl`` on an XPU-only host. Returns whether it did."""
    global _registered
    if _registered:
        return True
    if not xpu_only_host():
        return False

    from verl.checkpoint_engine.base import CheckpointEngineRegistry

    engine_cls = build_engine_class()
    CheckpointEngineRegistry.register(_BACKEND)(engine_cls)
    # verl recorded the failed cupy import before this ran; the backend works now.
    CheckpointEngineRegistry._import_errors.pop("nixl_checkpoint_engine", None)
    _registered = True
    logger.info("Registered XPU nixl checkpoint engine as %r", _BACKEND)
    return True
