# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Mooncake checkpoint engine for hosts that have an Intel XPU and no CUDA.

verl's ``mooncake`` engine hardcodes two things that break on XPU: its buffers default to
``device="cuda"``, and it initialises the Mooncake ``TransferEngine`` with protocol ``"rdma"``
(``"ascend_direct"`` for NPU) whatever the host can do.

This module registers a subclass under the same ``mooncake`` name, so an existing config
(``rollout.checkpoint_engine.backend: mooncake``) works unchanged. It is registered only when the
host has an XPU and no CUDA, and only when the installed ``mooncake`` package is importable.

What it changes, and nothing else:

- ``device``: ``"cuda"`` (the engine default, or an explicit value in ``engine_kwargs``) becomes
  ``"cpu"``: host buckets that Mooncake registers as DRAM. ``"xpu"`` is honoured when asked for
  explicitly. ``VERL_XPU_MOONCAKE_DEVICE`` (``cpu`` or ``xpu``) overrides both.
- protocol: ``"rdma"`` becomes ``"tcp"`` when the host has no RDMA device
  (``/sys/class/infiniband`` empty), so a node without a NIC (for example a devctl pod) still works.
  ``VERL_XPU_MOONCAKE_PROTOCOL`` (``tcp`` or ``rdma``) overrides it.
- ``MC_USE_TENT=1`` is set if unset, and with TENT ``RDMAV_FORK_SAFE=1`` (TENT's own ``ibv_fork_init`` fails
  inside a verl worker). XPU support exists only in Mooncake's TENT transport, and only
  in a wheel built with ``-DUSE_TENT=ON -DUSE_XPU=ON``. The PyPI wheel is CUDA-linked and cannot
  be imported on an XPU host.

See ``docs/accelerators/xpu/mooncake_checkpoint_engine.md``.
"""

import importlib
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

DEVICE_ENV = "VERL_XPU_MOONCAKE_DEVICE"
PROTOCOL_ENV = "VERL_XPU_MOONCAKE_PROTOCOL"
_BACKEND = "mooncake"
_CORE_MODULE = "verl.checkpoint_engine.mooncake_checkpoint_engine"
_VALID_DEVICES = ("cpu", "xpu")
_VALID_PROTOCOLS = ("tcp", "rdma")
_RDMA_SYSFS = "/sys/class/infiniband"

_registered = False


def xpu_only_host() -> bool:
    """True when torch sees an XPU and no CUDA device."""
    import torch

    xpu = getattr(torch, "xpu", None)
    try:
        return bool(xpu is not None and xpu.is_available()) and not torch.cuda.is_available()
    except Exception:  # pragma: no cover - a broken runtime is not an XPU-only host
        return False


def has_rdma_device() -> bool:
    try:
        return bool(os.listdir(_RDMA_SYSFS))
    except OSError:
        return False


def resolve_device(requested: Optional[str]) -> str:
    override = os.getenv(DEVICE_ENV)
    if override:
        if override not in _VALID_DEVICES:
            raise ValueError(f"{DEVICE_ENV}={override!r} is not one of {_VALID_DEVICES}")
        return override
    if requested in (None, "cuda"):
        logger.info("mooncake checkpoint engine: device=%r has no CUDA here, staging buckets in host memory", requested)
        return "cpu"
    return requested


def resolve_protocol(requested: str) -> str:
    """Map the protocol verl asked for to one this host can run."""
    override = os.getenv(PROTOCOL_ENV)
    if override:
        if override not in _VALID_PROTOCOLS:
            raise ValueError(f"{PROTOCOL_ENV}={override!r} is not one of {_VALID_PROTOCOLS}")
        return override
    if requested == "rdma" and not has_rdma_device():
        logger.warning("mooncake: no RDMA device under %s, using protocol 'tcp' instead of 'rdma'", _RDMA_SYSFS)
        return "tcp"
    return requested


class _TransferEngineProxy:
    """The mooncake ``TransferEngine`` with the protocol argument of ``initialize`` resolved."""

    def __init__(self, engine_cls):
        self._engine = engine_cls()

    def initialize(self, local_hostname, metadata_server, protocol, device_name, *args, **kwargs):
        return self._engine.initialize(
            local_hostname, metadata_server, resolve_protocol(protocol), device_name, *args, **kwargs
        )

    def __getattr__(self, name):
        return getattr(self._engine, name)


def build_engine_class():
    """Import verl's mooncake engine and return the XPU subclass (not registered)."""
    os.environ.setdefault("MC_USE_TENT", "1")
    if os.environ["MC_USE_TENT"] == "1":
        # TENT calls ibv_fork_init() and aborts if it fails. Inside a verl worker it fails with ENOENT
        # ("context.cpp: ibv_fork_init: No such file or directory", B60 -> B60 across nodes, 2026-12-11), so
        # let libibverbs enable fork safety itself. Must be set before anything in the process opens a verbs
        # device; the plugin registers while verl is imported, before engines or oneCCL start.
        os.environ.setdefault("RDMAV_FORK_SAFE", "1")
    core = importlib.import_module(_CORE_MODULE)
    real_transfer_engine = core.TransferEngine

    class XPUMooncakeCheckpointEngine(core.MooncakeCheckpointEngine):
        def __init__(self, *args, device: str = "cuda", **kwargs):
            device = resolve_device(device)
            # verl constructs the engine inside __init__; swap the class only for that call so that
            # nothing else sharing the module sees the proxy.
            core.TransferEngine = lambda: _TransferEngineProxy(real_transfer_engine)
            try:
                super().__init__(*args, device=device, **kwargs)
            finally:
                core.TransferEngine = real_transfer_engine

    return XPUMooncakeCheckpointEngine


def register() -> bool:
    """Register the XPU engine as ``mooncake`` on an XPU-only host. Returns whether it did."""
    global _registered
    if _registered:
        return True
    if not xpu_only_host():
        return False

    from verl.checkpoint_engine.base import CheckpointEngineRegistry

    try:
        engine_cls = build_engine_class()
    except ImportError as exc:
        logger.info("XPU mooncake checkpoint engine not registered: %s", exc)
        return False
    CheckpointEngineRegistry.register(_BACKEND)(engine_cls)
    CheckpointEngineRegistry._import_errors.pop("mooncake_checkpoint_engine", None)
    _registered = True
    logger.info("Registered XPU mooncake checkpoint engine as %r", _BACKEND)
    return True
