# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""WORKAROUND for an Intel GPU driver bug: block on weight copies into shared memory.

verl's code is correct. This patch can be removed once the driver is fixed.

The problem: XPU reports no device IPC, so verl hands new weights to vLLM through `/dev/shm`.
`BucketedWeightSender` maps a new segment for every sync and unmaps it afterwards, and the next segment often lands
on the same virtual address. An async (`non_blocking=True`) device-to-host copy into such a re-used address range
fails with `UR_RESULT_ERROR_DEVICE_LOST`, typically on the second or third sync. The same copy passes when it is
blocking, or when the address is not re-used. Reproduced without verl on compute-runtime 26.31 to 26.44.

What this patch changes: after `BucketedWeightSender._init_buffer` has created a shared-memory buffer on XPU, copies
into that buffer ignore `non_blocking=True` and wait. The data sent is the same. Device IPC buffers and every other
platform keep verl's behavior.

Gates (all must hold, otherwise this is a no-op):
- `VERL_XPU_SHM_WEIGHT_COPY_PATCH` is not "0";
- torch.xpu is available;
- at call time, verl's selected device is "xpu" and the sender uses shared memory.

Import order: the sender module is usually imported after the platform is built, so unless it is already loaded a
one-shot import hook runs the patch right after the module has been executed.
"""

import contextlib
import functools
import importlib.abc
import importlib.machinery
import logging
import os
import sys
import types
from typing import Any

import torch

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_SENDER_MODULE = "verl.workers.rollout.vllm.utils.bucketed_weight_transfer"
_PATCHED = "_xpu_blocking_shm_copy"

_applied = False


class _BlockingCopyBuffer(torch.Tensor):
    """Host buffer whose slices and views always finish a `copy_` before returning."""

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if func is torch.Tensor.copy_ and isinstance(args[0], cls):
            args = args[:2]  # non_blocking may also be passed as the third positional argument
            kwargs["non_blocking"] = False
        return super().__torch_function__(func, types, args, kwargs)


def _xpu_available() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def _patch_sender(mod: Any) -> None:
    sender_cls = vars(mod)["BucketedWeightSender"]
    original = sender_cls._init_buffer
    if getattr(original, _PATCHED, False):
        return

    @functools.wraps(original)
    def _init_buffer(self):
        original(self)
        if self.use_shm and mod.get_device_name() == "xpu":
            self.buffer = self.buffer.as_subclass(_BlockingCopyBuffer)

    setattr(_init_buffer, _PATCHED, True)
    sender_cls._init_buffer = _init_buffer
    logger.info("shm_weight_copy_patch: weight copies into shared memory now block on xpu")


def _try_patch(mod) -> None:
    try:
        _patch_sender(mod)
    except Exception:
        logger.warning("shm_weight_copy_patch failed; weight sync may lose the device on XPU", exc_info=True)


class _PatchAfterImport(importlib.abc.MetaPathFinder):
    """One-shot: run the patch right after the sender module has been executed."""

    def find_spec(self, fullname, path, target=None):
        if fullname != _SENDER_MODULE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return spec
        original_exec = spec.loader.exec_module

        def exec_module(module):
            # Stay installed until the module has really run, so a failed import can be retried.
            original_exec(module)
            _remove_hooks()
            _try_patch(module)

        spec.loader.exec_module = exec_module
        return spec


def _remove_hooks() -> None:
    for hook in [f for f in sys.meta_path if isinstance(f, _PatchAfterImport)]:
        with contextlib.suppress(ValueError):  # another thread has just removed it
            sys.meta_path.remove(hook)


def _wait_for_import(name: str) -> None:
    """Block until another thread's import of `name` has finished (a no-op for a reentrant import)."""
    try:
        import importlib._bootstrap as bootstrap

        bootstrap._lock_unlock_module(name)  # type: ignore[attr-defined]
    except Exception:  # private API: if it is missing, _is_complete() still catches a module that is not ready
        pass


def _is_complete(mod: Any) -> bool:
    return hasattr(mod, "BucketedWeightSender") and hasattr(mod, "get_device_name")


class _PatchOnFirstUse(types.ModuleType):
    """Class for a module that is still being executed: patch the sender when somebody first asks for it."""

    def __getattribute__(self, name):
        value = super().__getattribute__(name)
        if name == "BucketedWeightSender":
            _remove_hooks()
            _try_patch(self)
            self.__class__ = types.ModuleType  # last, so no other thread can get the class unpatched
        return value


def apply() -> None:
    global _applied
    if _applied or os.getenv("VERL_XPU_SHM_WEIGHT_COPY_PATCH", "1") == "0" or not _xpu_available():
        return
    _applied = True
    # Install the hook first, so an import that starts from here on is patched. An import that is already running
    # may have missed the hook: wait for it before looking the module up.
    sys.meta_path.insert(0, _PatchAfterImport())
    _wait_for_import(_SENDER_MODULE)
    mod = sys.modules.get(_SENDER_MODULE)
    if mod is None:
        return
    if _is_complete(mod):
        _remove_hooks()
        _try_patch(mod)
    else:
        # The platform is being built from inside the sender's own import, so the class does not exist yet. Code
        # outside the module can only reach the class through the module, so patching it there is early enough.
        mod.__class__ = _PatchOnFirstUse
