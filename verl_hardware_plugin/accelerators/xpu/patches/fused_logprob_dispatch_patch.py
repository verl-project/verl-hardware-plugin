# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Let verl's fused log-prob dispatcher accept Intel XPU.

Why this is needed: `verl.workers.kernel.linear_cross_entropy.triton.lce_kernel._get_backend_kernels` picks the kernel
module by `hidden.device.type` and knows only `"cuda"` and `"npu"`; any other device raises
`ValueError: Unsupported device type: xpu`. Before that dispatcher existed, every non-NPU device ran the CUDA-style
Triton kernels, which is what XPU needs. With `use_fused_kernels` on (it becomes the default for non-NVIDIA
hardware together with the `auto` backend, which selects Triton on Intel), a run on XPU would fail before any
kernel is reached, however those kernels are tuned.

What this patch changes, after `lce_kernel` has been imported: `_get_backend_kernels("xpu")` returns what
`_get_backend_kernels("cuda")` returns. Every other device type is passed through untouched. If a verl release
already accepts `"xpu"`, the dispatcher is not changed.

On the XPU path the returned kernel module's `libdevice` is also switched from the CUDA-only
`triton.language.extra.cuda.libdevice` to Intel's, so softcap (`libdevice.tanh`) kernels can load. A verl that
imports the backend-dispatching `triton.language.extra.libdevice` is left as it is.

Gates (all must hold, otherwise this is a no-op):
- `VERL_XPU_FUSED_LOGPROB_DISPATCH_PATCH` is not "0";
- torch.xpu is available.

Import order: verl imports `lce_kernel` lazily (on the first fused call), usually after the platform is built, so
unless it is already loaded a one-shot import hook runs the patch right after the module has been executed.
"""

import importlib.abc
import importlib.machinery
import logging
import os
import sys

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_applied = False


def _xpu_available() -> bool:
    import torch

    return hasattr(torch, "xpu") and torch.xpu.is_available()


def _wait_for_import(name: str) -> None:
    """Block until a concurrent import of `name` has finished (a no-op for a reentrant import)."""
    try:
        import importlib._bootstrap as bootstrap

        bootstrap._lock_unlock_module(name)  # type: ignore[attr-defined]
    except Exception:  # private API: if it is missing, the completeness check in apply() still protects us
        pass


_DISPATCH_MODULE = "verl.workers.kernel.linear_cross_entropy.triton.lce_kernel"
_DISPATCH_FUNCTION = "_get_backend_kernels"


_CUDA_LIBDEVICE = "triton.language.extra.cuda.libdevice"


def _intel_libdevice():
    from triton.language.extra.intel import libdevice

    return libdevice


def _use_intel_libdevice(kernels) -> None:
    """Point the kernels' `libdevice` at Intel's math library if verl imported the CUDA-only one.

    `libdevice.tanh` (softcap) from `triton.language.extra.cuda` compiles to an `__nv_tanhf` call that Intel's
    Triton cannot link: the kernel then fails to load with `ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED`. The kernels
    read `libdevice` as a module global when they are first compiled, so this must run before the first XPU launch.
    A verl that imports the backend-dispatching `triton.language.extra.libdevice` is left alone.
    """
    libdevice = getattr(kernels, "libdevice", None)
    if getattr(libdevice, "__name__", None) != _CUDA_LIBDEVICE:
        return
    try:
        kernels.libdevice = _intel_libdevice()
    except ImportError:
        logger.warning("fused_logprob_dispatch_patch: Triton has no Intel libdevice; softcap kernels will not load")
        return
    logger.info("fused_logprob_dispatch_patch: kernels use Intel libdevice instead of CUDA libdevice")


def _patch_dispatcher(mod) -> None:
    original = getattr(mod, _DISPATCH_FUNCTION)
    try:
        _use_intel_libdevice(original("xpu"))
        logger.info("fused_logprob_dispatch_patch: verl already accepts xpu, nothing to do")
        return
    except ValueError:
        pass

    def get_backend_kernels(device_type: str):
        if device_type != "xpu":
            return original(device_type)
        kernels = original("cuda")
        _use_intel_libdevice(kernels)
        return kernels

    setattr(mod, _DISPATCH_FUNCTION, get_backend_kernels)
    logger.info("fused_logprob_dispatch_patch: xpu now uses verl's CUDA-style Triton kernels")


class _PatchAfterImport(importlib.abc.MetaPathFinder):
    """One-shot: run the patch right after `lce_kernel` has been executed."""

    def find_spec(self, fullname, path, target=None):
        if fullname != _DISPATCH_MODULE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return spec
        loader, finder = spec.loader, self
        original_exec = loader.exec_module

        def exec_module(module):
            # Stay installed until the module has really run: a spec-only lookup must not consume the hook,
            # and if the import raises, a retried import must still be patched.
            original_exec(module)
            if finder in sys.meta_path:
                sys.meta_path.remove(finder)
            try:
                _patch_dispatcher(module)
            except Exception:
                logger.warning("fused_logprob_dispatch_patch failed; XPU keeps verl's dispatcher", exc_info=True)

        loader.exec_module = exec_module
        return spec


def apply() -> None:
    global _applied
    if _applied:
        return
    if os.getenv("VERL_XPU_FUSED_LOGPROB_DISPATCH_PATCH", "1") == "0":
        return
    if not _xpu_available():
        return
    mod = sys.modules.get(_DISPATCH_MODULE)
    if mod is None:
        hook = _PatchAfterImport()
        sys.meta_path.insert(0, hook)
        # An import that finished between the lookup above and the insert never saw the hook: look again.
        mod = sys.modules.get(_DISPATCH_MODULE)
        if mod is None:
            _applied = True
            return
        try:  # the hook may already have run and removed itself if the import went through it
            sys.meta_path.remove(hook)
        except ValueError:
            pass
    _wait_for_import(_DISPATCH_MODULE)
    if not hasattr(mod, _DISPATCH_FUNCTION):
        logger.warning(
            "fused_logprob_dispatch_patch: %s is not fully imported yet; patch not applied", _DISPATCH_MODULE
        )
        return
    try:
        _patch_dispatcher(mod)
    except Exception:
        logger.warning("fused_logprob_dispatch_patch failed; XPU keeps verl's dispatcher", exc_info=True)
        return
    _applied = True
