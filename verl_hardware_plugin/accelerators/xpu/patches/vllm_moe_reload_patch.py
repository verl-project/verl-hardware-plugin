# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Let vLLM's direct weight reload (the mode verl uses) work for MoE models on Intel XPU.

Why this is needed: on the first forward pass `XpuFusedMoe` transposes the expert weights in place to the layout of
its grouped GEMM, marks the parameter with `xpu_fused_moe` and is cached on the `XPUExperts` object. A direct reload
views the parameters back to the checkpoint layout and writes the new weights, but the mark and the cached kernel
stay, so the weights are not transposed again. The next forward pass then fails with
`ptr_A.size(1) must match ptr_B.size(1)`, or computes with transposed weights if the sizes happen to agree.

What this patch changes:
- `begin_direct_reload` removes the mark from every parameter once vLLM has restored the checkpoint layout;
- `XPUExperts.apply` drops a cached kernel whose weights lost their mark, so it is rebuilt from the new weights.

`VLLM_RELOAD_MODE=layerwise` is not covered: it fails earlier, while the weights are being loaded.

Gates: `VERL_XPU_VLLM_MOE_RELOAD_PATCH` is not "0", and torch.xpu is available. vLLM is never imported from here:
modules that are not loaded yet are patched right after their import.
"""

import functools
import importlib.abc
import importlib.machinery
import logging
import os
import sys

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_MARK = "xpu_fused_moe"
# An own attribute: `__wrapped__` is already there on functions vLLM decorates with `torch.no_grad()`.
_PATCHED = "_verl_moe_reload_patched"
_applied = False


def _xpu_available() -> bool:
    import torch

    return hasattr(torch, "xpu") and torch.xpu.is_available()


def _patch_lifecycle(mod) -> None:
    original = mod.begin_direct_reload
    if hasattr(original, _PATCHED):
        return

    @functools.wraps(original)
    def begin_direct_reload(model):
        original(model)
        for param in model.parameters():
            param.__dict__.pop(_MARK, None)

    setattr(begin_direct_reload, _PATCHED, True)
    mod.begin_direct_reload = begin_direct_reload


def _patch_experts(mod) -> None:
    original = mod.XPUExperts.apply
    if hasattr(original, _PATCHED):
        return

    @functools.wraps(original)
    def apply(self, *args, **kwargs):
        # only kernels that marked their weights: the reference kernel reads the checkpoint layout and never does
        if getattr(self, "_weights_were_marked", False) and not hasattr(self.fused_moe_impl.w13, _MARK):
            self.fused_moe_impl = None
        result = original(self, *args, **kwargs)
        self._weights_were_marked = hasattr(self.fused_moe_impl.w13, _MARK)
        return result

    setattr(apply, _PATCHED, True)
    mod.XPUExperts.apply = apply


_TARGETS = {
    "vllm.model_executor.model_loader.reload.lifecycle": _patch_lifecycle,
    "vllm.model_executor.layers.fused_moe.experts.xpu_moe": _patch_experts,
}


def _run(name: str, module) -> None:
    try:
        _TARGETS[name](module)
        logger.info("vllm_moe_reload_patch: patched %s", name)
    except Exception:
        logger.warning("vllm_moe_reload_patch: could not patch %s", name, exc_info=True)


class _PatchAfterImport(importlib.abc.MetaPathFinder):
    """Patch each target right after its module has been executed."""

    def find_spec(self, fullname, path, target=None):
        if fullname not in _TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return spec
        original_exec = spec.loader.exec_module

        def exec_module(module):
            original_exec(module)
            _run(fullname, module)

        spec.loader.exec_module = exec_module
        return spec


def apply() -> None:
    global _applied
    if _applied or os.getenv("VERL_XPU_VLLM_MOE_RELOAD_PATCH", "1") == "0" or not _xpu_available():
        return
    _applied = True
    # Hook first, then the modules already loaded: the patch functions skip a module that was patched before.
    sys.meta_path.insert(0, _PatchAfterImport())
    for name in _TARGETS:
        module = sys.modules.get(name)
        if module is not None:
            _run(name, module)
