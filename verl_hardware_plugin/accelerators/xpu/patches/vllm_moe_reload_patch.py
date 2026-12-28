# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Let vLLM weight reloads (the direct mode verl uses, and layerwise) work for MoE models on Intel XPU.

Why this is needed: `XpuFusedMoe.prepack_weights` transposes the expert weights in place to the layout of its
grouped GEMM and marks the parameter with `xpu_fused_moe`; the kernel object is cached on `XPUExperts`. A reload
writes the new weights in the checkpoint layout, but they are not transposed again: from vLLM 0.35 on a weight update
reruns the MoE method's post-load processing without the experts' own `process_weights_after_loading`, the step that
prepacks, and the mark (still on the parameter after a direct reload) would make `prepack_weights` skip them anyway.
The next forward pass then fails with `ptr_A.size(1) must match ptr_B.size(1)` (direct), the layerwise copy-back
fails on the shape, or, if the sizes happen to agree, the kernel computes with transposed weights.

What this patch changes:
- `begin_direct_reload` removes the mark from every parameter once vLLM has restored the checkpoint layout;
- after `UnquantizedFusedMoEMethod.process_weights_after_loading`, an XPU kernel whose layer weights are unmarked
  (just reloaded) is rebuilt and prepacked (vLLM versions whose `XPUExperts` prepacks in
  `process_weights_after_loading`);
- `XPUExperts.apply` drops a cached kernel whose weights lost their mark, so it is rebuilt from the new weights (older
  vLLM builds the kernel there, and the kernel prepacks when it is created).

Checked on Intel Arc B60 with an unquantized MoE: direct reload on vLLM 0.34, 0.35 and 0.36; layerwise reload on 0.35
and 0.36 (on 0.34 layerwise still fails while the weights are being loaded).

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


def _prepacks_after_loading(experts) -> bool:
    """Whether this `XPUExperts` prepacks in `process_weights_after_loading` (vLLM 0.35 and later)."""
    return "process_weights_after_loading" in type(experts).__dict__ and getattr(experts, "_layer", None) is not None


def _rebuild(experts) -> None:
    """Drop the cached kernel; where `process_weights_after_loading` prepacks, rebuild and prepack it now."""
    experts.fused_moe_impl = None
    if hasattr(experts, "_weight_bindings"):
        experts._weight_bindings = None
    if _prepacks_after_loading(experts):
        experts.process_weights_after_loading(experts._layer)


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


def _patch_method(mod) -> None:
    cls = mod.UnquantizedFusedMoEMethod
    original = cls.process_weights_after_loading
    if hasattr(original, _PATCHED):
        return

    @functools.wraps(original)
    def process_weights_after_loading(self, layer):
        original(self, layer)
        experts = getattr(getattr(self, "moe_kernel", None), "fused_experts", None)
        if type(experts).__name__ != "XPUExperts" or not getattr(experts, "_weights_were_marked", False):
            return  # not XPU, or its kernel never prepacked (the reference kernel reads the checkpoint layout)
        experts._layer = layer
        weight = getattr(layer, "w13_weight", None)
        if weight is not None and not hasattr(weight, _MARK) and _prepacks_after_loading(experts):
            _rebuild(experts)

    setattr(process_weights_after_loading, _PATCHED, True)
    cls.process_weights_after_loading = process_weights_after_loading


def _patch_experts(mod) -> None:
    original = mod.XPUExperts.apply
    if hasattr(original, _PATCHED):
        return

    original_pwal = mod.XPUExperts.__dict__.get("process_weights_after_loading")
    if original_pwal is not None and not hasattr(original_pwal, _PATCHED):

        @functools.wraps(original_pwal)
        def process_weights_after_loading(self, layer):
            original_pwal(self, layer)
            self._weights_were_marked = hasattr(self.fused_moe_impl.w13, _MARK)

        setattr(process_weights_after_loading, _PATCHED, True)
        mod.XPUExperts.process_weights_after_loading = process_weights_after_loading

    @functools.wraps(original)
    def apply(self, *args, **kwargs):
        impl = getattr(self, "fused_moe_impl", None)
        if getattr(self, "_weights_were_marked", False) and impl is not None and not hasattr(impl.w13, _MARK):
            _rebuild(self)
        result = original(self, *args, **kwargs)
        self._weights_were_marked = hasattr(self.fused_moe_impl.w13, _MARK)
        return result

    setattr(apply, _PATCHED, True)
    mod.XPUExperts.apply = apply


_TARGETS = {
    "vllm.model_executor.model_loader.reload.lifecycle": _patch_lifecycle,
    "vllm.model_executor.layers.fused_moe.experts.xpu_moe": _patch_experts,
    "vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method": _patch_method,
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
