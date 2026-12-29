# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Release the MoE router probabilities a Megatron token dispatcher keeps after combine.

Why this is needed: with MoE and full activation recompute (`recompute_granularity=full`),
Megatron-Core <= 0.20 leaves the input hidden states of every recomputed chunk, and their
gradients, on the device after the step. The token dispatcher keeps the router probabilities
as an attribute after the layer is done with them: `MoEAlltoAllTokenDispatcher.probs`
(verl's default dispatcher) and `MoEAllGatherTokenDispatcher.local_probs` (Megatron's default). They
still carry autograd history back to the recomputed input, so the input and its `.grad` cannot
be freed until the next forward replaces the attribute. The residual is about
2 x tokens x hidden x 2 bytes per recomputed chunk and does not grow from step to step.

verl works around it with `apply_patch_megatron_recomputation_backward`
(`verl/workers/engine/megatron/patch/mcore_patch.py`), which replaces
`CheckpointFunction.backward` but is applied only when CUDA is available, so XPU keeps the
residual. Megatron-LM fixed the cause itself in core_v0.21.0 (NVIDIA/Megatron-LM 8e134118ba):
`MoEAlltoAllTokenDispatcher.combine_postprocess` ends with `self.probs = None`. This patch
backports that line, after `combine_postprocess` returns, instead of copying
`CheckpointFunction.backward` (which moved to `megatron.core.activation_policy` in 0.21).
The all-gather dispatcher has the same problem and is not fixed upstream as of core_v0.21.0;
it gets the same treatment for `local_probs`.

Measured with a 4-layer local-spec GPTModel (8 experts, top-2, full recompute,
`recompute_num_layers=1`, Megatron-Core 0.19.2), device memory left after a step beyond the
model: 72.4 MiB without the patch, 32.4 MiB with it, the same as without recompute
(B60 and A100 give identical numbers; core_v0.21.0 without the patch also gives 32.2 MiB).
The all-gather dispatcher leaves 72.3 MiB on B60 without the patch. Losses are bit-identical
with and without the patch.

Setting the attribute to None is safe: in the dispatchers patched here, `combine_preprocess`
and `token_combine` are the last readers and both run before `combine_postprocess`, and the
next forward sets the attribute again before reading it. On a Megatron that already does
this, the patch only repeats the assignment.

Gates (all must hold, otherwise this is a no-op):
- `VERL_XPU_MOE_PROBS_RELEASE` is not "0";
- torch.xpu is available.

Import order: verl imports Megatron when it builds the Megatron engine, usually after
`PlatformXPU.__init__`. If the dispatcher module is not loaded yet, a one-shot import hook
patches it right after it executes; if it is already loaded it is patched at once.
"""

import functools
import importlib.abc
import importlib.machinery
import logging
import os
import sys

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_applied = False

_DISPATCHER_MODULE = "megatron.core.transformer.moe.token_dispatcher"
# dispatcher class -> attribute that holds router probabilities after combine
_RELEASED_ATTRS = {"MoEAlltoAllTokenDispatcher": "probs", "MoEAllGatherTokenDispatcher": "local_probs"}
_MARK = "_verl_xpu_moe_probs_release"


def _xpu_available() -> bool:
    import torch

    return hasattr(torch, "xpu") and torch.xpu.is_available()


def _wait_for_import(name: str) -> None:
    """Block until a concurrent import of `name` has finished (a no-op for a reentrant import)."""
    try:
        import importlib._bootstrap as bootstrap

        bootstrap._lock_unlock_module(name)  # type: ignore[attr-defined]
    except Exception:  # private API: if it is missing, patching an incomplete module is still skipped below
        pass


def _still_importing(mod) -> bool:
    """Whether `mod` is still executing: importlib sets `__spec__._initializing` for that time."""
    return bool(getattr(getattr(mod, "__spec__", None), "_initializing", False))


def _releasing(combine_postprocess, attr: str):
    @functools.wraps(combine_postprocess)
    def wrapper(self, *args, **kwargs):
        output = combine_postprocess(self, *args, **kwargs)
        setattr(self, attr, None)
        return output

    setattr(wrapper, _MARK, True)
    return wrapper


def _patch_dispatcher_module(mod) -> None:
    patched = []
    for class_name, attr in _RELEASED_ATTRS.items():
        cls = getattr(mod, class_name, None)
        original = getattr(cls, "combine_postprocess", None) if cls is not None else None
        if cls is None or original is None:
            logger.info("moe_probs_release_patch: %s.combine_postprocess not found, skipped", class_name)
            continue
        if getattr(original, _MARK, False):
            continue
        cls.combine_postprocess = _releasing(original, attr)
        patched.append(class_name)
    if patched:
        logger.info("moe_probs_release_patch: %s release router probs after combine", ", ".join(patched))


class _PatchAfterImport(importlib.abc.MetaPathFinder):
    """One-shot: run the patch right after the dispatcher module has been executed."""

    def find_spec(self, fullname, path, target=None):
        if fullname != _DISPATCHER_MODULE:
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
                _patch_dispatcher_module(module)
            except Exception:
                logger.warning("moe_probs_release_patch failed; Megatron's dispatcher is unchanged", exc_info=True)

        loader.exec_module = exec_module
        return spec


def apply() -> None:
    global _applied
    if _applied:
        return
    if os.getenv("VERL_XPU_MOE_PROBS_RELEASE", "1") == "0":
        return
    if not _xpu_available():
        return
    # A second pass is needed only when the import we waited for failed (importlib then drops the module
    # from sys.modules) or was replaced: start over, so a later import is patched or caught by the hook.
    for _ in range(2):
        mod = sys.modules.get(_DISPATCHER_MODULE)
        if mod is None:
            hook = _PatchAfterImport()
            sys.meta_path.insert(0, hook)
            # An import that started before the insert never sees the hook: wait for it (it holds the module's
            # import lock from before its finder lookup until it is done), then look again.
            _wait_for_import(_DISPATCHER_MODULE)
            mod = sys.modules.get(_DISPATCHER_MODULE)
            if mod is None:
                _applied = True
                return
            try:  # the hook may already have run and removed itself if the import went through it
                sys.meta_path.remove(hook)
            except ValueError:
                pass
        _wait_for_import(_DISPATCHER_MODULE)
        if sys.modules.get(_DISPATCHER_MODULE) is not mod:
            continue
        if _still_importing(mod):  # a reentrant import from inside the module, or a concurrent one not waited for
            break
        _patch_dispatcher_module(mod)  # skips each dispatcher class this Megatron does not have
        _applied = True
        return
    # Not patched and nothing installed: leave _applied unset so a later apply() tries again.
    logger.info("moe_probs_release_patch: %s is not fully imported yet, skipped", _DISPATCHER_MODULE)
