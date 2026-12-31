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
`triton.language.extra.cuda.libdevice` to the backend-dispatching `triton.language.extra.libdevice`, which Triton
resolves to Intel's math library for XPU kernels and to CUDA's for CUDA kernels, so softcap (`libdevice.tanh`)
kernels can load on XPU. A verl that already imports the backend-dispatching module is left as it is.

Also on the XPU path, the backward accumulates dHidden in fp32 across vocabulary chunks as it does on CUDA (verl
gates that on `hidden.is_cuda`; see `_accumulate_dhidden_in_fp32`). It logs WARNING if verl's code changed so that
this can no longer be applied. Switch only this part off with `VERL_XPU_FUSED_LOGPROB_FP32_DHIDDEN=0`.

Also on the XPU path, bf16/fp16 `hidden` and `weight` whose address is not 4-byte aligned are copied before the
kernels run (see `_align_inputs`).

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


def _dispatching_libdevice():
    """Triton's backend-dispatching libdevice, if this Triton has an Intel backend to dispatch to."""
    import triton.language.extra.intel  # noqa: F401  (raises ImportError without the Intel backend)
    from triton.language.extra import libdevice

    return libdevice


def _use_dispatching_libdevice(kernels) -> None:
    """Replace the kernels' CUDA-only `libdevice` with Triton's backend-dispatching one.

    `libdevice.tanh` (softcap) from `triton.language.extra.cuda` compiles to an `__nv_tanhf` call that Intel's
    Triton cannot link: the kernel then fails to load with `ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED`.
    `triton.language.extra.libdevice` is resolved per compile target instead (each backend's `get_module_map`):
    Intel's math library for XPU kernels and CUDA's for CUDA kernels, so CUDA kernels of the same shared module are
    unaffected. The kernels read `libdevice` as a module global when they are first compiled, so this must run before
    the first XPU launch. A verl that already imports the backend-dispatching module is left alone.
    """
    libdevice = getattr(kernels, "libdevice", None)
    if getattr(libdevice, "__name__", None) != _CUDA_LIBDEVICE:
        return
    try:
        kernels.libdevice = _dispatching_libdevice()
    except ImportError:
        logger.warning(
            "fused_logprob_dispatch_patch: Triton has no Intel backend libdevice; softcap kernels will not load"
        )
        return
    logger.info(
        "fused_logprob_dispatch_patch: kernels use the backend-dispatching libdevice (Intel math on XPU) "
        "instead of CUDA libdevice"
    )


_BACKWARD_FUNCTION = "efficient_entropy_backward"
_FP32_FLAG = "accumulate_chunks_fp32"
_CUDA_ONLY_GATE = "and hidden.is_cuda"
_DEVICE_GATE = 'and hidden.device.type != "cpu"'
_FP32_DONE_ATTR = "_verl_xpu_fp32_dhidden_checked"


def _accumulate_dhidden_in_fp32(kernels) -> None:
    """Let XPU accumulate dHidden in fp32 across vocabulary chunks, as CUDA does.

    In the default backward (`_Split_Dlogits_N`), verl adds the dHidden contribution of each vocabulary chunk
    (`vocab_per_split`, 9504 columns in that path) into an fp32 buffer and rounds it to bf16/fp16 once at the end,
    but only when `hidden.is_cuda`. On XPU `is_cuda` is False, so dHidden is rounded after every chunk (16 times for a
    151936-token vocabulary; vocabularies up to 9504 have one chunk and are not affected). That flag
    is a local variable of `efficient_entropy_backward`, so the function is recompiled from its own source with
    `hidden.is_cuda` replaced by `hidden.device.type != "cpu"`, and nothing else changed. verl looks the function up
    on the module at call time, so the replacement is what it runs.

    Logs INFO when patched or when verl already covers XPU, and WARNING when verl's function changed so that the
    patch cannot be applied (dHidden on XPU may then be rounded per chunk again).
    """
    import types

    if not isinstance(kernels, types.ModuleType) or getattr(kernels, _FP32_DONE_ATTR, False):
        return
    setattr(kernels, _FP32_DONE_ATTR, True)
    if os.getenv("VERL_XPU_FUSED_LOGPROB_FP32_DHIDDEN", "1") == "0":
        return
    original = getattr(kernels, _BACKWARD_FUNCTION, None)
    if original is None:
        return

    import inspect

    try:
        source = inspect.getsource(original)
    except (OSError, TypeError):
        logger.warning(
            "fused_logprob_dispatch_patch: cannot read the source of %s.%s; fp32 dHidden accumulation on XPU not "
            "enabled, dHidden may be rounded to bf16 after every vocabulary chunk",
            kernels.__name__,
            _BACKWARD_FUNCTION,
        )
        return
    count = source.count(_CUDA_ONLY_GATE)
    if count == 0:
        if _FP32_FLAG in source and _DEVICE_GATE in source:
            logger.info("fused_logprob_dispatch_patch: verl already accumulates dHidden in fp32 on XPU, nothing to do")
        else:
            logger.warning(
                "fused_logprob_dispatch_patch: verl's %s changed and no longer matches this patch; fp32 dHidden "
                "accumulation on XPU not enabled. Check whether dHidden is still accumulated in fp32 on XPU",
                _BACKWARD_FUNCTION,
            )
        return
    if count != 1 or _FP32_FLAG not in source:
        logger.warning(
            "fused_logprob_dispatch_patch: verl's %s changed (%d `hidden.is_cuda` checks); fp32 dHidden accumulation "
            "on XPU not enabled",
            _BACKWARD_FUNCTION,
            count,
        )
        return
    try:
        first_line = original.__code__.co_firstlineno
        # Pad so tracebacks point at the same line numbers as verl's file.
        new_source = "\n" * (first_line - 1) + source.replace(_CUDA_ONLY_GATE, _DEVICE_GATE)
        namespace: dict = {}
        exec(compile(new_source, original.__code__.co_filename, "exec"), original.__globals__, namespace)
        replacement = namespace[original.__name__]
        replacement.__doc__ = original.__doc__
        replacement.__wrapped__ = original
    except Exception:
        logger.warning(
            "fused_logprob_dispatch_patch: rebuilding %s failed; fp32 dHidden accumulation on XPU not enabled",
            _BACKWARD_FUNCTION,
            exc_info=True,
        )
        return
    setattr(kernels, _BACKWARD_FUNCTION, replacement)
    logger.info(
        "fused_logprob_dispatch_patch: XPU accumulates dHidden in fp32 across vocabulary chunks (verl gates this on "
        "hidden.is_cuda)"
    )


def _prepare_xpu_kernels(kernels) -> None:
    _use_dispatching_libdevice(kernels)
    _accumulate_dhidden_in_fp32(kernels)


def _aligned(tensor):
    """`tensor`, or a copy of it if it is 16-bit XPU data at an address that is not 4-byte aligned."""
    if tensor.device.type == "xpu" and tensor.element_size() == 2 and tensor.data_ptr() % 4:
        return tensor.clone()
    return tensor


def _align_inputs(mod) -> None:
    """Give verl's fused forward and backward 4-byte aligned `hidden` and `weight`.

    A bf16/fp16 view at an odd element offset is not 4-byte aligned. Intel 2D block loads (the tensor-descriptor path)
    and PyTorch's XPU matmul (used by the backward) then return wrong values without an error: seen on a B60 with
    torch 2.15 and Triton 3.9. The forward saves the tensors it uses for the backward, so one copy covers both.
    """
    function = getattr(mod, "LinearCrossEntropy", None)
    if function is None:
        logger.warning(
            "fused_logprob_dispatch_patch: verl's LinearCrossEntropy not found; bf16/fp16 inputs that are not 4-byte "
            "aligned may give wrong results on XPU"
        )
        return
    original = function.forward

    def forward(ctx, hidden, weight, *args, **kwargs):
        return original(ctx, _aligned(hidden), _aligned(weight), *args, **kwargs)

    function.forward = staticmethod(forward)


def _patch_dispatcher(mod) -> None:
    _align_inputs(mod)
    original = getattr(mod, _DISPATCH_FUNCTION)
    try:
        _prepare_xpu_kernels(original("xpu"))
        logger.info("fused_logprob_dispatch_patch: verl already accepts xpu, nothing to do")
        return
    except ValueError:
        pass

    def get_backend_kernels(device_type: str):
        if device_type != "xpu":
            return original(device_type)
        kernels = original("cuda")
        _prepare_xpu_kernels(kernels)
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
