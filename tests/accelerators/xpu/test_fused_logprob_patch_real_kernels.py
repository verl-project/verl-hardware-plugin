# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Run `fused_logprob_patch` against the installed verl's real Triton kernels, without a GPU.

verl's own forward and backward host code runs on meta tensors (shapes only), through Triton's real autotuner. Only
the last step, compiling and launching the kernel, is replaced by a recorder. This fails when verl changes how it
calls the kernels in a way the patch does not handle, for example a tile size moving from the autotune config to the
call. It does not check numbers or speed; those need an XPU.
"""

import inspect

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from verl_hardware_plugin.accelerators.xpu.patches import fused_logprob_patch as patch_mod  # noqa: E402

FORWARD, BACKWARD = patch_mod._TILED_KERNELS
TILE = (64, 128, 32, 16, 2)
HIDDEN, VOCAB, TOKENS = 256, 9504 + 131, 65  # two `_Split_Dlogits_N` vocabulary chunks


@pytest.fixture
def lce(monkeypatch):
    """verl's kernels module, with everything the patch changes restored afterwards."""
    import triton.runtime._allocation as alloc

    # Import failures must fail the test: a moved module also disables the patch.
    from verl.workers.kernel.linear_cross_entropy.triton import lce_cuda

    monkeypatch.setattr(alloc, "_allocator", alloc._allocator)
    monkeypatch.setattr("triton.set_allocator", lambda fn: None)
    monkeypatch.setattr(lce_cuda, "SUPPORT_CUDA_TMA", False)
    kernels = [getattr(lce_cuda, name) for name in patch_mod._TILED_KERNELS]
    # The XPU platform may have patched these kernels already: restore that state, including its `run` wrapper.
    saved = [(dict(vars(kernel)), dict(kernel.cache)) for kernel in kernels]
    yield lce_cuda
    for kernel, (attributes, cache) in zip(kernels, saved, strict=True):
        vars(kernel).clear()
        vars(kernel).update(attributes)
        kernel.cache.clear()
        kernel.cache.update(cache)


@pytest.fixture
def launches(monkeypatch):
    """Record every kernel launch as (kernel name, bound kernel arguments, compile options)."""
    from triton.runtime.jit import JITFunction

    seen = []

    def record(self, *args, grid=None, warmup=False, **kwargs):
        signature = inspect.signature(self.fn)
        options = {k: kwargs.pop(k) for k in list(kwargs) if k not in signature.parameters}
        bound = dict(signature.bind(*args, **kwargs).arguments)
        if callable(grid):
            grid(bound)
        seen.append((self.fn.__name__, bound, options))

    monkeypatch.setattr(JITFunction, "run", record)
    return seen


def _forward_backward(lce, topk=1):
    def zeros(*shape, dtype=torch.float32):
        return torch.zeros(*shape, dtype=dtype, device="meta")

    hidden = zeros(TOKENS, HIDDEN, dtype=torch.bfloat16)
    weight = zeros(VOCAB, HIDDEN, dtype=torch.bfloat16)
    labels = zeros(TOKENS, topk, dtype=torch.int64)
    none = lce.get_entropy_reduction_enum_number("none")
    _, _, maximum, acc, entropy_b = lce.efficient_entropy_forward(hidden, weight, labels, none, 1.0, None)
    lce.efficient_entropy_backward(
        dlogprobs=zeros(TOKENS, topk),
        dentropy=zeros(TOKENS),
        hidden=hidden,
        weight=weight,
        labels=labels,
        maximum=maximum,
        acc=acc,
        entropy_b=entropy_b,
        reduction=none,
        temperature=1.0,
    )


@pytest.mark.parametrize("topk", [1, 4])
def test_real_kernels_launch_with_the_xpu_tile(lce, launches, topk):
    patch_mod._patch_kernels_module(lce, TILE)
    _forward_backward(lce, topk)
    for name in (FORWARD, BACKWARD):
        calls = [(args, options) for kernel, args, options in launches if kernel == name]
        assert calls, f"verl no longer launches {name}; the patch tunes a kernel that is not used"
        for args, options in calls:
            assert (args["BLOCK_SIZE_M"], args["BLOCK_SIZE_N"], args["BLOCK_SIZE_K"]) == TILE[:3]
            assert (options["num_warps"], options["num_stages"]) == TILE[3:]
            assert args["USE_TMA"] is True  # tensor-descriptor path


def test_unpatched_kernels_launch(lce, launches):
    """The harness itself must work with verl's untouched kernels, so a failure above points at the patch."""
    _forward_backward(lce)
    assert {FORWARD, BACKWARD} <= {name for name, _, _ in launches}
