# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Real-hardware checks for `fused_logprob_dispatch_patch` on verl's own Triton kernels.

`test_fused_logprob_dispatch_patch_xpu.py` checks the patch logic against stub modules. This runs verl's
`linear_cross_entropy` on an XPU and compares it with an fp64 CPU reference:

- softcap kernels load and are accurate (they fail with `ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED` without the
  libdevice swap);
- dHidden accumulated across several `_Split_Dlogits_N` vocabulary chunks is as accurate as dW, which has no
  cross-chunk accumulation, and more accurate than verl's unpatched backward;
- results do not depend on the address of `hidden` and `weight`.

Skipped unless an XPU and verl's fused kernels are present, so the CPU CI run is unaffected.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

pytestmark = pytest.mark.skipif(not (hasattr(torch, "xpu") and torch.xpu.is_available()), reason="needs an XPU")

lce_kernel = pytest.importorskip("verl.workers.kernel.linear_cross_entropy.triton.lce_kernel")

from verl.workers.kernel.linear_cross_entropy import linear_cross_entropy  # noqa: E402
from verl_hardware_plugin.accelerators.xpu.patches import fused_logprob_dispatch_patch as patch_mod  # noqa: E402

# `_Split_Dlogits_N` processes the vocabulary in chunks of 9504 columns: 4 full chunks plus a partial one.
VOCAB = 4 * 9504 + 131
HIDDEN = 1024
TOKENS = 512


@pytest.fixture(scope="module")
def kernels():
    patch_mod.apply()
    return lce_kernel._get_backend_kernels("xpu")


def _inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    hidden = (torch.randn(TOKENS, HIDDEN, generator=g) * 0.5).bfloat16()
    weight = (torch.randn(VOCAB, HIDDEN, generator=g) * 0.05).bfloat16()
    labels = torch.randint(0, VOCAB, (TOKENS,), generator=g)
    g_lp = torch.randn(TOKENS, generator=g)
    g_ent = torch.randn(TOKENS, generator=g) * 0.1
    return hidden, weight, labels, g_lp, g_ent


def _reference(hidden, weight, labels, g_lp, g_ent, softcap=None):
    h = hidden.double().requires_grad_()
    w = weight.double().requires_grad_()
    logits = h @ w.T
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    lse = torch.logsumexp(logits, -1)
    lp = logits.gather(-1, labels[:, None])[:, 0] - lse
    ent = lse - (torch.softmax(logits, -1) * logits).sum(-1)
    ((g_lp.double() * lp).sum() + (g_ent.double() * ent).sum()).backward()
    return lp.detach(), h.grad, w.grad


def _run(hidden, weight, labels, g_lp, g_ent, softcap=None):
    h = hidden.to("xpu").requires_grad_()
    w = weight.to("xpu").requires_grad_()
    lp, ent = linear_cross_entropy(h, w, labels.to("xpu"), 1.0, "none", softcap=softcap, impl_backend="triton")
    ((g_lp.to("xpu") * lp).sum() + (g_ent.to("xpu") * ent).sum()).backward()
    torch.xpu.synchronize()
    return lp.detach().double().cpu(), h.grad.double().cpu(), w.grad.double().cpu()


def _rel(actual, expected):
    return ((actual - expected).norm() / expected.norm()).item()


def test_softcap_kernels_load_and_match_fp64(kernels):
    inputs = _inputs(seed=1)
    lp_ref, dh_ref, dw_ref = _reference(*inputs, softcap=30.0)
    lp, dh, dw = _run(*inputs, softcap=30.0)
    assert (lp - lp_ref).abs().max().item() < 1e-4
    assert _rel(dh, dh_ref) < 1e-2
    assert _rel(dw, dw_ref) < 1e-2


def test_multi_chunk_dhidden_is_as_accurate_as_dweight(kernels, monkeypatch):
    inputs = _inputs()
    _, dh_ref, dw_ref = _reference(*inputs)

    _, dh, dw = _run(*inputs)
    dh_err, dw_err = _rel(dh, dh_ref), _rel(dw, dw_ref)
    # dW is computed per chunk with no cross-chunk accumulation, so it is the accuracy dHidden should reach.
    assert dh_err < 1.5 * dw_err, f"dHidden rel err {dh_err:.2e} vs dW {dw_err:.2e}"

    original = getattr(kernels.efficient_entropy_backward, "__wrapped__", None)
    if original is None:  # verl itself accumulates in fp32 on XPU: nothing to compare against
        return
    monkeypatch.setattr(kernels, "efficient_entropy_backward", original)
    _, dh_unpatched, _ = _run(*inputs)
    assert dh_err < _rel(dh_unpatched, dh_ref), "the patched backward should beat verl's per-chunk bf16 rounding"


@pytest.mark.parametrize("hidden_offset, weight_offset", [(1, 0), (0, 1), (1, 1), (2, 2)])
def test_result_does_not_depend_on_input_alignment(kernels, hidden_offset, weight_offset):
    """An odd element offset gives a bf16 address that is not 4-byte aligned; Intel block loads misread it."""

    def at_offset(tensor, offset):
        buffer = torch.empty(tensor.numel() + offset, device="xpu", dtype=tensor.dtype)
        return buffer[offset:].view_as(tensor).copy_(tensor)

    hidden, weight, *rest = _inputs(seed=2)
    expected = _run(hidden, weight, *rest)
    actual = _run(at_offset(hidden, hidden_offset), at_offset(weight, weight_offset), *rest)
    for name, got, want in zip(("log-prob", "dHidden", "dWeight"), actual, expected, strict=True):
        assert _rel(got, want) < 1e-3, f"{name} changes with the input address"
