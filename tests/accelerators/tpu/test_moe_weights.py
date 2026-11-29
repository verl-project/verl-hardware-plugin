# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""CPU tests for the vLLM fused-MoE expert weight writers shared by the direct tpu-sync installs."""

import pytest
import torch

from verl_hardware_plugin.accelerators.tpu.rollout import moe_weights
from verl_hardware_plugin.accelerators.tpu.weight_sync.tpu_sync_parity import ExactParityCheck

E, INTER, HID, PAD = 3, 4, 6, 128  # experts, rank-local intermediate size, hidden size, vllm-torchtpu's padded half


def _experts(seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(E, INTER, HID, generator=g) for _ in range(2)), torch.randn(E, HID, INTER, generator=g)


def _reference(gate, up, down, layout):
    """``(w13, w2)`` as vLLM's loaders (+ vllm-torchtpu's re-layout for ``MOE_LAYOUT_TPU``) leave them."""
    if layout == moe_weights.MOE_LAYOUT_VLLM:
        return torch.cat([gate, up], dim=1), down.clone()
    w13 = torch.zeros(E, HID, 2 * PAD)
    w13[..., :INTER] = gate.transpose(1, 2)
    w13[..., PAD : PAD + INTER] = up.transpose(1, 2)
    w2 = torch.zeros(E, PAD, HID)
    w2[:, :INTER] = down.transpose(1, 2)
    return w13, w2


@pytest.mark.parametrize("layout", [moe_weights.MOE_LAYOUT_TPU, moe_weights.MOE_LAYOUT_VLLM])
def test_writers_match_vllm_layout(layout):
    (gate, up), down = _experts()
    ref_w13, ref_w2 = _reference(gate, up, down, layout)
    w13, w2 = torch.zeros_like(ref_w13), torch.zeros_like(ref_w2)
    moe_weights.write_w13(w13, gate, up, layout, check_padding=True)
    moe_weights.write_w2(w2, down, layout, check_padding=True)
    torch.testing.assert_close(w13, ref_w13, rtol=0, atol=0)
    torch.testing.assert_close(w2, ref_w2, rtol=0, atol=0)


def test_writers_refuse_wrong_shapes_layouts_and_nonzero_padding():
    (gate, up), down = _experts()
    w13, w2 = _reference(gate, up, down, moe_weights.MOE_LAYOUT_TPU)
    with pytest.raises(RuntimeError, match="w13_weight"):  # vLLM's own layout expected, vllm-torchtpu's found
        moe_weights.write_w13(w13.clone(), gate, up, moe_weights.MOE_LAYOUT_VLLM, check_padding=True)
    with pytest.raises(RuntimeError, match="w2_weight"):
        moe_weights.write_w2(w2.clone(), down, moe_weights.MOE_LAYOUT_VLLM, check_padding=True)
    with pytest.raises(RuntimeError, match="unknown MoE layout"):
        moe_weights.write_w13(w13.clone(), gate, up, "fp8", check_padding=True)
    for region, what in (((..., INTER), "w13 gate"), ((..., PAD + INTER), "w13 up")):
        bad = w13.clone()
        bad[region] = 1.0
        with pytest.raises(RuntimeError, match=f"{what} padding is not zero"):
            moe_weights.write_w13(bad, gate, up, moe_weights.MOE_LAYOUT_TPU, check_padding=True)
        moe_weights.write_w13(bad, gate, up, moe_weights.MOE_LAYOUT_TPU, check_padding=False)  # later syncs
    bad = w2.clone()
    bad[:, INTER] = 1.0
    with pytest.raises(RuntimeError, match="w2 padding is not zero"):
        moe_weights.write_w2(bad, down, moe_weights.MOE_LAYOUT_TPU, check_padding=True)


@pytest.mark.parametrize("layout", [moe_weights.MOE_LAYOUT_TPU, moe_weights.MOE_LAYOUT_VLLM])
def test_parity_hook_sees_every_written_region(layout):
    """``check`` compares each written region (not the padding) before it is overwritten."""
    (gate, up), down = _experts()
    w13, w2 = _reference(gate, up, down, layout)  # vLLM already holds the checkpoint (the step-0 case)
    parity = ExactParityCheck()
    moe_weights.write_w13(w13, gate, up, layout, True, check=parity.check, name="l0.w13_weight")
    moe_weights.write_w2(w2, down, layout, True, check=parity.check, name="l0.w2_weight")
    regions = 3 if layout == moe_weights.MOE_LAYOUT_TPU else 2  # w13 gate + up + w2, or w13 + w2
    assert parity.checked == regions and not parity.mismatched

    w2[1, 0, 0] += 1  # one misplaced expert value
    seen = []
    moe_weights.write_w13(w13, gate, up, layout, False, check=lambda n, t, r: seen.append(n), name="l0.w13_weight")
    parity = ExactParityCheck()
    moe_weights.write_w2(w2, down, layout, False, check=parity.check, name="l0.w2_weight")
    expected = ["l0.w13_weight[gate]", "l0.w13_weight[up]"] if regions == 3 else ["l0.w13_weight"]
    assert seen == expected
    assert [line.split(":")[0] for line in parity.mismatched] == ["l0.w2_weight"]


def test_expert_param_finds_and_caches_nested_keys():
    model_sd = {"model.layers.3.mlp.experts.routed_experts.w13_weight": torch.zeros(1)}
    cache: dict = {}

    def find(key):
        return key if key in model_sd else None

    key = moe_weights.expert_param(model_sd, find, "model.layers.3.mlp.experts", "w13_weight", cache)
    assert key == "model.layers.3.mlp.experts.routed_experts.w13_weight"
    assert cache == {("model.layers.3.mlp.experts", "w13_weight"): key}
    model_sd["language_model.model.layers.3.mlp.experts.w2_weight"] = torch.zeros(1)
    assert moe_weights.expert_param(model_sd, find, "model.layers.3.mlp.experts", "w2_weight", cache).startswith(
        "language_model."
    )
    with pytest.raises(RuntimeError, match="expected one vLLM parameter"):
        moe_weights.expert_param(model_sd, find, "model.layers.4.mlp.experts", "w13_weight", cache)


def test_format_ep_expert_weight_syncs_tpu_on_single_and_multi_chunk(monkeypatch):
    """``format_ep_expert_weight`` materializes lazy TPU tensors on both single-chunk and multi-chunk exports."""
    synced: list[int] = []
    monkeypatch.setattr(moe_weights, "_is_tpu_tensor", lambda _t: True)
    monkeypatch.setattr(moe_weights, "tpu_synchronize", lambda tensors: synced.append(len(tensors)))

    w13_in = torch.randn(E, 2 * INTER, HID, dtype=torch.bfloat16)
    quant = moe_weights.ExpertWireQuant(moe_weights.FP8_MOE_DTYPE, block_size=None, activation="silu")

    # 1. Unquantized BF16 EP: single sync of [out_w].
    out_bf16, scale_bf16 = moe_weights.format_ep_expert_weight(w13_in, "w13", quant=None)
    assert scale_bf16 is None and out_bf16.shape == (E, HID, 2 * INTER)
    assert synced == [1]

    # 2. Single-chunk quantized (num_experts <= per_chunk): syncs [q_gmm, scale] once (no double sync).
    synced.clear()
    q_single, s_single = moe_weights.format_ep_expert_weight(w13_in, "w13", quant=quant)
    assert s_single is not None and synced == [2]

    # 3. Multi-chunk quantized (chunk_bytes=1 -> 1 expert per chunk): syncs each chunk plus the concatenated pair.
    synced.clear()
    q_multi, s_multi = moe_weights.format_ep_expert_weight(w13_in, "w13", quant=quant, chunk_bytes=1)
    assert s_multi is not None and synced == [2] * (E + 1)
    assert torch.equal(q_single.view(torch.uint8), q_multi.view(torch.uint8))
    assert torch.equal(s_single, s_multi)


def test_expert_wire_quant_and_pad_validation():
    """``ExpertWireQuant`` rejects invalid dtypes, boolean/non-positive block_size, and swigluoai."""
    for bad_bs in (True, False, 0, -2, "128", (128, 128)):
        with pytest.raises(ValueError, match="positive int"):
            moe_weights.ExpertWireQuant.from_dict({"quant_dtype": "torch.float8_e4m3fn", "block_size": bad_bs})
    for bad_dtype in ("torch.bfloat16", "torch.float32", "torch.uint8", "not_a_dtype"):
        with pytest.raises(ValueError, match="dtype"):
            moe_weights.ExpertWireQuant.from_dict({"quant_dtype": bad_dtype})
    with pytest.raises(ValueError, match="not supported"):
        moe_weights.ExpertWireQuant.from_dict({"quant_dtype": "torch.float8_e4m3fn", "activation": "swigluoai"})
    with pytest.raises(ValueError, match="not supported"):
        moe_weights._pad_expert_for_gmm(torch.zeros(1, 4, 4), "w13", "swigluoai")


def _make_fp8_shared_linear(n_in: int, n_out: int, w_bf16: torch.Tensor | None = None):
    VllmFp8LinearMethodTPU = type("VllmFp8LinearMethodTPU", (), {})
    mod = torch.nn.Module()
    mod.quant_method = VllmFp8LinearMethodTPU()
    mod._tpu_weight_flipped = True
    if w_bf16 is None:
        q = torch.zeros(n_in, n_out, dtype=moe_weights.FP8_MOE_DTYPE)
        s = torch.ones(n_out, dtype=torch.float32)
    else:
        q, s = moe_weights.quantize_fp8_linear_kmajor(w_bf16)
    mod.weight = torch.nn.Parameter(q, requires_grad=False)
    mod.weight_scale = torch.nn.Parameter(s, requires_grad=False)
    return mod


def _make_nested_fmd_model(
    hidden: int = 8,
    shared_inter: int = 4,
    *,
    armed: bool = True,
    static_dispatch: bool = False,
    distinct_fmd_buffers: bool = False,
    gate_bf16: torch.Tensor | None = None,
    up_bf16: torch.Tensor | None = None,
    down_bf16: torch.Tensor | None = None,
    gate_w_bf16: torch.Tensor | None = None,
):
    VllmFp8MoEMethodTPU = type("VllmFp8MoEMethodTPU", (), {"_tpu_activation_str": "silu"})
    UnquantizedLinearMethod = type("UnquantizedLinearMethod", (), {})

    root = torch.nn.Module()
    root.language_model = torch.nn.Module()
    root.language_model.model = torch.nn.Module()
    layer = torch.nn.Module()
    mlp = torch.nn.Module()
    mlp.shared_expert = torch.nn.Module()
    gu_in = torch.cat([gate_bf16, up_bf16], dim=0) if gate_bf16 is not None and up_bf16 is not None else None
    mlp.shared_expert.gate_up_proj = _make_fp8_shared_linear(hidden, 2 * shared_inter, gu_in)
    mlp.shared_expert.down_proj = _make_fp8_shared_linear(shared_inter, hidden, down_bf16)
    mlp.shared_expert_gate = torch.nn.Module()
    mlp.shared_expert_gate.quant_method = UnquantizedLinearMethod()
    gw = (
        gate_w_bf16.to(torch.bfloat16).clone()
        if gate_w_bf16 is not None
        else torch.zeros(1, hidden, dtype=torch.bfloat16)
    )
    mlp.shared_expert_gate.weight = torch.nn.Parameter(gw, requires_grad=False)

    runner = torch.nn.Module()
    routed = torch.nn.Module()
    qm = VllmFp8MoEMethodTPU()
    if armed:
        qm._fused_moe_decode_op = object()
        if static_dispatch:
            qm._fused_moe_decode_qm_static_dispatch = True
    routed.quant_method = qm
    routed.w13_weight = torch.nn.Parameter(
        torch.zeros(2, hidden, 2 * PAD, dtype=moe_weights.FP8_MOE_DTYPE), requires_grad=False
    )
    routed.w2_weight = torch.nn.Parameter(
        torch.zeros(2, PAD, hidden, dtype=moe_weights.FP8_MOE_DTYPE), requires_grad=False
    )
    routed.w13_weight_scale_inv = torch.nn.Parameter(torch.ones(2, 1, 1, 2 * PAD), requires_grad=False)
    routed.w2_weight_scale_inv = torch.nn.Parameter(torch.ones(2, 1, 1, hidden), requires_grad=False)
    if armed and not static_dispatch:
        buf_sources = (
            ("_fmd_w1s", mlp.shared_expert.gate_up_proj.weight.data),
            ("_fmd_s1s", mlp.shared_expert.gate_up_proj.weight_scale.data),
            ("_fmd_w2s", mlp.shared_expert.down_proj.weight.data),
            ("_fmd_s2s", mlp.shared_expert.down_proj.weight_scale.data),
            ("_fmd_wg", mlp.shared_expert_gate.weight.data),
        )
        for name, src in buf_sources:
            routed.register_buffer(name, src.clone() if distinct_fmd_buffers else src, persistent=False)
    runner.routed_experts = routed
    mlp.experts = runner
    layer.mlp = mlp
    root.language_model.model.layers = torch.nn.ModuleList([layer])
    return root, routed


def test_quantize_fp8_linear_kmajor_and_fresh_tpu_buffer(monkeypatch):
    """``quantize_fp8_linear_kmajor`` matches per-channel ``quantize_expert_stack`` bit for bit and uses the TPU
    fresh-buffer path on TPU tensors."""
    g = torch.Generator().manual_seed(17)
    w = torch.randn(12, 8, generator=g, dtype=torch.bfloat16)
    w[0].zero_()
    w[1] = torch.tensor([-1e-6, 1e-6, -500.0, 500.0, 0.0, -0.0, 448.0, -448.0], dtype=torch.bfloat16)

    q_kn, s_1d = moe_weights.quantize_fp8_linear_kmajor(w)
    ref_q, ref_s = moe_weights.quantize_expert_stack(w, moe_weights.ExpertWireQuant(moe_weights.FP8_MOE_DTYPE, None))
    assert q_kn.shape == (8, 12) and q_kn.dtype == moe_weights.FP8_MOE_DTYPE and q_kn.is_contiguous()
    assert s_1d.shape == (12,) and s_1d.dtype == torch.float32 and s_1d.is_contiguous()
    assert torch.equal(q_kn.view(torch.uint8), ref_q.transpose(0, 1).contiguous().view(torch.uint8))
    assert torch.equal(s_1d.view(torch.int32), ref_s.reshape(-1).contiguous().view(torch.int32))
    assert float(s_1d[0].item()) == 0.0 and torch.equal(q_kn[:, 0].float(), torch.zeros(8))

    with pytest.raises(ValueError, match="2-D"):
        moe_weights.quantize_fp8_linear_kmajor(torch.zeros(2, 4, 4))

    # Exercise both TPU branches of _fresh_tpu_buffer (FP8 bf16 round-trip and non-FP8 + 0).
    ops: list[str] = []

    class _FakeTpuTensor:
        def __init__(self, dtype):
            self.dtype = dtype
            self.device = type("D", (), {"type": "tpu"})()

        def to(self, dtype):
            ops.append(f"to:{dtype}")
            return _FakeTpuTensor(dtype)

        def __add__(self, other):
            ops.append(f"add:{other}")
            return self

    monkeypatch.setattr(torch, "clone", lambda t, memory_format=None: _FakeTpuTensor(t.dtype))
    moe_weights._fresh_tpu_buffer(torch.zeros(2, 2, dtype=moe_weights.FP8_MOE_DTYPE))
    moe_weights._fresh_tpu_buffer(torch.zeros(2, dtype=torch.float32))
    assert ops == ["to:torch.bfloat16", f"to:{moe_weights.FP8_MOE_DTYPE}", "add:0"]


def test_discover_fp8_shared_experts_accepts_valid_modes_and_refuses_mismatches():
    """Validates ``main`` ``_fmd_*`` buffers, PR #3648 static dispatch, unarmed FP8 shared experts, and refusals."""

    def moe_mods(m):
        return [(n, mod) for n, mod in m.named_modules() if hasattr(mod, "w13_weight") and hasattr(mod, "quant_method")]

    # 1. Valid armed (main _fmd_* buffers), static dispatch (PR #3648), and unarmed FP8 shared_expert.
    m_fmd, _ = _make_nested_fmd_model(armed=True, static_dispatch=False)
    plans, why = moe_weights.discover_fp8_shared_experts(m_fmd, moe_mods(m_fmd))
    assert why == "" and plans is not None and len(plans) == 1
    assert plans[0].fused_moe_decode_armed and plans[0].has_fmd_buffers
    assert plans[0].mlp_prefix == "language_model.model.layers.0.mlp"
    assert plans[0].gate_weight_key == "language_model.model.layers.0.mlp.shared_expert_gate.weight"

    m_static, _ = _make_nested_fmd_model(armed=True, static_dispatch=True)
    plans_s, why_s = moe_weights.discover_fp8_shared_experts(m_static, moe_mods(m_static))
    assert why_s == "" and plans_s is not None and len(plans_s) == 1
    assert plans_s[0].fused_moe_decode_armed and not plans_s[0].has_fmd_buffers

    m_unarmed, _ = _make_nested_fmd_model(armed=False)
    plans_u, why_u = moe_weights.discover_fp8_shared_experts(m_unarmed, moe_mods(m_unarmed))
    assert why_u == "" and plans_u is not None and len(plans_u) == 1
    assert (
        not plans_u[0].fused_moe_decode_armed and not plans_u[0].has_fmd_buffers and plans_u[0].gate_weight_key is None
    )

    # 2. Refusals: missing / bad _fmd_* buffers, partial static buffers, stray buffers, bad shared_expert / gate.
    m_missing_buf, routed = _make_nested_fmd_model(armed=True)
    del routed._buffers["_fmd_s2s"]
    p, w = moe_weights.discover_fp8_shared_experts(m_missing_buf, moe_mods(m_missing_buf))
    assert p is None and "lacks buffers ['_fmd_s2s']" in w

    m_bad_shape, routed = _make_nested_fmd_model(armed=True)
    routed.register_buffer("_fmd_w1s", torch.zeros(4, 8, dtype=moe_weights.FP8_MOE_DTYPE), persistent=False)
    p, w = moe_weights.discover_fp8_shared_experts(m_bad_shape, moe_mods(m_bad_shape))
    assert p is None and "_fmd_w1s" in w

    m_bad_dtype, routed = _make_nested_fmd_model(armed=True)
    routed.register_buffer("_fmd_s1s", torch.ones(8, dtype=torch.bfloat16), persistent=False)
    p, w = moe_weights.discover_fp8_shared_experts(m_bad_dtype, moe_mods(m_bad_dtype))
    assert p is None and "_fmd_s1s" in w

    m_noncontig, routed = _make_nested_fmd_model(armed=True)
    routed.register_buffer("_fmd_w2s", torch.zeros(8, 4, dtype=moe_weights.FP8_MOE_DTYPE).t(), persistent=False)
    p, w = moe_weights.discover_fp8_shared_experts(m_noncontig, moe_mods(m_noncontig))
    assert p is None and "_fmd_w2s" in w and "contiguous=False" in w

    m_partial_static, routed = _make_nested_fmd_model(armed=True, static_dispatch=True)
    routed.register_buffer("_fmd_w1s", torch.zeros(8, 8, dtype=moe_weights.FP8_MOE_DTYPE), persistent=False)
    p, w = moe_weights.discover_fp8_shared_experts(m_partial_static, moe_mods(m_partial_static))
    assert p is None and "lacks buffers" in w

    m_stray, routed = _make_nested_fmd_model(armed=False)
    routed.register_buffer("_fmd_w1s", torch.zeros(8, 8, dtype=moe_weights.FP8_MOE_DTYPE), persistent=False)
    p, w = moe_weights.discover_fp8_shared_experts(m_stray, moe_mods(m_stray))
    assert p is None and "without _fused_moe_decode_op" in w

    m_not_flipped, _ = _make_nested_fmd_model(armed=True)
    m_not_flipped.language_model.model.layers[0].mlp.shared_expert.gate_up_proj._tpu_weight_flipped = False
    p, w = moe_weights.discover_fp8_shared_experts(m_not_flipped, moe_mods(m_not_flipped))
    assert p is None and "_tpu_weight_flipped=False" in w

    m_keep_vllm, _ = _make_nested_fmd_model(armed=True)
    m_keep_vllm.language_model.model.layers[0].mlp.shared_expert.down_proj._tpu_keep_vllm_weight_layout = True
    p, w = moe_weights.discover_fp8_shared_experts(m_keep_vllm, moe_mods(m_keep_vllm))
    assert p is None and "_tpu_keep_vllm_weight_layout=True" in w

    m_bias, _ = _make_nested_fmd_model(armed=True)
    m_bias.language_model.model.layers[0].mlp.shared_expert.gate_up_proj.bias = torch.nn.Parameter(torch.zeros(8))
    p, w = moe_weights.discover_fp8_shared_experts(m_bias, moe_mods(m_bias))
    assert p is None and "has bias" in w

    m_2d_scale, _ = _make_nested_fmd_model(armed=True)
    m_2d_scale.language_model.model.layers[0].mlp.shared_expert.down_proj.weight_scale = torch.nn.Parameter(
        torch.ones(1, 8), requires_grad=False
    )
    p, w = moe_weights.discover_fp8_shared_experts(m_2d_scale, moe_mods(m_2d_scale))
    assert p is None and "weight_scale is (1, 8)" in w

    m_flipped_gate, _ = _make_nested_fmd_model(armed=True)
    m_flipped_gate.language_model.model.layers[0].mlp.shared_expert_gate._tpu_weight_flipped = True
    p, w = moe_weights.discover_fp8_shared_experts(m_flipped_gate, moe_mods(m_flipped_gate))
    assert p is None and "is transposed" in w

    m_no_gate, _ = _make_nested_fmd_model(armed=True)
    del m_no_gate.language_model.model.layers[0].mlp._modules["shared_expert_gate"]
    p, w = moe_weights.discover_fp8_shared_experts(m_no_gate, moe_mods(m_no_gate))
    assert p is None and "fused shared+routed decode kernel without" in w

    m_half, _ = _make_nested_fmd_model(armed=False)
    m_half.language_model.model.layers[0].mlp.shared_expert.down_proj = torch.nn.Linear(4, 8, bias=False)
    p, w = moe_weights.discover_fp8_shared_experts(m_half, moe_mods(m_half))
    assert p is None and "mixes quantized and unquantized" in w

    m_tp_op, routed = _make_nested_fmd_model(armed=True)
    routed.quant_method._moe_tp_decode_op = object()
    p, w = moe_weights.discover_fp8_shared_experts(m_tp_op, moe_mods(m_tp_op))
    assert p is None and "fused shared+routed decode kernel" in w


@pytest.mark.parametrize("distinct_fmd_buffers", [False, True])
def test_write_fp8_shared_expert_updates_live_params_and_fmd_buffers_with_parity(distinct_fmd_buffers):
    """``write_fp8_shared_expert`` verifies parity on live params and ``_fmd_*`` buffers, catches stale buffers, and
    updates both live parameters and distinct ``_fmd_*`` buffers bit-exactly."""
    g0 = torch.Generator().manual_seed(0)
    gate0 = torch.randn(4, 8, generator=g0, dtype=torch.bfloat16)
    up0 = torch.randn(4, 8, generator=g0, dtype=torch.bfloat16)
    down0 = torch.randn(8, 4, generator=g0, dtype=torch.bfloat16)
    gw0 = torch.randn(1, 8, generator=g0, dtype=torch.bfloat16)

    model, routed = _make_nested_fmd_model(
        8,
        4,
        armed=True,
        distinct_fmd_buffers=distinct_fmd_buffers,
        gate_bf16=gate0,
        up_bf16=up0,
        down_bf16=down0,
        gate_w_bf16=gw0,
    )
    moe_mods = [(n, m) for n, m in model.named_modules() if hasattr(m, "w13_weight") and hasattr(m, "quant_method")]
    plans, why = moe_weights.discover_fp8_shared_experts(model, moe_mods)
    assert why == "" and plans is not None and len(plans) == 1
    sp = plans[0]
    sd = model.state_dict()

    # Step 0 exact parity passes (checks both live params and all 5 _fmd_* buffers).
    parity = ExactParityCheck()
    moe_weights.write_fp8_shared_expert(
        sp, sd, lambda k: k if k in sd else None, "model.layers.0", gate0, up0, down0, gw0, check=parity.check
    )
    assert parity.checked == 10 and not parity.mismatched

    # Step 1 updates both live parameters and all 5 _fmd_* buffers bit-exactly (even when buffers are distinct).
    g1 = torch.Generator().manual_seed(9)
    gate1 = torch.randn(4, 8, generator=g1, dtype=torch.bfloat16)
    up1 = torch.randn(4, 8, generator=g1, dtype=torch.bfloat16)
    down1 = torch.randn(8, 4, generator=g1, dtype=torch.bfloat16)
    gw1 = torch.randn(1, 8, generator=g1, dtype=torch.bfloat16)
    moe_weights.write_fp8_shared_expert(
        sp, sd, lambda k: k if k in sd else None, "model.layers.0", gate1, up1, down1, gw1
    )
    ref_gu_q, ref_gu_s = moe_weights.quantize_fp8_linear_kmajor(torch.cat([gate1, up1], dim=0))
    ref_dn_q, ref_dn_s = moe_weights.quantize_fp8_linear_kmajor(down1)
    assert torch.equal(sd[sp.gate_up_weight_key].view(torch.uint8), ref_gu_q.view(torch.uint8))
    assert torch.equal(sd[sp.gate_up_scale_key].view(torch.int32), ref_gu_s.view(torch.int32))
    assert torch.equal(sd[sp.down_weight_key].view(torch.uint8), ref_dn_q.view(torch.uint8))
    assert torch.equal(sd[sp.down_scale_key].view(torch.int32), ref_dn_s.view(torch.int32))
    assert torch.equal(sd[sp.gate_weight_key], gw1)
    assert torch.equal(routed._fmd_w1s.view(torch.uint8), ref_gu_q.view(torch.uint8))
    assert torch.equal(routed._fmd_s1s.view(torch.int32), ref_gu_s.view(torch.int32))
    assert torch.equal(routed._fmd_w2s.view(torch.uint8), ref_dn_q.view(torch.uint8))
    assert torch.equal(routed._fmd_s2s.view(torch.int32), ref_dn_s.view(torch.int32))
    assert torch.equal(routed._fmd_wg, gw1)

    # Corrupting a distinct _fmd_w2s buffer alone is caught by ExactParityCheck.
    if distinct_fmd_buffers:
        routed._fmd_w2s[0, 0] = torch.tensor(
            -float(routed._fmd_w2s[0, 0].float().item()) - 4.0, dtype=moe_weights.FP8_MOE_DTYPE
        )
        bad_parity = ExactParityCheck()
        moe_weights.write_fp8_shared_expert(
            sp, sd, lambda k: k if k in sd else None, "model.layers.0", gate1, up1, down1, gw1, check=bad_parity.check
        )
        assert len(bad_parity.mismatched) == 1 and "_fmd_w2s" in bad_parity.mismatched[0]


def test_plan_fp8_shared_experts_refuses_unparseable_or_mismatched_layers_when_armed():
    """Armed ``fused_moe_decode`` layers fail closed when ``layers.<N>`` cannot be parsed on either side."""
    model, _ = _make_nested_fmd_model(hidden=8, shared_inter=2, armed=True)
    moe_mods = [(n, m) for n, m in model.named_modules() if hasattr(m, "w13_weight") and hasattr(m, "quant_method")]
    plans, why = moe_weights.discover_fp8_shared_experts(model, moe_mods)
    assert why == "" and plans is not None

    def make_shapes(block: str, tp: int = 2) -> dict[str, list[int]]:
        return {
            f"{block}.mlp.shared_expert.gate_proj.weight": [2 * tp, 8],
            f"{block}.mlp.shared_expert.up_proj.weight": [2 * tp, 8],
            f"{block}.mlp.shared_expert.down_proj.weight": [8, 2 * tp],
            f"{block}.mlp.shared_expert_gate.weight": [1, 8],
        }

    # Happy path: both sides parse layers.0.
    planned, why = moe_weights.plan_fp8_shared_experts(
        plans, {"model.layers.0"}, moe_mods, make_shapes("model.layers.0"), tp_size=2, vllm_model=model
    )
    assert why == "" and planned is not None and list(planned) == ["model.layers.0"]

    # Unparseable trainer block name (no layers.<N>) -> refused when armed.
    p, w = moe_weights.plan_fp8_shared_experts(
        plans, {"model.blocks.0"}, moe_mods, make_shapes("model.blocks.0"), tp_size=2, vllm_model=model
    )
    assert p is None and "cannot verify layer alignment" in w

    # Mismatched layer index -> refused.
    p, w = moe_weights.plan_fp8_shared_experts(
        plans, {"model.layers.1"}, moe_mods, make_shapes("model.layers.1"), tp_size=2, vllm_model=model
    )
    assert p is None and "does not align" in w

    # Unparseable vLLM module hierarchy (model.blocks.0.mlp instead of layers.0) -> refused when armed.
    m_blocks = torch.nn.Module()
    m_blocks.model = torch.nn.Module()
    m_blocks.model.blocks = torch.nn.ModuleList([model.language_model.model.layers[0]])
    blk_moe = [(n, m) for n, m in m_blocks.named_modules() if hasattr(m, "w13_weight") and hasattr(m, "quant_method")]
    blk_plans, blk_why = moe_weights.discover_fp8_shared_experts(m_blocks, blk_moe)
    assert blk_why == "" and blk_plans is not None
    p, w = moe_weights.plan_fp8_shared_experts(
        blk_plans, {"model.layers.0"}, blk_moe, make_shapes("model.layers.0"), tp_size=2, vllm_model=m_blocks
    )
    assert p is None and "cannot verify layer alignment" in w


def test_plan_fp8_shared_experts_validates_tp_divisibility_and_local_shard_shapes():
    """``plan_fp8_shared_experts`` checks TP divisibility and live local/``_fmd_*`` shapes up front at plan time."""
    model, routed = _make_nested_fmd_model(hidden=8, shared_inter=2, armed=True, distinct_fmd_buffers=True)
    moe_mods = [(n, m) for n, m in model.named_modules() if hasattr(m, "w13_weight") and hasattr(m, "quant_method")]
    plans, why = moe_weights.discover_fp8_shared_experts(model, moe_mods)
    assert why == "" and plans is not None

    base_shapes = {
        "model.layers.0.mlp.shared_expert.gate_proj.weight": [4, 8],
        "model.layers.0.mlp.shared_expert.up_proj.weight": [4, 8],
        "model.layers.0.mlp.shared_expert.down_proj.weight": [8, 4],
        "model.layers.0.mlp.shared_expert_gate.weight": [1, 8],
    }

    # Global intermediate dim not divisible by tp_size -> refused at plan time.
    for key, bad_shape in (
        ("model.layers.0.mlp.shared_expert.gate_proj.weight", [5, 8]),
        ("model.layers.0.mlp.shared_expert.up_proj.weight", [5, 8]),
        ("model.layers.0.mlp.shared_expert.down_proj.weight", [8, 5]),
    ):
        p, w = moe_weights.plan_fp8_shared_experts(
            plans, {"model.layers.0"}, moe_mods, {**base_shapes, key: bad_shape}, tp_size=2, vllm_model=model
        )
        assert p is None and "does not split evenly over TP=2" in w

    # Non-2D wire tensor -> refused at plan time.
    p, w = moe_weights.plan_fp8_shared_experts(
        plans,
        {"model.layers.0"},
        moe_mods,
        {**base_shapes, "model.layers.0.mlp.shared_expert.gate_proj.weight": [1, 4, 8]},
        tp_size=2,
        vllm_model=model,
    )
    assert p is None and "expected 2-D" in w

    # Divisible global shape whose local shard mismatches live vLLM shared_expert (e.g. replicated vs TP=2).
    for key, bad_shape in (
        ("model.layers.0.mlp.shared_expert.gate_proj.weight", [8, 8]),
        ("model.layers.0.mlp.shared_expert.down_proj.weight", [8, 8]),
        ("model.layers.0.mlp.shared_expert_gate.weight", [2, 8]),
    ):
        p, w = moe_weights.plan_fp8_shared_experts(
            plans, {"model.layers.0"}, moe_mods, {**base_shapes, key: bad_shape}, tp_size=2, vllm_model=model
        )
        assert p is None and "shards to local" in w

    # Module tp_size mismatch -> refused at plan time.
    plans[0].gate_up_module.tp_size = 1
    p, w = moe_weights.plan_fp8_shared_experts(
        plans, {"model.layers.0"}, moe_mods, base_shapes, tp_size=2, vllm_model=model
    )
    assert p is None and "tp_size 1 != 2" in w
    del plans[0].gate_up_module.tp_size

    # Drifted live _fmd_* buffer shape -> refused at plan time.
    routed.register_buffer("_fmd_w1s", torch.zeros(8, 2, dtype=moe_weights.FP8_MOE_DTYPE), persistent=False)
    p, w = moe_weights.plan_fp8_shared_experts(
        plans, {"model.layers.0"}, moe_mods, base_shapes, tp_size=2, vllm_model=model
    )
    assert p is None and "_fmd_w1s" in w
