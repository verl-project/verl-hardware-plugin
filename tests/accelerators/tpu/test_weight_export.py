# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""CPU tests for TPU TrainerWeights FP8 MoE export dtype rounding."""

from types import SimpleNamespace

import pytest
import torch
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

from verl_hardware_plugin.accelerators.tpu.engines import weight_export
from verl_hardware_plugin.accelerators.tpu.engines.weight_export import TrainerWeights
from verl_hardware_plugin.accelerators.tpu.rollout import moe_weights, qwen3_5_layout, qwen3_moe_layout

EXPERTS = "model.layers.0.mlp.experts"
E, INTER, HID = 2, 4, 8
FP8 = torch.float8_e4m3fn

CONFIG = SimpleNamespace(
    model_type="qwen3_5_moe_text",
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=4,
    linear_value_head_dim=4,
    moe_intermediate_size=INTER,
)


def _midpoint_bf16_experts() -> tuple[torch.Tensor, torch.Tensor]:
    """Builds bf16 expert weights whose entries sit on exact FP8 E4M3FN half-ULP midpoint ties.

    Setting one element per output channel to ``448.0`` (``FP8_E4M3FN_MAX``) makes the per-channel FP8 scale
    exact ``1.0``, so ``1.0625, 1.1875, ..., 1.9375`` (all exact in bf16) sit on exact half-ULP midpoints between
    adjacent FP8 E4M3FN values (spacing ``0.125`` in ``[1.0, 2.0)``).
    """
    midpoints = torch.tensor([1.0625, 1.1875, 1.3125, 1.4375, 1.5625, 1.6875, 1.8125, 1.9375], dtype=torch.bfloat16)
    gate_up = midpoints.view(1, 1, HID).expand(E, 2 * INTER, HID).clone()
    gate_up[:, :, 0] = 448.0
    down = midpoints[:INTER].view(1, 1, INTER).expand(E, HID, INTER).clone()
    down[:, :, 0] = 448.0
    return gate_up, down


def _assert_bits_equal(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, label
    if actual.dtype == FP8:
        actual, expected = actual.view(torch.uint8), expected.view(torch.uint8)
    assert torch.equal(actual, expected), label


def _make_shard0_dtensor(full: torch.Tensor, local: torch.Tensor) -> DTensor:
    class _FakeMesh:
        ndim = 1
        device_type = "cpu"

        def size(self, d: int = 0) -> int:
            return 2

        def get_coordinate(self):
            return [0]

    spec = DTensorSpec(_FakeMesh(), (Shard(0),), tensor_meta=TensorMeta(full.shape, full.stride(), full.dtype))  # type: ignore[arg-type]
    return DTensor(local.clone(), spec, requires_grad=False)


def test_export_ep_fp8_rounds_fp32_master_weights_to_bf16_before_quantizing():
    """Sub-bf16 FP32 Adam steps across FP8 half-ULP midpoints must not alter exported FP8 weights or scales.

    Covers all trainer EP FP8 export paths: ``TrainerWeights`` dense replicated, ``TrainerWeights`` FSDP ``Shard(0)``
    DTensor, ``TrainerWeights`` fused expert stacks (Qwen3-MoE), and ``qwen3_5_layout.make_tpu_sync_local_layout``.
    """
    gu_bf16, dn_bf16 = _midpoint_bf16_experts()
    step = 5e-7
    gu_fp32 = gu_bf16.float() + step
    dn_fp32 = dn_bf16.float() + step

    # The bf16 trainer forward pass sees zero change from a 5e-7 update on ~1.0-scale weights.
    assert torch.equal(gu_fp32.to(torch.bfloat16), gu_bf16)
    assert torch.equal(dn_fp32.to(torch.bfloat16), dn_bf16)

    quant = moe_weights.ExpertWireQuant(FP8, None)
    ref_w13, ref_s13 = moe_weights.format_ep_expert_weight(gu_bf16, "w13", quant)
    ref_w2, ref_s2 = moe_weights.format_ep_expert_weight(dn_bf16, "w2", quant)
    assert ref_s13 is not None and ref_s2 is not None

    # Regression proof: quantizing raw FP32 directly coherently flips midpoint weights upward by +1 FP8 ULP.
    raw_w13, _ = moe_weights.format_ep_expert_weight(gu_fp32, "w13", quant)
    raw_w2, _ = moe_weights.format_ep_expert_weight(dn_fp32, "w2", quant)
    assert not torch.equal(raw_w13.view(torch.uint8), ref_w13.view(torch.uint8))
    assert not torch.equal(raw_w2.view(torch.uint8), ref_w2.view(torch.uint8))
    assert float((raw_w13.float() - ref_w13.float()).sum()) > 0.0
    assert float((raw_w2.float() - ref_w2.float()).sum()) > 0.0

    # 1. TrainerWeights dense replicated path (Qwen3.5).
    tw_dense = TrainerWeights(
        {f"{EXPERTS}.gate_up_proj": gu_fp32.clone(), f"{EXPERTS}.down_proj": dn_fp32.clone()},
        [],
        "cpu",
        rollout_expert_parallel=True,
        rollout_fp8_moe=True,
    )
    out_dense = {n: t for n, t, _ in tw_dense.local_shards()}
    _assert_bits_equal(out_dense[f"{EXPERTS}.w13_ep"], ref_w13, "dense w13")
    _assert_bits_equal(out_dense[f"{EXPERTS}.w13_scale_ep"], ref_s13, "dense s13")
    _assert_bits_equal(out_dense[f"{EXPERTS}.w2_ep"], ref_w2, "dense w2")
    _assert_bits_equal(out_dense[f"{EXPERTS}.w2_scale_ep"], ref_s2, "dense s2")

    # 2. TrainerWeights FSDP Shard(0) DTensor path (rank 0 holds expert [0]).
    gu_s0 = _make_shard0_dtensor(gu_fp32, gu_fp32[:1])
    dn_s0 = _make_shard0_dtensor(dn_fp32, dn_fp32[:1])
    tw_s0 = TrainerWeights(
        {f"{EXPERTS}.gate_up_proj": gu_s0, f"{EXPERTS}.down_proj": dn_s0},
        [],
        "cpu",
        rollout_expert_parallel=True,
        rollout_fp8_moe=True,
    )
    out_s0 = {n: (t, shard) for n, t, shard in tw_s0.local_shards()}
    assert out_s0[f"{EXPERTS}.w13_ep"][1] == (2, 0)
    assert out_s0[f"{EXPERTS}.w2_ep"][1] == (2, 0)
    _assert_bits_equal(out_s0[f"{EXPERTS}.w13_ep"][0], ref_w13[:1], "shard0 w13")
    _assert_bits_equal(out_s0[f"{EXPERTS}.w13_scale_ep"][0], ref_s13[:1], "shard0 s13")
    _assert_bits_equal(out_s0[f"{EXPERTS}.w2_ep"][0], ref_w2[:1], "shard0 w2")
    _assert_bits_equal(out_s0[f"{EXPERTS}.w2_scale_ep"][0], ref_s2[:1], "shard0 s2")

    # 3. TrainerWeights fused expert-stack path (Qwen3-MoE gate_proj / up_proj / down_proj).
    gate_fp32, up_fp32 = gu_fp32[:, :INTER].clone(), gu_fp32[:, INTER:].clone()
    stacks = [
        (gate_fp32, [(f"{EXPERTS}.{e}.gate_proj.weight", (INTER, HID)) for e in range(E)]),
        (up_fp32, [(f"{EXPERTS}.{e}.up_proj.weight", (INTER, HID)) for e in range(E)]),
        (dn_fp32.clone(), [(f"{EXPERTS}.{e}.down_proj.weight", (HID, INTER)) for e in range(E)]),
    ]
    tw_stack = TrainerWeights(
        {},
        stacks,
        "cpu",
        expert_stack_wire=qwen3_moe_layout.expert_stack_wire_name,
        rollout_expert_parallel=True,
        rollout_fp8_moe=True,
    )
    out_stack = {n: t for n, t, _ in tw_stack.local_shards()}
    _assert_bits_equal(out_stack[f"{EXPERTS}.w13_ep"], ref_w13, "stack w13")
    _assert_bits_equal(out_stack[f"{EXPERTS}.w13_scale_ep"], ref_s13, "stack s13")
    _assert_bits_equal(out_stack[f"{EXPERTS}.w2_ep"], ref_w2, "stack w2")
    _assert_bits_equal(out_stack[f"{EXPERTS}.w2_scale_ep"], ref_s2, "stack s2")

    # 4. qwen3_5_layout.make_tpu_sync_local_layout standalone FP8 EP path.
    local_layout = qwen3_5_layout.make_tpu_sync_local_layout(CONFIG, expert_parallel=True, fp8_moe=True)
    out_layout = local_layout({f"{EXPERTS}.gate_up_proj": gu_fp32.clone(), f"{EXPERTS}.down_proj": dn_fp32.clone()})
    _assert_bits_equal(out_layout[f"{EXPERTS}.w13_ep"], ref_w13, "local_layout w13")
    _assert_bits_equal(out_layout[f"{EXPERTS}.w13_scale_ep"], ref_s13, "local_layout s13")
    _assert_bits_equal(out_layout[f"{EXPERTS}.w2_ep"], ref_w2, "local_layout w2")
    _assert_bits_equal(out_layout[f"{EXPERTS}.w2_scale_ep"], ref_s2, "local_layout s2")


@pytest.mark.parametrize("path", ["trainer_weights", "local_layout"])
def test_export_ep_fp8_bfloat16_input_is_bit_identical_and_noop_cast(monkeypatch, path):
    """Under ``PARAM_DTYPE=bfloat16``, casting to bf16 before FP8 quantization is a zero-copy no-op."""
    gu_bf16, dn_bf16 = _midpoint_bf16_experts()
    quant = moe_weights.ExpertWireQuant(FP8, None)
    ref_w13, ref_s13 = moe_weights.format_ep_expert_weight(gu_bf16, "w13", quant)
    ref_w2, ref_s2 = moe_weights.format_ep_expert_weight(dn_bf16, "w2", quant)
    assert ref_s13 is not None and ref_s2 is not None

    seen_bases: dict[str, torch.Tensor] = {}
    orig_format = moe_weights.format_ep_expert_weight

    def spy_format(weight, kind, q=None, *args, **kwargs):
        seen_bases[kind] = weight
        return orig_format(weight, kind, q, *args, **kwargs)

    if path == "trainer_weights":
        monkeypatch.setattr(weight_export, "format_ep_expert_weight", spy_format)
        tw = TrainerWeights(
            {f"{EXPERTS}.gate_up_proj": gu_bf16, f"{EXPERTS}.down_proj": dn_bf16},
            [],
            "cpu",
            rollout_expert_parallel=True,
            rollout_fp8_moe=True,
        )
        out = {n: t for n, t, _ in tw.local_shards()}
    else:
        monkeypatch.setattr(qwen3_5_layout, "format_ep_expert_weight", spy_format)
        out = qwen3_5_layout.make_tpu_sync_local_layout(CONFIG, expert_parallel=True, fp8_moe=True)(
            {f"{EXPERTS}.gate_up_proj": gu_bf16, f"{EXPERTS}.down_proj": dn_bf16}
        )

    assert seen_bases["w13"] is gu_bf16
    assert seen_bases["w2"] is dn_bf16
    _assert_bits_equal(out[f"{EXPERTS}.w13_ep"], ref_w13, f"{path} bf16 w13")
    _assert_bits_equal(out[f"{EXPERTS}.w13_scale_ep"], ref_s13, f"{path} bf16 s13")
    _assert_bits_equal(out[f"{EXPERTS}.w2_ep"], ref_w2, f"{path} bf16 w2")
    _assert_bits_equal(out[f"{EXPERTS}.w2_scale_ep"], ref_s2, f"{path} bf16 s2")
