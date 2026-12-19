# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""The XPU TorchTitan engine: registered for (xpu, intel), and the oneCCL AVG workaround reaches every FSDP2 module."""

import pytest
import torch

pytest.importorskip("torchtitan")
pytest.importorskip("verl")

from verl.workers.engine.base import EngineRegistry  # noqa: E402
from verl.workers.engine.torchtitan.transformer_impl import TorchTitanEngineWithLMHead  # noqa: E402

from verl_hardware_plugin.accelerators.xpu.engines import torchtitan_xpu  # noqa: E402


def test_registered_for_xpu_intel(monkeypatch):
    monkeypatch.setenv("VERL_ENGINE_DEVICE", "xpu")
    monkeypatch.setenv("VERL_ENGINE_VENDOR", "intel")
    cls = EngineRegistry.get_engine_cls("language_model", "torchtitan")
    assert cls is torchtitan_xpu.TorchTitanXPUEngineWithLMHead
    assert issubclass(cls, TorchTitanEngineWithLMHead)


def test_stock_registration_untouched(monkeypatch):
    monkeypatch.setenv("VERL_ENGINE_DEVICE", "cuda")
    monkeypatch.setenv("VERL_ENGINE_VENDOR", "nvidia")
    assert EngineRegistry.get_engine_cls("language_model", "torchtitan") is TorchTitanEngineWithLMHead


class _FakeFSDP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.forced = False

    def set_force_sum_reduction_for_comms(self, value):
        self.forced = value


def test_force_sum_reaches_every_fsdp_module_in_every_part():
    part_a = _FakeFSDP()
    part_a.add_module("layer", _FakeFSDP())
    part_a.add_module("plain", torch.nn.Linear(2, 2))
    part_b = _FakeFSDP()
    count = torchtitan_xpu._force_sum_reduction_on_all_fsdp_modules([part_a, part_b])
    assert count == 3
    assert part_a.forced and part_a.layer.forced and part_b.forced


class FlexAttention(torch.nn.Module):  # same class name TorchTitan uses; the hook matches by name
    def forward(self, q, k, v, *, attention_masks=None):
        return q, k, v


def test_qkv_dtype_hook_casts_q_and_k_to_v():
    attn = FlexAttention()
    wrapper = torch.nn.Sequential(attn)
    assert torchtitan_xpu._register_qkv_dtype_hooks([wrapper]) == 1
    q = torch.randn(1, 4, 2, 8, dtype=torch.float32)
    k = torch.randn(1, 4, 2, 8, dtype=torch.float32)
    v = torch.randn(1, 4, 2, 8, dtype=torch.bfloat16)
    out_q, out_k, out_v = attn(q, k, v, attention_masks=None)
    assert out_q.dtype == out_k.dtype == out_v.dtype == torch.bfloat16
    assert out_v is v


def test_qkv_dtype_hook_leaves_matching_dtypes_alone():
    attn = FlexAttention()
    torchtitan_xpu._register_qkv_dtype_hooks([torch.nn.Sequential(attn)])
    q = torch.randn(1, 4, 2, 8, dtype=torch.bfloat16)
    out_q, _, _ = attn(q, q.clone(), q.clone())
    assert out_q is q
