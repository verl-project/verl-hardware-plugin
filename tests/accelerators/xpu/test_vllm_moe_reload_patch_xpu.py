# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""After a direct reload the XPU MoE kernel must be rebuilt from the new weights, exactly once.

Two fakes: the older vLLM, which builds the kernel at the first forward pass (the kernel prepacks when created), and
vLLM 0.35+, which prepacks in `XPUExperts.process_weights_after_loading` and skips that step on a weight update.
"""

import sys
import types

import pytest
import torch

from verl_hardware_plugin.accelerators.xpu.patches import vllm_moe_reload_patch as patch_mod

LIFECYCLE, EXPERTS, METHOD = patch_mod._TARGETS


class _Kernel:
    """Stands in for XpuFusedMoe: transposes the weights in place once and marks them."""

    built = 0

    def __init__(self, w13, mark=True):
        type(self).built += 1
        if mark and not hasattr(w13, "xpu_fused_moe"):
            w13.data = w13.data.transpose(-1, -2).contiguous()
            w13.xpu_fused_moe = True
        self.w13 = w13


def _fake_modules(mark=True):
    lifecycle, experts = types.ModuleType(LIFECYCLE), types.ModuleType(EXPERTS)

    @torch.no_grad()  # as in vLLM; the decorator sets `__wrapped__`
    def begin_direct_reload(model):
        for param in model.parameters():  # what vLLM does: back to the checkpoint layout
            param.data = param.data.view(2, 6, 4)

    class XPUExperts:
        fused_moe_impl = None

        def apply(self, w13):
            if self.fused_moe_impl is None:
                self.fused_moe_impl = _Kernel(w13, mark)
            return self.fused_moe_impl.w13.data.clone()

    lifecycle.begin_direct_reload = begin_direct_reload
    experts.XPUExperts = XPUExperts
    return lifecycle, experts


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    before = list(sys.meta_path)
    monkeypatch.setattr(patch_mod, "_applied", False)
    monkeypatch.setattr(patch_mod, "_xpu_available", lambda: True)
    monkeypatch.delenv("VERL_XPU_VLLM_MOE_RELOAD_PATCH", raising=False)
    _Kernel.built = 0
    yield
    sys.meta_path[:] = before


def _install(monkeypatch, mark=True):
    lifecycle, experts = _fake_modules(mark)
    monkeypatch.setitem(sys.modules, LIFECYCLE, lifecycle)
    monkeypatch.setitem(sys.modules, EXPERTS, experts)
    patch_mod.apply()
    model = torch.nn.Module()
    model.w13 = torch.nn.Parameter(torch.arange(48.0).view(2, 6, 4), requires_grad=False)
    return lifecycle, experts.XPUExperts(), model


def test_new_weights_are_converted_after_a_reload(monkeypatch):
    lifecycle, experts, model = _install(monkeypatch)
    experts.apply(model.w13)
    for step in (1, 2):
        lifecycle.begin_direct_reload(model)
        new = torch.arange(48.0).view(2, 6, 4) + 100 * step
        model.w13.data.copy_(new)
        assert torch.equal(experts.apply(model.w13), new.transpose(-1, -2))
        experts.apply(model.w13)
        assert _Kernel.built == 1 + step


def test_the_fake_reproduces_the_bug_without_the_patch(monkeypatch):
    monkeypatch.setenv("VERL_XPU_VLLM_MOE_RELOAD_PATCH", "0")
    lifecycle, experts, model = _install(monkeypatch)
    experts.apply(model.w13)
    lifecycle.begin_direct_reload(model)
    assert experts.apply(model.w13).shape == (2, 6, 4)  # not transposed for the kernel


def test_a_kernel_that_does_not_mark_its_weights_is_kept(monkeypatch):
    _, experts, model = _install(monkeypatch, mark=False)
    for _ in range(3):
        experts.apply(model.w13)
    assert _Kernel.built == 1


def test_modules_imported_later_are_patched(monkeypatch, tmp_path):
    package = tmp_path
    for part in LIFECYCLE.split(".")[:-1]:
        package = package / part
        package.mkdir()
        (package / "__init__.py").write_text("")
    source = "import torch\n\n\n@torch.no_grad()\ndef begin_direct_reload(model):\n    pass\n"
    (package / "lifecycle.py").write_text(source)
    for name in [n for n in sys.modules if n == "vllm" or n.startswith("vllm.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    patch_mod.apply()
    module = __import__(LIFECYCLE, fromlist=["begin_direct_reload"])
    assert hasattr(module.begin_direct_reload, patch_mod._PATCHED)
    for name in [n for n in sys.modules if n == "vllm" or n.startswith("vllm.")]:
        del sys.modules[name]


class _PrepackKernel:
    """Stands in for the newer XpuFusedMoe: `prepack_weights` transposes in place unless the weights are marked."""

    built = 0

    def __init__(self, w13):
        type(self).built += 1
        self.w13 = w13

    def prepack_weights(self):
        if not hasattr(self.w13, "xpu_fused_moe"):
            self.w13.data = self.w13.data.transpose(-1, -2).contiguous()
            self.w13.xpu_fused_moe = True


def _fake_modules_035():
    lifecycle, experts, method = (types.ModuleType(n) for n in (LIFECYCLE, EXPERTS, METHOD))

    class XPUExperts:
        fused_moe_impl = None
        _weight_bindings = None
        _layer = None

        def initialize_weights(self, w13):
            if self.fused_moe_impl is not None and self._weight_bindings is w13:
                return
            self.fused_moe_impl = _PrepackKernel(w13)
            self._weight_bindings = w13

        def process_weights_after_loading(self, layer):
            self._layer = layer
            self.initialize_weights(layer.w13_weight)
            self.fused_moe_impl.prepack_weights()

        def apply(self, w13):
            if not (self.fused_moe_impl is not None and self._weight_bindings is w13):
                self.initialize_weights(w13)  # binds without prepacking, as vLLM 0.35
            return self.fused_moe_impl.w13.data.clone()

    class UnquantizedFusedMoEMethod:
        moe_kernel = None

        def process_weights_after_loading(self, layer):
            if self.moe_kernel is None:  # as vLLM 0.35: the experts' own step runs on the first load only
                self.moe_kernel = types.SimpleNamespace(fused_experts=experts.XPUExperts())
                self.moe_kernel.fused_experts.process_weights_after_loading(layer)

    @torch.no_grad()
    def begin_direct_reload(model):
        for param in model.parameters():
            param.data = param.data.view(2, 6, 4)

    lifecycle.begin_direct_reload = begin_direct_reload
    experts.XPUExperts = XPUExperts
    method.UnquantizedFusedMoEMethod = UnquantizedFusedMoEMethod
    return lifecycle, experts, method


def _install_035(monkeypatch):
    modules = _fake_modules_035()
    for module in modules:
        monkeypatch.setitem(sys.modules, module.__name__, module)
    patch_mod.apply()
    layer = torch.nn.Module()
    layer.w13_weight = torch.nn.Parameter(torch.arange(48.0).view(2, 6, 4), requires_grad=False)
    layer.quant_method = modules[2].UnquantizedFusedMoEMethod()
    layer.quant_method.process_weights_after_loading(layer)  # cold start
    _PrepackKernel.built = 0
    return modules[0], layer


@pytest.mark.parametrize("patched", [True, False])
def test_vllm_035_direct_reload_prepacks_the_new_weights(monkeypatch, patched):
    if not patched:
        monkeypatch.setenv("VERL_XPU_VLLM_MOE_RELOAD_PATCH", "0")
    lifecycle, layer = _install_035(monkeypatch)
    experts = layer.quant_method.moe_kernel.fused_experts
    for step in (1, 2):
        lifecycle.begin_direct_reload(layer)
        new = torch.arange(48.0).view(2, 6, 4) + 100 * step
        layer.w13_weight.data.copy_(new)
        layer.quant_method.process_weights_after_loading(layer)  # what finish_direct_reload reruns
        out = experts.apply(layer.w13_weight)
        if not patched:  # the bug: the kernel reads the checkpoint layout
            assert out.shape == (2, 6, 4)
            return
        assert torch.equal(out, new.transpose(-1, -2))
        assert torch.equal(experts.apply(layer.w13_weight), new.transpose(-1, -2))
        assert _PrepackKernel.built == step  # rebuilt when the weights were processed, not again per forward


def test_vllm_035_layerwise_reload_copies_back_the_kernel_layout(monkeypatch):
    _, layer = _install_035(monkeypatch)
    experts = layer.quant_method.moe_kernel.fused_experts
    kept = layer.w13_weight  # what layerwise reload restores on the layer afterwards
    new = torch.arange(48.0).view(2, 6, 4) + 7
    layer.w13_weight = torch.nn.Parameter(new.clone(), requires_grad=False)  # materialized, checkpoint layout
    layer.quant_method.process_weights_after_loading(layer)
    kept.data.copy_(layer.w13_weight)  # fails on the shape when the new weights were not prepacked
    layer.w13_weight = kept
    assert torch.equal(experts.apply(layer.w13_weight), new.transpose(-1, -2))
