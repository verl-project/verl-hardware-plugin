# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Unit tests for shm_weight_copy_patch. They need no XPU: the sender module and the device are faked."""

import sys
import types

import pytest
import torch

from verl_hardware_plugin.accelerators.xpu.patches import shm_weight_copy_patch as patch


@pytest.fixture
def copies(monkeypatch):
    """Record the non_blocking value that reaches the real copy."""
    seen = []
    real = torch.Tensor.__torch_function__.__func__

    def recording(cls, func, types_, args=(), kwargs=None):
        if func is torch.Tensor.copy_:
            seen.append((kwargs or {}).get("non_blocking"))
        return real(cls, func, types_, args, kwargs)

    monkeypatch.setattr(torch.Tensor, "__torch_function__", classmethod(recording))
    return seen


def _sender_module(device="xpu"):
    mod = types.ModuleType(patch._SENDER_MODULE)

    class BucketedWeightSender:
        def __init__(self, use_shm):
            self.use_shm, self.buffer = use_shm, None

        def _init_buffer(self):
            self.buffer = torch.zeros(64, dtype=torch.uint8)

    mod.BucketedWeightSender = BucketedWeightSender
    mod.get_device_name = lambda: device
    return mod


def _send(mod, use_shm):
    """The same slice/view/copy_ chain as verl's sender."""
    sender, weight = mod.BucketedWeightSender(use_shm), torch.arange(6, dtype=torch.float32).view(2, 3)
    sender._init_buffer()
    sender.buffer[8 : 8 + weight.nbytes].view(dtype=weight.dtype).view(weight.shape).copy_(weight, non_blocking=True)
    assert torch.equal(torch.Tensor(sender.buffer[8:32].view(torch.float32)).view(2, 3), weight)
    return sender.buffer


def test_shared_memory_copy_blocks_on_xpu(copies):
    mod = _sender_module()
    patch._patch_sender(mod)
    assert isinstance(_send(mod, use_shm=True), patch._BlockingCopyBuffer)
    assert copies == [False]


@pytest.mark.parametrize("device, use_shm", [("xpu", False), ("cuda", True), ("npu", True)])
def test_other_paths_are_untouched(device, use_shm):
    mod = _sender_module(device)
    patch._patch_sender(mod)
    assert type(_send(mod, use_shm)) is torch.Tensor


def test_positional_non_blocking_is_overridden(copies):
    torch.zeros(4).as_subclass(patch._BlockingCopyBuffer).copy_(torch.ones(4), True)
    assert copies == [False]


def test_patching_twice_wraps_once():
    mod = _sender_module()
    patch._patch_sender(mod)
    once = mod.BucketedWeightSender._init_buffer
    patch._patch_sender(mod)
    assert mod.BucketedWeightSender._init_buffer is once


@pytest.fixture
def fresh_apply(monkeypatch):
    monkeypatch.setattr(patch, "_applied", False)
    monkeypatch.setattr(patch, "_xpu_available", lambda: True)
    # On a host with a real XPU, building the platform has already installed this patch's import hook.
    others = [f for f in sys.meta_path if not isinstance(f, patch._PatchAfterImport)]
    monkeypatch.setattr(sys, "meta_path", others)
    monkeypatch.delenv("VERL_XPU_SHM_WEIGHT_COPY_PATCH", raising=False)


def test_apply_patches_loaded_module(monkeypatch, fresh_apply):
    mod = _sender_module()
    monkeypatch.setitem(sys.modules, patch._SENDER_MODULE, mod)
    patch.apply()
    assert mod.BucketedWeightSender._init_buffer._xpu_blocking_shm_copy
    assert not any(isinstance(f, patch._PatchAfterImport) for f in sys.meta_path)


def test_apply_patches_module_imported_later(monkeypatch, fresh_apply, tmp_path):
    import importlib

    (tmp_path / "fake_sender_mod.py").write_text(
        "def get_device_name():\n    return 'xpu'\n"
        "class BucketedWeightSender:\n    def _init_buffer(self):\n        pass\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(patch, "_SENDER_MODULE", "fake_sender_mod")
    patch.apply()
    mod = importlib.import_module("fake_sender_mod")
    monkeypatch.delitem(sys.modules, "fake_sender_mod")
    assert mod.BucketedWeightSender._init_buffer._xpu_blocking_shm_copy
    assert not any(isinstance(f, patch._PatchAfterImport) for f in sys.meta_path)


def test_apply_waits_for_an_import_running_in_another_thread(monkeypatch, fresh_apply, tmp_path):
    import importlib
    import threading

    (tmp_path / "slow_sender_mod.py").write_text(
        "import sys, time\nsys.slow_import_started.set()\ntime.sleep(0.5)\n"
        "def get_device_name():\n    return 'xpu'\n"
        "class BucketedWeightSender:\n    def _init_buffer(self):\n        pass\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(patch, "_SENDER_MODULE", "slow_sender_mod")
    monkeypatch.setattr(sys, "slow_import_started", threading.Event(), raising=False)
    importer = threading.Thread(target=importlib.import_module, args=("slow_sender_mod",))
    importer.start()
    assert sys.slow_import_started.wait(10)
    patch.apply()
    importer.join()
    mod = sys.modules.pop("slow_sender_mod")
    assert mod.BucketedWeightSender._init_buffer._xpu_blocking_shm_copy


def test_apply_retries_after_an_unfinished_import(monkeypatch, fresh_apply):
    monkeypatch.setitem(sys.modules, patch._SENDER_MODULE, types.ModuleType(patch._SENDER_MODULE))
    patch.apply()
    mod = _sender_module()
    monkeypatch.setitem(sys.modules, patch._SENDER_MODULE, mod)
    patch.apply()
    assert mod.BucketedWeightSender._init_buffer._xpu_blocking_shm_copy


@pytest.mark.parametrize("reason", ["env", "no_xpu"])
def test_apply_is_a_noop_when_gated_off(monkeypatch, fresh_apply, reason):
    if reason == "env":
        monkeypatch.setenv("VERL_XPU_SHM_WEIGHT_COPY_PATCH", "0")
    else:
        monkeypatch.setattr(patch, "_xpu_available", lambda: False)
    mod = _sender_module()
    monkeypatch.setitem(sys.modules, patch._SENDER_MODULE, mod)
    patch.apply()
    assert not hasattr(mod.BucketedWeightSender._init_buffer, "_xpu_blocking_shm_copy")
