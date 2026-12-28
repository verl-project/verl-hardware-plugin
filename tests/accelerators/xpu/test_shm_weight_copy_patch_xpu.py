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


def test_apply_waits_for_an_import_that_is_not_in_sys_modules_yet(monkeypatch, fresh_apply):
    """Another thread has picked its loader before the hook was there, but has not published the module."""
    mod = _sender_module()
    monkeypatch.delitem(sys.modules, patch._SENDER_MODULE, raising=False)
    monkeypatch.setattr(patch, "_wait_for_import", lambda name: monkeypatch.setitem(sys.modules, name, mod))
    patch.apply()
    assert mod.BucketedWeightSender._init_buffer._xpu_blocking_shm_copy
    assert not any(isinstance(f, patch._PatchAfterImport) for f in sys.meta_path)


def test_apply_from_inside_the_senders_own_import(monkeypatch, fresh_apply, tmp_path):
    """The sender's import builds the platform, which calls apply() once, before the class exists."""
    (tmp_path / "reentrant_sender_mod.py").write_text(
        "import sys\nsys.call_apply()\n"
        "def get_device_name():\n    return 'xpu'\n"
        "class BucketedWeightSender:\n    def _init_buffer(self):\n        pass\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(patch, "_SENDER_MODULE", "reentrant_sender_mod")
    monkeypatch.setattr(sys, "call_apply", patch.apply, raising=False)
    from reentrant_sender_mod import BucketedWeightSender  # the very first use must already be patched

    assert BucketedWeightSender._init_buffer._xpu_blocking_shm_copy
    assert type(sys.modules.pop("reentrant_sender_mod")) is types.ModuleType
    assert not any(isinstance(f, patch._PatchAfterImport) for f in sys.meta_path)


def test_two_threads_may_use_the_sender_first_at_the_same_time(monkeypatch, fresh_apply):
    import threading

    monkeypatch.setitem(sys.modules, patch._SENDER_MODULE, mod := types.ModuleType(patch._SENDER_MODULE))
    patch.apply()  # the module is still empty, so the patch waits for the first use
    vars(mod).update(vars(_sender_module()))
    both_hold_the_hook, real_remove, seen = threading.Barrier(2, timeout=10), list.remove, []

    class MetaPath(list):
        def remove(self, item):
            both_hold_the_hook.wait()
            real_remove(self, item)

    monkeypatch.setattr(sys, "meta_path", MetaPath(sys.meta_path))
    threads = [threading.Thread(target=lambda: seen.append(mod.BucketedWeightSender)) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(seen) == 2 and seen[0]._init_buffer._xpu_blocking_shm_copy


def test_failed_reentrant_import_is_patched_on_the_next_attempt(monkeypatch, fresh_apply, tmp_path):
    import importlib

    (tmp_path / "failing_sender_mod.py").write_text(
        "import sys\nsys.call_apply()\n"
        "if sys.fail_once.pop():\n    raise ImportError('first attempt')\n"
        "def get_device_name():\n    return 'xpu'\n"
        "class BucketedWeightSender:\n    def _init_buffer(self):\n        pass\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(patch, "_SENDER_MODULE", "failing_sender_mod")
    monkeypatch.setattr(sys, "call_apply", patch.apply, raising=False)
    monkeypatch.setattr(sys, "fail_once", [False, True], raising=False)
    with pytest.raises(ImportError):
        importlib.import_module("failing_sender_mod")
    from failing_sender_mod import BucketedWeightSender

    sys.modules.pop("failing_sender_mod")
    assert BucketedWeightSender._init_buffer._xpu_blocking_shm_copy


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
