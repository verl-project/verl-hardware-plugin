# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""The XPU MoE probs-release patch must clear the router probabilities a Megatron token dispatcher
keeps after combine_postprocess, only on XPU, and must be a no-op everywhere else."""

import importlib.machinery
import importlib.util
import sys
import types
from unittest import mock

import pytest

from verl_hardware_plugin.accelerators.xpu.patches import moe_probs_release_patch as patch_mod


def _fake_dispatcher_module():
    mod = types.ModuleType(patch_mod._DISPATCHER_MODULE)

    class MoEAlltoAllTokenDispatcher:
        def dispatch_preprocess(self, hidden_states, probs):
            self.probs = probs
            return hidden_states

        def combine_postprocess(self, hidden_states):
            """Restores the original tensor shape."""
            return ("out", hidden_states, self.probs)

    class MoEAllGatherTokenDispatcher:
        def dispatch_postprocess(self, hidden_states, probs):
            self.local_probs = probs
            return hidden_states

        def combine_postprocess(self, hidden_states):
            return ("out", hidden_states, self.local_probs)

    mod.MoEAlltoAllTokenDispatcher = MoEAlltoAllTokenDispatcher
    mod.MoEAllGatherTokenDispatcher = MoEAllGatherTokenDispatcher
    return mod


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    patch_mod._applied = False
    monkeypatch.delenv("VERL_XPU_MOE_PROBS_RELEASE", raising=False)
    monkeypatch.delitem(sys.modules, patch_mod._DISPATCHER_MODULE, raising=False)
    before = list(sys.meta_path)
    yield
    sys.meta_path[:] = before
    patch_mod._applied = False


def _apply_to_loaded(monkeypatch, mod, xpu=True):
    monkeypatch.setitem(sys.modules, patch_mod._DISPATCHER_MODULE, mod)
    monkeypatch.setattr(patch_mod, "_xpu_available", lambda: xpu)
    patch_mod.apply()


def test_releases_probs_after_combine(monkeypatch):
    mod = _fake_dispatcher_module()
    _apply_to_loaded(monkeypatch, mod)
    dispatcher = mod.MoEAlltoAllTokenDispatcher()
    dispatcher.dispatch_preprocess("h", "p")
    # The original still sees the probs during the call; they are dropped only after it returns.
    assert dispatcher.combine_postprocess("h2") == ("out", "h2", "p")
    assert dispatcher.probs is None
    assert mod.MoEAlltoAllTokenDispatcher.combine_postprocess.__doc__ == "Restores the original tensor shape."


def test_releases_local_probs_of_allgather_dispatcher(monkeypatch):
    mod = _fake_dispatcher_module()
    _apply_to_loaded(monkeypatch, mod)
    dispatcher = mod.MoEAllGatherTokenDispatcher()
    dispatcher.dispatch_postprocess("h", "p")
    assert dispatcher.combine_postprocess("h2") == ("out", "h2", "p")
    assert dispatcher.local_probs is None


def test_no_op_without_xpu(monkeypatch):
    mod = _fake_dispatcher_module()
    original = mod.MoEAlltoAllTokenDispatcher.combine_postprocess
    _apply_to_loaded(monkeypatch, mod, xpu=False)
    assert mod.MoEAlltoAllTokenDispatcher.combine_postprocess is original


def test_disabled_by_env(monkeypatch):
    monkeypatch.setenv("VERL_XPU_MOE_PROBS_RELEASE", "0")
    mod = _fake_dispatcher_module()
    original = mod.MoEAlltoAllTokenDispatcher.combine_postprocess
    _apply_to_loaded(monkeypatch, mod)
    assert mod.MoEAlltoAllTokenDispatcher.combine_postprocess is original


def test_patches_once(monkeypatch):
    mod = _fake_dispatcher_module()
    _apply_to_loaded(monkeypatch, mod)
    wrapped = mod.MoEAlltoAllTokenDispatcher.combine_postprocess
    patch_mod._patch_dispatcher_module(mod)  # e.g. a second platform probe or a re-import
    assert mod.MoEAlltoAllTokenDispatcher.combine_postprocess is wrapped


def test_missing_class_or_method_is_skipped(monkeypatch):
    mod = _fake_dispatcher_module()
    del mod.MoEAllGatherTokenDispatcher  # a Megatron without this dispatcher
    mod.MoEAlltoAllTokenDispatcher = type("MoEAlltoAllTokenDispatcher", (), {})
    _apply_to_loaded(monkeypatch, mod)
    assert not hasattr(mod.MoEAlltoAllTokenDispatcher, "combine_postprocess")


def test_loaded_module_with_only_allgather_dispatcher_is_patched(monkeypatch):
    mod = _fake_dispatcher_module()
    del mod.MoEAlltoAllTokenDispatcher
    _apply_to_loaded(monkeypatch, mod)
    dispatcher = mod.MoEAllGatherTokenDispatcher()
    dispatcher.dispatch_postprocess("h", "p")
    dispatcher.combine_postprocess("h2")
    assert dispatcher.local_probs is None


def test_module_still_importing_is_skipped_then_patched(monkeypatch):
    mod = _fake_dispatcher_module()
    original = mod.MoEAlltoAllTokenDispatcher.combine_postprocess
    mod.__spec__ = importlib.machinery.ModuleSpec(patch_mod._DISPATCHER_MODULE, None)
    mod.__spec__._initializing = True  # what importlib sets while the module executes
    _apply_to_loaded(monkeypatch, mod)
    assert mod.MoEAlltoAllTokenDispatcher.combine_postprocess is original
    assert patch_mod._applied is False  # a later apply() must still patch it
    mod.__spec__._initializing = False
    patch_mod.apply()
    assert getattr(mod.MoEAlltoAllTokenDispatcher.combine_postprocess, patch_mod._MARK, False)


def test_failed_concurrent_import_leaves_the_hook_for_the_retry(monkeypatch):
    stale = _fake_dispatcher_module()
    original = stale.MoEAlltoAllTokenDispatcher.combine_postprocess
    # The import being waited for fails: importlib removes the module from sys.modules.
    monkeypatch.setattr(patch_mod, "_wait_for_import", lambda name: sys.modules.pop(name, None))
    n = len(sys.meta_path)
    _apply_to_loaded(monkeypatch, stale)
    assert stale.MoEAlltoAllTokenDispatcher.combine_postprocess is original
    assert isinstance(sys.meta_path[0], patch_mod._PatchAfterImport) and len(sys.meta_path) == n + 1
    assert patch_mod._applied is True


def test_module_replaced_while_waiting_patches_the_new_one(monkeypatch):
    stale, fresh = _fake_dispatcher_module(), _fake_dispatcher_module()
    original = stale.MoEAlltoAllTokenDispatcher.combine_postprocess
    monkeypatch.setattr(patch_mod, "_wait_for_import", lambda name: sys.modules.__setitem__(name, fresh))
    _apply_to_loaded(monkeypatch, stale)
    assert stale.MoEAlltoAllTokenDispatcher.combine_postprocess is original
    assert getattr(fresh.MoEAlltoAllTokenDispatcher.combine_postprocess, patch_mod._MARK, False)


def test_import_in_flight_when_the_hook_is_installed_is_patched(monkeypatch):
    late = _fake_dispatcher_module()

    def in_flight_import_finishes(name):  # it passed the finders before the hook was inserted
        if name not in sys.modules:
            sys.modules[name] = late

    monkeypatch.setattr(patch_mod, "_wait_for_import", in_flight_import_finishes)
    monkeypatch.setattr(patch_mod, "_xpu_available", lambda: True)
    n = len(sys.meta_path)
    patch_mod.apply()
    assert getattr(late.MoEAlltoAllTokenDispatcher.combine_postprocess, patch_mod._MARK, False)
    assert len(sys.meta_path) == n  # the hook was taken out again
    assert patch_mod._applied is True


def test_import_hook_installed_when_module_not_loaded(monkeypatch):
    monkeypatch.setattr(patch_mod, "_xpu_available", lambda: True)
    n = len(sys.meta_path)
    patch_mod.apply()
    assert len(sys.meta_path) == n + 1
    assert isinstance(sys.meta_path[0], patch_mod._PatchAfterImport)


def test_hook_patches_after_the_real_import(monkeypatch, tmp_path):
    src = tmp_path / "fake_token_dispatcher.py"
    src.write_text(
        "class MoEAlltoAllTokenDispatcher:\n"
        "    def combine_postprocess(self, hidden_states):\n"
        "        return hidden_states\n"
    )
    hook = patch_mod._PatchAfterImport()
    sys.meta_path.insert(0, hook)
    spec = importlib.util.spec_from_file_location(patch_mod._DISPATCHER_MODULE, src)
    monkeypatch.setattr(importlib.machinery.PathFinder, "find_spec", staticmethod(lambda *a, **k: spec))
    found = hook.find_spec(patch_mod._DISPATCHER_MODULE, None)  # what importlib.util.find_spec triggers
    assert found is spec and hook in sys.meta_path  # a spec-only lookup must not consume the hook
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)  # the real import
    assert hook not in sys.meta_path
    dispatcher = module.MoEAlltoAllTokenDispatcher()
    dispatcher.probs = "p"
    assert dispatcher.combine_postprocess("h") == "h"
    assert dispatcher.probs is None


def test_failed_patch_keeps_import_working(monkeypatch, tmp_path):
    src = tmp_path / "fake_token_dispatcher.py"
    src.write_text("X = 1\n")
    hook = patch_mod._PatchAfterImport()
    spec = importlib.util.spec_from_file_location(patch_mod._DISPATCHER_MODULE, src)
    monkeypatch.setattr(importlib.machinery.PathFinder, "find_spec", staticmethod(lambda *a, **k: spec))
    found = hook.find_spec(patch_mod._DISPATCHER_MODULE, None)
    module = importlib.util.module_from_spec(found)
    with mock.patch.object(patch_mod, "_patch_dispatcher_module", side_effect=RuntimeError("boom")):
        found.loader.exec_module(module)
    assert module.X == 1
