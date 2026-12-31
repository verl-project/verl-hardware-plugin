# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""The dispatch patch must make `xpu` resolve to the CUDA kernels and leave every other device type alone."""

import importlib.machinery
import importlib.util
import sys
import types

import pytest

from verl_hardware_plugin.accelerators.xpu.patches import fused_logprob_dispatch_patch as patch_mod


def _fake_linear_cross_entropy():
    def forward(ctx, hidden, weight, *args):
        return hidden, weight, args

    return type("LinearCrossEntropy", (), {"forward": staticmethod(forward)})


def _fake_dispatch_module(accepts_xpu=False):
    mod = types.ModuleType(patch_mod._DISPATCH_MODULE)

    def get_backend_kernels(device_type):
        if device_type == "cuda":
            return "CUDA_KERNELS"
        if device_type == "npu":
            return "NPU_KERNELS"
        if device_type == "xpu" and accepts_xpu:
            return "NATIVE_XPU_KERNELS"
        raise ValueError(f"Unsupported device type: {device_type}")

    setattr(mod, patch_mod._DISPATCH_FUNCTION, get_backend_kernels)
    mod.LinearCrossEntropy = _fake_linear_cross_entropy()
    return mod


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    patch_mod._applied = False
    monkeypatch.delenv("VERL_XPU_FUSED_LOGPROB_DISPATCH_PATCH", raising=False)
    monkeypatch.delitem(sys.modules, patch_mod._DISPATCH_MODULE, raising=False)
    before = list(sys.meta_path)
    yield
    sys.meta_path[:] = before
    patch_mod._applied = False


def _load(monkeypatch, mod, xpu=True):
    monkeypatch.setattr(patch_mod, "_xpu_available", lambda: xpu)
    monkeypatch.setitem(sys.modules, patch_mod._DISPATCH_MODULE, mod)
    patch_mod.apply()


def test_xpu_resolves_to_cuda_kernels_and_others_are_untouched(monkeypatch):
    mod = _fake_dispatch_module()
    _load(monkeypatch, mod)
    fn = getattr(mod, patch_mod._DISPATCH_FUNCTION)
    assert fn("xpu") == "CUDA_KERNELS"
    assert fn("cuda") == "CUDA_KERNELS" and fn("npu") == "NPU_KERNELS"
    with pytest.raises(ValueError):
        fn("mps")
    assert patch_mod._applied is True


def test_native_xpu_support_is_left_alone(monkeypatch):
    mod = _fake_dispatch_module(accepts_xpu=True)
    original = getattr(mod, patch_mod._DISPATCH_FUNCTION)
    _load(monkeypatch, mod)
    assert getattr(mod, patch_mod._DISPATCH_FUNCTION) is original
    assert original("xpu") == "NATIVE_XPU_KERNELS"


def test_noop_without_xpu(monkeypatch):
    mod = _fake_dispatch_module()
    _load(monkeypatch, mod, xpu=False)
    with pytest.raises(ValueError):
        getattr(mod, patch_mod._DISPATCH_FUNCTION)("xpu")
    assert patch_mod._applied is False


def test_disable_switch(monkeypatch):
    monkeypatch.setenv("VERL_XPU_FUSED_LOGPROB_DISPATCH_PATCH", "0")
    mod = _fake_dispatch_module()
    _load(monkeypatch, mod)
    with pytest.raises(ValueError):
        getattr(mod, patch_mod._DISPATCH_FUNCTION)("xpu")


def test_idempotent(monkeypatch):
    mod = _fake_dispatch_module()
    _load(monkeypatch, mod)
    first = getattr(mod, patch_mod._DISPATCH_FUNCTION)
    patch_mod.apply()
    assert getattr(mod, patch_mod._DISPATCH_FUNCTION) is first


class _FakeTensor:
    """An XPU tensor stand-in with a chosen address."""

    def __init__(self, address, element_size=2, device="xpu"):
        self.device = types.SimpleNamespace(type=device)
        self.data_ptr, self.element_size, self.clone = lambda: address, lambda: element_size, lambda: "COPY"


@pytest.mark.parametrize("accepts_xpu", [False, True])
def test_only_misaligned_16bit_xpu_inputs_are_copied(monkeypatch, accepts_xpu):
    mod = _fake_dispatch_module(accepts_xpu)
    _load(monkeypatch, mod)
    forward = mod.LinearCrossEntropy.forward
    aligned, misaligned = _FakeTensor(64), _FakeTensor(66)
    assert forward(None, aligned, misaligned, "labels", 1.0) == (aligned, "COPY", ("labels", 1.0))
    assert forward(None, misaligned, aligned) == ("COPY", aligned, ())
    for untouched in (_FakeTensor(66, device="cuda"), _FakeTensor(66, element_size=1)):
        assert forward(None, untouched, untouched) == (untouched, untouched, ())


def _fake_kernels(libdevice_name):
    kernels = types.ModuleType("fake_lce_cuda")
    kernels.libdevice = types.ModuleType(libdevice_name)
    return kernels


def _dispatch_module_returning(kernels, accepts_xpu=False):
    mod = types.ModuleType(patch_mod._DISPATCH_MODULE)

    def get_backend_kernels(device_type):
        if device_type == "cuda" or (device_type == "xpu" and accepts_xpu):
            return kernels
        raise ValueError(f"Unsupported device type: {device_type}")

    setattr(mod, patch_mod._DISPATCH_FUNCTION, get_backend_kernels)
    mod.LinearCrossEntropy = _fake_linear_cross_entropy()
    return mod


DISPATCHING_LIBDEVICE = types.ModuleType("triton.language.extra.libdevice")
CUDA_LIBDEVICE_NAME = "triton.language.extra.cuda.libdevice"


@pytest.fixture
def dispatching(monkeypatch):
    monkeypatch.setattr(patch_mod, "_dispatching_libdevice", lambda: DISPATCHING_LIBDEVICE)


@pytest.mark.parametrize("accepts_xpu", [False, True])
def test_cuda_libdevice_is_replaced_by_dispatching_one_on_xpu(monkeypatch, dispatching, accepts_xpu):
    kernels = _fake_kernels(CUDA_LIBDEVICE_NAME)
    mod = _dispatch_module_returning(kernels, accepts_xpu=accepts_xpu)
    _load(monkeypatch, mod)
    assert getattr(mod, patch_mod._DISPATCH_FUNCTION)("xpu") is kernels
    assert kernels.libdevice is DISPATCHING_LIBDEVICE


@pytest.mark.parametrize("accepts_xpu", [False, True])
def test_cuda_dispatch_after_xpu_never_gets_an_intel_only_libdevice(monkeypatch, dispatching, accepts_xpu):
    # The CUDA and XPU paths share one kernel module: whatever XPU installs must still be valid for CUDA kernels.
    kernels = _fake_kernels(CUDA_LIBDEVICE_NAME)
    mod = _dispatch_module_returning(kernels, accepts_xpu=accepts_xpu)
    _load(monkeypatch, mod)  # with a native-xpu dispatcher the swap already happens here
    dispatch = getattr(mod, patch_mod._DISPATCH_FUNCTION)
    dispatch("xpu")
    assert dispatch("cuda") is kernels
    assert kernels.libdevice.__name__ == "triton.language.extra.libdevice"
    assert "intel" not in kernels.libdevice.__name__


def test_backend_neutral_libdevice_is_left_alone(monkeypatch, dispatching):
    kernels = _fake_kernels("triton.language.extra.libdevice")
    neutral = kernels.libdevice
    _load(monkeypatch, _dispatch_module_returning(kernels))
    getattr(sys.modules[patch_mod._DISPATCH_MODULE], patch_mod._DISPATCH_FUNCTION)("xpu")
    assert kernels.libdevice is neutral


def test_cuda_device_type_keeps_cuda_libdevice(monkeypatch, dispatching):
    kernels = _fake_kernels(CUDA_LIBDEVICE_NAME)
    cuda_libdevice = kernels.libdevice
    mod = _dispatch_module_returning(kernels)
    _load(monkeypatch, mod)
    getattr(mod, patch_mod._DISPATCH_FUNCTION)("cuda")
    assert kernels.libdevice is cuda_libdevice


def test_triton_without_intel_backend_keeps_cuda_libdevice(monkeypatch, caplog):
    def no_intel():
        raise ImportError("no intel backend")

    monkeypatch.setattr(patch_mod, "_dispatching_libdevice", no_intel)
    kernels = _fake_kernels(CUDA_LIBDEVICE_NAME)
    cuda_libdevice = kernels.libdevice
    mod = _dispatch_module_returning(kernels)
    _load(monkeypatch, mod)
    assert getattr(mod, patch_mod._DISPATCH_FUNCTION)("xpu") is kernels
    assert kernels.libdevice is cuda_libdevice
    assert any("no Intel backend libdevice" in r.getMessage() for r in caplog.records if r.levelname == "WARNING")


def test_half_imported_module_is_not_claimed_and_can_be_retried(monkeypatch):
    partial = types.ModuleType(patch_mod._DISPATCH_MODULE)  # dispatcher not defined yet
    _load(monkeypatch, partial)
    assert patch_mod._applied is False
    setattr(partial, patch_mod._DISPATCH_FUNCTION, _fake_dispatch_module()._get_backend_kernels)
    patch_mod.apply()
    assert patch_mod._applied is True
    assert getattr(partial, patch_mod._DISPATCH_FUNCTION)("xpu") == "CUDA_KERNELS"


def test_import_hook_installed_and_patches_after_exec(monkeypatch, tmp_path):
    monkeypatch.setattr(patch_mod, "_xpu_available", lambda: True)
    patch_mod.apply()
    hook = sys.meta_path[0]
    assert isinstance(hook, patch_mod._PatchAfterImport)

    src = tmp_path / "fake_lce_kernel.py"
    src.write_text(
        "def _get_backend_kernels(t):\n"
        "    if t == 'cuda':\n        return 'CUDA_KERNELS'\n"
        "    raise ValueError('Unsupported device type: ' + t)\n"
    )
    spec = importlib.util.spec_from_file_location(patch_mod._DISPATCH_MODULE, src)
    monkeypatch.setattr(importlib.machinery.PathFinder, "find_spec", staticmethod(lambda *a, **k: spec))
    found = hook.find_spec(patch_mod._DISPATCH_MODULE, None)  # a spec-only lookup must not consume the hook
    assert found is spec and hook in sys.meta_path
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)  # the real import
    assert hook not in sys.meta_path
    assert module._get_backend_kernels("xpu") == "CUDA_KERNELS"


def test_failed_import_keeps_the_hook_so_a_retry_is_patched(monkeypatch, tmp_path):
    monkeypatch.setattr(patch_mod, "_xpu_available", lambda: True)
    patch_mod.apply()
    hook = sys.meta_path[0]
    bad = tmp_path / "bad_lce_kernel.py"
    bad.write_text("raise RuntimeError('first import fails')\n")
    spec = importlib.util.spec_from_file_location(patch_mod._DISPATCH_MODULE, bad)
    monkeypatch.setattr(importlib.machinery.PathFinder, "find_spec", staticmethod(lambda *a, **k: spec))
    found = hook.find_spec(patch_mod._DISPATCH_MODULE, None)
    with pytest.raises(RuntimeError):
        found.loader.exec_module(importlib.util.module_from_spec(found))
    assert hook in sys.meta_path  # still installed for the retry

    good = tmp_path / "good_lce_kernel.py"
    good.write_text(
        "def _get_backend_kernels(t):\n    if t == 'cuda':\n        return 'CUDA_KERNELS'\n    raise ValueError(t)\n"
    )
    spec = importlib.util.spec_from_file_location(patch_mod._DISPATCH_MODULE, good)
    found = hook.find_spec(patch_mod._DISPATCH_MODULE, None)
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    assert hook not in sys.meta_path
    assert module._get_backend_kernels("xpu") == "CUDA_KERNELS"


def test_import_finishing_between_lookup_and_hook_install_is_still_patched(monkeypatch):
    monkeypatch.setattr(patch_mod, "_xpu_available", lambda: True)
    late = _fake_dispatch_module()

    class _RacyMetaPath(list):
        def insert(self, index, item):  # the import "finishes" right as the hook is being installed
            super().insert(index, item)
            monkeypatch.setitem(sys.modules, patch_mod._DISPATCH_MODULE, late)

    racy = _RacyMetaPath(sys.meta_path)
    hooks_before = [f for f in racy if isinstance(f, patch_mod._PatchAfterImport)]  # the platform may own one already
    monkeypatch.setattr(patch_mod, "sys", types.SimpleNamespace(modules=sys.modules, meta_path=racy))
    patch_mod.apply()
    assert patch_mod._applied is True
    assert getattr(late, patch_mod._DISPATCH_FUNCTION)("xpu") == "CUDA_KERNELS"
    assert [f for f in racy if isinstance(f, patch_mod._PatchAfterImport)] == hooks_before  # the unused hook is removed


def test_import_that_runs_through_the_new_hook_before_the_second_lookup(monkeypatch, tmp_path):
    monkeypatch.setattr(patch_mod, "_xpu_available", lambda: True)
    src = tmp_path / "racing_lce_kernel.py"
    src.write_text(
        "def _get_backend_kernels(t):\n    if t == 'cuda':\n        return 'CUDA_KERNELS'\n    raise ValueError(t)\n"
    )
    spec = importlib.util.spec_from_file_location(patch_mod._DISPATCH_MODULE, src)
    monkeypatch.setattr(importlib.machinery.PathFinder, "find_spec", staticmethod(lambda *a, **k: spec))
    imported = {}

    class _RacyMetaPath(list):
        def insert(self, index, item):  # the import runs through the hook that is being installed
            super().insert(index, item)
            found = item.find_spec(patch_mod._DISPATCH_MODULE, None)
            module = importlib.util.module_from_spec(found)
            found.loader.exec_module(module)  # the hook removes itself and patches the module
            imported["module"] = module
            monkeypatch.setitem(sys.modules, patch_mod._DISPATCH_MODULE, module)

    racy = _RacyMetaPath(sys.meta_path)
    monkeypatch.setattr(patch_mod, "sys", types.SimpleNamespace(modules=sys.modules, meta_path=racy))
    patch_mod.apply()  # must not raise although the hook is already gone
    assert patch_mod._applied is True
    assert imported["module"]._get_backend_kernels("xpu") == "CUDA_KERNELS"


# --- fp32 dHidden accumulation on XPU ------------------------------------------------------------------------------

_BACKWARD_CUDA_GATED = '''
SCALE = 3


def efficient_entropy_backward(hidden, dtype="bf16"):
    """original docstring"""
    accumulate_chunks_fp32 = (
        dtype in ("bf16", "fp16")
        and hidden.is_cuda
    )
    return accumulate_chunks_fp32, SCALE
'''

_BACKWARD_DEVICE_GATED = _BACKWARD_CUDA_GATED.replace("and hidden.is_cuda", 'and hidden.device.type != "cpu"')
_BACKWARD_CHANGED = """
def efficient_entropy_backward(hidden, dtype="bf16"):
    return False, 0
"""

_XPU_HIDDEN = types.SimpleNamespace(is_cuda=False, device=types.SimpleNamespace(type="xpu"))


def _kernels_from_source(monkeypatch, tmp_path, source, name="fake_lce_cuda_fp32"):
    path = tmp_path / f"{name}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    kernels = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, kernels)
    spec.loader.exec_module(kernels)
    return kernels


def _dispatch_xpu(monkeypatch, kernels):
    mod = _dispatch_module_returning(kernels)
    _load(monkeypatch, mod)
    return getattr(mod, patch_mod._DISPATCH_FUNCTION)("xpu")


def _log_on(caplog):
    caplog.set_level("INFO", logger=patch_mod.__name__)


def test_xpu_gets_fp32_dhidden_accumulation(monkeypatch, tmp_path, caplog):
    _log_on(caplog)
    kernels = _kernels_from_source(monkeypatch, tmp_path, _BACKWARD_CUDA_GATED)
    original = kernels.efficient_entropy_backward
    assert original(_XPU_HIDDEN) == (False, 3)
    assert _dispatch_xpu(monkeypatch, kernels) is kernels
    patched = kernels.efficient_entropy_backward
    assert patched is not original and patched.__wrapped__ is original
    assert patched(_XPU_HIDDEN) == (True, 3)  # fp32 on XPU, module globals still resolved
    assert patched(types.SimpleNamespace(is_cuda=False, device=types.SimpleNamespace(type="cpu"))) == (False, 3)
    assert patched.__doc__ == "original docstring"
    assert patched.__code__.co_firstlineno == original.__code__.co_firstlineno
    assert "accumulates dHidden in fp32" in caplog.text


def test_fp32_patch_runs_once(monkeypatch, tmp_path):
    kernels = _kernels_from_source(monkeypatch, tmp_path, _BACKWARD_CUDA_GATED)
    mod = _dispatch_module_returning(kernels)
    _load(monkeypatch, mod)
    dispatch = getattr(mod, patch_mod._DISPATCH_FUNCTION)
    dispatch("xpu")
    first = kernels.efficient_entropy_backward
    dispatch("xpu")
    assert kernels.efficient_entropy_backward is first


def test_cuda_device_type_keeps_original_backward(monkeypatch, tmp_path):
    kernels = _kernels_from_source(monkeypatch, tmp_path, _BACKWARD_CUDA_GATED)
    original = kernels.efficient_entropy_backward
    mod = _dispatch_module_returning(kernels)
    _load(monkeypatch, mod)
    getattr(mod, patch_mod._DISPATCH_FUNCTION)("cuda")
    assert kernels.efficient_entropy_backward is original


def test_verl_already_device_agnostic_is_left_alone(monkeypatch, tmp_path, caplog):
    _log_on(caplog)
    kernels = _kernels_from_source(monkeypatch, tmp_path, _BACKWARD_DEVICE_GATED)
    original = kernels.efficient_entropy_backward
    _dispatch_xpu(monkeypatch, kernels)
    assert kernels.efficient_entropy_backward is original
    assert "already accumulates dHidden in fp32" in caplog.text
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_changed_verl_backward_warns_and_is_left_alone(monkeypatch, tmp_path, caplog):
    kernels = _kernels_from_source(monkeypatch, tmp_path, _BACKWARD_CHANGED)
    original = kernels.efficient_entropy_backward
    _dispatch_xpu(monkeypatch, kernels)
    assert kernels.efficient_entropy_backward is original
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warnings and "no longer matches this patch" in warnings[0]


def test_unreadable_source_warns_and_is_left_alone(monkeypatch, caplog):
    kernels = types.ModuleType("fake_lce_cuda_nosrc")
    exec(compile(_BACKWARD_CUDA_GATED, "<no file>", "exec"), kernels.__dict__)
    original = kernels.efficient_entropy_backward
    _dispatch_xpu(monkeypatch, kernels)
    assert kernels.efficient_entropy_backward is original
    assert any("cannot read the source" in r.getMessage() for r in caplog.records if r.levelname == "WARNING")


def test_fp32_switch_off(monkeypatch, tmp_path):
    monkeypatch.setenv("VERL_XPU_FUSED_LOGPROB_FP32_DHIDDEN", "0")
    kernels = _kernels_from_source(monkeypatch, tmp_path, _BACKWARD_CUDA_GATED)
    original = kernels.efficient_entropy_backward
    _dispatch_xpu(monkeypatch, kernels)
    assert kernels.efficient_entropy_backward is original
