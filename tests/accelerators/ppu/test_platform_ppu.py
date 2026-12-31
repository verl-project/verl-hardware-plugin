# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Check what PlatformPPU overrides and what it must inherit from PlatformCUDA.

Mock device access to distinguish vendor detection from CUDA availability and
verify that communication, rollout defaults and profiling still use CUDA behavior."""

from unittest.mock import MagicMock, Mock

import pytest
import torch

from verl.plugin.platform.platform_manager import PlatformRegistry
from verl_hardware_plugin.accelerators.ppu import platform_ppu


@pytest.mark.parametrize("found", [True, False])
def test_smi_probe_uses_only_vendor_command(monkeypatch, found):
    """Auto-detection must use ppu-smi, not the NVIDIA-compatible CUDA probe."""
    p = platform_ppu.PlatformPPU()
    check = Mock(return_value=found)
    monkeypatch.setattr(p, "check_smi_command", check)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(platform_ppu, "is_ppu_runtime", lambda: not found)
    assert p.is_platform_available(use_smi_check=True) is found
    check.assert_called_once_with("ppu-smi")


@pytest.mark.parametrize("runtime", [True, False])
@pytest.mark.parametrize("visible", [True, False])
def test_ppu_availability_requires_runtime_and_device(monkeypatch, runtime, visible):
    """Explicit selection requires both the vendor runtime and a visible device."""
    p = PlatformRegistry.get("ppu")()
    assert isinstance(p, platform_ppu.PlatformPPU)
    assert p.vendor_name == "zhenwu_ppu"
    check = Mock()
    monkeypatch.setattr(p, "check_smi_command", check)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: visible)
    monkeypatch.setattr(platform_ppu, "is_ppu_runtime", lambda: runtime)
    assert p.is_platform_available() is (runtime and visible)
    check.assert_not_called()


@pytest.mark.parametrize(
    ("torch_version", "metadata_version", "expected"),
    [
        ("2.11.0+v0.2.0.ppu2.2.0", "2.11.0+cu130", True),
        ("2.11.0", "2.11.0+v0.2.0.ppu2.2.0", True),
        ("2.11.0+cu130", "2.11.0+cu130", False),
    ],
)
def test_ppu_runtime_detection_accepts_official_local_version(monkeypatch, torch_version, metadata_version, expected):
    """Recognize the SDK 2.2.0 vendor tag in torch.__version__ or distribution metadata."""
    platform_ppu._torch_distribution_is_ppu.cache_clear()
    monkeypatch.setattr(torch, "__version__", torch_version)
    monkeypatch.setattr(torch.version, "sail", None, raising=False)
    monkeypatch.setattr(platform_ppu, "version", lambda _: metadata_version)
    try:
        assert platform_ppu.is_ppu_runtime() is expected
    finally:
        platform_ppu._torch_distribution_is_ppu.cache_clear()


def test_ppu_uses_cuda_profiling(monkeypatch):
    """Forward profiling and NVTX ranges to torch.cuda without vendor-specific hooks."""
    platform = platform_ppu.PlatformPPU()
    nvtx_range = MagicMock()
    start, stop = Mock(), Mock()
    monkeypatch.setattr(torch.cuda.nvtx, "range", nvtx_range)
    monkeypatch.setattr(torch.cuda.profiler, "start", start)
    monkeypatch.setattr(torch.cuda.profiler, "stop", stop)

    platform.profiler_start()
    with platform.nvtx_range("rollout"):
        nvtx_range.return_value.__enter__.assert_called_once_with()
        nvtx_range.return_value.__exit__.assert_not_called()
    platform.profiler_stop()

    start.assert_called_once_with()
    nvtx_range.assert_called_once_with("rollout")
    nvtx_range.return_value.__exit__.assert_called_once_with(None, None, None)
    stop.assert_called_once_with()


@pytest.mark.parametrize("flagcx", [None, "1"])
def test_ppu_follows_cuda_communication_and_rollout_defaults(monkeypatch, flagcx):
    """Match CUDA defaults with and without the FlagCX override."""
    if flagcx is None:
        monkeypatch.delenv("USE_FLAGCX", raising=False)
    else:
        monkeypatch.setenv("USE_FLAGCX", flagcx)
    monkeypatch.setenv("NCCL_CUMEM_ENABLE", "1")
    monkeypatch.delenv("NCCL_NVLS_ENABLE", raising=False)
    cuda = platform_ppu.PlatformCUDA()
    ppu = platform_ppu.PlatformPPU()
    assert ppu.communication_backend_name() == cuda.communication_backend_name()
    assert ppu.rollout_env_vars() == cuda.rollout_env_vars()
