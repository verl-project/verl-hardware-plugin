# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""The Zhenwu PPU runtime exposes PyTorch's CUDA interface."""

import re
from functools import cache
from importlib.metadata import PackageNotFoundError, version

import torch

from verl.plugin.platform.platform_cuda import PlatformCUDA
from verl.plugin.platform.platform_manager import PlatformRegistry


def _has_ppu_suffix(version_string: str) -> bool:
    local_version = version_string.partition("+")[2]
    return bool(re.search(r"(?:^|[.])ppu\d+(?:[.]|$)", local_version, re.IGNORECASE))


@cache
def _torch_distribution_is_ppu() -> bool:
    # Vendor PyTorch builds may expose a plain torch.__version__ and no
    # torch.version.sail; the PPU build tag is then in distribution metadata.
    try:
        return _has_ppu_suffix(version("torch"))
    except PackageNotFoundError:
        return False


def is_ppu_runtime() -> bool:
    """Identify vendor PyTorch builds, even in a Ray worker with no visible cards."""
    return (
        bool(getattr(torch.version, "sail", None)) or _has_ppu_suffix(torch.__version__) or _torch_distribution_is_ppu()
    )


@PlatformRegistry.register(platform="ppu")
class PlatformPPU(PlatformCUDA):
    """Use the CUDA device, IPC and Ray resource APIs with a PPU vendor key."""

    @property
    def vendor_name(self) -> str:
        return "zhenwu_ppu"

    def is_platform_available(self, use_smi_check: bool = False) -> bool:
        # Built-in NVIDIA detection runs first and may also succeed on this vendor runtime.
        # Set VERL_PLATFORM=ppu to select this backend in every process.
        return self.check_smi_command("ppu-smi") if use_smi_check else self.is_available()

    def is_available(self) -> bool:
        return is_ppu_runtime() and super().is_available()
