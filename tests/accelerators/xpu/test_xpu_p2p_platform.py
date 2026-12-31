# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""PlatformXPU must give verl's sharded_p2p engine a transport and registrable host memory."""

from unittest import mock

import pytest
import torch

from verl_hardware_plugin.accelerators.xpu.platform_xpu import PlatformXPU


@pytest.fixture
def platform():
    # Skip __init__: it installs the process-wide XPU patches, which these tests do not need.
    return object.__new__(PlatformXPU)


def test_default_backend_is_nixl(platform):
    assert platform.default_p2p_backend() == "nixl"


@pytest.mark.parametrize("env, pinned", [(None, False), ("malloc", False), ("pinned", True)])
def test_host_buffer_is_unpinned_unless_asked(platform, monkeypatch, env, pinned):
    monkeypatch.delenv("VERL_P2P_HOST_ALLOC", raising=False)
    if env is not None:
        monkeypatch.setenv("VERL_P2P_HOST_ALLOC", env)
    with (
        mock.patch.object(PlatformXPU, "is_available", return_value=True),
        mock.patch.object(torch, "empty") as empty,
    ):
        platform.alloc_pinned_host(64)
    empty.assert_called_once_with(64, dtype=torch.uint8, pin_memory=pinned)


def test_unknown_host_alloc_is_rejected(platform, monkeypatch):
    monkeypatch.setenv("VERL_P2P_HOST_ALLOC", "pined")
    with pytest.raises(ValueError, match="VERL_P2P_HOST_ALLOC"):
        platform.alloc_pinned_host(64)
