# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Tests for the XPU-only-host Mooncake checkpoint engine.

No accelerator and no Mooncake: ``mooncake.engine`` and the vLLM import verl needs are stubbed.
"""

import os
import sys
import types
from unittest.mock import MagicMock

import pytest
import verl.utils.distributed.device as core_device

from verl_hardware_plugin.accelerators.xpu.engines import xpu_mooncake_checkpoint_engine as xme

CORE = "verl.checkpoint_engine.mooncake_checkpoint_engine"


class FakeTransferEngine:
    instances = []

    def __init__(self):
        self.init_args = None
        FakeTransferEngine.instances.append(self)

    def initialize(self, hostname, metadata_server, protocol, device_name):
        self.init_args = (hostname, metadata_server, protocol, device_name)
        return 0

    def get_rpc_port(self):
        return 1234

    def batch_register_memory(self, ptrs, lens):
        return 0


@pytest.fixture
def core(monkeypatch):
    FakeTransferEngine.instances = []
    mooncake = types.ModuleType("mooncake")
    engine = types.ModuleType("mooncake.engine")
    engine.TransferEngine = FakeTransferEngine
    monkeypatch.setitem(sys.modules, "mooncake", mooncake)
    monkeypatch.setitem(sys.modules, "mooncake.engine", engine)
    vllm_utils = types.ModuleType("vllm.distributed.utils")
    vllm_utils.StatelessProcessGroup = MagicMock()
    for name in ("vllm", "vllm.distributed"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.distributed.utils", vllm_utils)
    monkeypatch.delitem(sys.modules, CORE, raising=False)
    for env in (xme.DEVICE_ENV, xme.PROTOCOL_ENV, "MC_USE_TENT", "RDMAV_FORK_SAFE"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(xme, "has_rdma_device", lambda: False)
    yield
    sys.modules.pop(CORE, None)


@pytest.fixture
def engine_cls(core, monkeypatch):
    import ray

    monkeypatch.setattr(ray.util, "get_node_ip_address", lambda: "10.0.0.1")
    fake_device = MagicMock()
    fake_device.device_count.return_value = 1
    monkeypatch.setattr(core_device, "get_torch_device", lambda: fake_device)
    return xme.build_engine_class()


def test_cuda_default_becomes_host_buckets(engine_cls):
    engine = engine_cls(bucket_size=4096)
    assert engine.device == "cpu"
    assert engine.buf.device.type == "cpu" and engine.buf.numel() == 2 * 4096


def test_user_yaml_cuda_is_translated(engine_cls):
    assert engine_cls(bucket_size=4096, device="cuda").device == "cpu"


def test_explicit_xpu_is_kept(core, monkeypatch):
    assert xme.resolve_device("xpu") == "xpu"
    assert xme.resolve_device("cpu") == "cpu"


def test_device_env_override_wins_and_is_validated(core, monkeypatch):
    monkeypatch.setenv(xme.DEVICE_ENV, "xpu")
    assert xme.resolve_device("cuda") == "xpu"
    monkeypatch.setenv(xme.DEVICE_ENV, "cuda")
    with pytest.raises(ValueError):
        xme.resolve_device("cuda")


def test_rdma_becomes_tcp_without_a_nic(engine_cls):
    engine_cls(bucket_size=4096)
    assert FakeTransferEngine.instances[-1].init_args[2] == "tcp"


def test_rdma_is_kept_with_a_nic(engine_cls, monkeypatch):
    monkeypatch.setattr(xme, "has_rdma_device", lambda: True)
    engine_cls(bucket_size=4096)
    assert FakeTransferEngine.instances[-1].init_args[2] == "rdma"


def test_protocol_env_override_wins_and_is_validated(core, monkeypatch):
    monkeypatch.setenv(xme.PROTOCOL_ENV, "rdma")
    assert xme.resolve_protocol("rdma") == "rdma"
    monkeypatch.setenv(xme.PROTOCOL_ENV, "tcp")
    assert xme.resolve_protocol("rdma") == "tcp"
    monkeypatch.setenv(xme.PROTOCOL_ENV, "ib")
    with pytest.raises(ValueError):
        xme.resolve_protocol("rdma")


def test_other_protocols_pass_through(core):
    assert xme.resolve_protocol("ascend_direct") == "ascend_direct"


def test_tent_is_enabled_unless_the_user_set_it(core, monkeypatch):
    xme.build_engine_class()
    assert os.environ["MC_USE_TENT"] == "1"
    monkeypatch.setenv("MC_USE_TENT", "0")
    xme.build_engine_class()
    assert os.environ["MC_USE_TENT"] == "0"


def test_fork_safe_is_set_only_with_tent(core, monkeypatch):
    xme.build_engine_class()
    assert os.environ["RDMAV_FORK_SAFE"] == "1"
    monkeypatch.delenv("RDMAV_FORK_SAFE")
    monkeypatch.setenv("MC_USE_TENT", "0")
    xme.build_engine_class()
    assert "RDMAV_FORK_SAFE" not in os.environ


def test_core_transfer_engine_is_restored_after_construction(engine_cls):
    module = sys.modules[CORE]
    engine_cls(bucket_size=4096)
    assert module.TransferEngine is FakeTransferEngine


def test_core_transfer_engine_is_restored_when_construction_fails(engine_cls):
    module = sys.modules[CORE]
    with pytest.raises(Exception):
        engine_cls(bucket_size=4096, no_such_argument=True)
    assert module.TransferEngine is FakeTransferEngine


def test_register_does_nothing_off_xpu(monkeypatch):
    monkeypatch.setattr(xme, "_registered", False)
    monkeypatch.setattr(xme, "xpu_only_host", lambda: False)
    build = MagicMock()
    monkeypatch.setattr(xme, "build_engine_class", build)
    assert xme.register() is False
    build.assert_not_called()


def test_register_skips_when_mooncake_is_not_importable(monkeypatch):
    monkeypatch.setattr(xme, "_registered", False)
    monkeypatch.setattr(xme, "xpu_only_host", lambda: True)
    monkeypatch.setattr(xme, "build_engine_class", MagicMock(side_effect=ImportError("libcudart.so.12")))
    assert xme.register() is False


def test_register_replaces_mooncake_and_clears_the_import_error(core, monkeypatch):
    from verl.checkpoint_engine.base import CheckpointEngineRegistry

    monkeypatch.setattr(xme, "_registered", False)
    monkeypatch.setattr(xme, "xpu_only_host", lambda: True)
    monkeypatch.setitem(CheckpointEngineRegistry._registry, "mooncake", object)
    monkeypatch.setitem(CheckpointEngineRegistry._import_errors, "mooncake_checkpoint_engine", ImportError("x"))

    assert xme.register() is True

    assert CheckpointEngineRegistry.get("mooncake").__name__ == "XPUMooncakeCheckpointEngine"
    assert "mooncake_checkpoint_engine" not in CheckpointEngineRegistry._import_errors
