# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Tests for the XPU-only-host NIXL checkpoint engine.

No accelerator, no NIXL, no ZMQ: those packages are stubbed, and ``cupy`` is blocked so any
CUDA-only import or call in verl's engine fails loudly, as it would on a real XPU-only host.
"""

import importlib
import os
import sys
import types
from unittest.mock import MagicMock

import pytest
import torch

from verl_hardware_plugin.accelerators.xpu.engines import xpu_nixl_checkpoint_engine as xne

CORE = "verl.checkpoint_engine.nixl_checkpoint_engine"


@pytest.fixture
def core(monkeypatch):
    """verl's nixl module, imported with nixl/zmq stubbed and cupy absent."""
    for name in ("nixl", "nixl._api", "nixl._bindings", "zmq", "zmq.asyncio"):
        stub = types.ModuleType(name)
        stub.__getattr__ = lambda attr: MagicMock()
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(xne.importlib.util, "find_spec", lambda name, *a: None if name == "cupy" else MagicMock())
    monkeypatch.delitem(sys.modules, CORE, raising=False)
    monkeypatch.delenv(xne.DEVICE_ENV, raising=False)
    yield
    sys.modules.pop("cupy", None)
    sys.modules.pop(CORE, None)


@pytest.fixture
def engine_cls(core, monkeypatch):
    monkeypatch.setattr(torch, "xpu", MagicMock(), raising=False)
    cls = xne.build_engine_class()
    module = sys.modules[CORE]
    monkeypatch.setattr(module, "NixlAgent", MagicMock())
    return cls


def test_cuda_default_becomes_host_buckets(engine_cls):
    engine = engine_cls(bucket_size=4096)
    assert engine.device == "cpu"


def test_user_yaml_cuda_is_translated(engine_cls):
    assert engine_cls(bucket_size=4096, device="cuda").device == "cpu"


def test_explicit_xpu_and_cpu_are_kept(engine_cls, monkeypatch):
    monkeypatch.setenv("UCX_TLS", "tcp,ze_copy")
    assert engine_cls(bucket_size=4096, device="xpu").device == "xpu"
    assert engine_cls(bucket_size=4096, device="cpu").device == "cpu"


def test_env_override_wins(engine_cls, monkeypatch):
    monkeypatch.setenv(xne.DEVICE_ENV, "xpu")
    monkeypatch.setenv("UCX_TLS", "tcp,ze_copy")
    assert engine_cls(bucket_size=4096, device="cuda").device == "xpu"


def test_env_override_rejects_unknown_value(engine_cls, monkeypatch):
    monkeypatch.setenv(xne.DEVICE_ENV, "cuda")
    with pytest.raises(ValueError):
        engine_cls(bucket_size=4096)


def test_xpu_buckets_warn_without_ze_transport(engine_cls, monkeypatch, caplog):
    monkeypatch.delenv("UCX_TLS", raising=False)
    monkeypatch.delenv("UCX_MEMTYPE_CACHE", raising=False)
    with caplog.at_level("WARNING", logger=xne.logger.name):
        engine_cls(bucket_size=4096, device="xpu")
    assert "ze_copy" in caplog.text
    assert os.environ["UCX_MEMTYPE_CACHE"] == "n"


def test_cpu_buckets_are_host_uint8_and_registered(engine_cls, monkeypatch):
    # verl pins the host buckets, which needs an accelerator runtime. This test host has none, so drop the
    # flag here; pinning on a real XPU host is covered by the B60 run, not by this test.
    real_zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: real_zeros(*a, **{**kw, "pin_memory": False}))
    engine = engine_cls(bucket_size=4096)
    engine.prepare()
    for buf in (engine.send_buf, engine.recv_buf):
        assert buf.device.type == "cpu" and buf.dtype == torch.uint8 and buf.numel() == 4096
    assert engine.agent.register_memory.call_count == 2


def test_cupy_stand_in_is_safe_to_introspect(core):
    """Ray workers walk sys.modules and read __file__; the stand-in must look like an empty module."""
    xne._ensure_cupy_stub()
    stub = sys.modules["cupy"]
    assert getattr(stub, "__file__", None) is None
    assert not hasattr(stub, "zeros")
    for name, module in list(sys.modules.items()):
        getattr(module, "__file__", None)  # must never raise, for any module including the stand-in
        getattr(module, "__spec__", None)


def test_cuda_bucket_path_without_cupy_fails_clearly(core, monkeypatch):
    monkeypatch.setattr(torch, "xpu", MagicMock(), raising=False)
    module_cls = xne.build_engine_class()
    base = module_cls.__mro__[1]
    monkeypatch.setattr(sys.modules[CORE], "NixlAgent", MagicMock())
    engine = base(bucket_size=4096, device="cuda")  # verl's own class, bypassing the translation
    with pytest.raises(AttributeError, match="cupy"):
        engine.prepare()


def test_cuda_synchronize_is_routed_to_xpu(core, monkeypatch):
    fake_xpu = MagicMock()
    monkeypatch.setattr(torch, "xpu", fake_xpu, raising=False)
    xne.build_engine_class()
    sys.modules[CORE].torch.cuda.synchronize()
    fake_xpu.synchronize.assert_called_once()
    assert sys.modules[CORE].torch.uint8 is torch.uint8  # everything else still reaches real torch


def test_shim_is_skipped_when_verl_is_already_device_agnostic(core, monkeypatch):
    monkeypatch.setattr(torch, "xpu", MagicMock(), raising=False)
    monkeypatch.setattr(xne, "_core_has_cuda_only_code", lambda source: False)
    xne.build_engine_class()
    assert sys.modules[CORE].torch is torch


@pytest.mark.parametrize("rollout_world_size", [1, 2, 3])
@pytest.mark.parametrize("actor_world_size", [1, 2])
def test_topology_is_a_chain_with_any_number_of_rollout_workers(engine_cls, actor_world_size, rollout_world_size):
    metadata = [f"agent{i}" for i in range(actor_world_size + rollout_world_size)]
    rollout_agents = metadata[actor_world_size:]

    actor, rollout = engine_cls.build_topology(actor_world_size, rollout_world_size, metadata)

    assert actor["next_agent_metadata"] == [rollout_agents[0]] + [None] * (actor_world_size - 1)
    assert rollout["rank"] == list(range(1, rollout_world_size + 1))
    assert rollout["prev_agent_metadata"] == [metadata[0]] + rollout_agents[:-1]
    assert rollout["next_agent_metadata"] == rollout_agents[1:] + [None]


def test_register_does_nothing_off_xpu(monkeypatch):
    monkeypatch.setattr(xne, "_registered", False)
    monkeypatch.setattr(xne, "xpu_only_host", lambda: False)
    build = MagicMock()
    monkeypatch.setattr(xne, "build_engine_class", build)
    assert xne.register() is False
    build.assert_not_called()


def test_register_replaces_nixl_and_clears_the_import_error(core, monkeypatch):
    from verl.checkpoint_engine.base import CheckpointEngineRegistry

    monkeypatch.setattr(torch, "xpu", MagicMock(), raising=False)
    monkeypatch.setattr(xne, "_registered", False)
    monkeypatch.setattr(xne, "xpu_only_host", lambda: True)
    monkeypatch.setitem(CheckpointEngineRegistry._registry, "nixl", object)
    monkeypatch.setitem(CheckpointEngineRegistry._import_errors, "nixl_checkpoint_engine", ImportError("cupy"))

    assert xne.register() is True

    assert CheckpointEngineRegistry.get("nixl").__name__ == "XPUNixlCheckpointEngine"
    assert "nixl_checkpoint_engine" not in CheckpointEngineRegistry._import_errors
    importlib.import_module(CORE)  # still importable afterwards
