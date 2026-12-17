# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Check the PPU-only SGLang named-tensor IPC patch without devices or SGLang.

Exercise lazy adapter registration, version guards and TP synchronization.
The transfer tests check cleanup ordering, failure handling and idempotence
when a vendor image already includes a barrier or final cleanup."""

import asyncio
import sys
from types import ModuleType
from unittest.mock import Mock, patch

import pytest
import torch
from packaging.version import Version

import verl
from verl.workers.rollout.base import _ROLLOUT_REGISTRY, get_rollout_class
from verl_hardware_plugin.accelerators.ppu import platform_ppu, registration
from verl_hardware_plugin.accelerators.ppu.patches import sglang_ipc_patch


@pytest.fixture(autouse=True)
def stock_torch_metadata(monkeypatch):
    platform_ppu._torch_distribution_is_ppu.cache_clear()
    monkeypatch.setattr(platform_ppu, "version", lambda _: "2.10.0+cu130")
    yield
    platform_ppu._torch_distribution_is_ppu.cache_clear()


def test_installed_verl_rollout_registry(monkeypatch):
    """Use the installed core's actual entry. Never seed this test with the expected path."""
    key = ("sglang", "async")
    before = dict(_ROLLOUT_REGISTRY)
    monkeypatch.setenv("VERL_PLATFORM", "ppu")
    monkeypatch.setattr(platform_ppu, "is_ppu_runtime", lambda: True)
    with patch.dict(_ROLLOUT_REGISTRY):
        registration.register_rollout()
        if Version(verl.__version__).public == "0.9.1":
            assert before[key] == f"{registration.UPSTREAM_SGLANG_MODULE}.ServerAdapter"
            before[key] = f"{sglang_ipc_patch.__name__}.ServerAdapter"
        else:
            # Newer cores own their own adapter. This is not an IPC support claim.
            assert key in before
        assert _ROLLOUT_REGISTRY == before


@pytest.mark.parametrize(
    ("platform", "version", "register"),
    [
        ("ppu", "2.10.0+ppu2.1.0.cu130", True),
        ("nvidia", "2.10.0+ppu2.1.0.cu130", False),
        (None, "2.10.0+ppu2.1.0.cu130", False),
        ("ppu", "2.10.0", False),
    ],
)
def test_rollout_registration_is_ppu_only(monkeypatch, platform, version, register):
    """Redirect only stock async SGLang on an explicitly selected PPU runtime."""
    key = ("sglang", "async")
    original = "verl.workers.rollout.sglang_rollout.sglang_rollout.ServerAdapter"
    monkeypatch.setitem(_ROLLOUT_REGISTRY, key, original)
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(torch.version, "sail", None, raising=False)
    if platform is None:
        monkeypatch.delenv("VERL_PLATFORM", raising=False)
    else:
        monkeypatch.setenv("VERL_PLATFORM", platform)
    before = dict(_ROLLOUT_REGISTRY)
    registration.register_rollout()
    registration.register_rollout()
    if register:
        before[key] = f"{sglang_ipc_patch.__name__}.ServerAdapter"
    assert _ROLLOUT_REGISTRY == before


@pytest.mark.parametrize("existing", [None, "other_plugin.ServerAdapter"])
def test_rollout_registration_preserves_non_stock_entry(monkeypatch, existing):
    """Do not create a missing entry or overwrite a third-party adapter."""
    key = ("sglang", "async")
    if existing is None:
        monkeypatch.delitem(_ROLLOUT_REGISTRY, key, raising=False)
    else:
        monkeypatch.setitem(_ROLLOUT_REGISTRY, key, existing)
    monkeypatch.setenv("VERL_PLATFORM", "ppu")
    monkeypatch.setattr(platform_ppu, "is_ppu_runtime", lambda: True)
    before = dict(_ROLLOUT_REGISTRY)
    registration.register_rollout()
    assert _ROLLOUT_REGISTRY == before


@pytest.mark.parametrize(
    ("verl_version", "sglang_version"),
    [
        ("0.10.0", "0.5.12"),
        ("0.9.1.dev0", "0.5.12+ppu2.1.0.cu130"),
        ("0.9.0", "0.5.12"),
        ("0.9.1", "0.5.12rc1+ppu2.1.0.cu130"),
        ("0.9.1", "0.5.13"),
    ],
)
def test_sglang_adapter_rejects_unvalidated_versions(monkeypatch, verl_version, sglang_version):
    """Reject unsupported versions before importing or patching the upstream adapter."""
    import_upstream = Mock()
    apply_patch = Mock()
    monkeypatch.setattr(sglang_ipc_patch, "import_module", import_upstream)
    monkeypatch.setattr(sglang_ipc_patch, "apply", apply_patch)
    monkeypatch.setattr(sglang_ipc_patch, "version", {"verl": verl_version, "sglang": sglang_version}.__getitem__)
    with pytest.raises(RuntimeError, match="PPU SGLang IPC integration expects") as error:
        _ = sglang_ipc_patch.ServerAdapter
    assert f"found verl {verl_version} and SGLang {sglang_version}" in str(error.value)
    import_upstream.assert_not_called()
    apply_patch.assert_not_called()


@pytest.fixture
def rollout():
    module = ModuleType("fake_rollout")
    module.events = []

    async def update_weights(engine, params_batch, device_mesh_key, device_mesh, load_format=None):
        if engine is not None:
            await engine.update(params_batch)
        return load_format

    async def get_named_tensor_buckets(values):
        for value in values:
            yield value

    class Adapter:
        async def update_weights(self):
            raise AssertionError("The IPC patch must not replace the adapter method")

    module.sgl_update_weights = update_weights
    module.get_named_tensor_buckets = get_named_tensor_buckets
    module.ServerAdapter = Adapter
    return module


@pytest.mark.parametrize("verl_version", ["0.9.1", "0.9.1+vendor"])
def test_sglang_adapter_accepts_validated_versions(monkeypatch, rollout, verl_version):
    """Resolve the supported adapter lazily and install its wrappers only once."""
    monkeypatch.setenv("VERL_PLATFORM", "ppu")
    monkeypatch.setattr(platform_ppu, "is_ppu_runtime", lambda: True)
    monkeypatch.setitem(_ROLLOUT_REGISTRY, ("sglang", "async"), f"{registration.UPSTREAM_SGLANG_MODULE}.ServerAdapter")
    monkeypatch.setattr(
        sglang_ipc_patch, "version", {"verl": verl_version, "sglang": "0.5.12+ppu2.1.0.cu130"}.__getitem__
    )
    monkeypatch.setitem(sys.modules, registration.UPSTREAM_SGLANG_MODULE, rollout)
    adapter = rollout.ServerAdapter
    update_bucket, get_buckets = rollout.sgl_update_weights, rollout.get_named_tensor_buckets
    registration.register_rollout()
    assert (rollout.sgl_update_weights, rollout.get_named_tensor_buckets) == (update_bucket, get_buckets)
    assert get_rollout_class("sglang") is adapter
    assert rollout.sgl_update_weights.__wrapped__ is update_bucket
    assert rollout.get_named_tensor_buckets.__wrapped__ is get_buckets


@pytest.mark.parametrize("is_leader", [True, False])
@pytest.mark.parametrize("sglang_has_barrier", [True, False])
def test_ipc_order_on_all_tp_ranks(monkeypatch, rollout, is_leader, sglang_has_barrier):
    """Every rank must barrier per bucket and collect once before the final flush."""
    group = object()
    mesh = {"infer_tp": Mock(get_group=Mock(return_value=group))}

    class Engine:
        async def update(self, bucket):
            rollout.events.append(("update", bucket))

    monkeypatch.setattr(sglang_ipc_patch.dist, "barrier", lambda *, group: rollout.events.append(("barrier", group)))
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: rollout.events.append("collect"))
    if sglang_has_barrier:
        original_update = rollout.sgl_update_weights

        async def update_with_barrier(engine, params_batch, device_mesh_key, device_mesh, load_format=None):
            result = await original_update(engine, params_batch, device_mesh_key, device_mesh, load_format)
            torch.distributed.barrier(group=device_mesh[device_mesh_key].get_group())
            return result

        rollout.sgl_update_weights = update_with_barrier

    update_before = rollout.sgl_update_weights
    sglang_ipc_patch.apply(rollout)
    update_bucket, get_buckets = rollout.sgl_update_weights, rollout.get_named_tensor_buckets
    assert (update_bucket is update_before) == sglang_has_barrier
    sglang_ipc_patch.apply(rollout)  # Repeated get_rollout_class calls must not stack wrappers.
    assert (rollout.sgl_update_weights, rollout.get_named_tensor_buckets) == (update_bucket, get_buckets)

    async def transfer():
        async for bucket in rollout.get_named_tensor_buckets(range(2)):
            result = await rollout.sgl_update_weights(Engine() if is_leader else None, bucket, "infer_tp", mesh, "test")
            assert result == "test"
        rollout.events.append("flush")

    asyncio.run(transfer())
    expected = []
    for bucket in range(2):
        if is_leader:
            expected.append(("update", bucket))
        expected.append(("barrier", group))
    assert rollout.events == [*expected, "collect", "flush"]


def test_incomplete_transfer_does_not_collect(monkeypatch, rollout):
    """A failed bucket must not trigger a barrier or release outstanding IPC storage."""
    barrier = Mock()
    collect = Mock()
    monkeypatch.setattr(sglang_ipc_patch.dist, "barrier", barrier)
    monkeypatch.setattr(torch.cuda, "ipc_collect", collect)
    sglang_ipc_patch.apply(rollout)

    class Engine:
        async def update(self, bucket):
            raise RuntimeError("transfer failed")

    async def transfer():
        async for bucket in rollout.get_named_tensor_buckets([1]):
            await rollout.sgl_update_weights(Engine(), bucket, "infer_tp", {})

    with pytest.raises(RuntimeError, match="transfer failed"):
        asyncio.run(transfer())
    barrier.assert_not_called()
    collect.assert_not_called()


def test_prepatched_image_is_unchanged(rollout):
    """Do not duplicate the vendor barrier or the adapter cleanup."""
    async def update_with_barrier(*args, **kwargs):
        torch.distributed.barrier()

    async def update_with_collect(self):
        torch.cuda.ipc_collect()

    rollout.sgl_update_weights = update_with_barrier
    rollout.ServerAdapter.update_weights = update_with_collect
    get_buckets = rollout.get_named_tensor_buckets
    sglang_ipc_patch.apply(rollout)
    assert rollout.sgl_update_weights is update_with_barrier
    assert rollout.get_named_tensor_buckets is get_buckets
