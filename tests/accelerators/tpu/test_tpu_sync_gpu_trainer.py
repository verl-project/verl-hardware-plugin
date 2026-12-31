# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Unit tests for the CUDA (GPU) trainer side of the ``tpu-sync`` weight sync (``weight_sync/gpu_trainer.py``).

The CUDA path is exercised on CPU: trainer tensors are treated as CUDA tensors and the host-only synchronizer is faked,
covering registration, host staging, the driver's ``skip_d2h`` / ``skip_tiling`` transfer, and rollout install.
"""

import asyncio
import logging
import sys
from types import ModuleType

import pytest
import torch

from tests.accelerators.tpu.test_tpu_sync_checkpoint_engine import (  # noqa: F401 (fixtures)
    TpuSyncId,
    _assert_state,
    _expected_vllm_state,
    _FakeVllmModel,
    _LocalShardWeights,
    _make_manager,
    _make_sampler,
    _trainer_engine,
    _trainer_weights,
    fake_tpu_sync,
    worker_ext,
)
from verl_hardware_plugin.accelerators.tpu.weight_sync import gpu_trainer
from verl_hardware_plugin.accelerators.tpu.weight_sync import tpu_sync_checkpoint_engine as tpu_sync_engine


class _FakeHostStaging:
    """Stands in for ``CudaHostStagedSynchronizer``: a host-only synchronizer whose ``stage`` fills ``ws.host``."""

    instances: list["_FakeHostStaging"] = []

    def __init__(self, nbytes, *, rank, parallelism, bind_ip):
        from tpu_sync.api.torch.weight_synchronizer import WeightSynchronizer

        self.nbytes = list(nbytes)
        self.rank, self.parallelism, self.bind_ip = rank, parallelism, bind_ip
        self.ws = WeightSynchronizer([[torch.empty(0)] for _ in self.nbytes], parallelism=parallelism, bind_ip=bind_ip)
        self.ws.bound = False
        self.stage_calls = 0
        self.closed = False
        _FakeHostStaging.instances.append(self)

    def stage(self, tensors):
        assert [t.numel() * t.element_size() for t in tensors] == self.nbytes
        self.ws.host = [t.clone() for t in tensors]
        self.stage_calls += 1
        return 0.01

    def close(self):
        self.closed = True


@pytest.fixture
def cuda_trainer(fake_tpu_sync, monkeypatch):  # noqa: F811
    _FakeHostStaging.instances = []
    monkeypatch.setattr(gpu_trainer, "optional_cuda_device", lambda tensors: torch.device("cpu"))
    monkeypatch.setattr(gpu_trainer, "CudaHostStagedSynchronizer", _FakeHostStaging)
    return fake_tpu_sync


@pytest.mark.parametrize(("trainer_ranks", "tp", "local_shards"), [(2, 2, False), (4, 2, True)])
def test_cuda_trainer_syncs_over_host_staging(cuda_trainer, worker_ext, caplog, trainer_ranks, tp, local_shards):  # noqa: F811
    weights = {"current": _trainer_weights(seed=0)}
    engines = [_trainer_engine(rank, verify_parity=True, receive_into_vllm=False) for rank in range(trainer_ranks)]
    models = [_FakeVllmModel(tp) for _ in range(tp)]
    samplers = [_make_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]

    def weights_for_rank(rank):
        if local_shards:
            return _LocalShardWeights(weights["current"], rank, trainer_ranks)
        return dict(weights["current"])

    events: list[str] = []
    manager, _ = _make_manager(
        engines, weights_for_rank, samplers, events, verify_parity=True, receive_into_vllm=False, return_after_d2h=False
    )

    for step in (1, 2):
        weights["current"] = _trainer_weights(seed=step)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
            metrics = asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=step))
        for rank, model in enumerate(models):
            _assert_state(model, _expected_vllm_state(weights["current"], rank, tp))
        assert f"TPU-SYNC PARITY VERIFIED | Step {step}" in caplog.text
        assert "tpu-sync/returned_after_d2h" not in metrics
        assert "timing_s/tpu-sync/total_sync" in metrics

    assert len(cuda_trainer.transfers) == 2
    for transfer in cuda_trainer.transfers:
        assert transfer["skip_d2h"] is True
        assert transfer["skip_tiling"] and set(transfer["skip_tiling"].values()) == {False}
    assert len(_FakeHostStaging.instances) == trainer_ranks
    assert [s.stage_calls for s in _FakeHostStaging.instances] == [2] * trainer_ranks
    assert {s.bind_ip for s in _FakeHostStaging.instances} == {"10.0.0.1"}
    for rank in range(trainer_ranks):
        assert TpuSyncId("trainer", str(rank), "weights") in cuda_trainer.registrations
    assert "release_sync_buffers" not in events


def test_cuda_trainer_returns_after_d2h_and_pipelines_in_background(cuda_trainer, worker_ext, caplog):  # noqa: F811
    trainer_ranks = tp = 2
    weights = {"current": _trainer_weights(seed=0)}
    engines = [_trainer_engine(rank, verify_parity=True, receive_into_vllm=False) for rank in range(trainer_ranks)]
    models = [_FakeVllmModel(tp) for _ in range(tp)]
    samplers = [_make_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]
    events: list[str] = []
    manager, _ = _make_manager(
        engines,
        lambda rank: _LocalShardWeights(weights["current"], rank, trainer_ranks),
        samplers,
        events,
        verify_parity=True,
        receive_into_vllm=False,
    )

    # Step 0 blocks until the first transfer caches the plan.
    m0 = asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    assert "tpu-sync/returned_after_d2h" not in m0
    assert "timing_s/tpu-sync/total_sync" in m0
    for rank, model in enumerate(models):
        _assert_state(model, _expected_vllm_state(weights["current"], rank, tp))

    # Step 1+ returns immediately after CUDA D2H staging and finishes H2H + install in the background.
    weights["current"] = _trainer_weights(seed=1)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        m1 = asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
        assert m1["tpu-sync/returned_after_d2h"] == 1.0
        assert "timing_s/tpu-sync/trainer_d2h" in m1
        bg_metrics = asyncio.run(tpu_sync_engine.wait_for_tpu_sync_update(manager))
    assert "timing_s/tpu-sync/total_sync" in bg_metrics
    assert f"TPU-SYNC PARITY VERIFIED | Step 1" in caplog.text
    for rank, model in enumerate(models):
        _assert_state(model, _expected_vllm_state(weights["current"], rank, tp))


def test_cuda_trainer_and_tpu_trainer_ranks_cannot_mix(cuda_trainer, worker_ext, monkeypatch):  # noqa: F811
    weights = _trainer_weights(seed=0)
    engines = [_trainer_engine(rank, receive_into_vllm=False) for rank in range(2)]
    samplers = [_make_sampler(worker_ext, rank, 2, _FakeVllmModel(2)) for rank in range(2)]
    manager, _ = _make_manager(engines, lambda rank: dict(weights), samplers, [], receive_into_vllm=False)
    calls = {"n": 0}

    def only_rank_0_is_cuda(tensors):
        calls["n"] += 1
        return torch.device("cpu") if calls["n"] == 1 else None

    monkeypatch.setattr(gpu_trainer, "optional_cuda_device", only_rank_0_is_cuda)
    with pytest.raises(RuntimeError, match="same kind of device"):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))


def test_fsdp_engine_hook_is_opt_in(monkeypatch):
    class FakeFSDPEngine:
        def get_per_tensor_param(self):
            return "original"

    orig = FakeFSDPEngine.get_per_tensor_param
    mod = ModuleType("verl.workers.engine.fsdp.transformer_impl")
    mod.FSDPEngine = FakeFSDPEngine  # type: ignore[attr-defined]
    fsdp_pkg = ModuleType("verl.workers.engine.fsdp")
    fsdp_pkg.transformer_impl = mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "verl.workers.engine.fsdp", fsdp_pkg)
    monkeypatch.setitem(sys.modules, "verl.workers.engine.fsdp.transformer_impl", mod)

    monkeypatch.delenv(gpu_trainer.GPU_LOCAL_SHARDS_ENV, raising=False)
    gpu_trainer.apply_fsdp_engine_hooks()
    assert FakeFSDPEngine.get_per_tensor_param is orig

    monkeypatch.setenv(gpu_trainer.GPU_LOCAL_SHARDS_ENV, "1")
    gpu_trainer.apply_fsdp_engine_hooks()
    assert FakeFSDPEngine.get_per_tensor_param is not orig
