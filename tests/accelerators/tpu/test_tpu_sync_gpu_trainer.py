# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Unit tests for the CUDA (GPU) trainer side of the ``tpu-sync`` weight sync (``weight_sync/gpu_trainer.py``).

The CUDA path is exercised on CPU: the trainer tensors are treated as CUDA tensors and the host-only synchronizer is
faked, so the tests cover the plugin's logic (registration, host staging, the driver's ``skip_d2h`` /
``skip_tiling`` transfer and the rollout install) rather than CUDA itself.
"""

import asyncio
import logging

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
        # No device buffers: the fake synchronizer is never bound, so a transfer that tried to D2H would fail.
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
    """Makes the trainer tensors look like CUDA tensors and fakes the host-only synchronizer."""
    _FakeHostStaging.instances = []
    monkeypatch.setattr(gpu_trainer, "optional_cuda_device", lambda tensors: torch.device("cpu"))
    monkeypatch.setattr(gpu_trainer, "CudaHostStagedSynchronizer", _FakeHostStaging)
    return fake_tpu_sync


@pytest.mark.parametrize(("trainer_ranks", "tp", "local_shards"), [(2, 2, False), (2, 2, True), (4, 2, True)])
def test_cuda_trainer_syncs_over_host_staging(cuda_trainer, worker_ext, caplog, trainer_ranks, tp, local_shards):  # noqa: F811
    """A CUDA trainer stages its weights in host memory; the driver reads them there and has the rollout retile."""
    weights = {"current": _trainer_weights(seed=0)}
    engines = [_trainer_engine(rank, verify_parity=True, receive_into_vllm=False) for rank in range(trainer_ranks)]
    models = [_FakeVllmModel(tp) for _ in range(tp)]
    samplers = [_make_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]

    def weights_for_rank(rank):
        if local_shards:
            return _LocalShardWeights(weights["current"], rank, trainer_ranks)
        return dict(weights["current"])

    events: list[str] = []
    manager, _ = _make_manager(engines, weights_for_rank, samplers, events, verify_parity=True, receive_into_vllm=False)

    for step in (1, 2):
        weights["current"] = _trainer_weights(seed=step)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
            metrics = asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=step))
        for rank, model in enumerate(models):
            _assert_state(model, _expected_vllm_state(weights["current"], rank, tp))
        assert f"TPU-SYNC PARITY VERIFIED | Step {step}" in caplog.text
        # On-policy: the sync finished before returning (no background tail).
        assert "tpu-sync/returned_after_d2h" not in metrics
        assert "timing_s/tpu-sync/total_sync" in metrics

    # Every transfer read the host staging buffers and had the rollout retile every variable.
    assert len(cuda_trainer.transfers) == 2
    for transfer in cuda_trainer.transfers:
        assert transfer["skip_d2h"] is True
        skip_tiling = transfer["skip_tiling"]
        assert skip_tiling and set(skip_tiling.values()) == {False}
    # One host-only synchronizer per rank, registered once (at the node IP) and restaged on every sync.
    assert len(_FakeHostStaging.instances) == trainer_ranks
    assert [s.stage_calls for s in _FakeHostStaging.instances] == [2] * trainer_ranks
    assert {s.bind_ip for s in _FakeHostStaging.instances} == {"10.0.0.1"}
    for rank in range(trainer_ranks):
        assert TpuSyncId("trainer", str(rank), "weights") in cuda_trainer.registrations
    # Nothing is bound on the device, so the driver asks no rank to release buffers.
    assert "release_sync_buffers" not in events


def test_cuda_trainer_and_tpu_trainer_ranks_cannot_mix(cuda_trainer, worker_ext, monkeypatch):  # noqa: F811
    """The driver rejects a sync where only some ranks staged their weights from CUDA."""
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


def test_host_staged_skip_tiling():
    assert gpu_trainer.host_staged_skip_tiling(3) == {0: False, 1: False, 2: False}
    assert gpu_trainer.host_staged_skip_tiling(0) == {}


def test_optional_cuda_device_is_none_for_cpu_tensors():
    assert gpu_trainer.optional_cuda_device([("w", torch.zeros(2)), ("b", None)]) is None


def test_fsdp_engine_hook_is_opt_in(monkeypatch):
    """Without VERL_TPU_SYNC_GPU_LOCAL_SHARDS=1 the hook leaves verl's FSDP engine alone."""
    monkeypatch.delenv(gpu_trainer.GPU_LOCAL_SHARDS_ENV, raising=False)
    imported = []
    monkeypatch.setattr("builtins.__import__", _recording_import(imported))
    gpu_trainer.apply_fsdp_engine_hooks()
    assert not any(name.startswith("verl.workers.engine.fsdp") for name in imported)


def _recording_import(imported):
    real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

    def _import(name, *args, **kwargs):
        imported.append(name)
        return real_import(name, *args, **kwargs)

    return _import
