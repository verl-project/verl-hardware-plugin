# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Unit tests for the heterogeneous (GPU trainer, TPU + GPU samplers) rollout in ``accelerators/tpu/hetero``."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from tests.accelerators.tpu.test_tpu_vllm_rollout import _FakeReplica, tpu_vllm  # noqa: F401 (fixture)
from verl_hardware_plugin.accelerators.tpu.weight_sync import ray_checkpoint_engine


def test_iter_published_tensors_round_trips_the_packed_payload():
    weights = {
        "model.embed_tokens.weight": torch.randn(4, 3, dtype=torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": torch.randn(3, 5, dtype=torch.bfloat16),
        "model.norm.weight": torch.randn(3, dtype=torch.float32),
        "_fsdp_wrapped_module.model.layers.1.input_layernorm.weight": torch.randn(3, dtype=torch.bfloat16),
    }
    packed = ray_checkpoint_engine.RayPlasmaCheckpointEngine.pack_weights_to_grouped_dict(iter(weights.items()))
    unpacked = dict(ray_checkpoint_engine.iter_published_tensors(packed))
    assert set(unpacked) == {ray_checkpoint_engine.get_clean_name(k) for k in weights}
    for name, tensor in weights.items():
        out = unpacked[ray_checkpoint_engine.get_clean_name(name)]
        assert out.dtype == tensor.dtype and torch.equal(out, tensor)


def test_fetch_published_weights_unwraps_the_registry_entry(monkeypatch):
    payload = {"grouped": {}}
    registry = SimpleNamespace(get_weights=SimpleNamespace(remote=lambda step: ("entry", step)))
    entries = {("entry", 3): ["ref"], ("entry", 4): None}

    class FakeRef:
        pass

    ref = FakeRef()
    entries[("entry", 3)] = [ref]
    monkeypatch.setattr(ray_checkpoint_engine.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray_checkpoint_engine.ray, "get_actor", lambda name, namespace: registry)
    monkeypatch.setattr(ray_checkpoint_engine.ray, "ObjectRef", FakeRef)
    monkeypatch.setattr(ray_checkpoint_engine.ray, "get", lambda x: payload if x is ref else entries[x])
    assert ray_checkpoint_engine.fetch_published_weights(3) is payload
    assert ray_checkpoint_engine.fetch_published_weights(4) is None


@pytest.fixture
def worker_extensions(monkeypatch):
    """Imports ``hetero.worker_extensions`` against a stubbed upstream vLLM worker extension."""
    utils = ModuleType("verl.workers.rollout.vllm.utils.vllm_utils")
    utils.vLLMColocateWorkerExtension = type("vLLMColocateWorkerExtension", (), {})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "verl.workers.rollout.vllm.utils.vllm_utils", utils)
    name = "verl_hardware_plugin.accelerators.tpu.hetero.worker_extensions"
    sys.modules.pop(name, None)
    import importlib

    module = importlib.import_module(name)
    yield module
    sys.modules.pop(name, None)


def test_gpu_sampler_loads_published_weights_with_vllm_load_weights(worker_extensions, monkeypatch):
    weights = {"model.norm.weight": torch.ones(3), "lm_head.weight": torch.zeros(2, 3)}
    packed = ray_checkpoint_engine.RayPlasmaCheckpointEngine.pack_weights_to_grouped_dict(iter(weights.items()))
    monkeypatch.setattr(worker_extensions, "fetch_published_weights", lambda step: packed if step == 5 else None)
    loaded = {}

    class FakeModel:
        def load_weights(self, weights):
            loaded.update({k: v.clone() for k, v in weights})

    ext = worker_extensions.GPUSamplerWorkerExtension()
    ext.model_runner = SimpleNamespace(model=FakeModel())
    assert ext.load_weights_from_ray_registry(5) == 2
    assert set(loaded) == set(weights) and all(torch.equal(loaded[k], v) for k, v in weights.items())
    assert ext.load_weights_from_ray_registry(6) == 0


def test_sampler_specs_and_rollout_config():
    server_manager = pytest.importorskip("verl_hardware_plugin.accelerators.tpu.hetero.server_manager")

    samplers = server_manager.hetero_sampler_config(
        OmegaConf.create(
            {"hetero": {"tpu": {"num_replicas": 1, "tensor_parallel_size": 4}, "gpu": {"num_replicas": 2}}}
        )
    )
    assert (samplers.tpu.num_replicas, samplers.tpu.tensor_parallel_size) == (1, 4)
    assert (samplers.gpu.num_replicas, samplers.gpu.tensor_parallel_size, samplers.gpu.gpu_memory_utilization) == (
        2,
        1,
        0.85,
    )
    empty = server_manager.hetero_sampler_config(OmegaConf.create({}))
    assert (empty.tpu.num_replicas, empty.gpu.num_replicas) == (0, 0)

    rollout = OmegaConf.create({"tensor_model_parallel_size": 8, "n_gpus_per_node": 8, "nnodes": 2, "name": "vllm"})
    spec = server_manager.SamplerSpec(num_replicas=1, tensor_parallel_size=2, gpu_memory_utilization=0.7)
    cfg = server_manager.sampler_rollout_config(rollout, spec)
    assert (cfg.tensor_model_parallel_size, cfg.n_gpus_per_node, cfg.nnodes, cfg.gpu_memory_utilization) == (
        2,
        2,
        1,
        0.7,
    )
    assert rollout.tensor_model_parallel_size == 8  # the shared rollout config is not modified


def _manager_config():
    return OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "name": "vllm",
                    "nnodes": 0,
                    "n_gpus_per_node": 1,
                    "tensor_model_parallel_size": 1,
                    "trace": {"enable_otel": False},
                },
                "model": {"path": "/models/qwen"},
            }
        }
    )


def test_hetero_server_manager_starts_every_sampler_kind_together(monkeypatch):
    import asyncio

    server_manager = pytest.importorskip("verl_hardware_plugin.accelerators.tpu.hetero.server_manager")
    events: list[str] = []

    def replica_cls(kind):
        class FakeReplica:
            def __init__(self, replica_rank, config, model_config, gpus_per_node):
                self.replica_rank, self.config, self.gpus_per_node = replica_rank, config, gpus_per_node

            async def init_standalone(self):
                events.append(f"start {kind}{self.replica_rank}")
                await asyncio.sleep(0)
                events.append(f"ready {kind}{self.replica_rank}")

            def get_request_server_endpoints(self):
                return [(f"{kind}:{self.replica_rank}", f"handle-{kind}{self.replica_rank}")]

        return FakeReplica

    samplers = server_manager.HeteroSamplerConfig(
        tpu=server_manager.SamplerSpec(num_replicas=1, tensor_parallel_size=4, gpu_memory_utilization=0.6),
        gpu=server_manager.SamplerSpec(num_replicas=2, tensor_parallel_size=1, gpu_memory_utilization=0.7),
    )
    manager = server_manager.HeteroLLMServerManager(config=_manager_config(), samplers=samplers)
    monkeypatch.setattr(
        manager,
        "_sampler_kinds",
        lambda: [("tpu", replica_cls("tpu"), samplers.tpu), ("gpu", replica_cls("gpu"), samplers.gpu)],
    )
    asyncio.run(manager._initialize_llm_servers())

    # Every replica starts before any is ready: TPU and GPU engines start in parallel.
    assert [e for e in events[:3]] == ["start tpu0", "start gpu1", "start gpu2"]
    assert manager.server_addresses == ["tpu:0", "gpu:1", "gpu:2"]
    assert manager.server_handles == ["handle-tpu0", "handle-gpu1", "handle-gpu2"]
    assert [r.replica_rank for r in manager.replicas_of("tpu")] == [0]
    assert [r.replica_rank for r in manager.replicas_of("gpu")] == [1, 2]
    tpu, gpu = manager.replicas_of("tpu")[0], manager.replicas_of("gpu")[0]
    assert (tpu.config.tensor_model_parallel_size, tpu.config.gpu_memory_utilization, tpu.gpus_per_node) == (4, 0.6, 4)
    assert (gpu.config.tensor_model_parallel_size, gpu.config.gpu_memory_utilization, gpu.gpus_per_node) == (1, 0.7, 1)


def test_hetero_server_manager_needs_a_sampler():
    server_manager = pytest.importorskip("verl_hardware_plugin.accelerators.tpu.hetero.server_manager")
    with pytest.raises(ValueError, match="at least one sampler"):
        server_manager.HeteroLLMServerManager(config=_manager_config(), samplers=server_manager.HeteroSamplerConfig())


@pytest.mark.parametrize(("backend", "ok"), [("ray-plasma-store", True), ("tpu", True), ("tpu-sync", False)])
def test_gpu_samplers_need_the_ray_plasma_store_backend(monkeypatch, backend, ok):
    trainer = pytest.importorskip("verl_hardware_plugin.accelerators.tpu.hetero.trainer")

    seen = {}

    def base_init(self, config):
        seen["nnodes"] = config.actor_rollout_ref.rollout.nnodes

    monkeypatch.setattr(trainer.PPOTrainerSync, "__init__", base_init)
    config = OmegaConf.create(
        {
            "hetero": {"gpu": {"num_replicas": 1}},
            "trainer": {"v1": {"trainer_mode": "hetero_sync"}},
            "actor_rollout_ref": {"rollout": {"checkpoint_engine": {"backend": backend}}},
        }
    )
    if ok:
        trainer.PPOTrainerHeteroSync(config)
        assert config.trainer.v1.trainer_mode == "sync"
        # Set before the base class builds its empty standalone server manager, which asserts nnodes > 0.
        assert seen == {"nnodes": 1}
    else:
        with pytest.raises(ValueError, match="ray-plasma-store"):
            trainer.PPOTrainerHeteroSync(config)


def test_plugin_registration_registers_the_hetero_sync_trainer(monkeypatch):
    pytest.importorskip("verl_hardware_plugin.accelerators.tpu.hetero.trainer")
    import importlib
    import sys

    from verl.trainer.ppo.v1 import trainer_base
    from verl_hardware_plugin.accelerators.tpu import registration

    # Forget the trainer so that only the plugin's registration module can bring it back.
    monkeypatch.setattr(trainer_base, "TRAINER_REGISTRY", {})
    monkeypatch.delitem(sys.modules, "verl_hardware_plugin.accelerators.tpu.hetero.trainer")
    monkeypatch.delattr(sys.modules["verl_hardware_plugin.accelerators.tpu.hetero"], "trainer")
    importlib.reload(registration)

    assert trainer_base.TRAINER_REGISTRY["hetero_sync"].__name__ == "PPOTrainerHeteroSync"


# ---------------------------------------------------------------------------
# HeteroTPUvLLMReplica: TPUvLLMReplica built by a CUDA driver
# ---------------------------------------------------------------------------


@pytest.fixture
def hetero_rollout(tpu_vllm, worker_extensions):  # noqa: F811
    """Imports ``hetero.rollout`` against the stubbed upstream vLLM replica of ``test_tpu_vllm_rollout``."""
    import importlib

    name = "verl_hardware_plugin.accelerators.tpu.hetero.rollout"
    sys.modules.pop(name, None)
    module = importlib.import_module(name)
    yield module
    sys.modules.pop(name, None)


def _hetero_tpu_replica(hetero_rollout, *, nnodes=1, world_size=2, **attrs):
    replica = hetero_rollout.HeteroTPUvLLMReplica(3, "config", "model_config")
    replica.__dict__.update(replica_rank=3, nnodes=nnodes, world_size=world_size, gpus_per_replica_node=world_size)
    replica.__dict__.update({"name_suffix": "", "is_reward_model": False, "is_teacher_model": False, **attrs})
    return replica


class _FakeWorkerCls:
    """Stands in for ``ray.remote(CheckpointEngineWorker)``: records each actor's options and init arguments."""

    def __init__(self):
        self.actors = []

    def options(self, **options):
        return SimpleNamespace(remote=lambda *args, **kwargs: self.actors.append((options, args, kwargs)))


def test_tpu_actor_env_runs_the_tpu_platform(hetero_rollout, monkeypatch):
    monkeypatch.setenv("VERL_USE_EXTERNAL_MODULES", "my_ext")
    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)
    env = hetero_rollout.tpu_actor_env()
    assert env["VERL_PLATFORM"] == "tpu" and env["PJRT_DEVICE"] == "TPU" and env["VLLM_TARGET_DEVICE"] == "tpu"
    assert env["VERL_USE_EXTERNAL_MODULES"] == "my_ext,verl_hardware_plugin"
    assert env["CUDA_VISIBLE_DEVICES"] == "" and env["LIBTPU_INIT_ARGS"] == hetero_rollout.DEFAULT_LIBTPU_INIT_ARGS


@pytest.mark.parametrize("kind, suffix", [({}, ""), ({"is_reward_model": True}, "_reward")])
def test_hetero_tpu_replica_asks_for_the_bundles_a_tpu_driver_would(hetero_rollout, monkeypatch, kind, suffix):
    from unittest import mock

    monkeypatch.setenv("VERL_USE_EXTERNAL_MODULES", "my_ext")
    worker_cls = _FakeWorkerCls()
    replica = _hetero_tpu_replica(hetero_rollout, **kind)
    replica.get_ray_class_with_init_args = lambda: SimpleNamespace(cls=worker_cls, args=(), kwargs={"replica_rank": 3})
    groups = []

    def placement_group(bundles, strategy, name):
        groups.append((bundles, strategy, name))
        return SimpleNamespace(ready=lambda: asyncio.sleep(0))

    import asyncio

    with (
        mock.patch.object(hetero_rollout.ray.util, "placement_group", placement_group),
        mock.patch.object(hetero_rollout.HeteroTPUvLLMReplica, "launch_servers", mock.AsyncMock()) as launch,
    ):
        asyncio.run(replica.init_standalone())

    assert groups == [([{"TPU": 1}, {"TPU": 1}], "STRICT_PACK", f"hetero_tpu_pg{suffix}_3")]
    assert [kwargs for _, _, kwargs in worker_cls.actors] == [{"replica_rank": 3}, {"replica_rank": 3}]
    for rank, (options, _, _) in enumerate(worker_cls.actors):
        env = options["runtime_env"]["env_vars"]
        assert options["num_cpus"] == 0
        assert options["scheduling_strategy"].placement_group_bundle_index == rank
        assert (env["RANK"], env["WORLD_SIZE"], env["MASTER_PORT"]) == (str(rank), "2", "29603")
        assert (env["VERL_PLATFORM"], env["PJRT_DEVICE"], env["CUDA_VISIBLE_DEVICES"]) == ("tpu", "TPU", "")
    launch.assert_awaited_once()


def test_hetero_tpu_replica_spans_one_host(hetero_rollout):
    import asyncio

    with pytest.raises(NotImplementedError, match="one TPU host"):
        asyncio.run(_hetero_tpu_replica(hetero_rollout, nnodes=2, world_size=8).init_standalone())
    with pytest.raises(NotImplementedError, match="its own placement group"):
        asyncio.run(_hetero_tpu_replica(hetero_rollout).init_standalone(resource_pool="pool"))


def test_hetero_tpu_server_env_is_the_tpu_platforms(hetero_rollout):
    from unittest import mock

    # Two hosts so that TPUvLLMReplica adds only TPU_MULTIHOST_BACKEND (no single-host topology lookup).
    replica = _hetero_tpu_replica(hetero_rollout, nnodes=2, world_size=8)
    cuda_driver_env = {
        "FROM_UPSTREAM": "1",
        "VERL_PLATFORM": "nvidia",
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
        "NCCL_CUMEM_ENABLE": "0",
    }
    with mock.patch.object(_FakeReplica, "_get_server_env_vars", lambda self, node_ids: dict(cuda_driver_env)):
        env = replica._get_server_env_vars(["a", "b"])
    assert "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES" not in env and "NCCL_CUMEM_ENABLE" not in env
    assert env["FROM_UPSTREAM"] == "1" and env["TPU_MULTIHOST_BACKEND"] == "mp"
    assert env == {**env, **hetero_rollout.tpu_actor_env()}
