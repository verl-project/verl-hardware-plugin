# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""``PlatformTPU.get_worker_env_vars`` computes the pool-wide TPU env once per resource pool."""

from types import SimpleNamespace

from verl_hardware_plugin.accelerators.tpu.platform_tpu import PlatformTPU


class _Pool:
    def __init__(self):
        self.pg_calls = 0

    def get_placement_groups(self, device_name=None):
        self.pg_calls += 1
        return [SimpleNamespace(id="pg-0"), SimpleNamespace(id="pg-1")]


def _fake_env(num_addresses):
    def get_tpu_env_vars(self, rank, world_size, local_rank, local_world_size, name_prefix, pgs):
        get_tpu_env_vars.calls += 1
        return {
            "TORCH_TPU_SLICEBUILDER_ADDRESSES": ",".join(
                f"10.0.0.{i // 8}:{8471 + i % 8}" for i in range(num_addresses)
            ),
            "TORCH_TPU_TOPOLOGY": "2,2,1,2",
            "TPU_WORKER_HOSTNAMES": "10.0.0.0,10.0.0.1",
            "LOCAL_RANK": str(local_rank),
            "LOCAL_WORLD_SIZE": str(local_world_size),
            "CHIPS_PER_HOST": "4",
        }

    get_tpu_env_vars.calls = 0
    return get_tpu_env_vars


def _call(platform, pool, rank, world_size=16, local_world_size=8, name_prefix="actor_rollout"):
    return platform.get_worker_env_vars(
        resource_pool=pool,
        rank=rank,
        world_size=world_size,
        local_rank=rank % local_world_size,
        local_world_size=local_world_size,
        name_prefix=name_prefix,
        device_name="tpu",
    )


def test_pool_env_is_computed_once_per_pool_and_local_rank_varies(monkeypatch):
    fake = _fake_env(16)
    monkeypatch.setattr(PlatformTPU, "get_tpu_env_vars", fake)
    platform, pool = PlatformTPU(), _Pool()
    envs = [_call(platform, pool, rank) for rank in range(16)]
    assert fake.calls == 1 and pool.pg_calls == 1
    assert [e["LOCAL_RANK"] for e in envs] == [str(r % 8) for r in range(16)]
    assert all(e["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == envs[0]["TORCH_TPU_SLICEBUILDER_ADDRESSES"] for e in envs)


def test_pool_env_cache_does_not_leak_across_pools_or_prefixes(monkeypatch):
    fake = _fake_env(16)
    monkeypatch.setattr(PlatformTPU, "get_tpu_env_vars", fake)
    platform = PlatformTPU()
    pool_a, pool_b = _Pool(), _Pool()
    _call(platform, pool_a, 0)
    _call(platform, pool_b, 0)
    _call(platform, pool_a, 1, name_prefix="other")
    assert fake.calls == 3


def test_incomplete_pool_env_is_not_cached(monkeypatch):
    fake = _fake_env(8)  # only 8 of the 16 bundles resolved to a host
    monkeypatch.setattr(PlatformTPU, "get_tpu_env_vars", fake)
    platform, pool = PlatformTPU(), _Pool()
    _call(platform, pool, 0)
    _call(platform, pool, 1)
    assert fake.calls == 2
