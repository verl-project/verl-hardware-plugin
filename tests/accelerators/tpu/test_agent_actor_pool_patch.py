# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from verl_hardware_plugin.accelerators.tpu.patches import agent_actor_pool_patch as patch


class _FakeActorHandle:
    def __init__(self, idx: int) -> None:
        self.idx = idx
        self.ready_called = False
        self.calls: list[dict[str, Any]] = []
        self.ready = types.SimpleNamespace(remote=self._ready_remote)
        self.run = types.SimpleNamespace(remote=self._run_remote)

    def _ready_remote(self) -> tuple[str, int]:
        self.ready_called = True
        return ("ready", self.idx)

    def _run_remote(self, **kwargs: Any) -> tuple[int, dict[str, Any]]:
        self.calls.append(kwargs)
        return (self.idx, kwargs)


class _FakeRay:
    def __init__(self) -> None:
        self.handles: list[_FakeActorHandle] = []
        self.options_seen: list[dict[str, Any]] = []
        self.got_refs: list[Any] = []

    def remote(self, **remote_kwargs: Any):
        def _decorator(cls: Any) -> Any:
            ray_self = self

            class _Wrapped:
                @staticmethod
                def options(**opts: Any) -> Any:
                    ray_self.options_seen.append(opts)

                    def _remote() -> _FakeActorHandle:
                        h = _FakeActorHandle(len(ray_self.handles))
                        ray_self.handles.append(h)
                        return h

                    return types.SimpleNamespace(remote=_remote)

            return _Wrapped

        return _decorator

    def get(self, refs: list[Any]) -> list[Any]:
        self.got_refs.extend(refs)
        return list(refs)


def _install_fake_uni_agent(monkeypatch: pytest.MonkeyPatch, fake_ray: _FakeRay) -> Any:
    fw_mod = types.ModuleType("uni_agent.framework.framework")
    fw_mod._run_agent_runner_ray_task = object()  # type: ignore[attr-defined]

    class _FakeWorker:
        def __init__(self, runner_registry: dict[str, Any]) -> None:
            self.runner_registry = runner_registry

    fw_mod.AgentFrameworkWorker = _FakeWorker  # type: ignore[attr-defined]

    ua_pkg = types.ModuleType("uni_agent")
    ua_fw_pkg = types.ModuleType("uni_agent.framework")
    ua_fw_pkg.framework = fw_mod  # type: ignore[attr-defined]
    ua_pkg.framework = ua_fw_pkg  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.setitem(sys.modules, "uni_agent", ua_pkg)
    monkeypatch.setitem(sys.modules, "uni_agent.framework", ua_fw_pkg)
    monkeypatch.setitem(sys.modules, "uni_agent.framework.framework", fw_mod)
    return fw_mod


def test_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    patch._reset_for_tests()
    monkeypatch.delenv("VERL_TPU_AGENT_ACTOR_POOL_SIZE", raising=False)
    assert patch.apply() is False


def test_actor_pool_prewarms_and_round_robins(monkeypatch: pytest.MonkeyPatch) -> None:
    patch._reset_for_tests()
    fake_ray = _FakeRay()
    fw_mod = _install_fake_uni_agent(monkeypatch, fake_ray)
    monkeypatch.setenv("VERL_TPU_AGENT_ACTOR_POOL_SIZE", "4")
    monkeypatch.setenv("VERL_TPU_AGENT_ACTOR_MAX_CONCURRENCY", "16")

    assert patch.apply() is True
    # Idempotent second call.
    assert patch.apply() is False

    # Constructing AgentFrameworkWorker with a ray_task runner pre-warms all 4 actors eagerly.
    fw_mod.AgentFrameworkWorker({"task": types.SimpleNamespace(dispatch_mode="ray_task")})
    assert len(fake_ray.handles) == 4
    assert all(h.ready_called for h in fake_ray.handles)
    assert all(o == {"max_concurrency": 16, "scheduling_strategy": "SPREAD"} for o in fake_ray.options_seen)

    # Dispatching 10 tasks round-robins across the 4 actors.
    results = [fw_mod._run_agent_runner_ray_task.remote(sample_index=i) for i in range(10)]
    actor_ids = [r[0] for r in results]
    assert actor_ids == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]
    assert [len(h.calls) for h in fake_ray.handles] == [3, 3, 2, 2]
    patch._reset_for_tests()
