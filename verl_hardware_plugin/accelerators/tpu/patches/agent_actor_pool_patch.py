# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Runtime patch replacing one-shot ``uni-agent`` Ray tasks with a pre-warmed async Ray actor pool.

Why this is needed:
* ``dispatch_mode="ray_task"`` spawns one cold Python worker process per session, causing a
  90-260 s staggered warmup start when 1,024 trajectories launch simultaneously.
* ``dispatch_mode="inline_async"`` eliminates the stagger by running all sessions in one
  process, but 512+ concurrent TLS/exec threads inside a single Python process trigger severe
  GIL contention.
* A pre-warmed pool of ``N`` async Ray actors (e.g. ``VERL_TPU_AGENT_ACTOR_POOL_SIZE=32``,
  ``scheduling_strategy="SPREAD"``, ``max_concurrency=64``) gives both instant warmup start
  (~1 s) and ~32 sessions/process with zero single-process GIL contention.

Opt-in via ``VERL_TPU_AGENT_ACTOR_POOL_SIZE`` (> 0). Leaves ``uni-agent`` untouched when unset
or when ``uni_agent`` / ``ray`` is not installed.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_applied = False


def _pool_size_from_env() -> int:
    raw = os.environ.get("VERL_TPU_AGENT_ACTOR_POOL_SIZE", "0").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _max_concurrency_from_env() -> int:
    raw = os.environ.get("VERL_TPU_AGENT_ACTOR_MAX_CONCURRENCY", "64").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 64


def _runner_cache_key(runner_fqn: str, runner_kwargs: dict[str, Any]) -> str:
    try:
        encoded = json.dumps(runner_kwargs, sort_keys=True, default=str)
    except Exception:
        encoded = repr(runner_kwargs)
    return f"{runner_fqn}::{encoded}"


def _build_actor_class(ray_mod: Any) -> Any:
    @ray_mod.remote(num_cpus=0)
    class _AgentRunnerPoolActor:
        """Long-lived async Ray actor that runs multiple agent sessions concurrently."""

        def __init__(self) -> None:
            self._runners: dict[str, Any] = {}

        async def ready(self) -> bool:
            return True

        async def run(
            self,
            *,
            runner_fqn: str,
            runner_kwargs: dict[str, Any],
            raw_prompt: Any,
            session: object,
            sample_index: int,
            tools_kwargs: object | None,
            log_context: Any | None,
        ) -> Any:
            from uni_agent.framework import framework as ua_fw

            key = _runner_cache_key(runner_fqn, runner_kwargs)
            runner = self._runners.get(key)
            if runner is None:
                runner = ua_fw._materialize_runner(runner_fqn, runner_kwargs)
                self._runners[key] = runner
            with ua_fw._log_scope(log_context):
                kwargs: dict[str, Any] = {}
                if tools_kwargs is not None:
                    kwargs["tools_kwargs"] = tools_kwargs
                return await runner(
                    raw_prompt=raw_prompt,
                    session=session,
                    sample_index=sample_index,
                    **kwargs,
                )

    return _AgentRunnerPoolActor


class _ActorPoolTaskProxy:
    """Drop-in replacement for ``uni_agent.framework.framework._run_agent_runner_ray_task``."""

    def __init__(
        self,
        ray_mod: Any,
        pool_size: int,
        max_concurrency: int,
        actor_cls: Any | None = None,
    ) -> None:
        self._ray = ray_mod
        self._pool_size = pool_size
        self._max_concurrency = max_concurrency
        self._actor_cls = actor_cls
        self._actors: list[Any] = []
        self._rr = 0
        self._lock = threading.Lock()

    def ensure_warm(self) -> list[Any]:
        with self._lock:
            if self._actors:
                return self._actors
            actor_cls = self._actor_cls or _build_actor_class(self._ray)
            actors = [
                actor_cls.options(
                    max_concurrency=self._max_concurrency,
                    scheduling_strategy="SPREAD",
                ).remote()
                for _ in range(self._pool_size)
            ]
            self._ray.get([a.ready.remote() for a in actors])
            self._actors = actors
            logger.info(
                "[verl_hardware_plugin] Pre-warmed uni-agent actor pool: %d actors (max_concurrency=%d)",
                len(actors),
                self._max_concurrency,
            )
            return self._actors

    def remote(self, **kwargs: Any) -> Any:
        actors = self.ensure_warm()
        with self._lock:
            idx = self._rr
            self._rr = (idx + 1) % len(actors)
        return actors[idx].run.remote(**kwargs)


def apply(*, pool_size: int | None = None, max_concurrency: int | None = None) -> bool:
    """Patch ``uni_agent.framework.framework`` to dispatch ``ray_task`` sessions onto an actor pool.

    Returns ``True`` if the patch was applied, ``False`` if disabled or already applied / unavailable.
    """
    global _applied
    if _applied:
        return False

    size = _pool_size_from_env() if pool_size is None else max(0, int(pool_size))
    if size <= 0:
        return False
    max_conc = _max_concurrency_from_env() if max_concurrency is None else max(1, int(max_concurrency))

    try:
        import ray
        from uni_agent.framework import framework as ua_fw
    except Exception as exc:
        logger.debug("Skipping agent_actor_pool_patch (dependency unavailable): %s", exc)
        return False

    proxy = _ActorPoolTaskProxy(ray, pool_size=size, max_concurrency=max_conc)
    ua_fw._run_agent_runner_ray_task = proxy

    # Pre-warm actors during AgentFrameworkWorker.__init__ so warmup batch starts with 0 cold-start lag.
    worker_cls = getattr(ua_fw, "AgentFrameworkWorker", None)
    if worker_cls is not None and not getattr(worker_cls.__init__, "_vhp_actor_pool_wrapped", False):
        orig_init = worker_cls.__init__

        def _wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            runner_registry = getattr(self, "runner_registry", {}) or {}
            if any(getattr(cfg, "dispatch_mode", None) == "ray_task" for cfg in runner_registry.values()):
                proxy.ensure_warm()

        _wrapped_init._vhp_actor_pool_wrapped = True  # type: ignore[attr-defined]
        worker_cls.__init__ = _wrapped_init

    _applied = True
    logger.info(
        "[verl_hardware_plugin] Patched uni-agent ray_task dispatch -> actor_pool (size=%d, max_concurrency=%d)",
        size,
        max_conc,
    )
    return True


def _reset_for_tests() -> None:
    global _applied
    _applied = False
