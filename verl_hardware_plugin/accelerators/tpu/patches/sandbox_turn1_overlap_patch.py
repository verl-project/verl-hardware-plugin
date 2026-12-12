# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Runtime patch overlapping R2E-Gym sandbox claim + single-exec setup behind Turn 1 inference.

Why this is needed:
* By default ``R2EGymTask.run`` awaits ``sandbox.__aenter__()`` and 3 sequential setup execs
  (``_SETUP_SCRIPT``, ``read_file(eval_assets)``, ``rm -f eval_assets``) before Turn 1
  ``model.query(prompt)`` is sent, exposing 2.5-15 s of idle gap before the first rollout token.
* Turn 1 only needs the prompt text, not the sandbox. This patch:
  1. Appends inline base64 streaming + ``rm -f`` of ``/tmp/r2e_eval_assets.tar.gz`` to
     ``_SETUP_SCRIPT`` (collapsing 3 setup execs -> 1, with automatic fallback if markers are absent).
  2. Starts ``sandbox.__aenter__()`` + setup as a background ``asyncio.Task`` and enters
     ``agent.run(...)`` immediately so Turn 1 inference starts in ~50 ms.
  3. Defers ``Toolbox.entered()`` and the initial ``cd -- <workdir>`` until the first real tool
     call, awaiting the background env task right before executing that tool.

Opt-in via ``VERL_TPU_OVERLAP_SANDBOX_TURN1=1``. No-op when unset or when ``uni_agent`` is absent.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import logging
import os
import time
from typing import Any

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_EVAL_B64_START = "__R2E_EVAL_B64_START__\n"
_EVAL_B64_END = "__R2E_EVAL_B64_END__"
_INLINE_B64_SNIPPET = (
    "\nprintf '__R2E_EVAL_B64_START__\\n'\n"
    "base64 /tmp/r2e_eval_assets.tar.gz\n"
    "printf '__R2E_EVAL_B64_END__\\n'\n"
    "rm -f /tmp/r2e_eval_assets.tar.gz"
)

_PENDING_ENV_TASK: contextvars.ContextVar[asyncio.Task[bytes] | None] = contextvars.ContextVar(
    "_vhp_pending_env_task", default=None
)

_applied = False


def _enabled_from_env() -> bool:
    return os.environ.get("VERL_TPU_OVERLAP_SANDBOX_TURN1", "0").strip() == "1"


def _extract_eval_assets(stdout: str) -> bytes | None:
    i = stdout.find(_EVAL_B64_START)
    if i < 0:
        return None
    j = stdout.find(_EVAL_B64_END, i + len(_EVAL_B64_START))
    if j < 0:
        return None
    return base64.b64decode(stdout[i + len(_EVAL_B64_START) : j])


def _wrap_toolbox_lazy(toolbox: Any, env_task: asyncio.Task[bytes]) -> Any:
    """Defer ``toolbox.entered()`` + initial ``cd`` until the first real tool call."""
    orig_entered = toolbox.entered
    orig_call = toolbox.call
    state: dict[str, Any] = {
        "entered": False,
        "retry": 3,
        "timeout": 60,
        "deferred_cd": None,
        "cm": None,
    }

    async def _ensure_entered() -> None:
        if state["entered"]:
            return
        await env_task
        cm = orig_entered(retry=state["retry"], timeout=state["timeout"])
        await cm.__aenter__()
        state["cm"] = cm
        state["entered"] = True
        deferred_cd = state["deferred_cd"]
        state["deferred_cd"] = None
        if deferred_cd is not None:
            await orig_call(*deferred_cd)

    @contextlib.asynccontextmanager
    async def _lazy_entered(*, retry: int = 3, timeout: float = 60):
        state["retry"] = retry
        state["timeout"] = timeout
        try:
            yield toolbox
        finally:
            cm = state["cm"]
            state["cm"] = None
            state["entered"] = False
            if cm is not None:
                await cm.__aexit__(None, None, None)

    async def _lazy_call(name: str, arguments: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        # ReActAgent.run() runs `cd -- <workdir>` before Turn 1; queue it until the first real tool call.
        if (
            not state["entered"]
            and state["deferred_cd"] is None
            and name == "shell"
            and isinstance(arguments, dict)
            and str(arguments.get("command", "")).startswith("cd -- ")
        ):
            state["deferred_cd"] = (name, arguments, *args)
            return ""
        await _ensure_entered()
        return await orig_call(name, arguments, *args, **kwargs)

    toolbox.entered = _lazy_entered
    toolbox.call = _lazy_call
    return toolbox


def apply(*, force: bool = False) -> bool:
    """Patch ``uni_agent`` R2E-Gym task & ``Toolbox`` for single-exec setup + Turn-1 overlap.

    Returns ``True`` if applied, ``False`` if disabled, already applied, or ``uni_agent`` is absent.
    """
    global _applied
    if _applied:
        return False
    if not force and not _enabled_from_env():
        return False

    try:
        from uni_agent.tasks.r2e_gym import task as r2e_task_mod
        from uni_agent.tools import toolbox as toolbox_mod
    except Exception as exc:
        logger.debug("Skipping sandbox_turn1_overlap_patch (dependency unavailable): %s", exc)
        return False

    # 1. Collapse setup from 3 execs -> 1 exec by inlining base64 eval assets.
    setup_script = getattr(r2e_task_mod, "_SETUP_SCRIPT", "")
    if _EVAL_B64_START.strip() not in setup_script:
        r2e_task_mod._SETUP_SCRIPT = setup_script.rstrip() + _INLINE_B64_SNIPPET

    # 2. Wrap Toolbox.from_specs so toolboxes created under an overlapped task defer entry until Turn 1's tool call.
    toolbox_cls = toolbox_mod.Toolbox
    orig_from_specs = toolbox_cls.from_specs

    @classmethod  # type: ignore[misc]
    def _patched_from_specs(cls: Any, *args: Any, **kwargs: Any) -> Any:
        tb = orig_from_specs.__func__(cls, *args, **kwargs)
        env_task = _PENDING_ENV_TASK.get()
        if env_task is not None:
            return _wrap_toolbox_lazy(tb, env_task)
        return tb

    toolbox_cls.from_specs = _patched_from_specs

    # 3. Wrap R2EGymTask.run to launch sandbox.__aenter__() + setup concurrently with Turn 1 inference.
    task_cls = r2e_task_mod.R2EGymTask
    orig_run = task_cls.run

    async def _overlapped_run(self: Any) -> Any:
        cfg = self.config
        if cfg.run_oracle_solution:
            return await orig_run(self)

        from uni_agent.logging import debug_inference
        from uni_agent.tasks import TaskResult
        from uni_agent.tasks.r2e_gym.reward import EVAL_ASSETS_PATH, compute_reward

        sample = cfg.metadata
        instance_id = sample.get("instance_id") or sample.get("docker_image", "unknown")
        sandbox = self.build_sandbox()
        sandbox_entered = False

        async def _prepare_env() -> bytes:
            nonlocal sandbox_entered
            sandbox_start = time.time()
            await sandbox.__aenter__()
            sandbox_entered = True
            debug_inference.emit("sandbox", sandbox_start, time.time() - sandbox_start, image=cfg.sandbox.image)
            with debug_inference.span("setup"):
                setup = await sandbox.exec_shell(
                    r2e_task_mod._SETUP_SCRIPT, workdir="/testbed", timeout=cfg.setup_timeout
                )
                if setup.exit_code != 0:
                    detail = setup.stderr.strip() or setup.stdout.strip() or f"exit code {setup.exit_code}"
                    raise RuntimeError(f"failed to prepare R2E-Gym sandbox for {instance_id}: {detail}")
                assets = _extract_eval_assets(setup.stdout or "")
                if assets is None:
                    assets = await sandbox.read_file(EVAL_ASSETS_PATH)
                    removed = await sandbox.exec(["rm", "-f", EVAL_ASSETS_PATH])
                    if removed.exit_code != 0:
                        detail = removed.stderr.strip() or removed.stdout.strip() or f"exit code {removed.exit_code}"
                        raise RuntimeError(f"failed to remove staged R2E-Gym tests for {instance_id}: {detail}")
                return assets

        env_task: asyncio.Task[bytes] = asyncio.create_task(_prepare_env())
        token = _PENDING_ENV_TASK.set(env_task)
        try:
            agent = self.build_agent()
            with debug_inference.span("agent") as agent_span:
                agent_result = await agent.run(sandbox=sandbox, messages=cfg.prompt, workdir="/testbed")
                agent_span.update(
                    steps=agent_result.info.get("steps"),
                    num_tool_calls=agent_result.info.get("num_tool_calls"),
                    finished=agent_result.finished,
                )
            eval_assets = await env_task
            finished = agent_result.finished
            agent_error = agent_result.info.get("error")
            with debug_inference.span("reward") as reward_span:
                result = await compute_reward(sample, sandbox, eval_timeout=cfg.eval_timeout, eval_assets=eval_assets)
                reward_span["resolved"] = result.get("resolved")
            if isinstance(agent_error, str) and agent_error.strip():
                result = {**result, "agent_error": agent_error}
            return TaskResult(
                reward=float(result["resolved"]),
                accuracy=float(result["resolved"]),
                finished=finished,
                extra_info=result,
            )
        finally:
            _PENDING_ENV_TASK.reset(token)
            if not env_task.done():
                env_task.cancel()
            with contextlib.suppress(BaseException):
                await env_task
            if sandbox_entered:
                await sandbox.__aexit__(None, None, None)

    task_cls.run = _overlapped_run
    _applied = True
    logger.info("[verl_hardware_plugin] Patched R2E-Gym task for single-exec setup + Turn-1 sandbox overlap")
    return True


def _reset_for_tests() -> None:
    global _applied
    _applied = False
