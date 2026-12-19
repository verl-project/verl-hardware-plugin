# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

from __future__ import annotations

import asyncio
import base64
import contextlib
import sys
import time
import types
from dataclasses import dataclass, field
from typing import Any

import pytest

from verl_hardware_plugin.accelerators.tpu.patches import sandbox_turn1_overlap_patch as patch


@dataclass
class _FakeExecResult:
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""


@dataclass
class _FakeTaskResult:
    reward: float = 0.0
    accuracy: float | None = None
    finished: bool = False
    extra_info: dict[str, Any] = field(default_factory=dict)


def test_extract_eval_assets() -> None:
    payload = b"hello-eval-tar-gz"
    b64 = base64.b64encode(payload).decode("ascii")
    out = f"noise\n__R2E_EVAL_B64_START__\n{b64}\n__R2E_EVAL_B64_END__\ntrail"
    assert patch._extract_eval_assets(out) == payload
    assert patch._extract_eval_assets("no markers here") is None


def test_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    patch._reset_for_tests()
    monkeypatch.delenv("VERL_TPU_OVERLAP_SANDBOX_TURN1", raising=False)
    assert patch.apply() is False


def test_overlap_hides_sandbox_and_setup_behind_turn1(monkeypatch: pytest.MonkeyPatch) -> None:
    patch._reset_for_tests()
    events: list[str] = []
    expected_assets = b"fake-tar-gz-bytes"
    encoded_assets = base64.b64encode(expected_assets).decode("ascii")

    class _FakeSandbox:
        def __init__(self) -> None:
            self.exited = False
            self.read_file_calls = 0

        async def __aenter__(self) -> _FakeSandbox:
            events.append("sb_enter_start")
            await asyncio.sleep(0.15)
            events.append("sb_enter_done")
            return self

        async def __aexit__(self, *args: Any) -> None:
            self.exited = True
            events.append("sb_exit")

        async def exec_shell(self, script: str, workdir: str = "", timeout: float = 60.0) -> _FakeExecResult:
            assert "__R2E_EVAL_B64_START__" in script
            await asyncio.sleep(0.10)
            events.append("setup_done")
            return _FakeExecResult(
                exit_code=0,
                stdout=f"__R2E_EVAL_B64_START__\n{encoded_assets}\n__R2E_EVAL_B64_END__\n",
            )

        async def read_file(self, path: str) -> bytes:
            self.read_file_calls += 1
            return expected_assets

    class _FakeToolbox:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []
            self.entered_count = 0
            self.exited_count = 0

        @classmethod
        def from_specs(cls, specs: Any, sandbox: Any) -> _FakeToolbox:
            return cls()

        @contextlib.asynccontextmanager
        async def entered(self, *, retry: int = 3, timeout: float = 60):
            self.entered_count += 1
            events.append("tb_enter")
            try:
                yield self
            finally:
                self.exited_count += 1
                events.append("tb_exit")

        async def call(self, name: str, arguments: dict[str, Any]) -> str:
            self.calls.append((name, arguments))
            events.append(f"call:{name}:{arguments.get('command', '')}")
            return "ok"

    class _FakeAgent:
        async def run(self, *, sandbox: Any, messages: Any, workdir: str | None = None) -> Any:
            tb = _FakeToolbox.from_specs([], sandbox=sandbox)
            async with tb.entered(retry=3, timeout=60):
                await tb.call("shell", {"command": f"cd -- {workdir}"})
                # Turn 1 model inference runs concurrently with sandbox claim + setup!
                events.append("turn1_model_start")
                await asyncio.sleep(0.25)
                events.append("turn1_model_done")
                await tb.call("shell", {"command": "pytest"})
            return types.SimpleNamespace(finished=True, info={"steps": 1, "num_tool_calls": 1})

    async def _fake_compute_reward(
        sample: Any, sandbox: Any, eval_timeout: float = 60.0, eval_assets: bytes | None = None
    ) -> dict[str, Any]:
        assert eval_assets == expected_assets
        return {"resolved": 1.0}

    # Install stub uni_agent modules.
    dbg_mod = types.ModuleType("uni_agent.logging.debug_inference")
    dbg_mod.emit = lambda *a, **k: None  # type: ignore[attr-defined]
    dbg_mod.span = lambda *a, **k: contextlib.nullcontext({})  # type: ignore[attr-defined]
    log_pkg = types.ModuleType("uni_agent.logging")
    log_pkg.debug_inference = dbg_mod  # type: ignore[attr-defined]

    tb_mod = types.ModuleType("uni_agent.tools.toolbox")
    tb_mod.Toolbox = _FakeToolbox  # type: ignore[attr-defined]
    tools_pkg = types.ModuleType("uni_agent.tools")
    tools_pkg.toolbox = tb_mod  # type: ignore[attr-defined]

    reward_mod = types.ModuleType("uni_agent.tasks.r2e_gym.reward")
    reward_mod.EVAL_ASSETS_PATH = "/tmp/r2e_eval_assets.tar.gz"  # type: ignore[attr-defined]
    reward_mod.compute_reward = _fake_compute_reward  # type: ignore[attr-defined]

    task_mod = types.ModuleType("uni_agent.tasks.r2e_gym.task")
    task_mod._SETUP_SCRIPT = "git -C /testbed reset --hard || true"  # type: ignore[attr-defined]

    sb_inst = _FakeSandbox()

    class _FakeR2EGymTask:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(
                run_oracle_solution=False,
                metadata={"instance_id": "demo__1"},
                sandbox=types.SimpleNamespace(image="demo:latest"),
                setup_timeout=60.0,
                eval_timeout=60.0,
                prompt=[{"role": "user", "content": "fix bug"}],
            )

        def build_sandbox(self) -> _FakeSandbox:
            return sb_inst

        def build_agent(self) -> _FakeAgent:
            return _FakeAgent()

        async def run(self) -> _FakeTaskResult:
            raise AssertionError("should be replaced by patch")

    task_mod.R2EGymTask = _FakeR2EGymTask  # type: ignore[attr-defined]
    r2e_pkg = types.ModuleType("uni_agent.tasks.r2e_gym")
    r2e_pkg.task = task_mod  # type: ignore[attr-defined]
    r2e_pkg.reward = reward_mod  # type: ignore[attr-defined]

    tasks_pkg = types.ModuleType("uni_agent.tasks")
    tasks_pkg.TaskResult = _FakeTaskResult  # type: ignore[attr-defined]
    tasks_pkg.r2e_gym = r2e_pkg  # type: ignore[attr-defined]

    ua_pkg = types.ModuleType("uni_agent")
    for mod_name, mod_obj in [
        ("uni_agent", ua_pkg),
        ("uni_agent.logging", log_pkg),
        ("uni_agent.logging.debug_inference", dbg_mod),
        ("uni_agent.tools", tools_pkg),
        ("uni_agent.tools.toolbox", tb_mod),
        ("uni_agent.tasks", tasks_pkg),
        ("uni_agent.tasks.r2e_gym", r2e_pkg),
        ("uni_agent.tasks.r2e_gym.task", task_mod),
        ("uni_agent.tasks.r2e_gym.reward", reward_mod),
    ]:
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    monkeypatch.setenv("VERL_TPU_OVERLAP_SANDBOX_TURN1", "1")
    assert patch.apply() is True

    t0 = time.monotonic()
    res = asyncio.run(_FakeR2EGymTask().run())
    wall = time.monotonic() - t0

    assert res.reward == 1.0
    assert res.finished is True
    assert sb_inst.exited is True
    assert sb_inst.read_file_calls == 0  # single-exec base64 path used!
    # Turn 1 started BEFORE sandbox finished, and total wall ~0.25s (not 0.15 + 0.10 + 0.25 = 0.50s)!
    assert events.index("turn1_model_start") < events.index("sb_enter_done")
    assert events.index("tb_enter") < events.index("call:shell:cd -- /testbed")
    assert events.index("call:shell:cd -- /testbed") < events.index("call:shell:pytest")
    assert wall < 0.40, f"expected overlap (~0.25s), got {wall:.3f}s"
    patch._reset_for_tests()
