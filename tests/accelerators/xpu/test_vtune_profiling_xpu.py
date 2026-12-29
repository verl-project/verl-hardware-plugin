# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Tests for VTune collection control and the per-worker VTune launch patch.

Mock only -- no accelerator, no VTune, no Ray cluster. What is checked is the
wiring that a hardware run cannot easily prove is not silently no-oping:

- ``PlatformXPU.profiler_start``/``profiler_stop`` reach ``ittapi.resume``/``pause``,
  and degrade to a single warning when ``ittapi`` is missing.
- ``RayWorkerGroup._create_worker`` hands Ray a ``py_executable`` that runs the
  worker under a paused VTune collector only when the opt-in conditions hold,
  and leaves the shared ``RayClassWithInitArgs`` as it found it.
- ``PlatformXPU.get_ray_init_kwargs`` forwards the ``VERL_VTUNE_*`` variables that
  are set, so they reach the worker-group creator on an existing Ray cluster.
"""

import sys
import types

import pytest

from verl_hardware_plugin.accelerators.xpu.patches import vtune_worker_launch_patch as launch
from verl_hardware_plugin.accelerators.xpu.platform_xpu import PlatformXPU
from verl_hardware_plugin.accelerators.xpu.profilers import itt_profile_xpu

# ---------------------------------------------------------------------------
# Collection control
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_ittapi(monkeypatch):
    calls = []
    module = types.SimpleNamespace(resume=lambda: calls.append("resume"), pause=lambda: calls.append("pause"))
    monkeypatch.setitem(sys.modules, "ittapi", module)
    monkeypatch.setattr(itt_profile_xpu, "_ittapi", None)
    return calls


def test_profiler_start_stop_resume_and_pause_collection(fake_ittapi):
    platform = PlatformXPU.__new__(PlatformXPU)  # skip __init__: no patches needed here
    platform.profiler_start()
    platform.profiler_stop()
    assert fake_ittapi == ["resume", "pause"]


def test_vtune_profiler_discrete_resumes_per_annotated_task(fake_ittapi, monkeypatch):
    platform = PlatformXPU.__new__(PlatformXPU)
    monkeypatch.setattr(itt_profile_xpu, "get_platform", lambda: platform)
    monkeypatch.setattr(itt_profile_xpu, "mark_start_range", lambda message=None: 0)
    monkeypatch.setattr(itt_profile_xpu, "mark_end_range", lambda range_id: None)

    discrete = itt_profile_xpu.VtuneProfiler(rank=0, config=None, tool_config=types.SimpleNamespace(discrete=True))
    discrete.start()  # step-level start is a no-op in discrete mode
    assert discrete.annotate("update_actor")(lambda: 7)() == 7
    discrete.stop()
    assert fake_ittapi == ["resume", "pause"]

    fake_ittapi.clear()
    continuous = itt_profile_xpu.VtuneProfiler(rank=0, config=None, tool_config=None)
    continuous.start()
    continuous.annotate("update_actor")(lambda: None)()
    continuous.stop()
    assert fake_ittapi == ["resume", "pause"]


def test_vtune_profiler_discrete_pauses_when_the_stage_raises(fake_ittapi, monkeypatch):
    platform = PlatformXPU.__new__(PlatformXPU)
    ended = []
    monkeypatch.setattr(itt_profile_xpu, "get_platform", lambda: platform)
    monkeypatch.setattr(itt_profile_xpu, "mark_start_range", lambda message=None: 7)
    monkeypatch.setattr(itt_profile_xpu, "mark_end_range", ended.append)

    discrete = itt_profile_xpu.VtuneProfiler(rank=0, config=None, tool_config=types.SimpleNamespace(discrete=True))

    def failing_stage():
        raise RuntimeError("stage failed")

    with pytest.raises(RuntimeError, match="stage failed"):
        discrete.annotate("update_actor")(failing_stage)()
    assert fake_ittapi == ["resume", "pause"]
    assert ended == [7]


def test_missing_ittapi_warns_once_and_does_not_raise(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "ittapi", None)  # makes `import ittapi` raise ImportError
    monkeypatch.setattr(itt_profile_xpu, "_ittapi", None)
    with caplog.at_level("WARNING", logger=itt_profile_xpu.logger.name):
        itt_profile_xpu.collection_resume()
        itt_profile_xpu.collection_pause()
        itt_profile_xpu.collection_resume()
    assert sum("ittapi" in r.getMessage() for r in caplog.records) == 1


# ---------------------------------------------------------------------------
# Per-worker launch
# ---------------------------------------------------------------------------


class _ClassWithInit:
    """Stand-in for ``RayClassWithInitArgs``: records the options it is given."""

    def __init__(self):
        self.options = []

    def update_options(self, options):
        self.options.append(options)


@pytest.fixture
def worker_group_cls(monkeypatch):
    """A fake ``verl.single_controller.ray.base`` whose ``_create_worker`` sets
    options the way core does, with the launch patch applied on top of it."""

    class RayWorkerGroup:
        def __init__(self, profile_steps=(2,), device_name="xpu", py_executable=None):
            self.profile_steps = list(profile_steps)
            self.device_name = device_name
            self.py_executable = py_executable

        def _create_worker(self, rank, pg_idx, pg, local_rank, resource_pool, ray_cls_with_init, worker_env, detached):
            runtime_env = {"env_vars": {"RANK": str(rank)}}
            if self.py_executable:
                runtime_env["py_executable"] = self.py_executable
            ray_cls_with_init.update_options({"runtime_env": runtime_env, "name": f"pfxWorkerDict_0:{rank}"})
            return rank

    base = types.ModuleType("verl.single_controller.ray.base")
    base.RayWorkerGroup = RayWorkerGroup
    monkeypatch.setitem(sys.modules, "verl.single_controller.ray.base", base)

    saved = launch._original_create_worker
    launch._original_create_worker = None
    launch.apply()
    yield RayWorkerGroup
    launch._reset()
    launch._original_create_worker = saved


def _create(worker_group, rank=0, cls_with_init=None):
    cls_with_init = cls_with_init or _ClassWithInit()
    worker_group._create_worker(
        rank=rank,
        pg_idx=0,
        pg=None,
        local_rank=rank,
        resource_pool=None,
        ray_cls_with_init=cls_with_init,
        worker_env=None,
        detached=False,
    )
    return cls_with_init


@pytest.fixture
def vtune_env(monkeypatch, tmp_path):
    monkeypatch.setenv(launch.ARGS_ENV, "-collect-with runsa -knob enable-user-tasks=true")
    monkeypatch.setenv(launch.RESULT_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(launch.BIN_ENV, "/opt/vtune/bin64/vtune")
    monkeypatch.delenv(launch.RANKS_ENV, raising=False)
    monkeypatch.delenv(launch.PYTHON_ENV, raising=False)
    monkeypatch.setattr(launch, "_inherited_py_executable", lambda: None)
    return tmp_path


def test_vtune_profiler_keeps_async_stage_inside_its_range(fake_ittapi, monkeypatch):
    """verl awaits async stages (e.g. update_weights) through the backend wrapper, so the
    range end and the discrete-mode pause must wait for the coroutine to finish."""
    import asyncio

    platform = PlatformXPU.__new__(PlatformXPU)
    events = []
    monkeypatch.setattr(itt_profile_xpu, "get_platform", lambda: platform)
    monkeypatch.setattr(itt_profile_xpu, "mark_start_range", lambda message=None: events.append("begin") or 7)
    monkeypatch.setattr(itt_profile_xpu, "mark_end_range", lambda range_id: events.append("end"))

    discrete = itt_profile_xpu.VtuneProfiler(rank=0, config=None, tool_config=types.SimpleNamespace(discrete=True))

    async def update_weights():
        await asyncio.sleep(0)
        events.append(f"body, collection {fake_ittapi[-1]}")
        return 3

    wrapped = discrete.annotate("update_weights")(update_weights)
    assert asyncio.iscoroutinefunction(wrapped)
    assert asyncio.run(wrapped()) == 3
    assert events == ["begin", "body, collection resume", "end"]
    assert fake_ittapi == ["resume", "pause"]


def _py_executable(cls_with_init):
    (options,) = cls_with_init.options
    return options["runtime_env"].get("py_executable")


def test_worker_runs_under_paused_vtune(worker_group_cls, vtune_env):
    cls_with_init = _create(worker_group_cls(), rank=1)
    command = _py_executable(cls_with_init)
    assert command == (
        "/opt/vtune/bin64/vtune -collect-with runsa -knob enable-user-tasks=true -start-paused "
        f"-result-dir {vtune_env}/pfxWorkerDict_0_1 -- python"
    )
    # Core's own runtime_env entries are kept.
    assert cls_with_init.options[0]["runtime_env"]["env_vars"] == {"RANK": "1"}


def test_worker_python_is_node_local_and_overridable(worker_group_cls, vtune_env, monkeypatch):
    """A bare `python` resolves on the worker's node after Ray's runtime-env activation;
    the creating process's own interpreter path is never baked into the command."""
    assert _py_executable(_create(worker_group_cls())).endswith(" -- python")
    assert sys.executable not in _py_executable(_create(worker_group_cls()))
    monkeypatch.setenv(launch.PYTHON_ENV, "/opt/venv/bin/python3")
    assert _py_executable(_create(worker_group_cls())).endswith(" -- /opt/venv/bin/python3")


def test_shared_class_with_init_is_restored(worker_group_cls, vtune_env):
    cls_with_init = _create(worker_group_cls())
    assert "update_options" not in vars(cls_with_init)
    cls_with_init.update_options({"runtime_env": {}})
    assert "py_executable" not in cls_with_init.options[-1]["runtime_env"]


@pytest.mark.parametrize(
    "group_kwargs",
    [
        {"profile_steps": ()},  # not a profiling run
        {"device_name": "cuda"},  # Nsight's path, not ours
    ],
)
def test_untouched_outside_xpu_profiling_runs(worker_group_cls, vtune_env, group_kwargs):
    assert _py_executable(_create(worker_group_cls(**group_kwargs))) is None


def test_untouched_without_opt_in(worker_group_cls, monkeypatch):
    monkeypatch.delenv(launch.ARGS_ENV, raising=False)
    assert _py_executable(_create(worker_group_cls())) is None


def test_rank_selection(worker_group_cls, vtune_env, monkeypatch):
    monkeypatch.setenv(launch.RANKS_ENV, "0,2")
    group = worker_group_cls()
    assert _py_executable(_create(group, rank=0)) is not None
    assert _py_executable(_create(group, rank=1)) is None


def test_existing_py_executable_is_kept(worker_group_cls, vtune_env):
    assert _py_executable(_create(worker_group_cls(py_executable="custom"))) == "custom"


def test_inherited_py_executable_is_kept(worker_group_cls, vtune_env, monkeypatch, caplog):
    """A launcher set in the job's runtime_env never reaches the options dict, and
    Ray would let an injected py_executable override it, so leave the worker alone."""
    monkeypatch.setattr(launch, "_inherited_py_executable", lambda: "uv run python")
    group = worker_group_cls()
    with caplog.at_level("WARNING", logger=launch.logger.name):
        first = _create(group, rank=0)
        second = _create(group, rank=1)
    assert _py_executable(first) is None and _py_executable(second) is None
    assert sum("py_executable" in r.getMessage() for r in caplog.records) == 1


def test_ray_init_kwargs_forward_only_set_vtune_vars(monkeypatch):
    platform = PlatformXPU.__new__(PlatformXPU)
    for key in launch.FORWARDED_ENVS:
        monkeypatch.delenv(key, raising=False)
    assert platform.get_ray_init_kwargs() == {}

    monkeypatch.setenv(launch.ARGS_ENV, "-collect-with runss")
    monkeypatch.setenv(launch.RESULT_DIR_ENV, "/shared/vtune")
    monkeypatch.setenv(launch.RANKS_ENV, "")
    assert platform.get_ray_init_kwargs() == {
        "runtime_env": {"env_vars": {launch.ARGS_ENV: "-collect-with runss", launch.RESULT_DIR_ENV: "/shared/vtune"}}
    }


def test_apply_is_idempotent(worker_group_cls):
    patched = worker_group_cls._create_worker
    launch.apply()
    assert worker_group_cls._create_worker is patched
