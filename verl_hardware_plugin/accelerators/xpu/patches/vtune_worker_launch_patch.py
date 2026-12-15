# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Launch each profiled Ray training worker under its own paused VTune collector.

The VTune counterpart of verl's per-worker Nsight launch. On CUDA,
``RayWorkerGroup._create_worker()`` gives every worker
``runtime_env={"nsight": worker_nsight_options}`` when ``profile_steps`` is set,
and Ray's built-in nsight plugin then starts that worker's Python as
``nsys profile <options> python``. That branch is gated on
``device_name == "cuda"`` and Ray has no VTune plugin, so on XPU the only way to
get VTune data was to wrap the whole job in ``vtune``, which follows every Ray
process (GCS, raylet, dashboard, every worker) and does not scale.

This patch does what Ray's nsight plugin does, through Ray's generic
``runtime_env["py_executable"]``: each training worker's Python is started as

    vtune <VERL_VTUNE_WORKER_ARGS> -start-paused -result-dir <dir>/<worker> -- python

so one collector per worker writes one result per worker, and the collection
stays paused until ``VtuneProfiler.start()`` resumes it on the profiled steps
(see ``PlatformXPU.profiler_start``). Workers on ranks that are not profiled
never resume, so their results stay empty.

Opt-in, because ``RayWorkerGroup`` sees ``profile_steps`` but not which profiler
tool was selected: nothing changes unless ``VERL_VTUNE_WORKER_ARGS`` is set in
the process that creates the worker groups, ``profile_steps`` is non-empty, and
the group's device is ``xpu``.

Environment:

- ``VERL_VTUNE_WORKER_ARGS`` (required to enable): VTune collection arguments,
  e.g. ``-collect-with runsa -knob enable-user-tasks=true -knob collect-programming-api=true``.
  ``-start-paused`` and ``-result-dir`` are added by this patch.
- ``VERL_VTUNE_RESULT_DIR``: parent directory of the per-worker results.
  Default ``<cwd>/outputs/vtune``. Use an absolute path shared by all nodes.
- ``VERL_VTUNE_BIN``: the ``vtune`` executable. Default ``vtune`` from ``PATH``.
- ``VERL_VTUNE_WORKER_RANKS``: comma-separated worker-group ranks to launch
  under VTune. Default: every rank.
- ``VERL_VTUNE_PYTHON``: the Python command VTune starts. Default ``python``,
  resolved on the worker's node, as in Ray's nsight plugin (``nsys ... python``):
  Ray runs ``py_executable`` after the runtime environment's activation
  (e.g. the virtualenv of a ``pip``/``uv`` runtime_env), so a bare ``python`` is
  that node's interpreter. An absolute path from the creating process would point
  at its own node's environment instead.

These variables are read in the process that creates the worker groups (verl's
TaskRunner actor), not in the shell that starts the trainer. On a cluster that
``ray.init`` starts itself, that process inherits the shell's environment. On an
already-running cluster it does not, so ``PlatformXPU.get_ray_init_kwargs()``
forwards the ones that are set through the job-level ``runtime_env`` (see
:func:`ray_runtime_env_vars`).

The wrapped target, ``RayWorkerGroup._create_worker``, is private API. The patch
touches only the ``runtime_env`` option that ``_create_worker`` passes to
``ray_cls_with_init.update_options()``. It never replaces a custom launcher: a
``py_executable`` already in those options is kept, and so is one the worker
would inherit from the job's runtime environment (Ray merges only ``env_vars``
between parent and child, so an injected ``py_executable`` would override an
inherited one). ``_reset()`` is for tests only.
"""

import logging
import os
import re
import shlex
from typing import Optional

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

ARGS_ENV = "VERL_VTUNE_WORKER_ARGS"
RESULT_DIR_ENV = "VERL_VTUNE_RESULT_DIR"
BIN_ENV = "VERL_VTUNE_BIN"
RANKS_ENV = "VERL_VTUNE_WORKER_RANKS"
PYTHON_ENV = "VERL_VTUNE_PYTHON"
FORWARDED_ENVS = (ARGS_ENV, RESULT_DIR_ENV, BIN_ENV, RANKS_ENV, PYTHON_ENV)

_original_create_worker = None
_warned_inherited_launcher = False


def ray_runtime_env_vars() -> dict[str, str]:
    """The ``VERL_VTUNE_*`` variables set in this process, for the job-level Ray
    ``runtime_env``. Empty when none is set, so non-profiling runs are unchanged."""
    return {key: os.environ[key] for key in FORWARDED_ENVS if os.environ.get(key)}


def _inherited_py_executable() -> Optional[str]:
    """The ``py_executable`` of this process's Ray runtime environment, which a new
    actor inherits when its own options do not set one."""
    try:
        import ray

        if not ray.is_initialized():
            return None
        return (ray.get_runtime_context().runtime_env or {}).get("py_executable")
    except Exception:  # pragma: no cover - a probe must never break worker creation
        return None


def _selected_ranks() -> Optional[set[int]]:
    raw = os.environ.get(RANKS_ENV, "").strip()
    if not raw:
        return None
    return {int(r) for r in raw.split(",") if r.strip()}


def vtune_worker_command(worker_name: str) -> Optional[str]:
    """The ``py_executable`` that runs a worker under a paused VTune collector,
    or None when ``VERL_VTUNE_WORKER_ARGS`` is not set."""
    args = os.environ.get(ARGS_ENV, "").strip()
    if not args:
        return None
    result_root = os.path.abspath(os.environ.get(RESULT_DIR_ENV) or os.path.join("outputs", "vtune"))
    # Worker names look like "<prefix>WorkerDict_0:1"; keep them readable but path-safe.
    result_dir = os.path.join(result_root, re.sub(r"[^A-Za-z0-9_.-]", "_", worker_name))
    vtune = os.environ.get(BIN_ENV) or "vtune"
    python = os.environ.get(PYTHON_ENV) or "python"
    return " ".join(
        [
            shlex.quote(vtune),
            args,
            "-start-paused",
            "-result-dir",
            shlex.quote(result_dir),
            "--",
            shlex.quote(python),
        ]
    )


def _wants_vtune(worker_group, rank: int) -> bool:
    if not os.environ.get(ARGS_ENV, "").strip():
        return False
    if not getattr(worker_group, "profile_steps", None):
        return False
    if getattr(worker_group, "device_name", None) != "xpu":
        return False
    ranks = _selected_ranks()
    return ranks is None or rank in ranks


def apply() -> None:
    """Wrap ``RayWorkerGroup._create_worker``. Idempotent, and inert unless the
    opt-in conditions in the module docstring hold for a given worker."""
    global _original_create_worker
    if _original_create_worker is not None:
        return
    try:
        from verl.single_controller.ray.base import RayWorkerGroup
    except ImportError:  # pragma: no cover - verl without Ray support
        logger.debug("verl.single_controller.ray.base unavailable; skipping VTune worker launch patch")
        return

    original = RayWorkerGroup._create_worker
    _original_create_worker = original

    def _create_worker(self, rank, pg_idx, pg, local_rank, resource_pool, ray_cls_with_init, worker_env, detached):
        if not _wants_vtune(self, rank):
            return original(self, rank, pg_idx, pg, local_rank, resource_pool, ray_cls_with_init, worker_env, detached)

        inherited = _inherited_py_executable()
        if inherited:
            global _warned_inherited_launcher
            if not _warned_inherited_launcher:
                _warned_inherited_launcher = True
                logger.warning(
                    "[verl_hardware_plugin] not launching workers under VTune: the job's runtime_env already "
                    "sets py_executable=%r, which a VTune launcher would replace",
                    inherited,
                )
            return original(self, rank, pg_idx, pg, local_rank, resource_pool, ray_cls_with_init, worker_env, detached)

        update_options = ray_cls_with_init.update_options

        def update_options_with_vtune(options):
            runtime_env = options.get("runtime_env")
            if runtime_env is not None and "py_executable" not in runtime_env:
                command = vtune_worker_command(options.get("name") or f"rank{rank}")
                if command is not None:
                    options = {**options, "runtime_env": {**runtime_env, "py_executable": command}}
                    logger.info("[verl_hardware_plugin] launching worker rank %s under VTune: %s", rank, command)
            return update_options(options)

        # Shadow the bound method on this instance for the duration of the call only:
        # the same RayClassWithInitArgs is reused for every rank of the group.
        ray_cls_with_init.update_options = update_options_with_vtune
        try:
            return original(self, rank, pg_idx, pg, local_rank, resource_pool, ray_cls_with_init, worker_env, detached)
        finally:
            del ray_cls_with_init.update_options

    RayWorkerGroup._create_worker = _create_worker


def _reset() -> None:
    """Restore ``RayWorkerGroup._create_worker``. Tests only."""
    global _original_create_worker, _warned_inherited_launcher
    _warned_inherited_launcher = False
    if _original_create_worker is None:
        return
    from verl.single_controller.ray.base import RayWorkerGroup

    RayWorkerGroup._create_worker = _original_create_worker
    _original_create_worker = None
