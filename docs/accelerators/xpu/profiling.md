# Intel VTune Profiling Guide

Last updated: 12/13/2026.

This guide describes Intel VTune (ITT) profiling support in `verl-hardware-plugin`
for Intel XPU. It follows the shape of verl's Nsight support on CUDA: each
profiled training worker runs under its own collector, and only the configured
`global_profiler.steps` are recorded.

PyTorch's own profiler also works on XPU (`profiler.tool=torch` with `xpu` in
`tool_config.torch.contents`) and needs nothing from this guide. Use VTune when
you want verl's stage ranges on the same timeline as GPU kernels and Level Zero
API calls, or VTune's hardware analyses.

The pieces:

- **Stage markers.** `PlatformXPU.profiler_markers()` returns ITT range
  functions, so verl's named stages (`generate_sequences`, `compute_log_prob`,
  `update_actor`, ...) become ITT tasks.
- **`profiler.tool=vtune`.** `VtuneProfiler` is registered by a monkeypatch on
  `DistProfiler`, applied from `PlatformXPU.__init__` (verl core has no profiler
  registry).
- **Step-level collection control.** `PlatformXPU.profiler_start()`/`profiler_stop()`
  resume and pause the collector through ITT collection control, the
  counterpart of `cudaProfilerStart`/`cudaProfilerStop` under Nsight's
  `capture-range=cudaProfilerApi`.
- **Per-worker launch.** On CUDA, `RayWorkerGroup._create_worker()` gives each
  worker `runtime_env={"nsight": worker_nsight_options}` and Ray's nsight plugin
  starts the worker's Python as `nsys profile ... python`. That branch is CUDA
  only and Ray has no VTune plugin, so the plugin sets Ray's generic
  `runtime_env["py_executable"]` instead, starting each selected worker as
  `vtune <args> -start-paused -result-dir <dir>/<worker> -- python`.

## Prerequisites

- verl `main` from 2026-10-08 or later (it has the `profiler_markers()` hook).
  On an older checkout ITT ranges are silently not emitted.
- **The VTune collector**, the `intel-oneapi-vtune` package from Intel's oneAPI
  apt repo, installed on every node that runs profiled workers. A plain oneAPI
  runtime install does not include it.
- **`ittapi`** (`pip install ittapi`) in the training environment. PyTorch's ITT
  bindings (`torch.profiler.itt`) emit ranges but cannot resume or pause a
  collection. Without `ittapi` the plugin logs one warning and a collection
  started paused records nothing.
- `verl-hardware-plugin` installed (see [install_guidance.md](./install_guidance.md)).

## Enabling VTune

Set the VTune environment in the shell that starts the trainer, then select the
tool and the steps. The `VERL_VTUNE_*` variables are read by the TaskRunner that
creates the worker groups, which does not inherit new exports from the
submitting shell when it connects to an already-running Ray cluster. Entry
points that call `PlatformXPU.get_ray_init_kwargs()` before `ray.init`
(`verl.trainer.main_ppo`) forward the ones that are set through the job's
`runtime_env` automatically. For other entry points, pass them through
`ray_kwargs.ray_init.runtime_env.env_vars` (or the Ray Job's `runtime_env.env_vars`).

```bash
export VERL_VTUNE_WORKER_ARGS="-collect-with runss -knob enable-user-tasks=true -knob collect-programming-api=true"
export VERL_VTUNE_RESULT_DIR=/shared/path/vtune      # one result directory per worker lands here
export VERL_VTUNE_WORKER_RANKS=0                      # optional; default is every rank

python -m verl.trainer.main_ppo \
  ... \
  global_profiler.tool=vtune \
  'global_profiler.steps=[2]' \
  actor_rollout_ref.actor.profiler.enable=True \
  actor_rollout_ref.actor.profiler.tool=vtune \
  actor_rollout_ref.actor.profiler.all_ranks=False \
  'actor_rollout_ref.actor.profiler.ranks=[0]'
```

Environment variables:

| Variable | Meaning |
|---|---|
| `VERL_VTUNE_WORKER_ARGS` | Required to enable the per-worker launch. VTune collection arguments; `-start-paused` and `-result-dir` are added by the plugin. |
| `VERL_VTUNE_RESULT_DIR` | Parent of the per-worker results. Default `<cwd>/outputs/vtune`. Use a path every node can write. |
| `VERL_VTUNE_BIN` | The `vtune` executable. Default `vtune` from `PATH`. |
| `VERL_VTUNE_WORKER_RANKS` | Comma-separated worker-group ranks to launch under VTune. Default every rank. |
| `VERL_VTUNE_PYTHON` | The Python command VTune starts. Default `python`, resolved on each worker's node after Ray's runtime-env activation (as Ray's nsight plugin does). Set it only if `python` is not on the workers' `PATH`. |

The launch only applies when `VERL_VTUNE_WORKER_ARGS` is set, `global_profiler.steps`
is non-empty and the worker group's device is `xpu`. Configuration is through
environment variables because verl core has no `vtune` entry in its profiler
config schema.

Only ranks listed in `profiler.ranks` resume the collection. A worker launched
under VTune whose rank is not profiled produces an empty result, so set
`VERL_VTUNE_WORKER_RANKS` to the same ranks to avoid starting collectors that
record nothing.

`tool_config.discrete` keeps Nsight's meaning. `False` (the default) records the
whole profiled step. `True` resumes the collection only inside each annotated
stage. No `tool_config.vtune` entry is needed.

### Choosing collection arguments

- **Tracing only:** `-collect-with runss -knob enable-user-tasks=true -knob collect-programming-api=true`.
  Records ITT tasks, GPU kernels and Level Zero API calls without CPU sampling.
  It needs no perf permissions, so it works in containers with the default
  `kernel.perf_event_paranoid` and no `CAP_PERFMON`.
- **With CPU hardware sampling:** `-collect-with runsa -knob enable-user-tasks=true -knob collect-programming-api=true`.
  Needs `kernel.perf_event_paranoid <= 2` or `CAP_PERFMON` on the node.
- `-collect gpu-hotspots` keeps only ITT frames, not tasks, so verl's stage
  ranges do not appear with it.

## Reading the results

Each profiled worker writes one VTune result directory under
`VERL_VTUNE_RESULT_DIR`, named after the Ray actor (for example
`<prefix>WorkerDict_0_0`). Nothing is written under `global_profiler.save_path`
for the `vtune` tool. Open a result in the VTune GUI, or from the CLI:

```bash
vtune -report summary -r $VERL_VTUNE_RESULT_DIR/<worker>
vtune -report hotspots -group-by=task -r $VERL_VTUNE_RESULT_DIR/<worker>
vtune -report hotspots -group-by=computing-task -r $VERL_VTUNE_RESULT_DIR/<worker>
```

The summary's Paused Time covers everything outside the profiled steps.

## Limitations

- Only the training worker groups created by `RayWorkerGroup._create_worker()`
  are launched under VTune. Rollout server processes are not.
- VTune writes some per-thread data, the ITT task data (verl's stage ranges)
  and CPU samples, when the worker process exits. Ray does not let the training
  workers exit normally at the end of the run, so that data is truncated and a
  result shows the GPU kernels and Level Zero calls of the profiled steps
  without the stage timeline or CPU hotspots. Detaching the collector from the
  worker (`ittapi.detach()`) to finalize it earlier killed the worker, so the
  plugin does not detach.
- Wrapping the whole job (`vtune ... -- python -m verl.trainer.main_ppo`) is not
  recommended: VTune then follows every Ray process, and host memory can run out
  before training starts.

## Troubleshooting

- **A result covers the whole run, not just the profiled steps.** The worker was
  not started paused (the job was wrapped by hand), or `ittapi` is missing. Look
  for the `ittapi` warning in the worker log.
- **A result is empty.** That worker's rank is not in `profiler.ranks`, or
  `ittapi` is missing.
- **No per-worker results at all.** `VERL_VTUNE_WORKER_ARGS` did not reach the
  process that creates the worker groups (see the existing-cluster note under
  Enabling VTune), `global_profiler.steps` is empty, or the job's `runtime_env`
  already sets `py_executable`. The plugin never replaces a custom launcher and
  logs a warning when it skips one.
  With `VERL_LOGGING_LEVEL=INFO` the driver logs one
  `launching worker rank N under VTune` line per worker.
- **No ITT ranges.** Check `python -c "import torch.profiler.itt as i; print(i.is_available())"`
  prints `True`, that the verl checkout has `profiler_markers()`, and that the
  collection arguments include `-knob enable-user-tasks=true`.
