# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Neuron Runtime (NRT) profiles through verl's ``global_profiler.tool=torch``.

Two ``contents`` values are added to ``TorchProfilerToolConfig``:

* ``neuron``: an NRT system profile (runtime, host CPU and host memory events) of each profiled
  process. Training workers capture it through ``torch_neuronx.profiling``; rollout replicas through
  vLLM-Neuron's ``NeuronProfiler``.
* ``neuron_device``: also the device profile (hardware instruction traces). It reserves about 5 GB
  of device memory per profiled core.

Sessions are written under the role's ``save_path`` (``neuron/<role>_step<k>_rank<r>/`` for training,
the replica's trace directory for rollout), with the NEFFs that ``neuron-explorer view`` needs to read them. verl's
``profiler.ranks`` selects the profiled processes. ``NEURON_PROFILE_CAPTURE_NC`` (default ``0,1``) and
``NEURON_PROFILE_NEFF_CACHE_DIR`` (default ``TORCH_NEURONX_NEFF_CACHE_DIR`` or ``/tmp/neff_cache``)
override the captured cores and the NEFF source of a training profile.
"""

import functools
import gzip
import json
import logging
import os
import shutil

logger = logging.getLogger(__name__)

NEURON_CONTENTS = frozenset({"neuron", "neuron_device"})
# The NeuronConfig default of 100K events per core drops most events of one distributed step.
MAX_EVENTS_PER_NC = 10_000_000
# Each process sees its own logical core as NC 0; "0,1" are the two physical cores of it at LNC=2.
CAPTURE_NC_ENV, DEFAULT_CAPTURE_NC = "NEURON_PROFILE_CAPTURE_NC", "0,1"


def wants_neuron(contents) -> bool:
    return bool(NEURON_CONTENTS & set(contents or ()))


def _neff_cache_dir() -> str:
    explicit = os.environ.get("NEURON_PROFILE_NEFF_CACHE_DIR")
    if explicit:
        return explicit
    return os.environ.get("TORCH_NEURONX_NEFF_CACHE_DIR", "/tmp/neff_cache")


def _patch_tool_config():
    from verl.utils.profiler.config import TorchProfilerToolConfig

    original = TorchProfilerToolConfig.__post_init__
    if getattr(original, "_neuron", False):
        return

    @functools.wraps(original)
    def post_init(self):
        saved = self.contents
        if isinstance(saved, list):
            object.__setattr__(self, "contents", [c for c in saved if c not in NEURON_CONTENTS] or ["cpu"])
        try:
            original(self)
        finally:
            object.__setattr__(self, "contents", saved)

    post_init._neuron = True
    TorchProfilerToolConfig.__post_init__ = post_init


def _session_name(role, rank, profile_step) -> str:
    parts = [str(role) if role else None, f"step{profile_step}" if profile_step is not None else None, f"rank{rank}"]
    return "_".join(p for p in parts if p)


def _copy_trace(src: str, dst: str) -> None:
    reader = gzip.open if src.endswith(".gz") else open
    writer = gzip.open if dst.endswith(".gz") else open
    with reader(src, "rb") as source, writer(dst, "wb") as target:
        shutil.copyfileobj(source, target)


def _neuron_profiler(prof, contents, out_dir):
    """The same ``torch.profiler.profile`` as ``prof``, plus the Neuron activity and an NRT session."""
    import torch
    from torch_neuronx.profiling import NeuronConfig, NeuronProfiler, ProfileMode

    modes = [ProfileMode.RUNTIME, ProfileMode.CPU_UTIL, ProfileMode.HOST_MEMORY]
    if "neuron_device" in contents:
        modes.append(ProfileMode.DEVICE)
    os.makedirs(out_dir, exist_ok=True)
    config = NeuronConfig(
        modes=modes,
        profile_output_dir=out_dir,
        max_events_per_nc=MAX_EVENTS_PER_NC,
        capture_enabled_for_nc=os.environ.get(CAPTURE_NC_ENV, DEFAULT_CAPTURE_NC),
        neff_cache_dir=_neff_cache_dir(),
    )
    exporter = NeuronProfiler(config)
    chrome_trace = prof.on_trace_ready

    def on_trace_ready(p):
        # Kineto saves a trace only once, and both verl's handler and the exporter save one.
        export, saved = p.export_chrome_trace, []

        def save(path):
            export(path)
            saved.append(path)

        def copy_saved(path):
            if not saved:
                return export(path)
            _copy_trace(saved[-1], path)

        try:
            if chrome_trace is not None:
                p.export_chrome_trace = save
                chrome_trace(p)
            p.export_chrome_trace = copy_saved
            exporter.export_trace(p)
        finally:
            p.export_chrome_trace = export

    neuron = torch.profiler.profile(
        activities=list(prof.activities | {torch.profiler.ProfilerActivity.PrivateUse1}),
        schedule=prof.schedule,
        on_trace_ready=on_trace_ready,
        record_shapes=prof.record_shapes,
        profile_memory=prof.profile_memory,
        with_stack=prof.with_stack,
        experimental_config=config,
    )
    neuron.record_steps = prof.record_steps
    return neuron


def _patch_get_torch_profiler():
    import verl.utils.profiler.torch_profile as tp

    original = tp.get_torch_profiler
    if getattr(original, "_neuron", False):
        return

    @functools.wraps(original)
    def get_torch_profiler(contents, save_path, *args, **kwargs):
        if not wants_neuron(contents):
            return original(contents, save_path, *args, **kwargs)
        base = [c for c in contents if c not in NEURON_CONTENTS] or ["cpu"]
        # Other accelerator patches can hide the signature, so map the arguments by verl's order.
        names = {**dict(zip(("role", "save_file_prefix", "rank", "profile_step"), args, strict=False)), **kwargs}
        session = _session_name(names.get("role"), names.get("rank", 0), names.get("profile_step"))
        prof = original(base, save_path, *args, **kwargs)
        return _neuron_profiler(prof, set(contents), os.path.join(save_path, "neuron", session))

    get_torch_profiler._neuron = True
    tp.get_torch_profiler = get_torch_profiler


def install_training_profiler():
    """Training workers: NRT sessions for the ``neuron`` contents. Idempotent."""
    _patch_tool_config()
    _patch_get_torch_profiler()


def install_rollout_profiler(server_module):
    """Rollout servers: select vLLM-Neuron's NRT profiler for the ``neuron`` contents. Idempotent."""
    _patch_tool_config()
    original = getattr(server_module, "build_vllm_profiler_args", None)
    if original is None:
        logger.debug("%s has no build_vllm_profiler_args; rollout NRT profiles are off", server_module.__name__)
        return
    if getattr(original, "_neuron", False):
        return

    @functools.wraps(original)
    def build_vllm_profiler_args(profiler_config, tool_config, rank, legacy_env=True):
        args = original(profiler_config, tool_config, rank, legacy_env=legacy_env)
        if args and wants_neuron(getattr(tool_config, "contents", None)):
            vllm_config = json.loads(args["profiler_config"])
            vllm_config = {key: value for key, value in vllm_config.items() if not key.startswith("torch_profiler")}
            # vLLM-Neuron reads the "cuda" kind as its NRT profiler.
            vllm_config["profiler"] = "cuda"
            args["profiler_config"] = json.dumps(vllm_config)
        return args

    build_vllm_profiler_args._neuron = True
    server_module.build_vllm_profiler_args = build_vllm_profiler_args


def rollout_profiler_config(tool_config, output_dir) -> dict:
    """The ``additional_config.neuron_profiler`` entry of a profiled rollout replica."""
    activities = ["system_profile"]
    if "neuron_device" in tool_config.contents:
        activities.append("device_profile")
    return {"activities": activities, "output_dir": output_dir}
