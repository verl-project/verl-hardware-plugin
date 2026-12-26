# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Exercise the NRT profile contents of verl's torch profiler without Neuron hardware."""

import enum
import gzip
import json
import os
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from verl_hardware_plugin.accelerators.neuron import profilers


@pytest.fixture(autouse=True)
def restore_verl_profiler(monkeypatch):
    """Undo the plugin's verl patches after each test."""
    import verl.utils.profiler.torch_profile as tp
    from verl.utils.profiler.config import TorchProfilerToolConfig

    monkeypatch.setattr(tp, "get_torch_profiler", tp.get_torch_profiler)
    monkeypatch.setattr(TorchProfilerToolConfig, "__post_init__", TorchProfilerToolConfig.__post_init__)


@pytest.fixture
def fake_torch_neuronx(monkeypatch):
    configs, exports = [], []

    class ProfileMode(enum.Enum):
        DEVICE = "device"
        RUNTIME = "runtime"
        CPU_UTIL = "cpu_util"
        HOST_MEMORY = "host_memory"

    class NeuronConfig(torch._C._profiler._ExperimentalConfig):
        def __init__(self, **kwargs):
            super().__init__()
            self.__dict__.update(kwargs)
            configs.append(self)

    class NeuronProfiler:
        def __init__(self, config):
            self.config = config

        def export_trace(self, prof):
            path = os.path.join(self.config.profile_output_dir, "trace.json")
            prof.export_chrome_trace(path)
            exports.append((self.config, path))

    module = types.ModuleType("torch_neuronx.profiling")
    module.NeuronConfig, module.NeuronProfiler, module.ProfileMode = NeuronConfig, NeuronProfiler, ProfileMode
    monkeypatch.setitem(sys.modules, "torch_neuronx", types.ModuleType("torch_neuronx"))
    monkeypatch.setitem(sys.modules, "torch_neuronx.profiling", module)
    return SimpleNamespace(configs=configs, exports=exports, ProfileMode=ProfileMode)


def test_tool_config_accepts_neuron_contents():
    from verl.utils.profiler.config import TorchProfilerToolConfig

    profilers.install_training_profiler()
    profilers.install_training_profiler()
    config = TorchProfilerToolConfig(contents=["neuron_device", "cpu", "stack"])
    assert config.contents == ["neuron_device", "cpu", "stack"]
    with pytest.raises(AssertionError):
        TorchProfilerToolConfig(contents=["neuron", "bogus"])


@pytest.mark.parametrize("contents", [["neuron"], ["neuron_device", "shapes"]])
def test_training_profile_adds_the_neuron_activity_and_session(tmp_path, fake_torch_neuronx, contents):
    import verl.utils.profiler.torch_profile as tp

    profilers.install_training_profiler()
    prof = tp.get_torch_profiler(
        contents=contents, save_path=str(tmp_path), role="actor_update", rank=3, profile_step=2
    )
    assert torch.profiler.ProfilerActivity.PrivateUse1 in prof.activities
    assert torch.profiler.ProfilerActivity.CUDA not in prof.activities
    assert prof.record_shapes == ("shapes" in contents)
    (config,) = fake_torch_neuronx.configs
    assert config.profile_output_dir == str(tmp_path / "neuron" / "actor_update_step2_rank3")
    assert config.capture_enabled_for_nc == "0,1"
    assert (fake_torch_neuronx.ProfileMode.DEVICE in config.modes) == ("neuron_device" in contents)
    saved = []

    def export_chrome_trace(path):
        if saved:
            raise RuntimeError("Trace is already saved.")
        with (gzip.open if path.endswith(".gz") else open)(path, "wt") as handle:
            handle.write('{"traceEvents": []}')
        saved.append(path)

    prof.on_trace_ready(SimpleNamespace(export_chrome_trace=export_chrome_trace))
    ((exported_config, path),) = fake_torch_neuronx.exports
    assert exported_config is config
    assert len(saved) == 1 and saved[0] != path
    with open(path) as handle:
        assert json.load(handle) == {"traceEvents": []}


def test_training_profile_without_neuron_contents_is_unchanged(tmp_path, fake_torch_neuronx):
    import verl.utils.profiler.torch_profile as tp

    profilers.install_training_profiler()
    prof = tp.get_torch_profiler(contents=["cpu"], save_path=str(tmp_path))
    assert torch.profiler.ProfilerActivity.PrivateUse1 not in prof.activities
    assert fake_torch_neuronx.configs == []


def test_training_profile_keeps_the_schedule_and_positional_arguments(tmp_path, fake_torch_neuronx):
    import verl.utils.profiler.torch_profile as tp

    profilers.install_training_profiler()
    schedule = {"wait": 0, "warmup": 0, "active": 1, "repeat": 1}
    prof = tp.get_torch_profiler(["neuron"], str(tmp_path), "actor_update", "actor", 3, 2, schedule)
    (config,) = fake_torch_neuronx.configs
    assert config.profile_output_dir == str(tmp_path / "neuron" / "actor_update_step2_rank3")
    assert prof.schedule(0) == torch.profiler.ProfilerAction.RECORD_AND_SAVE
    assert prof.schedule(1) == torch.profiler.ProfilerAction.NONE


def test_training_profile_environment_overrides(tmp_path, fake_torch_neuronx, monkeypatch):
    import verl.utils.profiler.torch_profile as tp

    monkeypatch.setenv("NEURON_PROFILE_CAPTURE_NC", "0")
    monkeypatch.setenv("TORCH_NEURONX_NEFF_CACHE_DIR", "/cache/a")
    monkeypatch.setenv("NEURON_PROFILE_NEFF_CACHE_DIR", "/cache/b")
    profilers.install_training_profiler()
    tp.get_torch_profiler(contents=["neuron"], save_path=str(tmp_path), role="a", rank=0)
    monkeypatch.delenv("NEURON_PROFILE_NEFF_CACHE_DIR")
    tp.get_torch_profiler(contents=["neuron"], save_path=str(tmp_path), role="b", rank=0)
    first, second = fake_torch_neuronx.configs
    assert first.capture_enabled_for_nc == "0"
    assert (first.neff_cache_dir, second.neff_cache_dir) == ("/cache/b", "/cache/a")


def test_profile_without_a_trace_handler_saves_one_trace(tmp_path, fake_torch_neuronx):
    base = SimpleNamespace(
        activities={torch.profiler.ProfilerActivity.CPU},
        schedule=None,
        on_trace_ready=None,
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        record_steps=False,
    )
    prof = profilers._neuron_profiler(base, {"neuron"}, str(tmp_path / "session"))
    saved = []

    def export_chrome_trace(path):
        with open(path, "w") as handle:
            handle.write('{"traceEvents": []}')
        saved.append(path)

    prof.on_trace_ready(SimpleNamespace(export_chrome_trace=export_chrome_trace))
    ((_, path),) = fake_torch_neuronx.exports
    assert saved == [path]


def test_rollout_selects_the_vllm_neuron_profiler():
    calls = []

    def build(profiler_config, tool_config, rank, legacy_env=True):
        calls.append(rank)
        payload = {"profiler": "torch", "torch_profiler_dir": "/p", "delay_iterations": 2, "max_iterations": 5}
        return {"profiler_config": json.dumps(payload)}

    server = SimpleNamespace(build_vllm_profiler_args=build)
    profilers.install_rollout_profiler(server)
    wrapped = server.build_vllm_profiler_args
    profilers.install_rollout_profiler(server)
    assert server.build_vllm_profiler_args is wrapped

    neuron = json.loads(wrapped(None, SimpleNamespace(contents=["neuron"]), 1)["profiler_config"])
    assert neuron == {"profiler": "cuda", "delay_iterations": 2, "max_iterations": 5}
    torch_only = json.loads(wrapped(None, SimpleNamespace(contents=["cpu"]), 1)["profiler_config"])
    assert torch_only["profiler"] == "torch"
    assert calls == [1, 1]
    assert profilers.rollout_profiler_config(SimpleNamespace(contents=["neuron_device"]), "/out") == {
        "activities": ["system_profile", "device_profile"],
        "output_dir": "/out",
    }
