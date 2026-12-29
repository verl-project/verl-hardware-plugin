# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Tests for the explicit, fail-closed Neuron install-time adaptation."""

import ast
import json
import os
import subprocess
import types
import venv
from pathlib import Path

import pytest

from scripts.accelerators.neuron import check_neuron_environment
from scripts.accelerators.neuron.patch_verl_scheduler import NEW, OLD, patch


def test_source_revisions_use_target_venv_prefix(tmp_path):
    prefix = tmp_path / "neuron venv"
    venv.EnvBuilder(symlinks=os.name == "posix", with_pip=False).create(prefix)
    executable = prefix / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if os.name == "posix":
        assert executable.resolve().parent.parent != prefix
    report = json.loads(subprocess.check_output([executable, "-c", check_neuron_environment.PROBE]))
    assert Path(report["prefix"]) == prefix
    pins = (Path(__file__).parents[3] / "compat/neuron.json").read_text()
    installed = prefix / "neuron-source-revisions.json"
    installed.write_text(pins)
    assert check_neuron_environment._check_source_revisions(report) == json.loads(pins)


@pytest.mark.parametrize("contents", [None, '{"verl_commit": "stale"}'])
def test_source_revisions_reject_missing_or_stale_pins(tmp_path, contents):
    if contents is not None:
        (tmp_path / "neuron-source-revisions.json").write_text(contents)
    with pytest.raises(SystemExit, match="Neuron source revisions do not match"):
        check_neuron_environment._check_source_revisions({"prefix": str(tmp_path)})


def test_engine_import_runs_as_a_training_worker(monkeypatch):
    calls = []
    monkeypatch.setattr(check_neuron_environment.subprocess, "check_call", lambda command, env: calls.append(env))
    # The README runs the check from a controller shell; the installer runs it without VLLM_PLUGINS.
    monkeypatch.setenv("VERL_NEURON_PROCESS_ROLE", "controller")
    monkeypatch.setenv("VLLM_PLUGINS", "neuron")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/aws/neuron/lib")
    check_neuron_environment._import_training_engine("python", "/env")
    (env,) = calls
    assert env["VERL_NEURON_PROCESS_ROLE"] == "trainer"
    assert env["VLLM_PLUGINS"] == ""
    assert env["LD_LIBRARY_PATH"].split(os.pathsep) == [str(Path("/env/lib")), "/opt/aws/neuron/lib"]


def test_scheduler_patch_is_narrow_and_repeatable(tmp_path):
    target = tmp_path / "verl/workers/engine/torchtitan/transformer_impl.py"
    target.parent.mkdir(parents=True)
    target.write_text(OLD + "\n", encoding="utf-8")
    patch(tmp_path)
    assert target.read_text(encoding="utf-8") == NEW + "\n"
    patch(tmp_path)
    assert target.read_text(encoding="utf-8") == NEW + "\n"


def test_scheduler_patch_rejects_unknown_source(tmp_path):
    target = tmp_path / "verl/workers/engine/torchtitan/transformer_impl.py"
    target.parent.mkdir(parents=True)
    target.write_text("# upstream changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown"):
        patch(tmp_path)
    assert target.read_text(encoding="utf-8") == "# upstream changed\n"


def _run_tensor_utils_import(monkeypatch, *, reorganized, missing_dependency=None):
    # Execute the production import block without mocking the entire engine stack.
    engine = Path(__file__).parents[3] / "verl_hardware_plugin/accelerators/neuron/engines/torchtitan_neuron.py"
    tree = ast.parse(engine.read_text(encoding="utf-8"))
    block = next(node for node in tree.body if isinstance(node, ast.Try))
    sentinel = object()
    real_import = __import__

    def import_module(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "verl.utils.tensor":
            if missing_dependency:
                raise ModuleNotFoundError("Missing transitive dependency", name=missing_dependency)
            if not reorganized:
                raise ModuleNotFoundError("Legacy verl layout", name=name)
            return types.SimpleNamespace(tensordict_utils=sentinel)
        if name == "verl.utils":
            return types.SimpleNamespace(tensordict_utils=sentinel)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", import_module)
    namespace = {}
    exec(compile(ast.Module(body=[block], type_ignores=[]), str(engine), "exec"), namespace)
    assert namespace["tu"] is sentinel


@pytest.mark.parametrize("reorganized", [False, True])
def test_tensor_utils_import_supports_release_and_main(monkeypatch, reorganized):
    _run_tensor_utils_import(monkeypatch, reorganized=reorganized)


def test_tensor_utils_import_preserves_transitive_import_failure(monkeypatch):
    with pytest.raises(ModuleNotFoundError) as error:
        _run_tensor_utils_import(monkeypatch, reorganized=True, missing_dependency="tensordict")
    assert error.value.name == "tensordict"
