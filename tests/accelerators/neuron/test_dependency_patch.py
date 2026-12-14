# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Tests for the explicit, fail-closed Neuron install-time adaptation."""

import ast
import types
from pathlib import Path

import pytest

from scripts.accelerators.neuron.patch_verl_scheduler import NEW, OLD, patch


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
