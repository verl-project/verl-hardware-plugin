# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Tests for the static verl API compatibility checker."""

from pathlib import Path

import pytest

from scripts.check_verl_api import check_contract


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


@pytest.mark.parametrize("layout", ["current", "legacy"])
def test_contract_selects_available_relocated_api(tmp_path, layout):
    plugin, verl = tmp_path / "plugin", tmp_path / "verl"
    _write(
        plugin / "adapter.py",
        "try:\n    from verl.current import func\nexcept ImportError:\n    from verl.legacy import func\n",
    )
    _write(verl / f"{layout}.py", "def func(): pass\n")

    requirements, missing = check_contract(plugin, verl)

    assert [item.qualified_name for item in requirements] == [f"verl.{layout}.func"]
    assert missing == []


def test_contract_reports_broken_fallback(tmp_path):
    plugin, verl = tmp_path / "plugin", tmp_path / "verl"
    _write(
        plugin / "adapter.py",
        "try:\n    from verl.current import func\nexcept ImportError:\n    from verl.legacy import func\n",
    )
    _write(verl / "legacy.py", "other = 1\n")

    _, missing = check_contract(plugin, verl)

    assert [(item.requirement.qualified_name, item.reason) for item in missing] == [
        ("verl.legacy.func", "symbol not found")
    ]


def test_contract_accepts_guarded_submodule_fallback_on_main(tmp_path):
    plugin, verl = tmp_path / "plugin", tmp_path / "verl"
    _write(
        plugin / "adapter.py",
        "try:\n    from verl.utils.tensor import tensordict_utils as tu\n"
        "except ModuleNotFoundError as exc:\n"
        "    if exc.name != 'verl.utils.tensor':\n        raise\n"
        "    from verl.utils import tensordict_utils as tu\n",
    )
    _write(verl / "utils/tensor/__init__.py", "")
    _write(verl / "utils/tensor/tensordict_utils.py", "")

    _, missing = check_contract(plugin, verl)

    assert missing == []


@pytest.mark.parametrize(
    ("handler", "fallback", "missing_name"),
    [
        ("ModuleNotFoundError", "func", "verl.current.func"),
        ("ImportError", "other", "verl.legacy.other"),
        ("ValueError", "func", "verl.current.func"),
    ],
)
def test_contract_keeps_unhandled_and_unrelated_imports(tmp_path, handler, fallback, missing_name):
    plugin, verl = tmp_path / "plugin", tmp_path / "verl"
    _write(
        plugin / "adapter.py",
        f"try:\n    from verl.current import func\nexcept {handler}:\n    from verl.legacy import {fallback}\n",
    )
    _write(verl / "current.py", "func = 1\n" if fallback == "other" else "")
    _write(verl / "legacy.py", "func = 1\n")

    _, missing = check_contract(plugin, verl)

    assert [item.requirement.qualified_name for item in missing] == [missing_name]


def test_contract_accepts_definitions_and_reexports(tmp_path):
    plugin_root = tmp_path / "plugin"
    verl_root = tmp_path / "upstream" / "verl"
    _write(
        plugin_root / "adapter.py",
        "from verl.api import PublicClass, public_function\nimport verl.api.impl\n",
    )
    _write(
        verl_root / "api" / "__init__.py",
        "from .impl import PublicClass\n\ndef public_function():\n    pass\n",
    )
    _write(verl_root / "api" / "impl.py", "class PublicClass:\n    pass\n")

    requirements, missing = check_contract(plugin_root, verl_root)

    assert len(requirements) == 3
    assert missing == []


def test_contract_reports_missing_module_and_symbol(tmp_path):
    plugin_root = tmp_path / "plugin"
    verl_root = tmp_path / "upstream" / "verl"
    _write(
        plugin_root / "adapter.py",
        "from verl.api import RemovedClass\nfrom verl.gone import Missing\n",
    )
    _write(verl_root / "api" / "__init__.py", "class CurrentClass:\n    pass\n")

    _requirements, missing = check_contract(plugin_root, verl_root)

    assert [(item.requirement.qualified_name, item.reason) for item in missing] == [
        ("verl.api.RemovedClass", "symbol not found"),
        ("verl.gone.Missing", "module not found"),
    ]


def test_contract_checks_attributes_used_through_module_aliases(tmp_path):
    plugin_root = tmp_path / "plugin"
    verl_root = tmp_path / "upstream" / "verl"
    _write(
        plugin_root / "adapter.py",
        "import verl.profiler.tools as tools\n\ndef patch():\n    return tools.removed_hook\n",
    )
    _write(verl_root / "profiler" / "tools.py", "def current_hook():\n    pass\n")

    _requirements, missing = check_contract(plugin_root, verl_root)

    assert [(item.requirement.qualified_name, item.reason) for item in missing] == [
        ("verl.profiler.tools.removed_hook", "symbol not found")
    ]


def test_contract_ignores_attribute_writes_but_checks_reads(tmp_path):
    plugin_root = tmp_path / "plugin"
    verl_root = tmp_path / "upstream" / "verl"
    _write(
        plugin_root / "adapter.py",
        "import verl.api as api\n"
        "api.injected = True\n"
        "api.Config: object = object()\n"
        "del api.old_marker\n"
        "api.counter += 1\n"
        "value = api.missing_read\n",
    )
    _write(verl_root / "api.py", "counter = 0\n")
    _requirements, missing = check_contract(plugin_root, verl_root)
    assert [item.requirement.qualified_name for item in missing] == ["verl.api.missing_read"]


def test_contract_accepts_imported_submodules(tmp_path):
    plugin_root = tmp_path / "plugin"
    verl_root = tmp_path / "upstream" / "verl"
    _write(plugin_root / "adapter.py", "from verl.api import helpers\n")
    _write(verl_root / "api" / "__init__.py", "")
    _write(verl_root / "api" / "helpers.py", "")

    _requirements, missing = check_contract(plugin_root, verl_root)

    assert missing == []


def test_contract_follows_relative_star_reexports(tmp_path):
    plugin_root = tmp_path / "plugin"
    verl_root = tmp_path / "upstream" / "verl"
    _write(plugin_root / "adapter.py", "from verl.config import PublicConfig\n")
    _write(verl_root / "config" / "__init__.py", "from .model import *\n")
    _write(
        verl_root / "config" / "model.py",
        '__all__ = ["PublicConfig"]\n\nclass PublicConfig:\n    pass\n',
    )

    _requirements, missing = check_contract(plugin_root, verl_root)

    assert missing == []


def test_contract_honors_all_when_following_star_reexports(tmp_path):
    plugin_root = tmp_path / "plugin"
    verl_root = tmp_path / "upstream" / "verl"
    _write(plugin_root / "adapter.py", "from verl.config import InternalConfig\n")
    _write(verl_root / "config" / "__init__.py", "from .model import *\n")
    _write(
        verl_root / "config" / "model.py",
        '__all__ = ["PublicConfig"]\n\nclass PublicConfig:\n    pass\n\nclass InternalConfig:\n    pass\n',
    )

    _requirements, missing = check_contract(plugin_root, verl_root)

    assert [(item.requirement.qualified_name, item.reason) for item in missing] == [
        ("verl.config.InternalConfig", "symbol not found")
    ]


def test_contract_accepts_lazy_getattr_exports_declared_in_all(tmp_path):
    plugin_root = tmp_path / "plugin"
    verl_root = tmp_path / "upstream" / "verl"
    _write(plugin_root / "adapter.py", "from verl.engine import LazyEngine\n")
    _write(
        verl_root / "engine" / "__init__.py",
        '__all__ = ["LazyEngine"]\n\ndef __getattr__(name: str):\n    raise AttributeError(name)\n',
    )

    _requirements, missing = check_contract(plugin_root, verl_root)

    assert missing == []
