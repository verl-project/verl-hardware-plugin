# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Tests for the explicit, fail-closed Neuron install-time adaptation."""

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
