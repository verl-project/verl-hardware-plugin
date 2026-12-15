# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Mandatory real-stack smoke test in the Neuron dependency CI job."""

import importlib
import os

import pytest


def test_installed_neuron_engine_import():
    if os.environ.get("REQUIRE_NEURON_ENGINE_IMPORT") != "1":
        pytest.skip("Real Neuron dependencies are checked in the dependency CI job")
    # Deliberately not importorskip: missing or broken dependencies must fail CI.
    engine = importlib.import_module("verl_hardware_plugin.accelerators.neuron.engines.torchtitan_neuron")
    assert engine.TorchTitanNeuronEngineWithLMHead is not None
