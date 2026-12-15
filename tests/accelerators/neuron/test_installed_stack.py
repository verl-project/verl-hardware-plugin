# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Mandatory real-stack smoke test in the Neuron dependency CI job."""

import importlib
import os

import pytest


def test_worker_setup_wraps_installed_verl_initializers_once(monkeypatch):
    from verl_hardware_plugin.accelerators.neuron.runtime import install_worker_setup

    # Exercise the actual import sites used by verl workers in the release and main CI jobs.
    owner = importlib.import_module("verl.utils.distributed")
    if hasattr(owner, "__path__"):
        owner = importlib.import_module("verl.utils.distributed.distributed")

    def initialize():
        return "initialized"

    names = ("initialize_global_process_group", "initialize_global_process_group_ray")
    for name in names:
        monkeypatch.setattr(owner, name, initialize)
    install_worker_setup()
    wrapped = [getattr(owner, name) for name in names]
    install_worker_setup()
    for name, wrapper in zip(names, wrapped, strict=True):
        assert wrapper.__wrapped__ is initialize
        assert getattr(owner, name) is wrapper


def test_installed_neuron_engine_import():
    if os.environ.get("REQUIRE_NEURON_ENGINE_IMPORT") != "1":
        pytest.skip("Real Neuron dependencies are checked in the dependency CI job")
    # Deliberately not importorskip: missing or broken dependencies must fail CI.
    engine = importlib.import_module("verl_hardware_plugin.accelerators.neuron.engines.torchtitan_neuron")
    assert engine.TorchTitanNeuronEngineWithLMHead is not None
