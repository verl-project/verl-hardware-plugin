# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Opt-in: use the shared TorchTitan >= 0.4 engine on NVIDIA GPUs. Nothing in this plugin imports this module.

    export VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin.accelerators.xpu.engines.torchtitan_v04.register_cuda

and then run verl with ``model_engine=torchtitan``. verl's stock engine keeps serving TorchTitan 0.3.x.
"""

from verl.workers.engine.base import EngineRegistry

from .engine import TorchTitanV04Engine


@EngineRegistry.register(model_type="language_model", backend="torchtitan", device="cuda", vendor="nvidia")
class TorchTitanCUDAV04EngineWithLMHead(TorchTitanV04Engine):
    """TorchTitan >= 0.4 engine with an LM head, for NVIDIA GPUs. Needs no device hook."""
