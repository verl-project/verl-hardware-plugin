# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Register Intel XPU components when imported."""

import importlib
import importlib.util
import logging
import os

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

try:
    from verl_hardware_plugin.accelerators.xpu.engines import fsdp_xpu  # noqa: F401
except Exception as exc:
    logger.debug("XPU FSDP engine registration failed: %s", exc)

try:
    from verl_hardware_plugin.accelerators.xpu.engines import megatron_xpu  # noqa: F401
except Exception as exc:
    logger.debug("XPU Megatron engine registration failed: %s", exc)

try:
    from verl_hardware_plugin.accelerators.xpu.engines import xccl_checkpoint_engine  # noqa: F401
except Exception as exc:
    logger.debug("XPU XCCL checkpoint engine registration failed: %s", exc)

try:
    from verl_hardware_plugin.accelerators.xpu.engines import veomni_xpu  # noqa: F401
except Exception as exc:
    logger.debug("XPU VeOmni engine registration failed: %s", exc)

# Exactly one TorchTitan engine registers for a given install: ``torchtitan_xpu`` (0.3.x) fails to import on 0.4+ and
# ``torchtitan_xpu_v04`` (>= 0.4, TrainingEngine) fails to import on 0.3.x. One failure is therefore normal and stays
# at debug level; if neither registers while TorchTitan is installed, ``model_engine=torchtitan`` would end with only
# "Unknown backend: torchtitan", so say why.
_torchtitan_errors = {}
for _name in ("torchtitan_xpu", "torchtitan_xpu_v04"):
    try:
        importlib.import_module(f"verl_hardware_plugin.accelerators.xpu.engines.{_name}")
    except Exception as exc:
        _torchtitan_errors[_name] = exc
        logger.debug("XPU TorchTitan engine %s registration failed: %s", _name, exc)
if len(_torchtitan_errors) == 2 and importlib.util.find_spec("torchtitan") is not None:
    logger.warning(
        "No XPU TorchTitan engine registered although torchtitan is installed (model_engine=torchtitan will fail "
        "with 'Unknown backend'). torchtitan_xpu (0.3.x): %r; torchtitan_xpu_v04 (>= 0.4): %r",
        _torchtitan_errors["torchtitan_xpu"],
        _torchtitan_errors["torchtitan_xpu_v04"],
    )
