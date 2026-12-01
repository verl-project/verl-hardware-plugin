# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Heterogeneous rollout and weight sync for verl: GPU and TPU samplers in one job.

Loaded automatically when ``VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin`` is set.
Select the trainer with ``trainer.v1.trainer_mode=hetero_sync`` and choose the
weight-sync backend via ``hetero.weight_sync_backend`` (``hetero-plasma`` or
``hetero-raiden``).

Only light, dependency-free registration runs at import time so TPU and GPU workers
that lack each other's runtime dependencies can still import the package safely.
"""

import logging
import os

logger = logging.getLogger(__name__)


def _register() -> None:
    try:
        from verl_hardware_plugin.accelerators.tpu.hetero import weight_sync  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment dependent
        logger.debug("verl hetero weight_sync registration skipped: %s", exc)
    if os.environ.get("VERL_HETERO_SKIP_TRAINER_REGISTRATION", "0") != "1":
        try:
            from verl_hardware_plugin.accelerators.tpu.hetero import trainer  # noqa: F401
        except Exception as exc:  # pragma: no cover - environment dependent
            logger.debug("verl hetero trainer registration skipped: %s", exc)


_register()
