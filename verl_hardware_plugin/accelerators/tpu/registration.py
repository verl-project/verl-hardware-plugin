# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Register Google TPU components and lazy rollout hooks when imported."""

import logging
import os

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

try:
    from verl_hardware_plugin.accelerators.tpu.engines import torchtitan_tpu  # noqa: F401
except Exception as exc:
    logger.debug("TPU TorchTitan engine registration failed: %s", exc)

try:
    from verl_hardware_plugin.accelerators.tpu.weight_sync import ray_checkpoint_engine  # noqa: F401
except Exception as exc:
    logger.debug("TPU ray-plasma-store checkpoint engine registration failed: %s", exc)

try:
    from verl_hardware_plugin.accelerators.tpu.weight_sync import tpu_sync_checkpoint_engine  # noqa: F401
except Exception as exc:
    logger.debug("TPU tpu-sync checkpoint engine registration failed: %s", exc)

try:
    from verl_hardware_plugin.accelerators.tpu.hetero import trainer  # noqa: F401
except Exception as exc:
    logger.debug("hetero_sync trainer registration failed: %s", exc)

try:
    # engine_kwargs.tpu.precompile_train_step: the trainer worker method (see engines/train_step_precompile.py).
    from verl_hardware_plugin.accelerators.tpu.engines import train_step_precompile

    train_step_precompile.register_worker_method()
except Exception as exc:
    logger.debug("TPU trainer precompile worker method registration failed: %s", exc)


def register_rollout() -> None:
    """Keep upstream vLLM and SGLang loaders on non-TPU devices without importing them eagerly."""
    from verl.workers.rollout.replica import RolloutReplicaRegistry

    if "vllm" in RolloutReplicaRegistry._registry:
        wrapped_vllm = RolloutReplicaRegistry._registry["vllm"]

        def _load_vllm() -> type:
            from verl.utils.distributed.device import get_resource_name

            if get_resource_name() == "TPU":
                from verl_hardware_plugin.accelerators.tpu.rollout.tpu_vllm import TPUvLLMReplica

                return TPUvLLMReplica
            return wrapped_vllm()

        try:
            RolloutReplicaRegistry.register("vllm", _load_vllm)
        except Exception as exc:
            logger.debug("TPU vLLM rollout registration failed: %s", exc)

    if "sglang" in RolloutReplicaRegistry._registry:
        wrapped_sglang = RolloutReplicaRegistry._registry["sglang"]

        def _load_sglang() -> type:
            from verl.utils.distributed.device import get_resource_name

            if get_resource_name() == "TPU":
                # Run upstream's loader first so its mock_vllm shims are installed when vLLM is absent.
                wrapped_sglang()
                from verl_hardware_plugin.accelerators.tpu.rollout.tpu_sglang import TPUSGLangReplica

                return TPUSGLangReplica
            return wrapped_sglang()

        try:
            RolloutReplicaRegistry.register("sglang", _load_sglang)
        except Exception as exc:
            logger.debug("TPU SGLang rollout registration failed: %s", exc)


try:
    register_rollout()
except Exception as exc:
    logger.debug("TPU rollout registration failed: %s", exc)

try:
    from verl_hardware_plugin.accelerators.tpu.patches import agent_actor_pool_patch

    agent_actor_pool_patch.apply()
except Exception as exc:
    logger.debug("TPU agent actor pool patch failed: %s", exc)

try:
    from verl_hardware_plugin.accelerators.tpu.patches import sandbox_turn1_overlap_patch

    sandbox_turn1_overlap_patch.apply()
except Exception as exc:
    logger.debug("TPU sandbox Turn-1 overlap patch failed: %s", exc)
