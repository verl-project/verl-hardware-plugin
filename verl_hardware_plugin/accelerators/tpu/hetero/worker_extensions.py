# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""GPU sampler worker extension: the same ``load_weights_from_ray_registry`` RPC as the TPU workers, so
``ray-plasma-store`` syncs both. vLLM's ``load_weights`` does the name mapping and TP slicing."""

import gc
import logging
import os
import time

import torch

try:
    from verl.workers.rollout.vllm.utils.vllm_utils import vLLMColocateWorkerExtension
except ImportError:  # verl before the rollout package reorganization
    from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension

from verl_hardware_plugin.accelerators.tpu.weight_sync.ray_checkpoint_engine import (
    fetch_published_weights,
    iter_published_tensors,
)

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

GPU_SAMPLER_EXTENSION_CLS = "verl_hardware_plugin.accelerators.tpu.hetero.worker_extensions.GPUSamplerWorkerExtension"


class GPUSamplerWorkerExtension(vLLMColocateWorkerExtension):
    def load_weights_from_ray_registry(self, step_key: int) -> int:
        t0 = time.perf_counter()
        state_dict = fetch_published_weights(step_key)
        if state_dict is None:
            return 0
        count = 0

        def weights(payload):
            nonlocal count
            for name, tensor in iter_published_tensors(payload):
                count += 1
                yield name, tensor

        worker = self.worker if getattr(self, "worker", None) is not None else self
        model = worker.get_model() if hasattr(worker, "get_model") else worker.model_runner.model
        with torch.no_grad():
            model.load_weights(weights=weights(state_dict))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        del state_dict
        gc.collect()
        logger.info("GPU sampler: loaded %d tensors for step %s in %.2fs", count, step_key, time.perf_counter() - t0)
        return count
