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

from verl_hardware_plugin.accelerators.tpu.weight_sync.delta_sync import DELTA_META_KEY, is_delta_payload
from verl_hardware_plugin.accelerators.tpu.weight_sync.ray_checkpoint_engine import (
    fetch_published_weights,
    iter_published_tensors,
    load_weights_on_worker,
)

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

GPU_SAMPLER_EXTENSION_CLS = "verl_hardware_plugin.accelerators.tpu.hetero.worker_extensions.GPUSamplerWorkerExtension"


class GPUSamplerWorkerExtension(vLLMColocateWorkerExtension):
    def load_weights_from_ray_registry(self, step_key: int) -> int | dict:
        t0 = time.perf_counter()
        state_dict = fetch_published_weights(step_key)
        if state_dict is None:
            return 0
        worker = self.worker if getattr(self, "worker", None) is not None else self
        model = worker.get_model() if hasattr(worker, "get_model") else worker.model_runner.model
        if is_delta_payload(state_dict):
            rank_val = getattr(self, "rank", getattr(worker, "rank", int(os.environ.get("RANK", "0"))))
            target_dev = "cuda" if torch.cuda.is_available() else "cpu"
            result = load_weights_on_worker(model, state_dict, rank_val, target_device=target_dev, worker_state=self)
            del state_dict
            gc.collect()
            logger.info("GPU sampler: applied delta for step %s in %.2fs (%s)", step_key, time.perf_counter() - t0, result)
            return result

        count = 0

        def weights(payload):
            nonlocal count
            for name, tensor in iter_published_tensors(payload):
                count += 1
                yield name, tensor

        with torch.no_grad():
            model.load_weights(weights=weights(state_dict))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if isinstance(state_dict, dict) and DELTA_META_KEY in state_dict:
            self._delta_last_step = state_dict[DELTA_META_KEY].get("step")
        del state_dict
        gc.collect()
        logger.info("GPU sampler: loaded %d tensors for step %s in %.2fs", count, step_key, time.perf_counter() - t0)
        return count
