# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""CUDA (GPU) trainer side of the ``tpu-sync`` weight sync; everything else is shared with the TPU trainer.

* ``CudaHostStagedSynchronizer``: a host-only tpu-sync ``WeightSynchronizer`` with pinned host buffers that
  ``stage()`` fills from CUDA with async D2H copies. The transfer reads host memory (``skip_d2h``) and the rollout
  hosts retile for TPU (``skip_tiling=False``).
* ``apply_fsdp_engine_hooks`` (``VERL_TPU_SYNC_GPU_LOCAL_SHARDS=1``, required for CUDA trainers): verl's FSDP2 engine
  returns ``TrainerWeights``, so each rank registers its local ``Shard(0)`` blocks. With full tensors on every rank
  the controller plans from one rank and the others fail with "Missing cached push schedule proto".

The host-only synchronizer uses ``WeightSynchronizer.test_only_create_cpu_instance`` until tpu-sync supports CUDA.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# Off by default: the hook changes what verl's FSDP engine returns for every checkpoint backend.
GPU_LOCAL_SHARDS_ENV = "VERL_TPU_SYNC_GPU_LOCAL_SHARDS"


def is_cuda_tensor(t: Any) -> bool:
    local = t.to_local() if hasattr(t, "to_local") else t
    return isinstance(local, torch.Tensor) and local.device.type == "cuda"


def cuda_trainer_device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


class CudaHostStagedSynchronizer:
    """Host-only tpu-sync ``WeightSynchronizer`` with one pinned host buffer per tensor (``nbytes``, in order)."""

    def __init__(self, nbytes: list[int], *, rank: int, parallelism: int, bind_ip: str) -> None:
        from tpu_sync.api.torch.weight_synchronizer import WeightSynchronizer

        self.nbytes = list(nbytes)
        self.ws = WeightSynchronizer.test_only_create_cpu_instance(
            num_layers=len(self.nbytes),
            num_shards=1,
            slice_byte_size=self.nbytes,
            local_port=0,
            listener_port=0,
            parallelism=parallelism,
            bind_ip=bind_ip,
            global_shard_indices=[rank],
        )
        self.host_buffers = [self.ws.get_host_buffer(i, 0) for i in range(len(self.nbytes))]
        for buf, n in zip(self.host_buffers, self.nbytes, strict=True):
            if buf.numel() < n:
                raise RuntimeError(f"tpu-sync host buffer of {buf.numel()} bytes is smaller than the tensor ({n})")
        self._cudart = torch.cuda.cudart()
        self._pinned: list[int] = []
        for buf in self.host_buffers:
            err = self._cudart.cudaHostRegister(buf.data_ptr(), buf.numel(), 0)
            if int(getattr(err, "value", err)) == 0:
                self._pinned.append(buf.data_ptr())
            else:
                logger.warning(f"cudaHostRegister failed ({err}); D2H copies into this buffer will be synchronous")
        self.stream = torch.cuda.Stream()

    @property
    def local_port(self) -> int:
        return self.ws.local_port

    @property
    def listener_port(self) -> int:
        return self.ws.listener_port

    @torch.no_grad()
    def stage(self, tensors: list[torch.Tensor]) -> float:
        """Copies ``tensors`` (CUDA, contiguous, registration order) into the host buffers; returns seconds."""
        if len(tensors) != len(self.host_buffers):
            raise ValueError(f"expected {len(self.host_buffers)} tensors, got {len(tensors)}")
        t0 = time.perf_counter()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for t, buf, n in zip(tensors, self.host_buffers, self.nbytes, strict=True):
                src = t.contiguous().reshape(-1).view(torch.uint8)
                if src.numel() != n:
                    raise ValueError(f"tensor of {src.numel()} bytes does not match its registered size {n}")
                buf[:n].copy_(src, non_blocking=True)
        self.stream.synchronize()
        return time.perf_counter() - t0

    def close(self) -> None:
        for ptr in self._pinned:
            try:
                self._cudart.cudaHostUnregister(ptr)
            except Exception as e:  # pragma: no cover - best effort
                logger.debug(f"cudaHostUnregister failed: {e}")
        self._pinned = []
        self.host_buffers = []
        self.ws = None


def fsdp_trainer_weights(engine: Any) -> Any:
    """``TrainerWeights`` over an FSDP2 engine's HF-named parameters (local ``Shard(0)`` blocks for tpu-sync)."""
    from verl_hardware_plugin.accelerators.tpu.engines.weight_export import TrainerWeights

    try:
        from verl.utils.tensor.model import convert_weight_keys
    except ImportError:  # verl before the verl.utils reorganization
        from verl.utils.model import convert_weight_keys

    module = engine.module
    params = convert_weight_keys(module.state_dict(), getattr(module, "_fsdp_wrapped_module", module))
    return TrainerWeights(dict(params), [], device=cuda_trainer_device())


def _local_export_supported(engine: Any) -> tuple[bool, str]:
    try:
        from verl.workers.engine.fsdp.utils.fsdp_utils import fsdp_version
    except ImportError:  # verl before the verl.utils reorganization
        from verl.utils.fsdp_utils import fsdp_version

    module = engine.module
    if fsdp_version(module) != 2:
        return False, "not FSDP2"
    if hasattr(getattr(module, "_fsdp_wrapped_module", module), "peft_config"):
        return False, "LoRA"
    if getattr(engine, "_uses_fsdp2_cpu_offload_policy", False) or getattr(engine, "_is_offload_param", False):
        return False, "parameter offload"
    model_type = getattr(getattr(engine.model_config, "hf_config", None), "model_type", "")
    if "moe" in str(model_type):
        # The expert-stack wire format is not wired up yet.
        return False, f"MoE model_type={model_type}"
    return True, ""


def apply_fsdp_engine_hooks() -> None:
    """With ``VERL_TPU_SYNC_GPU_LOCAL_SHARDS=1``, ``FSDPEngine.get_per_tensor_param`` returns ``TrainerWeights`` on
    CUDA when the layout allows it. Idempotent."""
    if os.environ.get(GPU_LOCAL_SHARDS_ENV, "0") != "1":
        return
    try:
        from verl.workers.engine.fsdp import transformer_impl
    except Exception as e:  # pragma: no cover - verl without the FSDP engine
        logger.debug(f"FSDP engine not importable, skipping the tpu-sync GPU export hook: {e}")
        return
    engine_cls = getattr(transformer_impl, "FSDPEngine", None)
    if engine_cls is None or getattr(engine_cls, "_tpu_sync_gpu_export_patched", False):
        return
    original = engine_cls.get_per_tensor_param

    def get_per_tensor_param(self, *args, **kwargs):
        if torch.cuda.is_available():
            ok, reason = _local_export_supported(self)
            if ok:
                return fsdp_trainer_weights(self), None
            if not getattr(self, "_tpu_sync_gpu_export_warned", False):
                logger.info(f"tpu-sync GPU export: keeping verl's full-tensor export ({reason})")
                self._tpu_sync_gpu_export_warned = True
        return original(self, *args, **kwargs)

    engine_cls.get_per_tensor_param = get_per_tensor_param
    engine_cls._tpu_sync_gpu_export_patched = True


def host_staged_skip_tiling(num_variables: int) -> dict[int, bool]:
    """Host-staged CUDA bytes are row-major, so the rollout hosts must retile every variable for TPU."""
    return {i: False for i in range(num_variables)}


def optional_cuda_device(tensors: list[tuple[str, Any]]) -> Optional[torch.device]:
    """The CUDA device of the trainer tensors, or ``None`` (TPU trainer)."""
    for _, t in tensors:
        if t is not None and is_cuda_tensor(t):
            local = t.to_local() if hasattr(t, "to_local") else t
            return local.device
    return None
