# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""``tpu-sync`` checkpoint engine: peer-to-peer weight sync between TPU slices with tpu-sync.

The ``ray-plasma-store`` checkpoint engine stages the whole model through Ray's object store. ``tpu-sync`` instead
moves the weights over the network from the trainer chips to the rollout chips with the tpu-sync transfer
library (``tpu-sync-torch``, https://github.com/google/tpu-sync). Every trainer rank registers its local FSDP
shard of each weight (tensors that are not split evenly on dim 0 are gathered and registered full), and each
rollout chip receives only its vLLM tensor-parallel shard; the controller reshards in between::

     [Trainer slice: FSDP ranks]                       [Rollout slice: vLLM TP workers]
    +--------------------------------------+           +--------------------------------------+
    | TPUSyncCheckpointEngine.send_weights |           | vLLMTPUSyncWorkerExtension           |
    |  - bind local FSDP shards to a       |           |  - init_tpu_sync_on_worker:          |
    |    WeightSynchronizer                |           |    allocate TP-sharded receive       |
    |  - register "trainer/<rank>"         |           |    buffers, register "sampler/<rank>"|
    +------------------+-------------------+           |  - install_tpu_sync_weights: H2D and |
                       |                               |    fuse into vLLM's parameters       |
                       +-- host-to-host, resharded --->+--------------------------------------+
                                     ^
                     [Driver: update_tpu_sync_weights + tpu-sync controller]

``update_tpu_sync_weights`` runs on the driver in place of ``CheckpointEngineManager.update_weights``
(see ``apply_checkpoint_engine_manager_hooks`` in ``weight_sync_backends.py``). Trainer and rollout
processes find the controller, and the tensor shapes, through the job's ``TpuSyncRendezvous`` actor
(``tpu_sync_rendezvous.py``).

Security: the controller and the WeightSynchronizer endpoints accept unauthenticated connections and
carry model weights in the clear. Run them only on a trusted cluster network.
"""

import asyncio
import concurrent.futures
import gc
import logging
import os
import threading
import time
from collections.abc import Iterable
from typing import Any, Optional

import ray
import torch

from verl.checkpoint_engine.base import CheckpointEngine, CheckpointEngineRegistry
from verl_hardware_plugin.accelerators.tpu.device_api import tpu_synchronize
from verl_hardware_plugin.accelerators.tpu.engines.weight_export import TrainerWeights
from verl_hardware_plugin.accelerators.tpu.options import TPU_SYNC_DEFAULT_PARALLELISM, get_tpu_sync_options
from verl_hardware_plugin.accelerators.tpu.profilers import timeline
from verl_hardware_plugin.accelerators.tpu.rollout.keep_kv_errors import (
    KeepKVUnsupportedError,
    prefix_cache_salting_enabled,
)
from verl_hardware_plugin.accelerators.tpu.weight_sync import gpu_trainer, tpu_sync_api
from verl_hardware_plugin.accelerators.tpu.weight_sync.rollout_replicas import (
    refresh_rollout_replicas,
    remove_from_load_balancer,
    rollout_pool,
    rollout_replicas,
)
from verl_hardware_plugin.accelerators.tpu.weight_sync.tpu_sync_parity import (
    TPUSyncParityError,
    post_trainer_stats,
    report_exact_parity,
    verify_rollout_parity,
)
from verl_hardware_plugin.accelerators.tpu.weight_sync.tpu_sync_rendezvous import (
    create_tpu_sync_rendezvous,
    get_tpu_sync_rendezvous,
)
from verl_hardware_plugin.accelerators.tpu.weight_sync.vllm_layout import (
    VllmLayoutError,
    VllmParam,
    build_vllm_layout_export,
)
from verl_hardware_plugin.accelerators.tpu.weight_sync.weight_sync_backends import (
    TPU_SYNC_BACKEND,
    apply_checkpoint_engine_manager_hooks,
)

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# How long the driver waits for every trainer and rollout worker to register with the controller.
TPU_SYNC_REGISTRATION_TIMEOUT_S = 60.0
# How long the driver waits for one rollout replica to answer a weight-sync RPC (init, abort, install, set_global_steps,
# resume) before it drops the replica for the rest of the run. Without a bound, one rollout host that stops answering
# (a hung or dead vLLM engine) keeps every replica paused and the trainer waiting for samples forever.
TPU_SYNC_REPLICA_RPC_TIMEOUT_S = float(os.getenv("VERL_TPU_SYNC_REPLICA_RPC_TIMEOUT_S", "300"))
# How long the driver waits for a weight transfer whose plan is already cached (every sync after the first; about a
# minute for Qwen3.5-397B to 128 replicas) before failing the step. A rollout host that is gone entirely (not just its
# vLLM engine) can leave the transfer waiting forever; failing loudly beats a silent hang. The first transfer of a run
# also plans the reshard (tens of minutes at scale, partly blocking the driver), so it is not bounded.
TPU_SYNC_TRANSFER_TIMEOUT_S = float(os.getenv("VERL_TPU_SYNC_TRANSFER_TIMEOUT_S", "1800"))
# tpu-sync reads and writes device buffers in place, so the tensors it is given must live on this device.
TPU_SYNC_DEVICE = "tpu"
# Set in the metrics a trainer rank returns from send_weights when it staged its weights in host memory itself
# (set_stage_d2h) and unbound them, so the transfer must not read them from the device (skip_d2h).
STAGED_D2H_METRIC = "tpu-sync/trainer_staged_d2h"
# Returned by a CUDA trainer rank, which stages its weights in host memory itself: the transfer reads host memory and
# the rollout retiles. Unlike STAGED_D2H_METRIC, the sync still finishes before send_weights returns.
HOST_STAGED_METRIC = "tpu-sync/trainer_host_staged"
TRAINER_D2H_METRIC = "timing_s/tpu-sync/trainer_d2h"
RECEIVE_INTO_VLLM_METRIC = "tpu-sync/trainer_receive_into_vllm"


def create_torch_weight_synchronizer(
    device_tensors: list[list[torch.Tensor]],
    local_port: int = 0,
    parallelism: int = TPU_SYNC_DEFAULT_PARALLELISM,
    listener_port: int = 0,
    bind_ip: Optional[str] = None,
) -> Any:
    """Creates a tpu_sync ``WeightSynchronizer`` over ``device_tensors``.

    Leave ``bind_ip`` unset: tpu-sync then serves on every data NIC of the host (the NICs with jumbo frames, e.g.
    the extra high-bandwidth NICs of a TPU VM) and reports them in ``get_local_endpoints()``. Passing an IP pins
    the transfer to that one NIC, typically the host's default NIC, which is slower.
    """
    from tpu_sync.api.torch.weight_synchronizer import WeightSynchronizer

    return WeightSynchronizer(
        device_tensors,
        local_port=local_port,
        parallelism=parallelism,
        listener_port=listener_port,
        bind_ip=bind_ip,
        unsafe_skip_buffer_lock=True,
        auto_h2d=False,
    )


_UNROUTABLE_HOSTS = ("", "0.0.0.0", "::", "127.0.0.1", "::1", "localhost")


def data_plane_address(ws: Any, fallback_ip: str, index: int) -> str:
    """The ``host:port`` that peers should send this process's weights to (the address registered as its shard).

    tpu-sync reports one endpoint per data NIC it listens on (``WeightSynchronizer.get_local_endpoints()``). Each
    process registers a single endpoint, so the processes of one host take the NICs in turn by ``index`` (e.g. its
    rank): with two data NICs, half of the host's processes receive and send on each. Without a usable endpoint
    (an older tpu-sync, or a host with no data NIC) this is ``fallback_ip:local_port``.
    """
    endpoints: list[str] = []
    get_local_endpoints = getattr(ws, "get_local_endpoints", None)
    if callable(get_local_endpoints):
        try:
            reported = get_local_endpoints() or []
        except Exception as e:
            logger.warning(f"tpu-sync: get_local_endpoints() failed, registering {fallback_ip}: {e}")
            reported = []
        for endpoint in reported:
            address = str(endpoint.get("endpoint", "")) if hasattr(endpoint, "get") else ""
            host, _, port = address.rpartition(":")
            if host.strip("[]") in _UNROUTABLE_HOSTS or not port.isdigit():
                continue
            if address not in endpoints:
                endpoints.append(address)
    if not endpoints:
        return f"{fallback_ip}:{ws.local_port}"
    return endpoints[index % len(endpoints)]


def _trainer_synchronize() -> None:
    """Waits for the trainer's pending device work (TPU or CUDA)."""
    from verl_hardware_plugin.accelerators.tpu.device_api import accelerator_is_tpu

    if not accelerator_is_tpu() and torch.cuda.is_available():
        torch.cuda.synchronize()
        return
    tpu_synchronize(strict=True)


def _d2h_returns_future() -> bool:
    """Whether the installed ``tpu-sync-torch`` returns a future from ``WeightSynchronizer.d2h()``.

    Only then can ``send_weights`` wait for its own D2H and unbind the weights while the transfer reads host memory.
    """
    try:
        from tpu_sync.api.torch import weight_synchronizer
    except ImportError:
        return False
    return hasattr(weight_synchronizer, "RaidenFuture")


def _unwrap_tensor(t: Any) -> Any:
    """Extract the raw underlying local tensor from nn.Parameter or DTensor wrappers."""
    t = t.to_local().data if hasattr(t, "to_local") else (t.data if hasattr(t, "data") else t)
    return t


def filter_tied_embeddings(
    named_items: Iterable[tuple[str, Any]], tie_word_embeddings: bool = True
) -> list[tuple[str, Any]]:
    """Drop ``lm_head.weight`` from the weights to send when it is tied to the input embedding.

    For tied models (``tie_word_embeddings=True``, e.g. Qwen3-0.6B / 4B), ``lm_head.weight`` is the same
    tensor as ``embed_tokens.weight``, so it is not sent; the sampler copies ``embed_tokens`` into its
    ``lm_head`` after receiving the weights.

    For untied models (``tie_word_embeddings=False``, e.g. Qwen3-8B and larger), ``lm_head.weight`` is a
    separate trained weight and is kept. Dropping it would leave the sampler with a wrong ``lm_head``
    (stale, or overwritten with ``embed_tokens``).

    Args:
        named_items: ``(name, tensor)`` pairs in HF naming.
        tie_word_embeddings: ``hf_config.tie_word_embeddings`` of the trained model.

    Returns:
        The ``(name, tensor)`` pairs to send.
    """
    items = list(named_items)
    has_embed = any("embed_tokens" in k or "tok_embeddings" in k for k, _ in items)
    if has_embed and tie_word_embeddings:
        items = [(k, v) for k, v in items if not (k == "lm_head.weight" or k.endswith(".lm_head.weight"))]
    return items


def validate_and_sanitize_tensors(
    named_tensors: Iterable[tuple[str, Any]],
    device: Optional[torch.device] = None,
) -> list[tuple[str, torch.Tensor]]:
    """Validate and sanitize tensors for zero-copy DMA registration with tpu-sync.

    Performs physical memory validation:
    1. Drops None, non-tensor objects, zero-element tensors, and unallocated meta tensors.
    2. Unwraps DTensor/nn.Parameter to local tensor buffers.
    3. Ensures tensors physically reside on ``device`` (TPU HBM by default).
    4. Guarantees memory contiguity (contiguous buffers) required for direct DMA.
    """
    if device is None:
        device = torch.device(TPU_SYNC_DEVICE)

    sanitized = []
    for item in named_tensors:
        name, p = item[0], item[1]
        if p is None:
            continue
        t = _unwrap_tensor(p)
        if not isinstance(t, torch.Tensor):
            continue

        # Skip 0-element tensors and unallocated meta tensors (prevents C++ nullptr faults)
        if t.numel() == 0 or getattr(t, "is_meta", False):
            continue

        # Ensure the tensor physically resides in device memory
        if t.device.type != device.type:
            try:
                t = t.to(device)
            except Exception as e:
                logger.warning(f"Could not move {name} to {device}: {e}")
                continue

        # Ensure contiguous memory layout (required for direct DMA pointer calculation)
        if not t.is_contiguous():
            t = t.contiguous()
        # tpu-sync transfers whole device buffers, so a view into a larger buffer (e.g. a slice of a fused or
        # all-gathered tensor) needs its own storage.
        if t._base is not None or t.storage_offset() != 0:
            t = t.clone()

        sanitized.append((name, t))

    return sanitized


def setup_tpu_sync_controller() -> tuple[Any, Any, str, Any, str]:
    """Start a tpu-sync controller server in this process and publish its address in the job's rendezvous actor.

    Returns:
        ``(controller, server, "host:port", rendezvous, rendezvous_name)``. The caller must keep ``server`` and
        ``rendezvous`` referenced while syncing (the rendezvous actor is not detached: Ray destroys it once no
        handle to it is left), and passes the address to the rollout workers.
    """
    # TODO(security): the controller (like the WeightSynchronizer endpoints) accepts unauthenticated
    # connections. Add authentication once tpu_sync supports it; until then it must only be reachable
    # from the cluster's trusted network.
    controller, server = tpu_sync_api.new_controller_server()
    port = server.start()
    ip = ray.util.get_node_ip_address().strip("[]")
    address = f"{ip}:{port}"
    logger.info(f"tpu-sync controller server started on the driver: {address}")

    try:
        # This job's own rendezvous actor: other jobs on the cluster have theirs, and it ends with this job.
        rendezvous, rendezvous_name = create_tpu_sync_rendezvous()
        ray.get(rendezvous.set_controller_address.remote(address))
        logger.info(f"Stored the tpu-sync controller address ({address}) in {rendezvous_name}")
    except Exception as reg_err:
        raise RuntimeError(
            f"Failed to store the tpu-sync controller address ({address}) in the tpu-sync rendezvous: {reg_err}"
        ) from reg_err
    return controller, server, address, rendezvous, rendezvous_name


@CheckpointEngineRegistry.register(TPU_SYNC_BACKEND)
class TPUSyncCheckpointEngine(CheckpointEngine):
    """Trainer-side ``tpu-sync`` engine: exposes this rank's weights to the controller-driven tpu-sync P2P transfer.

    Engine kwargs (``actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.tpu-sync``):

    * ``parallelism`` (default 8): parallel transfer streams per worker.
    * ``group_size`` (default 16, read by the driver): consecutive tensors the controller plans and schedules as
      one stage of the transfer.
    * ``verify_parity`` (default ``off``): ``norm`` posts weight norms after every sync so the driver can check
      that the rollout received the trainer's weights; ``exact`` has the rollout workers compare the step-0 sync
      bit for bit with the checkpoint vLLM loaded (trainer ranks do nothing for it); ``all`` runs both. A failed
      check raises ``TPUSyncParityError`` on the driver, before generation resumes.
    * ``tie_word_embeddings`` (default unset): whether ``lm_head`` is tied to the input embedding, so it
      need not be sent. Unset sends ``lm_head``, which is correct for tied and untied models alike.
    * ``release_buffers_after_sync`` (default True): free the bound send tensors after every transfer
      (``release_sync_buffers``) instead of keeping them resident until the next sync. The deprecated
      environment variable ``VERL_TPU_SYNC_RELEASE_BUFFERS`` still overrides it, with a warning.
    * ``keep_kv_across_sync`` (default False, read by the driver): pause the rollout in vLLM's ``keep`` mode for
      the install, keeping the in-flight requests and their KV cache, instead of aborting them and resetting the
      prefix cache. Needs vLLM >= 0.32; falls back to aborting if a replica cannot pause that way.

    The options are parsed by ``options.get_tpu_sync_options`` (``TPUSyncOptions``); unknown keys are an error.
    """

    def __init__(self, bucket_size: int = 0, is_master: bool = False, **kwargs: Any) -> None:
        # CheckpointEngine defines no __init__ (object.__init__ takes no arguments).
        self.bucket_size = bucket_size
        self.is_master = is_master
        # verl passes checkpoint_engine.engine_kwargs.<backend> here; parsed (and validated) in one place.
        options = get_tpu_sync_options(kwargs)
        self.parallelism = options.parallelism
        # Trainer ranks only post norm stats; the exact check runs on the rollout workers.
        self.verify_parity = options.verify_norms
        self.tie_word_embeddings = options.tie_word_embeddings
        # The synchronizer pins the device buffers of every bound tensor (a bf16 copy of this rank's weights), so
        # dropping the Python references alone frees nothing. On by default so the trainer keeps that HBM headroom
        # between syncs; opt out with engine_kwargs.tpu-sync.release_buffers_after_sync=False.
        self.release_buffers_after_sync = options.release_buffers_after_sync
        # Export in vLLM's layout so the rollout receives straight into its parameters (weight_sync/vllm_layout.py).
        # One of ReceiveIntoVllmMode.MODES ("auto", "on", "off"); _effective_receive_into_vllm caches the resolved
        # choice after the first sync so an "auto" fallback does not retry on every step.
        self.receive_into_vllm = options.receive_into_vllm
        self._effective_receive_into_vllm: Optional[bool] = False if self.receive_into_vllm == "off" else None
        self._vllm_params: Optional[dict[str, VllmParam]] = None
        self._vllm_tp_size: Optional[int] = None
        self._cached_vllm_params: Optional[dict[str, Any]] = None
        self._vllm_params_fetched: bool = False
        if torch.distributed.is_initialized():
            self.rank = torch.distributed.get_rank()
        else:
            self.rank = int(os.environ.get("RANK", "0"))

        self._registry: Any = None
        self._controller_addr: Optional[str] = None
        self._trainer_tpu_sync_ws: Any = None
        # (name, shape, dtype, shard) of the tensors the live synchronizer was created and registered with; a later
        # send_weights with the same signature rebinds instead of re-creating it.
        self._registered_signature: Optional[list[tuple]] = None
        # name -> (num_shards, shard_index) for the tensors of the last send_weights sent as a local shard, and the
        # dim they are sharded on (0, or 1 for a tensor exported transposed in vLLM's layout).
        self._shard_info: dict[str, tuple[int, int]] = {}
        self._shard_dims: dict[str, int] = {}
        # Keeps the bound device buffers alive until release_sync_buffers (the controller-driven push reads
        # them after send_weights returns).
        self._bound_tensors: Optional[list[torch.Tensor]] = None
        self._warned_no_unbind = False
        # Set by the driver (set_stage_d2h) when the next transfers may read this rank's weights from host memory.
        self._stage_d2h = False
        # CUDA trainer only (gpu_trainer.py).
        self._host_staging: Optional[gpu_trainer.CudaHostStagedSynchronizer] = None

    def set_stage_d2h(self, enabled: bool) -> None:
        """Whether ``send_weights`` copies the weights to host memory itself and unbinds them before returning.

        The driver enables it with ``return_after_d2h`` once a transfer to the current rollout topology has
        completed: from then on the transfer reads this rank's host staging buffers (``skip_d2h``), so the
        device buffers are free (and training can go on) as soon as the device-to-host copy is done.
        """
        self._stage_d2h = bool(enabled)

    @property
    def registry(self) -> Any:
        """This job's ``TpuSyncRendezvous`` actor, looked up on first use (the driver creates it before any sync)."""
        if self._registry is None:
            self._registry = get_tpu_sync_rendezvous()
        return self._registry

    async def _get_published_vllm_params(self) -> Optional[dict[str, Any]]:
        """Fetches and caches the rollout's ``describe_vllm_params`` payload from the rendezvous once."""
        if not self._vllm_params_fetched:
            if hasattr(self.registry, "get_vllm_params"):
                self._cached_vllm_params = await self.registry.get_vllm_params.remote()
            self._vllm_params_fetched = True
        return self._cached_vllm_params

    def prepare(self) -> dict:
        return {}

    @classmethod
    def build_topology(cls, actor_wg_world_size: int, rollout_world_size: int, metadata: list[dict]):
        return {}, {}

    def init_process_group(self, **kwargs: Any) -> None:
        pass

    def finalize(self) -> None:
        self._close_synchronizer()

    def _close_synchronizer(self) -> None:
        ws, self._trainer_tpu_sync_ws = self._trainer_tpu_sync_ws, None
        self._registered_signature = None
        self._bound_tensors = None
        staging, self._host_staging = self._host_staging, None
        if staging is not None:
            staging.close()
            return
        close = getattr(ws, "close", None)
        if close is not None:
            try:
                close()
            except Exception as e:
                logger.debug(f"Trainer Rank {self.rank}: closing the WeightSynchronizer failed: {e}")

    async def send_weights(self, weights: Any, global_steps: Optional[int] = None) -> dict[str, float]:
        """Bind this rank's weights to its WeightSynchronizer and register them with the controller.

        Args:
            weights: What the training engine's ``get_per_tensor_param`` returned. When it has ``local_shards()``
                (``TrainerWeights``), every FSDP shard that method recognizes is registered as this rank's block of
                the full tensor and tpu-sync reshards the blocks for the rollout, so the trainer never gathers them;
                the remaining tensors arrive full. Otherwise an iterable (or dict) of ``(hf_name, tensor)`` pairs
                holding the full weights on every rank.
            global_steps: Trainer step of these weights.

        The transfer itself, including the device-to-host copy, is driven by the controller after this returns,
        so the bound tensors are kept until ``release_sync_buffers``. The synchronizer is created and registered
        on the first sync and reused (rebound through ``bind_weights``) afterwards as long as the tensor names,
        shapes, dtypes and shard layout do not change. With ``set_stage_d2h`` and a reused synchronizer, this
        rank copies its weights to host memory itself and unbinds them before returning instead.

        Returns:
            ``{STAGED_D2H_METRIC: 1.0, TRAINER_D2H_METRIC: seconds}`` when this rank staged its weights in host
            memory and unbound them, else ``{}``.
        """
        step_key = global_steps if global_steps is not None else 0
        timeline_lane = timeline.trainer_lane()
        t_start = time.time()
        logger.info(f"TPUSyncCheckpointEngine: [Step {step_key}] Start send_weights...")
        _trainer_synchronize()

        # Materialize weights in a single pass and filter tied embeddings
        if isinstance(weights, TrainerWeights):
            if weights.needs_moe_quant_probe:
                published_vllm = await self._get_published_vllm_params()
                weights.configure_moe_wire(published_vllm)
            exported = list(weights.local_shards())
            shard_info = {name: shard for name, _, shard in exported if shard is not None}
            named_weights = [(name, tensor) for name, tensor, _ in exported]
            del exported
        else:
            shard_info = {}
            named_weights = weights.items() if hasattr(weights, "items") else weights
        named_weights = filter_tied_embeddings(named_weights, tie_word_embeddings=bool(self.tie_word_embeddings))

        # Trainer sends pure canonical un-fused model weights directly
        unfused_weights = {k: _unwrap_tensor(v) for k, v in named_weights}

        sorted_weights = sorted(unfused_weights.items(), key=lambda x: x[0])
        cuda_device = gpu_trainer.optional_cuda_device(sorted_weights)
        target_device = cuda_device if cuda_device is not None else torch.device(TPU_SYNC_DEVICE)
        valid_weights = validate_and_sanitize_tensors(sorted_weights, device=target_device)
        self._shard_info = {name: shard_info[name] for name, _ in valid_weights if name in shard_info}
        self._shard_dims = {}
        if self._effective_receive_into_vllm is not False:
            exported_vllm = await self._maybe_export_in_vllm_layout(valid_weights)
            if exported_vllm is not None:
                valid_weights = exported_vllm

        _trainer_synchronize()
        t_gathered = time.time()

        # Reuse the synchronizer when the tensor signature is unchanged: rebinding keeps the pinned host staging
        # buffers, listener threads and controller registration, and only swaps the device buffers the D2H reads
        # from (release_sync_buffers unbinds them between syncs). Re-creating it every sync re-allocates, pins
        # and first-touches a model-sized host buffer per rank and re-registers with the controller.
        signature = [
            (name, tuple(t.shape), t.dtype, self._shard_info.get(name), self._shard_dims.get(name, 0))
            for name, t in valid_weights
        ]
        rebound = self._trainer_tpu_sync_ws is not None and signature == self._registered_signature
        if cuda_device is not None:
            # tpu-sync cannot bind CUDA buffers: copy into the pinned host buffers on every sync.
            if not rebound:
                await self._create_and_register(valid_weights, host_staged=True)
                self._registered_signature = signature
            assert self._host_staging is not None
            t_d2h = await asyncio.to_thread(self._host_staging.stage, [t for _, t in valid_weights])
            cuda_metrics = {HOST_STAGED_METRIC: 1.0, TRAINER_D2H_METRIC: t_d2h}
            if self._effective_receive_into_vllm:
                cuda_metrics[RECEIVE_INTO_VLLM_METRIC] = 1.0
            if self.verify_parity:
                post_trainer_stats(self.registry, step_key, self.rank, self.is_master, valid_weights, self._shard_info)
            logger.info(
                f"Trainer Rank {self.rank} (CUDA): staged {len(valid_weights)} tensors in host memory in "
                f"{t_d2h:.3f}s ({'rebound' if rebound else 'registered'}, export {t_gathered - t_start:.3f}s)"
            )
            return cuda_metrics
        if rebound:
            logger.info(f"Trainer Rank {self.rank}: rebinding {len(valid_weights)} tensors to the WeightSynchronizer")
            self._trainer_tpu_sync_ws.bind_weights([[t] for _, t in valid_weights])
        else:
            await self._create_and_register(valid_weights)
            self._registered_signature = signature
        self._bound_tensors = [t for _, t in valid_weights]
        t_bound = time.time()

        if timeline_lane is not None:
            timeline.emit(
                "update_weights",
                t_start,
                t_bound - t_start,
                group=timeline.TRAINER_WORKERS,
                lane=timeline_lane,
                step=step_key,
                tensors=len(valid_weights),
            )
            timeline.emit(
                "gather",
                t_start,
                t_gathered - t_start,
                group=timeline.TRAINER_WORKERS,
                lane=timeline_lane,
                step=step_key,
            )
            timeline.emit(
                "bind",
                t_gathered,
                t_bound - t_gathered,
                group=timeline.TRAINER_WORKERS,
                lane=timeline_lane,
                step=step_key,
            )

        # By default no explicit d2h() here: the controller-driven push (PushWeightsResharded, started by
        # start_transfer) performs a pipelined D2H overlapped with the host-to-host transfer, using the
        # per-transfer skip_tiling plan. An explicit d2h() before the first transfer has no plan yet and stages
        # the wrong (de-tiled) layout. With set_stage_d2h (return_after_d2h) the driver only asks for it once a
        # transfer to the current topology has completed and the synchronizer was reused (so it holds that
        # plan); the transfer then skips its own D2H.
        metrics: dict[str, float] = {}
        if self._stage_d2h and rebound and _d2h_returns_future():
            t_d2h_start = time.time()
            future = self._trainer_tpu_sync_ws.d2h()
            await asyncio.to_thread(future.wait)
            if not future.ok():
                raise RuntimeError(f"Trainer Rank {self.rank}: tpu-sync D2H failed: {future.error_message()}")
            t_d2h = time.time() - t_d2h_start
            metrics = {STAGED_D2H_METRIC: 1.0, TRAINER_D2H_METRIC: t_d2h}
            if timeline_lane is not None:
                timeline.emit(
                    "d2h", t_d2h_start, t_d2h, group=timeline.TRAINER_WORKERS, lane=timeline_lane, step=step_key
                )

        if self._effective_receive_into_vllm:
            metrics[RECEIVE_INTO_VLLM_METRIC] = 1.0
        if self.verify_parity:
            post_trainer_stats(self.registry, step_key, self.rank, self.is_master, valid_weights, self._shard_info)
        if STAGED_D2H_METRIC in metrics:
            # The transfer reads the host staging buffers from here on: give the device buffers back now, so
            # training can go on while it runs.
            self._trainer_tpu_sync_ws.unbind_weights()
            self._bound_tensors = None
        return metrics

    async def _maybe_export_in_vllm_layout(
        self, valid_weights: list[tuple[str, torch.Tensor]]
    ) -> Optional[list[tuple[str, torch.Tensor]]]:
        """Re-packs ``valid_weights`` (HF names) into vLLM's parameter layout when ``receive_into_vllm`` is active.

        The rollout's parameter description is read from the rendezvous once (the driver publishes it before the
        first sync). In ``auto`` mode, missing metadata (e.g. SGLang or standalone trainer tests) or an unsupported
        layout (``VllmLayoutError``) disables ``receive_into_vllm`` and falls back to rollout staging buffers; in
        ``on`` mode (``receive_into_vllm=True``), either raises.
        """
        auto = self.receive_into_vllm == "auto"
        if self._vllm_params is None:
            published = await self._get_published_vllm_params()
            if not published or published.get("dense_receive_disabled") or "params" not in published:
                if auto:
                    self._effective_receive_into_vllm = False
                    return None
                raise RuntimeError(
                    f"Trainer Rank {self.rank}: receive_into_vllm is on but the rollout's vLLM parameter description "
                    "is not in the rendezvous (the driver publishes it with describe_vllm_params before the first sync)"
                )
            unsupported = published.get("unsupported_reason", "")
            if unsupported:
                if auto:
                    logger.info(
                        f"Trainer Rank {self.rank}: receive_into_vllm=auto falling back to rollout staging buffers "
                        f"({unsupported})"
                    )
                    self._effective_receive_into_vllm = False
                    return None
                raise VllmLayoutError(unsupported)
            self._vllm_tp_size = int(published["tp_size"])
            self._vllm_params = {name: VllmParam.from_dict(d) for name, d in published["params"].items()}
        assert self._vllm_tp_size is not None
        gather = self._gather_fsdp_shard if torch.distributed.is_initialized() else None
        try:
            export = build_vllm_layout_export(
                valid_weights, self._shard_info, self._vllm_params, self._vllm_tp_size, gather=gather
            )
        except VllmLayoutError as err:
            if auto:
                logger.info(
                    f"Trainer Rank {self.rank}: receive_into_vllm=auto falling back to rollout staging buffers ({err})"
                )
                self._effective_receive_into_vllm = False
                return None
            raise
        self._effective_receive_into_vllm = True
        self._shard_info = {name: (n, i) for name, (n, i, _) in export.shards.items()}
        self._shard_dims = {name: dim for name, (_, _, dim) in export.shards.items()}
        logger.info(
            f"Trainer Rank {self.rank}: exported {len(export.weights)} tensors in vLLM's layout "
            f"({len(export.shards)} sharded, TP={self._vllm_tp_size})"
        )
        return export.weights

    @staticmethod
    def _gather_fsdp_shard(local_tensor: torch.Tensor, num_shards: int, shard_index: int) -> torch.Tensor:
        """All-gathers a dim-0 FSDP shard across the trainer world group."""
        world_size = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        if num_shards != world_size or shard_index != rank:
            raise VllmLayoutError(
                f"FSDP shard ({num_shards}, {shard_index}) does not match trainer world group "
                f"(world_size={world_size}, rank={rank})"
            )
        local_contig = local_tensor.contiguous()
        gathered = local_contig.new_empty((local_contig.size(0) * num_shards, *local_contig.shape[1:]))
        torch.distributed.all_gather_into_tensor(gathered, local_contig)
        return gathered

    async def _create_and_register(
        self, valid_weights: list[tuple[str, torch.Tensor]], host_staged: bool = False
    ) -> None:
        """(Re)creates the WeightSynchronizer over ``valid_weights`` and registers it with the controller.

        ``host_staged``: a CUDA trainer's host-only synchronizer, filled by ``send_weights``.
        """
        self._close_synchronizer()

        logger.info(f"Trainer Rank {self.rank}: binding {len(valid_weights)} tensors to WeightSynchronizer")
        # The node IP only serves the control RPCs; the weights go over the data NICs tpu-sync finds itself.
        node_ip = ray.util.get_node_ip_address().strip("[]")
        if host_staged:
            # The host-only constructor defaults to 127.0.0.1.
            self._host_staging = gpu_trainer.CudaHostStagedSynchronizer(
                [t.numel() * t.element_size() for _, t in valid_weights],
                rank=self.rank,
                parallelism=self.parallelism,
                bind_ip=node_ip,
            )
            self._trainer_tpu_sync_ws = self._host_staging.ws
        else:
            self._trainer_tpu_sync_ws = create_torch_weight_synchronizer(
                [[t] for _, t in valid_weights],
                local_port=0,
                listener_port=0,
                parallelism=self.parallelism,
            )

        def full_shape(name: str, p: torch.Tensor) -> list[int]:
            shape = list(p.shape)
            if name in self._shard_info:
                shape[self._shard_dims.get(name, 0)] *= self._shard_info[name][0]
            return shape

        # Record global shapes in the rendezvous so the sampler can size its receive buffers.
        # TODO(tpu): Move global_shapes registration to a one-time setup step during initialization
        # (e.g., in prepare or build_process_group/model_init) instead of per weight-sync step,
        # since tensor shapes are static across training iterations and only need to be communicated once.
        global_shapes = {name: full_shape(name, p) for name, p in valid_weights}
        global_dtypes = {name: str(p.dtype) for name, p in valid_weights if p.dtype != torch.bfloat16}
        try:
            await self.registry.set_global_shapes.remote(global_shapes)
        except Exception as e:
            logger.warning(f"Could not record global shapes in the tpu-sync rendezvous: {e}")
        if global_dtypes:
            await self.registry.set_global_dtypes.remote(global_dtypes)
        elif hasattr(self.registry, "set_global_dtypes"):
            try:
                await self.registry.set_global_dtypes.remote({})
            except Exception as e:
                logger.warning(f"Could not clear global dtypes in the tpu-sync rendezvous: {e}")

        # Build variable metadata protos for each dynamic tensor. Every variable carries its full shape:
        # - a local FSDP shard is block `shard_index` of `num_shards` blocks along its shard dim (dim 0; dim 1 for
        #   a tensor exported transposed in vLLM's layout): mesh_shape has num_shards on that dim and
        #   global_shard_indices=[shard_index], and tpu-sync reshards the blocks of all ranks for the rollout;
        # - a full tensor (the same on every rank) is unsharded: mesh_shape=[1] * rank.
        variable_protos = []
        max_shards = 1
        for idx, (name, p) in enumerate(valid_weights):
            shape = full_shape(name, p)
            if name in self._shard_info:
                num_shards, shard_index = self._shard_info[name]
                max_shards = max(max_shards, num_shards)
                dim = self._shard_dims.get(name, 0)
                mesh_shape, spec = [1] * len(shape), [""] * len(shape)
                mesh_shape[dim], spec[dim] = num_shards, "fsdp"
                sharding: dict[str, Any] = {
                    "mesh_shape": mesh_shape,
                    "sharding_spec": spec,
                    "global_shard_indices": [shard_index],
                }
            else:
                sharding = {"mesh_shape": [1] * len(shape), "sharding_spec": [""] * len(shape)}
            variable_protos.append(
                tpu_sync_api.variable_metadata(
                    name=name,
                    shape=shape,
                    layout=list(range(len(shape) - 1, -1, -1)),
                    item_size=p.element_size(),
                    layer_idx=idx,
                    **sharding,
                )
            )
        full_names = [name for name, _ in valid_weights if name not in self._shard_info]
        logger.info(
            f"Trainer Rank {self.rank}: registering {len(self._shard_info)} local shards and "
            f"{len(full_names)} full tensors (e.g. {full_names[:4]})"
        )

        # TODO(tpu): Consider passing controller_address directly during orchestration (e.g., via
        # CheckpointEngineManager / actor_wg.update_weights or init_process_group) rather than querying
        # the rendezvous actor, eliminating cross-process registry lookups altogether.
        if self._controller_addr is None:
            for _ in range(30):
                try:
                    self._controller_addr = await self.registry.get_controller_address.remote()
                    if self._controller_addr:
                        break
                except Exception as e:
                    logger.debug(f"Trainer Rank {self.rank}: controller address lookup failed: {e}")
                await asyncio.sleep(0.1)
        if not self._controller_addr:
            raise RuntimeError(
                f"Trainer Rank {self.rank}: No tpu-sync controller address found in the rendezvous after timeout"
            )

        try:
            ctrl_client = tpu_sync_api.controller_client(self._controller_addr)
            unit_id = tpu_sync_api.unit_id("trainer", str(self.rank))
            data_address = data_plane_address(self._trainer_tpu_sync_ws, node_ip, self.rank)
            ctrl_client.register_work_unit(
                unit_id,
                [data_address],
                f"{node_ip}:{self._trainer_tpu_sync_ws.listener_port}",
                mesh_shape=[max_shards, 1],
                variables=variable_protos,
                mesh_axes=["fsdp", "tp"],
            )
        except Exception as reg_err:
            logger.error(
                f"Trainer Rank {self.rank} failed to register with the tpu-sync controller "
                f"({self._controller_addr}): {reg_err}"
            )
            raise
        logger.info(
            f"Trainer Rank {self.rank} bound {len(valid_weights)} dynamic tensors and registered "
            f"directly with the tpu-sync controller ({self._controller_addr}): "
            f"data_address={data_address}, "
            f"listener_port={self._trainer_tpu_sync_ws.listener_port}"
        )

    def release_sync_buffers(self) -> dict:
        """Free this rank's bound send tensors after the transfer, keeping the WeightSynchronizer when possible.

        Must only be called after the controller transfer that reads them has completed. A no-op when
        ``release_buffers_after_sync`` is disabled, in which case the bound tensors stay resident between syncs.

        With a ``tpu_sync`` build that has ``WeightSynchronizer.unbind_weights()`` the synchronizer's holds on the
        bound device buffers are dropped, so dropping our own references returns the HBM. The synchronizer itself,
        its pinned host staging buffers and its controller registration survive, and the next ``send_weights``
        rebinds through ``bind_weights()``. Compared to destroying and re-creating the synchronizer each sync, this
        removes the per-step rebuild (host buffer allocation, pinning and first touch, plus controller
        re-registration: ~2 s "Trainer init" + ~2 s release on Qwen3-8B, v6e-8) from the sync critical path.

        Older ``tpu_sync`` builds without ``unbind_weights`` fall back to destroying the synchronizer; the next
        ``send_weights`` then re-creates and re-registers it.
        """
        if not self.release_buffers_after_sync or self._trainer_tpu_sync_ws is None or self._host_staging is not None:
            return {}
        with timeline.span("release_tpu_sync", group=timeline.TRAINER_WORKERS, lane=timeline.trainer_lane()):
            if hasattr(self._trainer_tpu_sync_ws, "unbind_weights"):
                self._trainer_tpu_sync_ws.unbind_weights()
                self._bound_tensors = None
            else:
                if not self._warned_no_unbind:
                    logger.warning(
                        f"Trainer Rank {self.rank}: tpu_sync WeightSynchronizer has no unbind_weights(); destroying "
                        "it to free the send buffers each sync (upgrade tpu-sync-torch to keep it across syncs)."
                    )
                    self._warned_no_unbind = True
                # The torch WeightSynchronizer has no close(); the C++ object (which holds references to the
                # device tensors and the host staging memory) is destroyed when the last Python reference goes.
                self._close_synchronizer()
                gc.collect()
            # No empty_cache(): the TPU runtime reuses freed HBM by itself (the platform's empty_cache() does
            # nothing, and torch.tpu._clear_cache() would evict the compiled executables, forcing recompiles).
            tpu_synchronize()
        return {}

    def receive_weights(self, global_steps: Optional[int] = None, **kwargs: Any):
        raise NotImplementedError(
            "Rollout workers receive tpu-sync weights through vLLMTPUSyncWorkerExtension via collective_rpc."
        )


def _tpu_sync_engine_kwargs(config: Any, backend: Optional[str] = None) -> dict[str, Any]:
    """Returns the engine kwargs of ``backend`` in a ``CheckpointEngineConfig`` (empty when unset).

    verl hands the trainer-side engine ``engine_kwargs[<configured backend name>]``, so the driver reads the
    same entry: ``engine_kwargs.tpu-sync``.
    """
    engine_kwargs = getattr(config, "engine_kwargs", None) or {}
    backend = backend or getattr(config, "backend", None) or TPU_SYNC_BACKEND
    return dict(engine_kwargs.get(backend) or {})


def _rollout_world_size(replica: Any) -> int:
    """Number of vLLM workers (one per chip) of a rollout replica."""
    if getattr(replica, "world_size", None):
        return int(replica.world_size)
    if getattr(replica, "workers", None):
        return len(replica.workers)
    return 1


def _replica_rank(replica: Any, index: int) -> int:
    """``replica.replica_rank`` (verl's stable id of a rollout replica), or its list position without one."""
    rank = getattr(replica, "replica_rank", None)
    return int(rank) if rank is not None else index


def _sampler_job_name(replica: Any, index: int) -> str:
    """tpu-sync job name of a rollout replica: ``sampler<replica_rank>``.

    A rollout worker registers as (job name, rank within its replica). With several replicas the ranks
    ``0..TP-1`` would all collide under one name, and the controller would wait for ranks ``TP..N*TP-1``
    that nothing registers. The name is keyed on ``replica_rank``, not on the replica's position in
    the rollout's replica list, so a replica keeps its name (and the registration its workers memoize on the
    first sync) when replicas are added or removed.
    """
    return f"sampler{_replica_rank(replica, index)}"


def _get_or_start_controller(manager: Any) -> Any:
    """Returns the tpu-sync controller of ``manager``, starting it on the first sync."""
    controller = getattr(manager, "_tpu_sync_controller", None)
    if controller is None:
        try:
            controller, server, address, rendezvous, rendezvous_name = setup_tpu_sync_controller()
        except Exception as e:
            raise RuntimeError(f"Failed to start the tpu-sync controller server on the driver: {e}") from e
        # The server must stay referenced while the trainer and rollout workers use it.
        manager._tpu_sync_controller, manager._tpu_sync_server, manager._tpu_sync_address = controller, server, address
        # Holding the handle keeps the job's rendezvous actor alive for as long as the manager.
        manager._tpu_sync_rendezvous, manager._tpu_sync_rendezvous_name = rendezvous, rendezvous_name
    return controller


async def _wait_for_registration(controller: Any, src_units: list, dst_units: list, timeout_s: float) -> None:
    """Waits until every trainer (``src_units``) and rollout (``dst_units``) unit registered with the controller."""
    deadline = time.perf_counter() + timeout_s
    while True:
        # TODO(tpu): Use a public tpu_sync API to list the registered units once there is one.
        with controller._lock:
            registered = set(controller._registered_shards.keys())
        missing_src = [u for u in src_units if u not in registered]
        missing_dst = [u for u in dst_units if u not in registered]
        if not missing_src and not missing_dst:
            logger.info(
                f"[TPU-SYNC CONTROLLER] All {len(src_units)} Trainer and {len(dst_units)} Sampler units "
                "verified and registered."
            )
            return
        if time.perf_counter() > deadline:
            raise RuntimeError(
                f"Timeout ({timeout_s}s) waiting for workers to register with the tpu-sync controller! "
                f"Missing Trainer: {missing_src}, Missing Sampler: {missing_dst}"
            )
        await asyncio.sleep(0.1)


class _BackgroundSync:
    """Runs the tail of a ``return_after_d2h`` sync on its own event loop thread, while training goes on.

    verl calls ``CheckpointEngineManager.update_weights`` through ``auto_await``, which runs every call in a fresh
    ``asyncio.run`` loop and closes it on return, so the tail cannot be a task of the caller's loop.
    """

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="tpu-sync-background", daemon=True)
        self._thread.start()
        self._future: Optional[concurrent.futures.Future] = None

    def submit(self, coro: Any) -> None:
        assert self._future is None, "the previous background sync was not joined"
        self._future = asyncio.run_coroutine_threadsafe(coro, self._loop)

    async def join(self) -> dict[str, float]:
        """Waits for the pending tail; returns its metrics or re-raises its error (once). ``{}`` when none."""
        future, self._future = self._future, None
        if future is None:
            return {}
        return await asyncio.wrap_future(future)


async def wait_for_tpu_sync_update(manager: Any) -> dict[str, float]:
    """Waits until the rollout holds the weights of the last sync (``return_after_d2h`` finishes it in the background).

    ``CheckpointEngineManager.wait_for_weight_update`` calls this for ``backend=tpu-sync`` (see
    ``apply_checkpoint_engine_manager_hooks``), so trainers that wait there (before validation and before the
    training loop exits) see the new weights installed.

    Returns:
        The metrics of the background part of that sync (``{}`` when nothing was pending).

    Raises:
        Whatever the background part raised (e.g. ``TPUSyncParityError``).
    """
    background = getattr(manager, "_tpu_sync_background", None)
    if background is None:
        return {}
    return await background.join()


async def update_tpu_sync_weights(manager: Any, global_steps: Optional[int] = None) -> dict[str, float]:
    """Sync the trainer's weights to the vLLM rollout over tpu-sync, coordinated by a controller on the driver.

    Replaces ``CheckpointEngineManager.update_weights`` for ``backend=tpu-sync``. The rollout may hold several
    replicas (``tensor_model_parallel_size`` smaller than the number of rollout chips): every replica registers
    under its own tpu-sync job name, all of them receive in one transfer, and the parity check runs per replica.

    With ``return_after_d2h`` (from the second sync on), this returns once the trainer ranks have copied their
    weights to host memory and unbound them; the transfer, install and resume run in the background (see
    ``_BackgroundSync``) and the next sync, or ``wait_for_tpu_sync_update``, waits for them.

    Args:
        manager: The ``CheckpointEngineManager`` (trainer worker group, rollout replicas and config).
        global_steps: Trainer step of the weights; the rollout tags new generations with it.

    Returns:
        Per-phase timings in seconds, logged as step metrics by trainers that record sync metrics. With
        ``return_after_d2h`` the phases after the trainer's D2H belong to the previous sync, whose background part
        this one waited for.

    Raises:
        TPUSyncParityError: An enabled parity check (``verify_parity``) failed, or, with ``tie_word_embeddings``, the
            tied LM head check (``_tied_lm_head_report``); generation is not resumed. With ``return_after_d2h`` the
            next sync (or ``wait_for_tpu_sync_update``) raises it.
    """
    backend = manager.backend or TPU_SYNC_BACKEND
    options = get_tpu_sync_options(_tpu_sync_engine_kwargs(manager.config, backend), backend)
    # Configuration errors fail here, before the controller starts or the trainer exports anything.
    await _check_salt_and_keep_kv(manager, options, global_steps)
    controller = _get_or_start_controller(manager)

    # A sync finishing in the background must be done before this one binds new weights: the trainer's host
    # staging buffers are single-buffered, and the rollout must not install two syncs at once.
    t_wait_previous_start = time.perf_counter()
    previous_metrics = await wait_for_tpu_sync_update(manager)
    t_wait_previous = time.perf_counter() - t_wait_previous_start

    t_sync_wall = time.time()
    t_total_start = time.perf_counter()

    src_units = [tpu_sync_api.unit_id("trainer", str(rank)) for rank in range(manager.actor_wg.world_size)]
    # Every replica registers its TP workers as ranks '0'..'TP-1' under its own job name, and all of them go
    # into ONE transfer: tpu-sync shards a transfer across the units that share a job name and broadcasts across
    # job names, so its planner puts rank k of every replica into one broadcast tree, seeds a few of them from
    # the trainer and relays between the rollout hosts. One transfer per replica would make the trainer push
    # every byte once per replica instead.
    # With verl's rollout pool (verl#8855) the replicas live in the LLMServerManager actor: look them up for this
    # sync; every helper below reads the same list (rollout_replicas).
    replicas = await refresh_rollout_replicas(manager)
    dst_units = [
        tpu_sync_api.unit_id(_sampler_job_name(replica, replica_idx), str(rank))
        for replica_idx, replica in enumerate(replicas)
        for rank in range(_rollout_world_size(replica))
    ]

    # With return_after_d2h the trainer ranks stage their weights in host memory themselves, which needs the
    # transfer plan of a completed transfer to these same rollout units (tpu-sync keeps the weights bound across
    # the first transfer to a new topology, to re-stage them on a tiling mismatch).
    transferred_before = getattr(manager, "_tpu_sync_transferred_dst_units", None) == dst_units
    stage_d2h = options.return_after_d2h and transferred_before
    if stage_d2h != getattr(manager, "_tpu_sync_stage_d2h", False):
        refs = manager.actor_wg.execute_checkpoint_engine(
            ["set_stage_d2h"] * manager.actor_wg.world_size, [stage_d2h] * manager.actor_wg.world_size
        )
        if refs is not None:
            await asyncio.to_thread(ray.get, refs)
        manager._tpu_sync_stage_d2h = stage_d2h

    # 0. Query the rollout's parameter description once before the first trainer export:
    #    - With receive_into_vllm ("auto" or "on"), the trainer exports dense weights in vLLM's layout when supported.
    #    - Even when receive_into_vllm is "off", ``moe_quant`` / ``moe_quant_ineligible_reason`` let ``TrainerWeights``
    #      auto-discover (or fail fast on) trainer-side MoE quantization without activating dense receive_into_vllm.
    if replicas and not getattr(manager, "_tpu_sync_vllm_params_checked", False):
        try:
            described = await replicas[0].server_handle.collective_rpc.remote(method="describe_vllm_params")
        except Exception:
            if options.receive_into_vllm != "off":
                raise
            described = None
        worker_descs = [d for d in (described or []) if isinstance(d, dict) and "params" in d]
        description = dict(worker_descs[0]) if worker_descs else None
        manager._tpu_sync_vllm_params_checked = True
        if description is None:
            if options.receive_into_vllm == "on":
                raise RuntimeError("receive_into_vllm: the rollout workers returned no vLLM parameter description")
            if options.receive_into_vllm == "auto":
                logger.info(
                    "tpu-sync: receive_into_vllm=auto falling back to rollout staging buffers "
                    "(rollout returned no vLLM parameter description)"
                )
        else:
            if len(worker_descs) > 1:
                moe_quants = [d.get("moe_quant") for d in worker_descs]
                if any(mq is None for mq in moe_quants) or any(mq != moe_quants[0] for mq in moe_quants[1:]):
                    description.pop("moe_quant", None)
                    reason = next(
                        (
                            d["moe_quant_ineligible_reason"]
                            for d in worker_descs
                            if d.get("moe_quant_ineligible_reason")
                        ),
                        None,
                    )
                    if reason is not None or any(mq is not None for mq in moe_quants):
                        description["moe_quant_ineligible_reason"] = (
                            reason or "rollout TP ranks disagreed on MoE quantization metadata"
                        )
            if not getattr(options, "direct_install_quantized_moe", True):
                description.pop("moe_quant", None)
                description["moe_quant_ineligible_reason"] = "engine_kwargs.tpu-sync.direct_install_quantized_moe=False"
            num_params = len(description["params"])
            if options.receive_into_vllm == "off":
                description.pop("params", None)
                description["dense_receive_disabled"] = True
            await manager._tpu_sync_rendezvous.set_vllm_params.remote(description)
            manager._tpu_sync_vllm_params_published = True
            if options.receive_into_vllm != "off":
                logger.info(
                    f"tpu-sync: published {num_params} vLLM parameters (TP={description['tp_size']}) for "
                    "the trainer's export in vLLM's layout"
                )

    # 1. Every trainer rank binds its tensors to its synchronizer, registers them with the controller and records
    #    the global shapes (and, with stage_d2h, copies them to host memory and unbinds them). ray.get blocks until
    #    all ranks finish, so run it in a thread to keep the event loop free.
    t_init_trainer_start = time.perf_counter()
    actor_refs = manager.actor_wg.update_weights(global_steps=global_steps, mode=manager.backend)
    trainer_results = await asyncio.to_thread(ray.get, actor_refs) if actor_refs is not None else None
    t_init_trainer = time.perf_counter() - t_init_trainer_start

    trainer_metrics = [r for r in (trainer_results or []) if isinstance(r, dict)]
    vllm_layout_ranks = sum(1 for r in trainer_metrics if r.get(RECEIVE_INTO_VLLM_METRIC))
    if vllm_layout_ranks and vllm_layout_ranks != manager.actor_wg.world_size:
        raise RuntimeError(
            f"Only {vllm_layout_ranks} of {manager.actor_wg.world_size} trainer ranks exported in vLLM's layout; "
            "all ranks must export the same layout"
        )
    receive_into_vllm = vllm_layout_ranks > 0 if trainer_metrics else (options.receive_into_vllm == "on")
    staged_ranks = sum(1 for r in trainer_metrics if r.get(STAGED_D2H_METRIC))
    if staged_ranks and staged_ranks != manager.actor_wg.world_size:
        raise RuntimeError(
            f"Only {staged_ranks} of {manager.actor_wg.world_size} trainer ranks staged their weights in host memory; "
            "the transfer must read all of them from the same place"
        )
    staged = staged_ranks > 0
    host_staged_ranks = sum(1 for r in trainer_metrics if r.get(HOST_STAGED_METRIC))
    if host_staged_ranks and host_staged_ranks != manager.actor_wg.world_size:
        raise RuntimeError(
            f"Only {host_staged_ranks} of {manager.actor_wg.world_size} trainer ranks are CUDA trainers staging in "
            "host memory; every rank must run on the same kind of device"
        )
    host_staged = host_staged_ranks > 0
    t_trainer_d2h = max((r.get(TRAINER_D2H_METRIC, 0.0) for r in trainer_metrics), default=0.0)

    tail = _finish_tpu_sync(
        manager,
        global_steps,
        options,
        controller,
        src_units,
        dst_units,
        staged=staged or host_staged,
        host_staged=host_staged,
        receive_into_vllm=receive_into_vllm,
        t_sync_wall=t_sync_wall,
        t_total_start=t_total_start,
        t_init_trainer=t_init_trainer,
    )
    if not staged:
        return await tail

    # The trainer's weights are in its host staging buffers and its device buffers are free: train on while the
    # rest of the sync runs.
    background = getattr(manager, "_tpu_sync_background", None)
    if background is None:
        background = manager._tpu_sync_background = _BackgroundSync()
    background.submit(tail)
    logger.info(
        f"[TPU-SYNC TELEMETRY | Orchestrator] Step {global_steps}: returned after the trainer D2H "
        f"({t_init_trainer:.4f}s, D2H {t_trainer_d2h:.4f}s); finishing the sync in the background"
    )
    return {
        **previous_metrics,
        "timing_s/tpu-sync/wait_previous_sync": t_wait_previous,
        "timing_s/tpu-sync/trainer_init": t_init_trainer,
        TRAINER_D2H_METRIC: t_trainer_d2h,
        "tpu-sync/returned_after_d2h": 1.0,
    }


async def _quiesce_rollout(manager: Any, global_steps: Optional[int], keep_kv: bool = False) -> float:
    """Pauses the rollout for the install (from step 1 on); returns how long it took.

    By default the in-flight requests are aborted and the prefix cache is reset; the client re-submits them, and they
    are prefilled again with the new weights. With ``keep_kv`` (``keep_kv_across_sync``) the replicas pause in vLLM's
    ``keep`` mode instead, so the requests keep their KV cache and continue decoding after the resume. If that pause
    fails on any replica, the rollout falls back to aborting.
    """
    t0 = time.perf_counter()
    if global_steps and global_steps > 0:
        if keep_kv and await _pause_keeping_kv(manager, global_steps):
            return time.perf_counter() - t0
        try:
            await _run_on_live_replicas(
                manager,
                "abort_all_requests",
                manager.abort_replicas,
                lambda replica, _: replica.abort_all_requests(),
                global_steps,
            )
        except Exception as e:
            if _salt_mode(manager):
                # Under "salt" the weights must not change while an old-salt request may still be admitted. A single
                # replica that fails the abort is dropped from the sync and from request routing instead
                # (_drop_replicas, which raises under "salt" when the routing removal fails or cannot be confirmed);
                # this is reached when the remaining replicas cannot continue.
                raise
            logger.warning(f"Failed to abort replicas at step {global_steps}: {e}")
    return time.perf_counter() - t0


def _truthy(value: Any) -> bool:
    """A Hydra/CLI flag value as a bool (``"false"``, ``"0"`` and ``""`` are False)."""
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(value)


def _effective_prefix_caching(config: Any) -> bool:
    """Whether vLLM serves with prefix caching for this rollout config.

    ``vLLMHttpServer`` passes ``enable_prefix_caching`` and then merges ``engine_kwargs.vllm`` over it, so an
    ``enable_prefix_caching`` or ``no_enable_prefix_caching`` there wins (``None`` drops the key). An unset (or
    ``None``) ``enable_prefix_caching`` leaves vLLM's own default, which is on in the v1 engine.
    """
    configured = getattr(config, "enable_prefix_caching", None)
    enabled = True if configured is None else _truthy(configured)
    engine_kwargs = getattr(config, "engine_kwargs", None) or {}
    vllm_kwargs = (engine_kwargs.get("vllm") if hasattr(engine_kwargs, "get") else None) or {}
    for key, value in vllm_kwargs.items():
        if value is None:
            continue
        name = str(key).replace("-", "_")
        if name == "enable_prefix_caching":
            enabled = _truthy(value)
        elif name == "no_enable_prefix_caching" and _truthy(value):
            enabled = False
    return enabled


def _salted(config: Any) -> bool:
    """Whether rollout requests carry a weight-version ``cache_salt``."""
    return prefix_cache_salting_enabled(config)


_ROLLOUT_CONFIGS_ATTR = "_tpu_sync_rollout_configs"


def _pool_rollout_config(owner: Any, pool_name: str) -> Any:
    """Runs inside verl's ``LLMServerManager`` actor: the rollout section the pool's replicas were launched with."""
    pool = owner._pool(pool_name)
    return pool.rollout_config


async def _rollout_configs(manager: Any, require_every_config: bool) -> list:
    """The rollout configs of the replicas this sync reaches.

    With replicas of its own (older verl, the hetero trainer) the manager's ``RolloutReplica`` objects carry their
    configs; with ``require_every_config`` (``keep_kv_across_sync`` is on) a replica without one is refused instead of
    skipped, so the keep guard never passes vacuously. With verl's rollout pool (verl#8855) the ``PoolReplica`` views
    carry none: the config comes from the pool itself, read once from the ``LLMServerManager`` actor that owns it (the
    pool's replicas share one rollout section) and kept for the rest of the run. Failing to read it raises.

    Raises:
        ValueError: a required replica config is missing, or the pool's config cannot be read.
    """
    replicas = getattr(manager, "replicas", None)
    if replicas is not None:
        configs = [getattr(replica, "config", None) for replica in replicas]
        if require_every_config and (not configs or any(config is None for config in configs)):
            raise ValueError("tpu-sync keep_kv_across_sync needs the rollout config of every replica")
        return [config for config in configs if config is not None]
    cached = getattr(manager, _ROLLOUT_CONFIGS_ATTR, None)
    if cached:
        return cached
    pool = rollout_pool(manager)
    owner = getattr(pool, "_manager", None)
    name = getattr(pool, "name", None)
    if owner is None or name is None:
        raise ValueError("tpu-sync needs the checkpoint engine manager's rollout replicas or rollout pool")
    try:
        config = await asyncio.wait_for(owner.__ray_call__.remote(_pool_rollout_config, name), timeout=60)
    except Exception as e:
        raise ValueError(f"tpu-sync could not read the rollout config of rollout pool {name!r}: {e}") from e
    if config is None:
        raise ValueError(f"tpu-sync could not read the rollout config of rollout pool {name!r}")
    configs = [config]
    setattr(manager, _ROLLOUT_CONFIGS_ATTR, configs)
    return configs


def _salt_mode(manager: Any) -> bool:
    """Whether any rollout replica salts its requests by weight version.

    Reads the configs ``_check_salt_and_keep_kv`` resolved at the start of the sync (it runs before anything that
    asks), and raises rather than guess when they are missing.
    """
    replicas = getattr(manager, "replicas", None)
    if replicas is not None:
        return any(_salted(getattr(replica, "config", None)) for replica in replicas)
    configs = getattr(manager, _ROLLOUT_CONFIGS_ATTR, None)
    if not configs:
        raise RuntimeError("tpu-sync: the rollout pool's config was not resolved before the sync used it")
    return any(_salted(config) for config in configs)


async def _check_salt_and_keep_kv(manager: Any, options: Any, global_steps: Optional[int]) -> None:
    """Refuses configurations under which the rollout would serve KV computed by older weights.

    * Prefix-cache salting (``prefix_cache_salt.enable=True`` or ``external_kv_cache_invalidation="salt"``) keys
      requests by ``global_steps``, so every weight update needs one (as verl's
      ``CheckpointEngineManager.update_weights`` requires).
    * ``keep_kv_across_sync`` does not clear the prefix cache. Without salting, verl relies on clearing the cache at
      every weight update instead, so requests started after a sync would reuse prefix KV that older weights computed
      (hot prefixes such as a shared system prompt are rarely evicted). Salting isolates the old blocks: the kept
      requests keep their own KV, and new requests miss the old prefixes.

    Raises:
        ValueError: ``global_steps`` is None while prefix-cache salting is enabled, ``keep_kv_across_sync`` is on
            while a replica serves with prefix caching and salting is disabled, or the rollout config cannot be read
            (``_rollout_configs``).
    """
    configs = await _rollout_configs(manager, require_every_config=bool(options.keep_kv_across_sync))
    if global_steps is None and any(_salted(config) for config in configs):
        raise ValueError("prefix cache salting requires global_steps on every weight update")
    if not options.keep_kv_across_sync:
        return
    for config in configs:
        if not _effective_prefix_caching(config) or _salted(config):
            continue
        raise ValueError(
            "tpu-sync keep_kv_across_sync keeps the prefix cache across weight syncs, so it needs "
            "actor_rollout_ref.rollout.prefix_cache_salt.enable=true (or "
            "actor_rollout_ref.rollout.external_kv_cache_invalidation=salt on older verl) when prefix caching is on; "
            "otherwise requests started after a sync reuse prefix KV computed by older weights. Enable prefix-cache "
            "salting, or turn prefix caching off."
        )


def _caused_by(error: BaseException, kind: type) -> bool:
    """Whether ``error`` is, or was raised from, ``kind`` (Ray re-raises remote errors as subclasses of the cause)."""
    seen = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        if isinstance(current, kind):
            return True
        seen.add(id(current))
        current = getattr(current, "cause", None) or current.__cause__
    return False


async def _pause_keeping_kv(manager: Any, global_steps: Optional[int]) -> bool:
    """Pauses every live replica with ``pause_generation_keep_kv``; returns whether the rollout stayed in keep mode.

    Each replica's result is classified on its own (each call bounded by ``TPU_SYNC_REPLICA_RPC_TIMEOUT_S``):

    * A replica that cannot keep (no such method, vLLM older than 0.32, or a verl without the submission gate) makes
      the whole rollout abort instead (returns False); the abort also covers the replicas that did pause (an abort on a
      paused engine aborts its frozen requests).
    * Any other failure (a dead actor, an RPC timeout, or a gate timeout under ``"salt"``): under
      ``external_kv_cache_invalidation="salt"`` the failing replicas are dropped from the sync and from request
      routing, as the abort path does, and the rest stay paused in keep mode. A dropped replica keeps its old weights
      and its old salt, so it is consistent on its own as long as it leaves routing (``_drop_replicas`` fails closed
      when that cannot be confirmed). Under ``"reset"`` the rollout aborts instead, as before.
    """
    live = _live_replicas(manager)

    async def pause_one(replica: Any) -> int:
        # Awaited inside the coroutine so an error raised while issuing the call counts as that replica failing too.
        return await replica.pause_generation_keep_kv()

    results = await asyncio.gather(
        *[asyncio.wait_for(pause_one(replica), timeout=TPU_SYNC_REPLICA_RPC_TIMEOUT_S) for _, replica in live],
        return_exceptions=True,
    )
    kept, paused, unsupported, failed = 0, [], [], []
    for (index, replica), result in zip(live, results, strict=True):
        if not isinstance(result, BaseException):
            kept += result
            paused.append(replica)
        elif isinstance(result, AttributeError) or _caused_by(result, KeepKVUnsupportedError):
            unsupported.append(result)
        else:
            failed.append((index, replica, result))
    if unsupported or (failed and not _salt_mode(manager)):
        first = (unsupported or [failed[0][2]])[0]
        logger.warning(
            f"[TPU-SYNC] Step {global_steps}: keep_kv_across_sync could not pause the rollout "
            f"({type(first).__name__}: {first}); aborting the in-flight requests instead"
        )
        return False
    if failed:
        try:
            await _drop_replicas(manager, failed, "pause_generation_keep_kv", global_steps)
        except BaseException:
            # The sync stops; do not leave the replicas that did pause frozen behind a closed gate.
            await _resume_after_failed_keep_pause(paused, global_steps)
            raise
    logger.info(f"[TPU-SYNC] Step {global_steps}: paused the rollout keeping {kept} requests and their KV cache")
    return True


async def _resume_after_failed_keep_pause(replicas: list, global_steps: Optional[int]) -> None:
    """Best-effort ``resume_generation`` on replicas that paused in keep mode before the sync stopped."""
    results = await asyncio.gather(
        *[
            asyncio.wait_for(replica.resume_generation(), timeout=TPU_SYNC_REPLICA_RPC_TIMEOUT_S)
            for replica in replicas
        ],
        return_exceptions=True,
    )
    for replica, result in zip(replicas, results, strict=True):
        if isinstance(result, BaseException):
            logger.warning(
                f"[TPU-SYNC] Step {global_steps}: could not resume rollout replica {_replica_rank(replica, 0)} "
                f"after the failed keep pause ({type(result).__name__}: {result})"
            )


async def _finish_tpu_sync(
    manager: Any,
    global_steps: Optional[int],
    options: Any,
    controller: Any,
    src_units: list,
    dst_units: list,
    *,
    staged: bool,
    host_staged: bool = False,
    receive_into_vllm: bool,
    t_sync_wall: float,
    t_total_start: float,
    t_init_trainer: float,
) -> dict[str, float]:
    """Steps 2-8 of ``update_tpu_sync_weights``: the transfer, the pause, the install and the resume.

    The rollout keeps generating (its requests are not aborted) through the trainer export (step 1), the rollout
    init (step 2) and the transfer (step 4), none of which writes vLLM's parameters: the transfer only writes the
    rollout hosts' DRAM. It is paused right before the install (step 5), whose H2D may write vLLM's parameters
    directly (tensors received zero-copy). The step-0 sync does not pause it.

    ``staged``: the trainer ranks already copied their weights to host memory and unbound them, so the transfer
    reads the host staging buffers (``skip_d2h``) and there is nothing to release afterwards.

    ``host_staged``: CUDA trainer ranks (implies ``staged``); the rollout retiles their row-major bytes.
    """
    verify_parity = options.verify_norms
    # The exact check needs the rollout to still hold the checkpoint vLLM loaded, which is only true for the step-0
    # sync of a fresh run: later syncs (and the first one after resuming from a checkpoint) carry trained weights.
    exact_install_kwargs = {"exact_parity": True} if options.verify_exact and not global_steps else {}
    parallelism = options.parallelism

    # 2. Every rollout worker allocates its receive buffers and registers them with the controller under
    #    its replica's job name (a no-op after the first sync).
    t_init_sampler_start = time.perf_counter()
    # vLLM's workers are not Ray processes, so the driver hands them what the trainer published in step 1.
    global_shapes = await manager._tpu_sync_rendezvous.get_global_shapes.remote()
    global_dtypes = (
        await manager._tpu_sync_rendezvous.get_global_dtypes.remote()
        if hasattr(manager._tpu_sync_rendezvous, "get_global_dtypes")
        else {}
    )
    # Optional kwargs are only passed when needed, so rollout workers of other engines keep their signature.
    direct_quantized = getattr(options, "direct_install_quantized_moe", True)
    extra_init_kwargs: dict[str, Any] = {} if direct_quantized else {"direct_install_quantized_moe": False}
    if global_dtypes:
        extra_init_kwargs["global_dtypes"] = global_dtypes
    await _call_live_replicas(
        manager,
        "init_tpu_sync_on_worker",
        lambda replica, replica_idx: replica.server_handle.collective_rpc.remote(
            method="init_tpu_sync_on_worker",
            kwargs={
                "controller_address": manager._tpu_sync_address,
                "global_shapes": global_shapes,
                "parallelism": parallelism,
                "job_name": _sampler_job_name(replica, replica_idx),
                "receive_into_vllm": receive_into_vllm,
                **extra_init_kwargs,
            },
        ),
        global_steps,
    )
    t_init_sampler = time.perf_counter() - t_init_sampler_start

    # 3. Registration barrier on the controller.
    # TODO(tpu): Move worker registration and barrier verification to a one-time setup step during
    # initialization (e.g. in prepare/build_process_group), since shard registration is persistent on the
    # controller and does not need to be repeated on every weight sync iteration.
    t_barrier_start = time.perf_counter()
    await _wait_for_registration(controller, src_units, dst_units, timeout_s=TPU_SYNC_REGISTRATION_TIMEOUT_S)
    t_barrier = time.perf_counter() - t_barrier_start

    # 4. Controller-driven P2P transfer: trainer device -> trainer host -> rollout host(s), resharded; one
    #    transfer whose destination holds the units of every replica (see dst_units). With staged, the trainer
    #    ranks already did the device -> host copy.
    t_transfer_start = time.perf_counter()
    transfer_kwargs: dict[str, Any] = {"skip_d2h": True} if staged else {}
    if host_staged:
        transfer_kwargs["skip_tiling"] = gpu_trainer.host_staged_skip_tiling(len(global_shapes or {}))
    transfer_future = controller.start_transfer(
        src_units=src_units,
        dst_units=dst_units,
        dst_mem_type=tpu_sync_api.dram_memory_type(),
        use_block_chunks=True,
        is_sender=True,
        expected_block_count=0,
        parallelism=parallelism,
        group_size=options.group_size,
        req_id=f"verl_step_{global_steps or 0}",
        **transfer_kwargs,
    )
    # The plan of a transfer to these rollout units is cached once one has finished (see below).
    plan_cached = getattr(manager, "_tpu_sync_transferred_dst_units", None) == dst_units
    if plan_cached:
        try:
            await asyncio.wait_for(transfer_future.wait(), timeout=TPU_SYNC_TRANSFER_TIMEOUT_S)
        except asyncio.TimeoutError as err:
            dropped = sorted(_dead_replica_keys(manager))
            raise RuntimeError(
                f"[TPU-SYNC] Step {global_steps}: the weight transfer to the rollout did not finish within "
                f"{TPU_SYNC_TRANSFER_TIMEOUT_S:.0f}s (VERL_TPU_SYNC_TRANSFER_TIMEOUT_S); a rollout host may be gone"
                f"{f' (dropped replicas: {dropped})' if dropped else ''}. Failing the step instead of hanging."
            ) from err
    else:
        await transfer_future.wait()
    t_transfer = time.perf_counter() - t_transfer_start
    # The plan of a transfer to these rollout units is cached now, so the trainer may stage the next syncs itself.
    manager._tpu_sync_transferred_dst_units = list(dst_units)

    # The trainer buffers are no longer read once the transfer is done; free them while the samplers install,
    # so the HBM is back before the next training step. Staged ranks unbound theirs already.
    release_refs = None
    if not staged:
        release_refs = manager.actor_wg.execute_checkpoint_engine(
            ["release_sync_buffers"] * manager.actor_wg.world_size
        )

    # Pause the rollout for the install: the weights are on the rollout hosts now.
    t_paused_start = time.perf_counter()
    t_abort = await _quiesce_rollout(manager, global_steps, keep_kv=options.keep_kv_across_sync)

    # 5. Rollout workers copy the received weights to TPU HBM and fuse them into vLLM's parameters.
    t_install_start = time.perf_counter()
    installed = await _call_live_replicas(
        manager,
        "install_tpu_sync_weights",
        lambda replica, _: replica.server_handle.collective_rpc.remote(
            method="install_tpu_sync_weights", kwargs=exact_install_kwargs
        ),
        global_steps,
    )
    install_results = [result for _, result in installed]
    t_install = time.perf_counter() - t_install_start
    # collective_rpc returns one result per TP worker of each replica (when the server passes worker results
    # through); each is the timing dict returned by vLLMTPUSyncWorkerExtension.install_tpu_sync_weights. The
    # slowest worker gates the sync, so report the max.
    worker_install_stats = [
        r for per_replica in install_results for r in (per_replica or []) if isinstance(r, dict) and "h2d" in r
    ]
    t_h2d_pure = max((r["h2d"] for r in worker_install_stats), default=None)
    # Tag new generations with this weight version (the trajectory staleness metrics read it), as the other
    # checkpoint backends do once the new weights are loaded. abort_replicas() already reset the prefix
    # cache, and no request has run since. Generations that finished before the pause ran on the previous
    # weights and keep the previous tag. With keep_kv_across_sync the prefix cache is kept, isolated per weight
    # version by the cache salt (_check_salt_and_keep_kv), and requests that arrived during the pause are
    # parked at the submission gate until the resume, so they are salted and tagged with this version. The
    # requests kept across the pause also get this tag when they finish, although the tokens they generated
    # before it came from the previous weights.
    t_finalize_start = time.perf_counter()
    if global_steps is not None:
        await _call_live_replicas(
            manager,
            "set_global_steps",
            lambda replica, _: replica.server_handle.set_global_steps.remote(global_steps),
            global_steps,
        )
    t_finalize = time.perf_counter() - t_finalize_start

    # 6. Parity verification (optional, default off). An enabled check raises TPUSyncParityError on a mismatch or on
    #    missing stats/results; it runs before resume_generation_replicas, so a failed sync stops the run instead
    #    of resuming generation on wrong weights.
    t_parity_start = time.perf_counter()
    # install_results holds the replicas that answered the install (_call_live_replicas drops one that stops
    # answering), so both reports name those replicas.
    labels = _replica_labels(manager)
    installed_labels = [labels[index] for index, _ in installed]
    # The tied LM head check of every rollout worker: one line each; with tie_word_embeddings set, a missing, not
    # copied or not bitwise equal lm_head raises TPUSyncParityError here, before generation resumes.
    _tied_lm_head_report(global_steps, install_results, installed_labels, bool(options.tie_word_embeddings))
    if exact_install_kwargs:
        report_exact_parity(global_steps, install_results, installed_labels)
    if verify_parity:
        await _verify_parity(manager, global_steps)
    t_parity = time.perf_counter() - t_parity_start

    # 7. Resume generation as soon as the rollout holds the new weights and their global_steps tag, without waiting
    #    for the trainer to free its send buffers below: that only gives trainer HBM back and must not keep the
    #    rollout idle.
    t_resume_start = time.perf_counter()
    await _run_on_live_replicas(
        manager,
        "resume_generation",
        manager.resume_generation_replicas,
        lambda replica, _: replica.resume_generation(),
        global_steps,
    )
    t_resume = time.perf_counter() - t_resume_start
    # From the pause (abort) to the resume (0 on the step-0 sync, which does not pause the rollout).
    t_rollout_paused = time.perf_counter() - t_paused_start if global_steps else 0.0

    # 8. Wait for the trainer to free its send buffers before the next training step.
    t_release_start = time.perf_counter()
    if release_refs is not None:
        await asyncio.to_thread(ray.get, release_refs)
    t_release = time.perf_counter() - t_release_start

    t_total = time.perf_counter() - t_total_start

    logger.info(
        f"[TPU-SYNC TELEMETRY | Orchestrator] Step {global_steps} Completed in {t_total:.4f}s"
        f"{' (in the background after the trainer D2H)' if staged and not host_staged else ''}:\n"
        f"  * Trainer Init           : {t_init_trainer:.4f}s\n"
        f"  * Sampler Init           : {t_init_sampler:.4f}s\n"
        f"  * Barrier Check          : {t_barrier:.4f}s\n"
        f"  * Controller P2P         : {t_transfer:.4f}s\n"
        f"  * Sampler Quiesce/Pause  : {t_abort:.4f}s (after the transfer)\n"
        f"  * Sampler H2D DMA        : {t_install:.4f}s\n"
        f"  * Parity Check           : {t_parity:.4f}s\n"
        f"  * Sampler Resume         : {t_resume:.4f}s\n"
        f"  * Rollout Paused         : {t_rollout_paused:.4f}s\n"
        f"  * Trainer Buffer Release : {t_release:.4f}s (rollout already generating)\n"
        f"  * Total End-to-End Sync  : {t_total:.4f}s"
    )

    if timeline.enabled():
        step = global_steps or 0
        # The phases run one after the other; the quiesce runs right before the install.
        sync_phases = [
            ("sync.trainer_send", t_init_trainer),
            ("sync.sampler_init", t_init_sampler),
            ("sync.barrier", t_barrier),
            ("sync.p2p_transfer", t_transfer),
            ("sync.quiesce", t_abort),
            ("sync.sampler_install", t_install),
            ("sync.finalize", t_finalize),
            ("sync.parity_check", t_parity if verify_parity or exact_install_kwargs else 0.0),
            ("sync.resume", t_resume),
            ("sync.trainer_release", t_release),
        ]
        timeline.emit(
            "update_weights" if step > 0 else "initial_weight_sync",
            t_sync_wall,
            sum(d for _, d in sync_phases),
            step=step,
            quiesce=round(t_abort, 3),
            trainer_send=round(t_init_trainer, 3),
            p2p=round(t_transfer, 3),
            install=round(t_install, 3),
            rollout_paused=round(t_rollout_paused, 3),
        )
        t_cursor = t_sync_wall
        for phase_name, phase_dur in sync_phases:
            if phase_dur >= 1e-4:
                timeline.emit(phase_name, t_cursor, phase_dur, step=step)
            t_cursor += phase_dur

    # Surface the phase timers as step metrics. Trainers that record sync metrics (e.g. the separate-async
    # trainer's _pending_sync_metrics) log them next to timing_s/update_weights with every configured
    # backend (console / tensorboard / wandb). total_sync spans the whole sync; rollout_paused runs from the pause
    # (abort) to the resume.
    metrics = {
        "timing_s/tpu-sync/quiesce": t_abort,
        "timing_s/tpu-sync/trainer_init": t_init_trainer,
        "timing_s/tpu-sync/sampler_init": t_init_sampler,
        "timing_s/tpu-sync/barrier": t_barrier,
        "timing_s/tpu-sync/p2p_transfer": t_transfer,
        "timing_s/tpu-sync/sampler_h2d": t_install,
        "timing_s/tpu-sync/sampler_resume": t_resume,
        "timing_s/tpu-sync/rollout_paused": t_rollout_paused,
        "timing_s/tpu-sync/trainer_release": t_release,
        "timing_s/tpu-sync/total_sync": t_total,
    }
    if _dead_replica_keys(manager):
        # Only once a replica has been dropped, so a healthy run reports the same metrics as before.
        metrics["tpu-sync/dropped_replicas"] = float(len(_dead_replica_keys(manager)))
    if t_h2d_pure is not None:
        # Pure _tpu_sync_ws.h2d() time on the slowest sampler worker (sampler_h2d above also includes the
        # fuse/transpose into vLLM params, the TPU sync barrier and the RPC round trip).
        metrics["timing_s/tpu-sync/sampler_h2d_pure"] = t_h2d_pure
    return metrics


def _replica_key(replica: Any, index: int) -> str:
    """Identifies a rollout replica: its server address (the load balancer's server id), or its rank."""
    return getattr(replica, "server_address", None) or f"replica{_replica_rank(replica, index)}"


def _dead_replica_keys(manager: Any) -> set[str]:
    """The replicas dropped from the weight sync (and from request routing) for the rest of the run."""
    dead = getattr(manager, "_tpu_sync_dead_replicas", None)
    if dead is None:
        dead = manager._tpu_sync_dead_replicas = set()
    return dead


def _live_replicas(manager: Any) -> list[tuple[int, Any]]:
    """``(index, replica)`` of every rollout replica (``rollout_replicas``) that has not been dropped."""
    dead = _dead_replica_keys(manager)
    return [
        (index, replica)
        for index, replica in enumerate(rollout_replicas(manager))
        if _replica_key(replica, index) not in dead
    ]


def _rollout_load_balancers() -> list[tuple[list[str], Any]]:
    """``(server addresses, load balancer)`` of the rollout's request routers in this (driver) process.

    Only looked up when a replica is dropped, which is rare, so a scan of the live objects is cheap enough and does
    not depend on when the plugin's hooks were installed relative to verl creating its LLMServerManager.
    """
    try:
        from verl.workers.rollout.llm_server import LLMServerManager
    except ImportError:
        return []
    balancers = []
    for obj in gc.get_objects():
        if isinstance(obj, LLMServerManager) and getattr(obj, "global_load_balancer", None) is not None:
            balancers.append((list(getattr(obj, "server_addresses", None) or []), obj.global_load_balancer))
    return balancers


async def _drop_replicas(manager: Any, failed: list[tuple[int, Any, BaseException]], what: str, global_steps) -> None:
    """Drops replicas that failed or timed out on a weight-sync RPC, from the sync and from request routing.

    A dropped replica keeps its place in the replica list (and its units in the transfer, whose plan is cached for
    that destination), so the remaining replicas reuse the cached plan; it is only skipped by every RPC from now on.
    Taking it out of the load balancer matters as much as unblocking the sync: a dead engine fails its requests at
    once, so a least-in-flight balancer would otherwise send it most new sessions.
    """
    dead = _dead_replica_keys(manager)
    keys = []
    for index, replica, err in failed:
        key = _replica_key(replica, index)
        dead.add(key)
        keys.append(key)
        logger.error(
            f"[TPU-SYNC] Step {global_steps}: rollout replica {_replica_rank(replica, index)} ({key}) failed "
            f"{what} ({type(err).__name__}: {err}); dropping it from the weight sync and from request routing for the "
            f"rest of the run ({len(dead)}/{len(rollout_replicas(manager))} replicas dropped)"
        )
    unrouted = set(keys)
    # verl >= #8855: the load balancer lives in the LLMServerManager actor that owns the rollout pool; a PoolReplica's
    # key is its address there.
    pool_addresses = [replica.server_address for _, replica, _ in failed if getattr(replica, "server_address", None)]
    if pool_addresses:
        try:
            if await remove_from_load_balancer(manager, pool_addresses):
                unrouted.difference_update(pool_addresses)
        except Exception as e:
            if _salt_mode(manager):
                # A dropped replica keeps its old weights; with salting active it must not keep receiving requests.
                raise RuntimeError(
                    f"[TPU-SYNC] Step {global_steps}: could not remove dropped replicas {pool_addresses} from the "
                    f"rollout pool's load balancer while prefix-cache salting is enabled: {e}"
                ) from e
            logger.warning(f"[TPU-SYNC] Failed to remove {pool_addresses} from the rollout load balancer: {e}")
    for addresses, balancer in _rollout_load_balancers():
        gone = [key for key in keys if key in addresses]
        if not gone:
            continue
        unrouted.difference_update(gone)
        try:
            await asyncio.wait_for(balancer.remove_servers.remote(gone), timeout=60)
        except Exception as e:
            if _salt_mode(manager):
                # A dropped replica keeps its old weights; with salting active it must not keep receiving requests.
                raise RuntimeError(
                    f"[TPU-SYNC] Step {global_steps}: could not remove dropped replicas {gone} from the rollout "
                    f"load balancer while prefix-cache salting is enabled: {e}"
                ) from e
            logger.warning(f"[TPU-SYNC] Failed to remove {gone} from the rollout load balancer: {e}")
    if len(dead) >= len(rollout_replicas(manager)):
        first_error = failed[0][2]
        raise RuntimeError(
            f"[TPU-SYNC] Step {global_steps}: every rollout replica failed {what}; cannot continue "
            f"(first error: {type(first_error).__name__}: {first_error})"
        ) from first_error
    if unrouted and _salt_mode(manager):
        # Neither the rollout pool's owner nor a load balancer in this process took them out of routing, so nothing
        # confirms that the dropped replicas (still on their old weights) stopped receiving requests.
        raise RuntimeError(
            f"[TPU-SYNC] Step {global_steps}: dropped replicas {sorted(unrouted)} were not found in any rollout load "
            "balancer; while prefix-cache salting is enabled they must leave request routing"
        )


async def _call_live_replicas(manager: Any, what: str, call, global_steps) -> list[tuple[int, Any]]:
    """Runs ``call(replica, index)`` on every live replica, each bounded by ``TPU_SYNC_REPLICA_RPC_TIMEOUT_S``.

    Replicas that raise or time out are dropped (``_drop_replicas``); returns ``(index, result)`` of the others.
    """
    live = _live_replicas(manager)

    async def call_one(replica: Any, index: int) -> Any:
        # Awaited inside the coroutine so an error raised while issuing the call counts as that replica failing too.
        return await call(replica, index)

    results = await asyncio.gather(
        *[
            asyncio.wait_for(call_one(replica, index), timeout=TPU_SYNC_REPLICA_RPC_TIMEOUT_S)
            for index, replica in live
        ],
        return_exceptions=True,
    )
    answered, failed = [], []
    for (index, replica), result in zip(live, results, strict=True):
        if isinstance(result, BaseException):
            failed.append((index, replica, result))
        else:
            answered.append((index, result))
    if failed:
        await _drop_replicas(manager, failed, what, global_steps)
    return answered


async def _run_on_live_replicas(manager: Any, what: str, manager_call, replica_call, global_steps) -> None:
    """Runs a manager-wide call (``abort_replicas``/``resume_generation_replicas``) bounded by the replica timeout.

    While no replica has been dropped, the manager's own call runs as before. If it fails or times out (some replica
    stopped answering), or once a replica has been dropped, the call runs replica by replica
    (``_call_live_replicas``), which finds and drops the replicas that do not answer. Both calls are idempotent.
    """
    if not _dead_replica_keys(manager):
        try:
            await asyncio.wait_for(manager_call(), timeout=TPU_SYNC_REPLICA_RPC_TIMEOUT_S)
            return
        except Exception as e:
            logger.warning(
                f"[TPU-SYNC] Step {global_steps}: {what} failed on the rollout ({type(e).__name__}: {e}); "
                "retrying replica by replica"
            )
    await _call_live_replicas(manager, what, replica_call, global_steps)


def _tied_lm_head_report(
    global_steps: Optional[int], install_results: list, replica_labels: list[str], tied: bool
) -> None:
    """Logs the tied LM head check of every rollout worker, and fails the sync on a failed check when ``tied``.

    Logs ``install_tpu_sync_weights(...)["tied_lm_head"]`` of every rollout worker as one
    ``[TPU-SYNC TIED LM_HEAD | Step <s> | replica <r>] rank <k>: ...`` line, at WARNING so that the lines reach the
    job log at any ``VERL_LOGGING_LEVEL``. With ``tied`` (``engine_kwargs.tpu-sync.tie_word_embeddings``) it raises
    ``TPUSyncParityError`` (the caller has not resumed generation) when a worker returned no result, did not copy
    ``lm_head`` from the embedding or share it with the embedding (any other mode), or is not bitwise equal to it.
    With ``tied`` unset it only logs what it got and never raises.
    """
    step = global_steps or 0
    failures: list[str] = []
    for label, per_replica in zip(replica_labels, install_results, strict=True):
        workers = per_replica if isinstance(per_replica, list | tuple) else [per_replica]
        stats = [w for w in workers if isinstance(w, dict) and "h2d" in w]
        prefix = f"[TPU-SYNC TIED LM_HEAD | Step {step}{label or ' | replica 0'}]"
        if not stats:
            if tied:  # Option unset: report only, never raise (the checks below behave exactly as before).
                failures.append(f"{prefix} no rollout worker returned install results")
            continue
        for w in stats:
            r = w.get("tied_lm_head")
            if not isinstance(r, dict):
                if tied:
                    failures.append(f"{prefix} a worker returned no tied LM head check result")
                continue
            if r.get("max_abs_diff") is None:
                line = f"{prefix} rank {r.get('rank')}: lm_head {r.get('mode')}; not paired with an embedding"
            else:
                line = (
                    f"{prefix} rank {r.get('rank')}: lm_head {r.get('mode')}; "
                    f"max|lm_head - embed|={r['max_abs_diff']:.6g} "
                    f"({'bitwise equal' if r.get('equal') else 'DIFFERENT'}); "
                    f"checksum lm_head l1={r.get('lm_head_l1', float('nan')):.9g} "
                    f"l2sq={r.get('lm_head_l2sq', float('nan')):.9g} | embed l1={r.get('embed_l1', float('nan')):.9g} "
                    f"l2sq={r.get('embed_l2sq', float('nan')):.9g}; numel {r.get('numel')}"
                )
            if tied and (r.get("mode") not in ("copied", "shared") or r.get("equal") is not True):
                failures.append(line)
            else:
                logger.warning(line)
    if failures:
        raise TPUSyncParityError(
            "TIED LM_HEAD CHECK FAILED (fail-closed, generation not resumed):\n" + "\n".join(failures)
        )


def _replica_labels(manager: Any) -> list[str]:
    """Names each rollout replica in the parity log lines (empty strings with one replica)."""
    replicas = rollout_replicas(manager)
    if len(replicas) == 1:
        return [""]
    return [f" | replica {_replica_rank(replica, index)}" for index, replica in enumerate(replicas)]


async def _verify_parity(manager: Any, global_steps: Optional[int]) -> None:
    """Runs the optional norm parity check (``tpu_sync_parity``), naming the replicas when there are several."""
    await verify_rollout_parity(manager, global_steps, _replica_labels(manager))


apply_checkpoint_engine_manager_hooks()
gpu_trainer.apply_fsdp_engine_hooks()
