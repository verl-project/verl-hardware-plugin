# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""vLLM rollout replica and HTTP server for Google TPU.

Upstream verl builds the vLLM rollout through ``RolloutReplicaRegistry``. On TPU the plugin
registers a ``vllm`` loader that returns :class:`TPUvLLMReplica`. It keeps upstream's HTTP server
and its multi-node layout, and changes only what TPU needs:

* One server actor per host of the replica, as upstream does on GPU: node 0 runs the engine and
  the HTTP API, the other hosts run vLLM headless. Each server holds no chips; vLLM's ``mp``
  executor starts one worker per local chip (or TensorCore on TPU 7x), and vllm-torchtpu's ``mp``
  multi-host backend (``TPU_MULTIHOST_BACKEND=mp``) joins the hosts of the replica into one TPU
  mesh through a TCPStore rendezvous at the replica's master address.
* ``enable_sleep_mode=False``: vllm-torchtpu has no sleep mode.
* With ``checkpoint_engine.backend=tpu-sync``, vLLM's workers load the tpu-sync worker extension
  (``tpu_sync_worker_extension.py``), which receives the trainer's weights over the network.
* On TPU 7x, TP=2 and TP=4 replicas share their host with other replicas (e.g. 4 x TP=2 or 2 x TP=4 per host):
  each engine takes a slot of the host's devices and its own fixed ports (see ``subhost_engine_env``), and all the
  engines of a host must come from one controller (``claim_host_for_subhost_engines``). Standalone sub-chip TP=1
  engines are unsupported on TPU 7x.

The same logic previously lived behind ``get_resource_name() == "TPU"`` branches in verl's
``vllm_async_server.py`` and ``replica.py``.
"""

import asyncio
import fcntl
import inspect
import logging
import os
import socket
import time
import uuid

import ray

from verl.single_controller.ray import RayResourcePool, ResourcePoolManager
from verl.utils.distributed.device import get_device_name
from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer, vLLMReplica
from verl_hardware_plugin.accelerators.tpu.platform_tpu import (
    TPU_V7X_DEVICES_PER_HOST,
    TPU_V7X_SUBHOST_TOPOLOGY_MAP,
    is_tpu_v7x,
    ray_tpu_accelerator_name,
    single_host_tpu_topology,
)
from verl_hardware_plugin.accelerators.tpu.profilers.tpu_vllm_timeline import vLLMServerTimelineMixin
from verl_hardware_plugin.accelerators.tpu.rollout.keep_kv_errors import (
    KeepKVUnsupportedError,
    SubmissionGateTimeoutError,
)
from verl_hardware_plugin.accelerators.tpu.rollout.tpu_vllm_patches import (
    SUBHOST_ENGINE_ID_ENV,
    SUBHOST_MEGASCALE_PORT_ENV,
    patch_vllm_for_tpu,
)
from verl_hardware_plugin.accelerators.tpu.weight_sync.weight_sync_backends import TPU_SYNC_BACKEND, canonical_backend

logger = logging.getLogger(__name__)

try:  # verl's own bound for abort_all_requests' gate barrier, so both pause paths wait the same.
    from verl.workers.rollout.vllm.vllm_async_server import _GATE_BARRIER_TIMEOUT_S
except ImportError:  # a verl without the gate barrier; pause_generation_keep_kv refuses to run there
    _GATE_BARRIER_TIMEOUT_S = 60.0

# vLLM imports the worker extension by name in its worker processes.
TPU_SYNC_WORKER_EXTENSION_CLS = (
    "verl_hardware_plugin.accelerators.tpu.rollout.tpu_sync_worker_extension.vLLMTPUSyncWorkerExtension"
)

# Engines that share a host listen on fixed ports. Otherwise vllm-torchtpu draws MASTER_PORT and the slice-builder
# ports from Linux's ephemeral range with portpicker, which several engines and Ray workers starting at once on one
# host can race for ("bind ... Address already in use"). The engine at device offset ``o`` takes the ports from
# ``base + 20 * o``, so a host's engines use ``[base, base + 20 * devices + 300)``: 21000-21459 by default, clear of
# Ray's default worker ports (``ray start --min-worker-port 10002 --max-worker-port 19999``) and of Linux's ephemeral
# ports (32768-60999). ``check_subhost_port_block`` enforces that.
SUBHOST_PORT_BASE_ENV = "VERL_TPU_ROLLOUT_SUBHOST_PORT_BASE"
DEFAULT_SUBHOST_PORT_BASE = 21000
_PORTS_PER_DEVICE = 20
RAY_DEFAULT_WORKER_PORTS = (10002, 19999)
EPHEMERAL_PORTS = (32768, 60999)

# A host's sub-host engines must all belong to one controller: each controller assigns slots on its own, so engines
# of two controllers would take the same devices and ports. The first engine of a host claims it for its controller
# (``claim_host_for_subhost_engines``), and engines of any other controller fail at startup.
SUBHOST_OWNER_ENV = "VERL_TPU_SUBHOST_OWNER"
SUBHOST_CLAIM_FILE = "/tmp/verl_tpu_subhost_rollout.lock"
_CONTROLLER_ID = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
# Attempts to take over a claim that names another controller (see claim_host_for_subhost_engines).
_CLAIM_ATTEMPTS = 3

# {node id: {engine: slot}} and {node id: devices per engine} of the engines that share a host. Every replica of a
# job is launched from this process (asyncio.gather), so the table sees all the engines of a host. A slot, once
# given, never moves, whatever order the replicas arrive in, and an engine launched again under the same name (a
# restarted replica) gets its slot back.
_HOST_SLOTS: dict[str, dict[str, int]] = {}
_HOST_ENGINE_DEVICES: dict[str, int] = {}


def allocate_host_slot(node_id: str, engine: str, devices_per_engine: int, devices_per_host: int) -> int:
    """The slot of ``engine`` on host ``node_id``: the one it holds, else the lowest free one.

    Slot ``s`` holds the host's devices ``[s * devices_per_engine, (s + 1) * devices_per_engine)``.

    Raises:
        ValueError: if ``devices_per_engine`` does not divide the host, differs from the size of the engines
            already on the host, or every slot of the host is taken.
    """
    if devices_per_engine <= 0 or devices_per_host % devices_per_engine:
        raise ValueError(f"Engines of {devices_per_engine} devices do not tile a host of {devices_per_host} devices")
    if _HOST_ENGINE_DEVICES.setdefault(node_id, devices_per_engine) != devices_per_engine:
        raise ValueError(
            f"Host {node_id} already runs engines of {_HOST_ENGINE_DEVICES[node_id]} devices; cannot add {engine!r} "
            f"with {devices_per_engine}"
        )
    slots = _HOST_SLOTS.setdefault(node_id, {})
    if engine not in slots:
        free = sorted(set(range(devices_per_host // devices_per_engine)) - set(slots.values()))
        if not free:
            raise ValueError(
                f"Host {node_id} has no free slot for {engine!r}: its {devices_per_host // devices_per_engine} "
                f"slots of {devices_per_engine} devices are taken by {slots}"
            )
        slots[engine] = free[0]
    return slots[engine]


def release_host_slot(node_id: str, engine: str) -> None:
    """Free the slot of ``engine`` on ``node_id``, e.g. for a replacement engine under another name."""
    slots = _HOST_SLOTS.get(node_id, {})
    slots.pop(engine, None)
    if not slots:
        reset_host_slots(node_id)


def reset_host_slots(node_id: str | None = None) -> None:
    """Forget the slots of ``node_id``, or of every host."""
    if node_id is None:
        _HOST_SLOTS.clear()
        _HOST_ENGINE_DEVICES.clear()
    else:
        _HOST_SLOTS.pop(node_id, None)
        _HOST_ENGINE_DEVICES.pop(node_id, None)


def _subhost_port_base() -> int:
    return int(os.environ.get(SUBHOST_PORT_BASE_ENV, DEFAULT_SUBHOST_PORT_BASE))


def subhost_port_block(devices_per_host: int = TPU_V7X_DEVICES_PER_HOST) -> range:
    """Every port the engines that share one host may listen on (see ``subhost_engine_env``)."""
    base = _subhost_port_base()
    return range(base, base + _PORTS_PER_DEVICE * devices_per_host + 300)


def ray_worker_port_range() -> tuple[int, int]:
    """The ports Ray workers bind, when this process started the Ray node and knows them; else ``ray start``'s default.

    A process that connected to a running cluster cannot read the raylet's ``--min-worker-port`` /
    ``--max-worker-port``: with a custom range, keep ``VERL_TPU_ROLLOUT_SUBHOST_PORT_BASE`` clear of it by hand.
    """
    try:
        params = ray._private.worker._global_node._ray_params
        low, high = int(params.min_worker_port or 0), int(params.max_worker_port or 0)
        if 0 < low <= high:
            return low, high
    except Exception:
        pass
    return RAY_DEFAULT_WORKER_PORTS


def check_subhost_port_block(block: range) -> None:
    """Raise if ``block`` reaches into Ray's worker ports or Linux's ephemeral ports, or is not a valid port range."""
    if block.start < 1024 or block.stop > 65536:
        raise ValueError(f"Rollout engine ports {block.start}-{block.stop - 1} are outside 1024-65535")
    for name, (low, high) in (
        ("Ray's worker ports", ray_worker_port_range()),
        ("Linux's ephemeral ports", EPHEMERAL_PORTS),
    ):
        if block.start <= high and low < block.stop:
            raise ValueError(
                f"The ports of the rollout engines that share a host, {block.start}-{block.stop - 1}, overlap {name} "
                f"{low}-{high}. Set {SUBHOST_PORT_BASE_ENV} to a base that keeps them clear of both Ray's worker "
                f"ports and {EPHEMERAL_PORTS[0]}-{EPHEMERAL_PORTS[1]} (default {DEFAULT_SUBHOST_PORT_BASE})."
            )


def claim_host_for_subhost_engines(owner: str, path: str = SUBHOST_CLAIM_FILE) -> int:
    """Claim this host for the sub-host engines of controller ``owner``; return the descriptor that holds the claim.

    Engines of one controller share the claim: each holds a shared ``flock`` on ``path`` for the life of its process,
    and the file names the owner. An engine of another controller fails here rather than open the same devices and
    ports. A claim whose engines are all gone (the kernel drops their locks) is taken over: only then does the
    exclusive ``flock`` that writes the owner succeed. As the last engine of a claim may exit between a failed
    exclusive attempt and the read of the file, which then still names its controller, a claim that names another
    controller is tried a few times before the engine gives up.
    """
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        for _ in range(_CLAIM_ATTEMPTS):
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass  # live engines hold the claim
            else:
                data = owner.encode()
                os.pwrite(fd, data, 0)  # write before truncating, so the file always names a controller
                os.ftruncate(fd, len(data))
            fcntl.flock(fd, fcntl.LOCK_SH)  # keeps our claim, or waits out another engine's takeover
            holder = os.pread(fd, 4096, 0).decode()
            if holder == owner:
                return fd
            fcntl.flock(fd, fcntl.LOCK_UN)  # another controller's engines hold the claim, or did until just now
        raise RuntimeError(
            f"This host already runs TP=2 / TP=4 rollout engines of another controller ({holder}); this engine "
            f"belongs to {owner}. Engines that share a host must all come from one verl job's rollout, which "
            "assigns their devices and ports: give each job its own rollout hosts."
        )
    except BaseException:
        os.close(fd)
        raise


def subhost_engine_env(slot: int, devices_per_engine: int, replica_rank: int) -> dict[str, str]:
    """The environment of a vLLM engine in slot ``slot`` of a host it shares with other engines.

    Everything here is per engine; the per-worker part (MegaScale ports and libtpu log dir) is set in each worker by
    ``tpu_vllm_patches.patch_tpu_worker_subhost_env``, which ``SUBHOST_MEGASCALE_PORT_ENV`` switches on.
    """
    offset = slot * devices_per_engine
    block = _subhost_port_base() + _PORTS_PER_DEVICE * offset
    return {
        # vllm-torchtpu binds worker r to device offset + r: TPU_LOCAL_RANK_OFFSET in its spawn-time worker binding,
        # DEBUG_TPU_LOCAL_RANK_OFFSET where TPUWorker.init_device sets LOCAL_RANK. Neither is part of its compile
        # cache key.
        "TPU_LOCAL_RANK_OFFSET": str(offset),
        "DEBUG_TPU_LOCAL_RANK_OFFSET": str(offset),
        "ALLOW_MULTIPLE_LIBTPU_LOAD": "1",
        # torch_tpu's rendezvous and slice builder on this engine's ports.
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(block + 200),
        "TORCH_TPU_SLICEBUILDER_ADDRESSES": ",".join(f"localhost:{block + 300 + r}" for r in range(devices_per_engine)),
        # libtpu's MegaScale coordinator of this engine alone: the GKE TPU webhook's container-level value names the
        # pod, so every engine in the container would share it.
        "MEGASCALE_COORDINATOR_ADDRESS": f"127.0.0.1:{block}",
        SUBHOST_MEGASCALE_PORT_ENV: str(block),
        # The server actor claims the host for this controller (see claim_host_for_subhost_engines), and this
        # per-launch engine ID groups the engine's TP workers for StartSession serialization.
        SUBHOST_OWNER_ENV: _CONTROLLER_ID,
        SUBHOST_ENGINE_ID_ENV: f"{_CONTROLLER_ID}:slot{slot}:r{replica_rank}:{uuid.uuid4().hex[:8]}",
        # Compile caches of their own: key by TP size and local host slot (not global replica_rank).
        # Keying by replica alone handed one TP size's executables to another ("local device count is 0" when a TP=8
        # engine loaded TP=4 executables), and keying by local host slot preserves per-slot cache alignment and reuse
        # across warm restarts for TP=2 / TP=4 engines regardless of which global replica_rank Ray schedules there.
        "VLLM_CACHE_ROOT": f"/tmp/vllm_cache_tp{devices_per_engine}_s{slot}",
        "TORCHINDUCTOR_CACHE_DIR": f"/tmp/inductor_cache_tp{devices_per_engine}_s{slot}",
        "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": f"/tmp/tpu_tier3_tp{devices_per_engine}_s{slot}",
    }


_KEEP_NEEDS_VLLM_032 = "keep_kv_across_sync needs vLLM >= 0.32, whose AsyncLLM.pause_generation takes mode='keep'"


def _accepts_keyword(fn, name: str) -> bool:
    """Whether ``fn`` takes keyword ``name`` (True when its signature cannot be read or it takes ``**kwargs``)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return True
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


class TPUvLLMHttpServer(vLLMServerTimelineMixin, vLLMHttpServer):
    """``vLLMHttpServer`` with the TPU engine arguments."""

    def __init__(self, *args, **kwargs):
        # This actor builds the vLLM engine and starts its EngineCore process, so patch vLLM before
        # anything else. The patches carry themselves into the EngineCore and vLLM's workers.
        patch_vllm_for_tpu()
        owner = os.environ.get(SUBHOST_OWNER_ENV)
        # Held until this actor exits; the engine's processes are its children.
        self._subhost_host_claim = claim_host_for_subhost_engines(owner, SUBHOST_CLAIM_FILE) if owner else None
        try:
            super().__init__(*args, **kwargs)
        except BaseException:
            if self._subhost_host_claim is not None:
                os.close(self._subhost_host_claim)  # an engine that fails to start gives the host back
            raise

    def _preprocess_engine_kwargs(self, engine_kwargs: dict) -> None:
        super()._preprocess_engine_kwargs(engine_kwargs)
        # engine_kwargs is merged last into the vLLM CLI args, so this wins over the default.
        engine_kwargs["enable_sleep_mode"] = False
        # vllm-torchtpu's EP data-parallel workers (tpu_worker.init_device) rendezvous on TORCH_TPU_DP_MASTER_ADDR/PORT,
        # which must be identical on every host of the replica: derive them from the replica's master address/port.
        config = getattr(self, "config", None)
        if getattr(config, "data_parallel_size", 1) > 1 and getattr(self, "_master_address", None):
            dp_port = int(self._master_port) + 1 if getattr(self, "_master_port", None) else 29600
            os.environ["TORCH_TPU_DP_MASTER_ADDR"] = str(self._master_address)
            os.environ["TORCH_TPU_DP_MASTER_PORT"] = str(dp_port)

    def _get_worker_extension_cls(self) -> str:
        # The tpu-sync checkpoint engine transfers weights straight into vLLM's workers, which need the
        # methods of the tpu-sync worker extension. Other backends keep upstream's extension.
        checkpoint_engine = getattr(getattr(self, "config", None), "checkpoint_engine", None)
        if canonical_backend(getattr(checkpoint_engine, "backend", None)) == TPU_SYNC_BACKEND:
            return TPU_SYNC_WORKER_EXTENSION_CLS
        return super()._get_worker_extension_cls()

    async def pause_generation_keep_kv(self) -> int:
        """Pauses generation for a weight sync, keeping the in-flight requests and their KV cache.

        The tpu-sync checkpoint engine calls this instead of ``abort_all_requests`` when
        ``engine_kwargs.tpu-sync.keep_kv_across_sync`` is set. vLLM's ``keep`` mode freezes the scheduler with the
        requests in place, and ``clear_cache=False`` keeps their KV blocks and the prefix cache, so after
        ``resume_generation`` the requests continue decoding with the new weights.

        Like ``abort_all_requests``, this closes verl's submission gate first and waits for the admissions already
        past it to land in the engine. Requests that arrive during the sync park at the gate until
        ``resume_generation`` reopens it, after ``set_global_steps``, so they are salted (``prefix_cache_salt``) and
        tagged with the weights they actually run on. If the pause fails, the gate is reopened before the error
        propagates.

        Requests admitted before the gate closed keep the salt of the version they were admitted on, including
        those still waiting in vLLM's scheduler queue without a prefill: after the resume they prefill on the new
        weights and may read and write blocks under that older salt. Like the running requests, they straddle the
        sync by design, and their start version is the admission version. No request admitted after the gate
        closes uses an older salt.

        Returns:
            The number of requests kept in flight (0 on the actors of a multi-node replica that own no engine).

        Raises:
            KeepKVUnsupportedError: vLLM's ``pause_generation`` takes no ``mode`` (vLLM older than 0.32), or this
                verl has no submission gate. The caller may abort instead.
            SubmissionGateTimeoutError: with ``external_kv_cache_invalidation="salt"``, an admission did not land
                before the gate timeout. The weight update must not proceed.
        """
        # Only node rank 0 owns AsyncLLM and serves generate (see vLLMHttpServer.abort_all_requests).
        if self.node_rank != 0:
            return 0
        if not all(hasattr(self, name) for name in ("_submission_paused", "_resume_event", "_admitting")):
            raise KeepKVUnsupportedError(
                "keep_kv_across_sync needs a verl whose vLLMHttpServer has the submission gate"
            )
        # Checked before closing the gate, so an unsupported vLLM falls back to aborting without first waiting out
        # the in-flight admissions.
        if not _accepts_keyword(self.engine.pause_generation, "mode"):
            raise KeepKVUnsupportedError(_KEEP_NEEDS_VLLM_032)
        try:
            await self._close_submission_gate_for_sync()
            kept = len(self.engine.output_processor.request_states)
            try:
                await self.engine.pause_generation(mode="keep", clear_cache=False)
            except TypeError as e:
                # The signature check above normally catches an old vLLM; a TypeError raised inside pause_generation is
                # classified the same way, which only makes the sync abort (re-closing the gate and clearing caches).
                raise KeepKVUnsupportedError(_KEEP_NEEDS_VLLM_032) from e
        except BaseException:
            # Never leave the gate closed behind a failed pause: requests would park until some later resume.
            await self._reopen_submission_gate()
            raise
        logger.info(f"Paused generation for a weight sync, keeping {kept} requests and their KV cache")
        return kept

    async def _reopen_submission_gate(self) -> None:
        """Reopens verl's submission gate after a failed keep pause.

        Calls verl's ``vLLMHttpServer.open_submission_gate`` directly, bypassing the timeline's wrapper (there was no
        completed pause to record); a verl without it gets the same state set here.
        """
        open_gate = getattr(vLLMHttpServer, "open_submission_gate", None)
        if open_gate is not None:
            await open_gate(self)
            return
        self._rejecting = False
        self._submission_paused = False
        self._resume_event.set()

    async def _close_submission_gate_for_sync(self) -> None:
        """Closes verl's submission gate and waits for in-flight admissions, as ``abort_all_requests`` does.

        New requests park in ``_park_until_admitted`` until ``open_submission_gate`` (run by
        ``resume_generation``). Under ``external_kv_cache_invalidation="salt"`` a straggler would run on the new
        weights under the old salt, so a timeout raises; otherwise it logs and proceeds.
        """
        self._submission_paused = True
        self._rejecting = False
        self._resume_event.clear()
        deadline = time.monotonic() + _GATE_BARRIER_TIMEOUT_S
        while self._admitting > 0:
            if time.monotonic() > deadline:
                if getattr(self.config, "external_kv_cache_invalidation", "reset") == "salt":
                    raise SubmissionGateTimeoutError(
                        f"Submission gate barrier timed out with {self._admitting} admission(s) in flight"
                    )
                logger.warning(
                    "Submission gate barrier timed out with %d admission(s) in flight, proceeding", self._admitting
                )
                break
            await asyncio.sleep(0.01)


class TPUvLLMReplica(vLLMReplica):
    """vLLM rollout replica for TPU: one server actor per host, none of which holds a chip."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(TPUvLLMHttpServer)

    async def pause_generation_keep_kv(self) -> int:
        """Pauses every server for a weight sync, keeping the in-flight requests and their KV cache.

        ``resume_generation`` resumes them. Returns the number of requests kept in flight.
        """
        kept = await asyncio.gather(*[server.pause_generation_keep_kv.remote() for server in self.servers])
        return sum(kept)

    async def init_standalone(self, resource_pool: RayResourcePool | None = None):
        # verl builds a standalone replica's workers with bin_pack=False: Ray's best-effort PACK, which fills the
        # best-scored host and puts the remaining bundles on others, so it can split a replica over partly used hosts.
        # A replica on one host hands verl its pool with a STRICT_PACK placement group instead. A verl whose
        # init_standalone takes no pool (before verl-project/verl#7993) keeps PACK, and a split replica fails in
        # PlatformTPU.get_tpu_env_vars or TPUvLLMReplica.launch_servers.
        if (
            resource_pool is None
            and self.nnodes == 1
            and "resource_pool" in inspect.signature(super().init_standalone).parameters
        ):
            resource_pool = self._single_host_pool()
        if resource_pool is None:
            await super().init_standalone()
        else:
            await super().init_standalone(resource_pool=resource_pool)

    def _single_host_pool(self) -> RayResourcePool:
        """verl's standalone pool of this replica (same name and spec), with its placement group created now by
        STRICT_PACK: on one host, or pending until a host has room. verl's worker group reuses that placement group."""
        kind = "_reward" if self.is_reward_model else "_teacher" if self.is_teacher_model else ""
        name = f"rollout_pool{kind}_{self.replica_rank}{self.name_suffix}"
        manager = ResourcePoolManager(
            resource_pool_spec={name: [self.gpus_per_replica_node]}, mapping=None, max_colocate_count=2
        )
        manager.create_resource_pool()
        pool = manager.resource_pool_dict[name]
        pool.get_placement_groups(strategy="STRICT_PACK", device_name=get_device_name())
        return pool

    def _server_actor_name(self, node_rank: int = 0) -> str:
        kind = "_reward" if self.is_reward_model else "_teacher" if self.is_teacher_model else ""
        return f"{self._get_server_name_prefix()}server{kind}_{self.replica_rank}_{node_rank}{self.name_suffix}"

    def _get_server_env_vars(self, node_ids: list[str]) -> dict[str, str]:
        env_vars = {
            **super()._get_server_env_vars(node_ids),
            # vllm-torchtpu's default; set so that a job-level value cannot switch the replica to the Ray backend.
            "TPU_MULTIHOST_BACKEND": "mp",
        }
        if self.nnodes == 1:
            # A replica on one host (e.g. one of several replicas on a multi-host rollout slice) is its own mesh; it
            # must not inherit the slice's TORCH_TPU_TOPOLOGY. Multi-host replicas get theirs from vllm-torchtpu's
            # rendezvous. The TPU type comes from the replica's host, not from this process's environment, which
            # may be a CPU Ray head without TPU_ACCELERATOR_TYPE. On TPU 7x a TP=2 or TP=4 replica gets the mesh
            # of its one chip or two chips; standalone sub-chip TP=1 is rejected explicitly, and other sizes without
            # a known mesh keep the inherited environment, as before.
            chips_per_host = self.gpus_per_replica_node
            pod_type = ray_tpu_accelerator_name(node_ids=list(node_ids))
            if is_tpu_v7x(pod_type) and chips_per_host == 1:
                raise ValueError(
                    "Standalone TP=1 (sub-chip 1,1,1,1) vLLM rollout replicas are not supported on TPU 7x. "
                    "Each TPU 7x physical chip (2 TensorCores) is the atomic ownership unit because both TensorCores "
                    "share chip-level interconnect/routing, HBM access, and failure domain, and the TPU HAL rejects "
                    "4-D sub-chip slices where the core axis is not 2. Use tensor_model_parallel_size>=2 "
                    "(e.g., TP=2 for 4 engines/host, TP=4 for 2 engines/host, or TP=8 per host)."
                )
            topology = single_host_tpu_topology(chips_per_host, pod_type=pod_type)
            if topology:
                env_vars["TORCH_TPU_TOPOLOGY"] = topology
            else:
                logger.warning(
                    "No single-host TPU mesh of %d chips (TPU type %r); the rollout replica keeps the inherited "
                    "TORCH_TPU_TOPOLOGY",
                    chips_per_host,
                    pod_type,
                )
            # Such a replica uses part of its host and shares it with other replicas (auto_assign_accelerator_type
            # spreads them over the rollout slices), so it takes a slot of the host's devices and ports of its own.
            if is_tpu_v7x(pod_type) and chips_per_host in TPU_V7X_SUBHOST_TOPOLOGY_MAP:
                check_subhost_port_block(subhost_port_block())
                node_id = node_ids[0]
                name = self._server_actor_name()
                slot = allocate_host_slot(node_id, name, chips_per_host, TPU_V7X_DEVICES_PER_HOST)
                env_vars = {**env_vars, **subhost_engine_env(slot, chips_per_host, self.replica_rank)}
                logger.info(
                    "Rollout engine %s takes slot %d (devices %d-%d) of host %s",
                    name,
                    slot,
                    slot * chips_per_host,
                    (slot + 1) * chips_per_host - 1,
                    node_id,
                )
        return env_vars

    async def launch_servers(self):
        # Engine-internal DP is supported only as vLLM's expert-parallel DP (EP = DP x TP, e.g. Qwen3.8-2.4T DP=8 x TP=8
        # on a 32-chip replica), whose DP ranks share one MoE mesh; plain DP groups would each need their own TPU mesh.
        dp_size = self.config.data_parallel_size
        ep_size = getattr(self.config, "expert_parallel_size", 1) or 1
        if dp_size > 1 and not (ep_size > 1 and ep_size == dp_size * self.config.tensor_model_parallel_size):
            raise NotImplementedError(
                "actor_rollout_ref.rollout.data_parallel_size="
                f"{self.config.data_parallel_size} is not supported on TPU. The TPU "
                "distributed runtime requires each compiled program to span the whole "
                "TPU mesh, but a single DP group only spans "
                f"tensor_model_parallel_size={self.config.tensor_model_parallel_size} "
                "chips. Set actor_rollout_ref.rollout.data_parallel_size=1 instead: verl "
                "then creates one rollout replica per tensor_model_parallel_size chips, "
                "which is equivalent to engine-internal data parallelism."
            )
        if self.nnodes == 1 and getattr(self, "workers", None):
            # Upstream launch_servers queries every worker's node id, then slices
            # worker_node_ids[::gpus_per_replica_node] (only worker 0 when nnodes == 1). Check every worker here so a
            # replica split across hosts by Ray's PACK strategy fails before any server starts: its engine runs on
            # worker 0's host and opens that host's devices.
            node_ids = await asyncio.gather(
                *[
                    worker.__ray_call__.remote(lambda self: ray.get_runtime_context().get_node_id())
                    for worker in self.workers
                ]
            )
            hosts = sorted(set(node_ids))
            if len(hosts) > 1:
                raise RuntimeError(
                    f"Rollout replica {self.replica_rank} must run on one host, but Ray placed its {len(node_ids)} "
                    f"workers on {len(hosts)} hosts ({', '.join(hosts)}): its engine would open devices of other "
                    "replicas. verl places rollout workers with Ray's best-effort PACK strategy (bin_pack=False), "
                    "which can split a replica over partly used hosts."
                )
        await super().launch_servers()
