# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Google TPU platform implementation.

Registers the ``tpu`` platform and provides the device abstraction, the Ray resource
options, and the worker-environment plumbing a TPU process needs to join a slice. The
training engine, the generation engine and the weight-transfer path live elsewhere.

``torch_tpu`` mirrors part of the NVIDIA device API surface, so ``TPUDeviceModuleProxy``
adapts it to the memory-management calls verl expects. The platform class itself derives
from ``PlatformBase``: every device query, Ray resource option and environment variable is
defined here rather than inherited from another vendor's platform.
"""

import importlib
import logging
import math
import os
import re
from contextlib import contextmanager
from typing import Any, Callable, Mapping, Optional, Sequence

import ray
import torch

from verl.plugin.platform.platform_base import PlatformBase
from verl.plugin.platform.platform_manager import PlatformRegistry
from verl_hardware_plugin.accelerators.tpu import device_api as tpu_device_api
from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import extend_torchtitan_engine_config
from verl_hardware_plugin.accelerators.tpu.options import tpu_chips_per_host_override
from verl_hardware_plugin.accelerators.tpu.patches import reduce_avg_allreduce_patch

extend_torchtitan_engine_config()

logger = logging.getLogger(__name__)


def _ensure_torch_tpu() -> bool:
    """Try to import torch_tpu, which registers the ``tpu_dist`` distributed backend.

    Returns True if the TPU runtime is usable after the attempt.
    """
    if hasattr(torch, "tpu"):
        return True
    try:
        import torch_tpu  # noqa: F401

        return hasattr(torch, "tpu")
    except Exception as e:
        logger.debug("The current machine has no torch.tpu, because: %s", e)
    return False


_ensure_torch_tpu()  # Attempt at module load time so availability checks are faster later

# Environment variables a recipe exports in the shell that runs the driver and that TPU worker processes
# read: the libtpu / XLA compiler flags, and the plugin's own knobs (``VERL_TPU_*``, including ``VERL_TPU_SYNC_*``). Ray
# workers start from the raylet's environment, not the driver's, so the platform names them in the job's
# runtime_env for them to reach the trainer workers, the rollout servers and vLLM's engine workers.
TPU_FORWARDED_ENV_VARS = ("LIBTPU_INIT_ARGS", "XLA_FLAGS", "VERL_MOE_PAIRED_GEMM", "TORCH_TPU_TOPOLOGY")
TPU_FORWARDED_ENV_PREFIXES = ("VERL_TPU_",)
# Extra ``LIBTPU_INIT_ARGS`` / ``XLA_FLAGS`` appended only on ``RayWorkerGroup`` trainer/reference workers (never on
# vLLM rollout servers), e.g. ``--xla_tpu_scoped_vmem_limit_kib=65472``, TorchTitan's MoE SparseCore collective-offload
# flags, and ``--xla_enable_hlo_sharding_v3=false``.
TRAINER_EXTRA_LIBTPU_INIT_ARGS_ENV = "VERL_TPU_TRAINER_LIBTPU_INIT_ARGS"
TRAINER_EXTRA_XLA_FLAGS_ENV = "VERL_TPU_TRAINER_XLA_FLAGS"

# Base port for the TPU distributed slice builder mesh. Each local rank takes ``base + local_rank``.
TPU_PROCESS_BASE_PORT = 8471

# verl names the resource pool of each standalone rollout replica ``rollout_pool[_reward|_teacher]_<rank>[_<model
# key>]`` (``verl.workers.rollout.replica``); the dedicated pools are ``global_pool``, ``reward_pool`` and
# ``teacher_pool``. A replica's kind is its pool name without the rank, so policy, reward and teacher replicas (and the
# replicas of different teacher models) are told apart.
ROLLOUT_REPLICA_POOL_PREFIX = "rollout_"
_ROLLOUT_POOL_RANK = re.compile(r"^(rollout_pool(?:_reward|_teacher)?)_\d+(.*)$")


def rollout_replica_kind(name_prefix: Optional[str]) -> Optional[str]:
    """The kind of rollout replica whose resource pool this is (its name without the rank), or None for other pools."""
    name = name_prefix or ""
    if not name.startswith(ROLLOUT_REPLICA_POOL_PREFIX):
        return None
    match = _ROLLOUT_POOL_RANK.match(name)
    return match.group(1) + match.group(2) if match else re.sub(r"_\d+$", "", name)


def tpu_slices_held_by_placement_groups() -> dict[str, set[str]]:
    """``{slice: pool names}`` for the ``tpu-group-*`` slices that live placement groups reserve, cluster-wide.

    verl's ``RayResourcePool`` names its placement groups ``<pool>verl_group_<sizes>:<i>``, so the pool is the part
    of the name before ``verl_group_`` (the whole name for groups named otherwise). Removed groups are skipped.
    """
    from ray.util.placement_group import placement_group_table

    held: dict[str, set[str]] = {}
    for pg in placement_group_table().values():
        if pg.get("state") == "REMOVED":
            continue
        pool = (pg.get("name") or "").split("verl_group_", 1)[0]
        for bundle in (pg.get("bundles") or {}).values():
            for res in bundle:
                if res.startswith("tpu-group-"):
                    held.setdefault(res, set()).add(pool)
    return held


# TPU slice topology (an ``x,y,z`` chip mesh) keyed by the number of chips in the slice. The vLLM
# rollout (``rollout/tpu_vllm_patches.py``) resolves its mesh here too, so the trainer and the
# rollout agree on the physical layout of a given slice size.
DEFAULT_TPU_TOPOLOGY_MAP = {
    1: "1,1,1",
    2: "1,2,1",
    4: "2,2,1",
    8: "2,4,1",
    16: "4,4,1",
    32: "4,8,1",
    64: "8,8,1",
    128: "8,16,1",
    256: "16,16,1",
}

# Pod types are consulted first: a pod type names the physical slice exactly, whereas the chip
# count is only the number of chips this job was given and can be a subset of the slice.
TPU_POD_TYPE_TOPOLOGY_MAP = {
    "v6e-4": "2,2,1",
    "v6e-8": "2,4,1",
    "v6e-16": "4,4,1",
    "v6e-32": "4,8,1",
}

# Slices at or below this many chips live on a single host, so the chips are addressed within
# the host bounds rather than across them.
TPU_SINGLE_HOST_MAX_CHIPS = 4

# TPU 7x (Ironwood): a chip has two TensorCores that torch_tpu drives as two devices, one process each,
# so a slice is a 4-D mesh ``x,y,z,cores`` of its DEVICES (what ``world_size`` counts). The mesh of a pool
# that spans its whole GKE slice comes from the slice shape the TPU webhook puts in the pod's environment
# (``gke_tpu_slice_topology``). A Ray pool's mesh comes from its hosts' slice coordinates (the
# ``ray.io/tpu-worker-id`` / ``ray.io/tpu-topology`` node labels, see ``ray_tpu_pool_chip_topology``), so a
# pool that uses part of a slice gets the block of hosts it actually holds. This table is only the fallback
# when neither is available (no webhook variables and no Ray labels), keyed by device count: a host holds 4
# chips (``2x2x1``) = 8 devices, and the multi-host entries follow the GKE slice shapes (``2x2x2`` = 2 hosts,
# ``2x2x4`` = 4, ``2x4x4`` = 8, ``4x4x4`` = 16, ``4x4x8`` = 32). Only whole hosts are listed: on TPU 7x each
# physical chip (2 TensorCores) is the atomic ownership unit and the TPU HAL rejects 4-D sub-chip ``1,1,1,1``
# slices where the core axis is not 2. Rollout engines that use full chips on part of a host take
# ``TPU_V7X_SUBHOST_TOPOLOGY_MAP`` instead (see ``single_host_tpu_topology``).
TPU_V7X_CORES_PER_CHIP = 2
TPU_V7X_DEVICES_PER_HOST = 8
# The chips of one TPU 7x host, ``x,y,z``.
TPU_V7X_CHIPS_PER_HOST_BOUNDS = "2,2,1"
TPU_V7X_TOPOLOGY_MAP = {
    8: "2,2,1,2",
    16: "2,2,2,2",
    32: "2,2,4,2",
    64: "2,4,4,2",
    128: "4,4,4,2",
    256: "4,4,8,2",
    512: "4,8,8,2",
    1024: "8,8,8,2",
    2048: "8,8,16,2",
}
# The mesh of a rollout engine on part of one TPU 7x host, one process per TensorCore: TP=2 is one full chip
# (``1,1,1,2``) and TP=4 is two full chips (``1,2,1,2``). Validated on ``2x2x1`` hosts running four TP=2 or two TP=4
# vLLM engines side by side. Standalone sub-chip TP=1 (``1,1,1,1``) is unsupported on TPU 7x because both TensorCores
# of a physical chip share chip-level interconnect/routing, HBM access, and failure domain, and the TPU HAL rejects
# 4-D slices where the core axis is not 2. Only the single-host rollout uses this map; a trainer pool of 2 or 4
# devices is not validated and still needs ``TORCH_TPU_TOPOLOGY``.
TPU_V7X_SUBHOST_TOPOLOGY_MAP = {
    2: "1,1,1,2",
    4: "1,2,1,2",
}
# One process per TensorCore: every process is a ``1,1,1,1`` cell of a valid full-chip / multi-chip mesh.
TPU_V7X_PROCESS_BOUNDS = "1,1,1,1"


def tpu_generation(name: str) -> str:
    """The TPU generation (``v6e``, ``v7x``, ...) a pod type, accelerator type or Ray label names, or ``""``.

    Accepts the spellings of the sources the platform reads: GKE's ``TPU_ACCELERATOR_TYPE`` (``tpu7x``,
    ``tpu-v6e-slice``), Ray's ``ray.io/tpu-pod-type`` label (``v6e-8``, ``v7x-16``: Ray spells the 7x
    generation ``v7x``) and ``ray.io/accelerator-type`` label (``TPU-V6E``), and gcloud's ``tpu7x-16``.
    """
    name = name.strip().lower()
    if name.startswith("tpu-"):
        name = name[4:]
    elif name.startswith("tpu"):
        name = "v" + name[3:]  # Ray applies the same rule to GKE's spelling: tpu7x -> v7x
    return name.split("-", 1)[0]


def is_tpu_v7x(pod_type: str = "") -> bool:
    """Whether the slice is TPU 7x: ``pod_type`` (what Ray reports for the pool, see
    ``ray_tpu_accelerator_name``) or, failing that, GKE's ``TPU_ACCELERATOR_TYPE`` of this pod, which
    torchtitan's launcher tests the same way (``startswith("tpu7x")``)."""
    return tpu_generation(pod_type or os.environ.get("TPU_ACCELERATOR_TYPE", "")) == "v7x"


def _bounds(value: str) -> list[int]:
    text = value.strip().lower()
    if not text:
        return []
    parts = text.replace("x", ",").split(",")
    if any(not p.strip() for p in parts):
        raise ValueError(f"invalid topology bounds {value!r}")
    return [int(p.strip()) for p in parts]


def _topology_override(environ: Mapping[str, str], expected_ndim: int, expected_count: int) -> str:
    """Validated comma-separated ``TORCH_TPU_TOPOLOGY`` matching ``(expected_ndim, expected_count)``, else ``""``.

    ``torch_tpu`` C++ splits ``TORCH_TPU_TOPOLOGY`` only on ``','``, so ``'x'``/``'X'`` inputs are normalized to commas.
    """
    override = environ.get("TORCH_TPU_TOPOLOGY", "").strip()
    if not override:
        return ""
    try:
        dims = _bounds(override)
    except ValueError as e:
        raise ValueError(f"Invalid TORCH_TPU_TOPOLOGY={override!r}: expected {expected_ndim} positive integers") from e
    if any(d <= 0 for d in dims):
        raise ValueError(f"Invalid TORCH_TPU_TOPOLOGY={override!r}: topology dimensions must be positive integers")
    if len(dims) == expected_ndim and math.prod(dims) == expected_count:
        return ",".join(map(str, dims))
    return ""


def gke_tpu_slice_topology(environ: Optional[Mapping[str, str]] = None) -> tuple[str, int]:
    """The chip topology ``x,y,z`` and host count of this pod's slice from the GKE TPU webhook's variables.

    ``TPU_HOST_BOUNDS`` times ``TPU_CHIPS_PER_HOST_BOUNDS``, axis by axis, as torchtitan's launcher computes it
    (``TPU_TOPOLOGY`` names the same shape). Returns ``("", 0)`` outside a GKE TPU pod, e.g. on the Ray head.
    """
    environ = os.environ if environ is None else environ
    host_bounds = environ.get("TPU_HOST_BOUNDS", "").strip()
    chip_bounds = environ.get("TPU_CHIPS_PER_HOST_BOUNDS", "").strip()
    if not host_bounds or not chip_bounds:
        return "", 0
    hosts, chips = _bounds(host_bounds), _bounds(chip_bounds)
    if len(hosts) != len(chips) or any(h <= 0 for h in hosts) or any(c <= 0 for c in chips):
        return "", 0
    return ",".join(str(h * c) for h, c in zip(hosts, chips, strict=True)), math.prod(hosts)


def tpu_pool_chip_topology(
    worker_ids: Sequence[int], slice_topology: str, chips_per_host_bounds: str = TPU_V7X_CHIPS_PER_HOST_BOUNDS
) -> str:
    """The chip topology ``x,y,z`` of a pool of whole hosts of one slice, from the hosts' worker ids.

    The slice's hosts form a grid of ``slice_topology / chips_per_host_bounds`` hosts, numbered x-fastest (worker
    ``i`` sits at ``(i % hx, i // hx % hy, i // (hx * hy))``), as GKE assigns ``TPU_WORKER_ID``. The pool's mesh is
    the axis-aligned block of hosts it holds, times the chips per host.

    Raises:
        ValueError: if the shapes do not parse or do not divide, a worker id is outside the slice, or the hosts do
            not fill an axis-aligned block exactly (they are not a sub-mesh of the slice: set
            ``TORCH_TPU_TOPOLOGY``).
    """
    slice_chips, host_chips = _bounds(slice_topology), _bounds(chips_per_host_bounds)
    if len(slice_chips) != len(host_chips) or any(s % c for s, c in zip(slice_chips, host_chips, strict=True)):
        raise ValueError(f"slice topology {slice_topology!r} is not a grid of {chips_per_host_bounds!r} hosts")
    host_grid = [s // c for s, c in zip(slice_chips, host_chips, strict=True)]
    ids = sorted(set(worker_ids))
    if not ids or len(ids) != len(worker_ids) or ids[0] < 0 or ids[-1] >= math.prod(host_grid):
        raise ValueError(f"worker ids {list(worker_ids)} do not name distinct hosts of a {slice_topology} slice")
    coords = []
    for worker_id in ids:
        coord = []
        for grid_extent in host_grid:
            coord.append(worker_id % grid_extent)
            worker_id //= grid_extent
        coords.append(coord)
    low = [min(c[axis] for c in coords) for axis in range(len(host_grid))]
    extent = [max(c[axis] for c in coords) - low[axis] + 1 for axis in range(len(host_grid))]
    if math.prod(extent) != len(ids):
        raise ValueError(
            f"the pool's {len(ids)} hosts (worker ids {ids}) of the {slice_topology} slice do not form a block "
            f"of hosts (their bounding box is {'x'.join(map(str, extent))} hosts), so they are not a sub-mesh; set "
            "TORCH_TPU_TOPOLOGY='x,y,z,cores' for this pool"
        )
    return ",".join(str(e * c) for e, c in zip(extent, host_chips, strict=True))


def ray_tpu_pool_chip_topology(
    node_ips: Sequence[str], chips_per_host_bounds: str = TPU_V7X_CHIPS_PER_HOST_BOUNDS
) -> str:
    """The chip topology ``x,y,z`` of the pool on ``node_ips`` (in rank order), from the hosts' Ray TPU labels.

    Reads ``ray.io/tpu-slice-name``, ``ray.io/tpu-worker-id`` and ``ray.io/tpu-topology`` (the labels Ray sets on
    a TPU node from GKE's ``TPU_WORKER_ID`` / ``TPU_TOPOLOGY``) and returns ``tpu_pool_chip_topology`` of the pool.
    Returns ``""`` when it cannot tell: no Ray, a host without the labels, or hosts of more than one slice.

    Raises:
        ValueError: from ``tpu_pool_chip_topology`` when the labels show the hosts are not a block of their slice.
    """
    try:
        if not ray.is_initialized():
            return ""
        nodes = {node.get("NodeManagerAddress"): node for node in ray.nodes() if node.get("Alive")}
    except Exception as e:  # noqa: BLE001 - the caller falls back to the table
        logger.debug("Could not read the TPU node labels from Ray: %s", e)
        return ""
    labels = [nodes.get(ip, {}).get("Labels", {}) for ip in node_ips]
    keys = ("ray.io/tpu-slice-name", "ray.io/tpu-worker-id", "ray.io/tpu-topology")
    if not labels or any(not label.get(key) for label in labels for key in keys):
        logger.info("The pool's hosts carry no Ray TPU slice coordinates; the TPU 7x mesh comes from the table")
        return ""
    if len({(label[keys[0]], label[keys[2]]) for label in labels}) > 1:
        logger.info("The pool's hosts belong to more than one TPU slice; the TPU 7x mesh comes from the table")
        return ""
    try:
        worker_ids = [int(label["ray.io/tpu-worker-id"]) for label in labels]
    except (TypeError, ValueError):
        logger.warning(
            "Ignoring non-integer Ray TPU worker id labels %s; the TPU 7x mesh comes from the table",
            [label.get("ray.io/tpu-worker-id") for label in labels],
        )
        return ""
    raw_slice_topology = labels[0]["ray.io/tpu-topology"]
    try:
        slice_chips, host_chips = _bounds(raw_slice_topology), _bounds(chips_per_host_bounds)
    except ValueError:
        logger.warning(
            "Ignoring malformed Ray TPU topology label %r (chips_per_host_bounds=%r); "
            "the TPU 7x mesh comes from the table",
            raw_slice_topology,
            chips_per_host_bounds,
        )
        return ""
    if len(slice_chips) == len(host_chips) and all(
        c > 0 and s % c == 0 for s, c in zip(slice_chips, host_chips, strict=True)
    ):
        host_grid = [s // c for s, c in zip(slice_chips, host_chips, strict=True)]
        if math.prod(host_grid) < len(node_ips):
            logger.warning(
                "Ray TPU topology label %r holds only %d host(s), fewer than the pool's %d hosts (worker ids %s); "
                "ignoring per-host topology labels so the TPU 7x mesh comes from the table",
                raw_slice_topology,
                math.prod(host_grid),
                len(node_ips),
                worker_ids,
            )
            return ""
    topology = tpu_pool_chip_topology(worker_ids, raw_slice_topology, chips_per_host_bounds)
    if worker_ids != sorted(worker_ids):
        logger.warning(
            "The pool's hosts are not in slice order by rank (worker ids %s); libtpu numbers the processes of the "
            "%s mesh in slice order",
            worker_ids,
            topology,
        )
    return topology


def resolve_tpu_v7x_topology(
    num_devices: int,
    num_nodes: int,
    environ: Optional[Mapping[str, str]] = None,
    pool_chip_topology: str = "",
    pool_chip_topology_fn: Optional[Callable[[], str]] = None,
) -> str:
    """The 4-D ``x,y,z,cores`` mesh of ``num_devices`` TensorCore processes on ``num_nodes`` TPU 7x hosts.

    ``TORCH_TPU_TOPOLOGY`` overrides (normalized to comma-separated ``x,y,z,cores``). Otherwise, when the pool
    spans the slice the GKE webhook describes (its chips times the cores per chip are the devices, its hosts are
    the nodes), the mesh is that slice with the core axis appended, as torchtitan does. Else ``pool_chip_topology``
    (or ``pool_chip_topology_fn()``, evaluated lazily so ``TORCH_TPU_TOPOLOGY`` and whole-slice webhook topologies
    take precedence over ``ray_tpu_pool_chip_topology``) with the core axis. Only without either, e.g. outside Ray,
    does the pool take the whole-host shape of ``TPU_V7X_TOPOLOGY_MAP``.

    Raises:
        ValueError: if ``TORCH_TPU_TOPOLOGY`` is malformed, ``pool_chip_topology`` does not hold ``num_devices``, or
            nothing names a mesh for ``num_devices``.
    """
    environ = os.environ if environ is None else environ
    override = _topology_override(environ, expected_ndim=4, expected_count=num_devices)
    if override:
        return override
    slice_topology, slice_hosts = gke_tpu_slice_topology(environ)
    slice_devices = math.prod(_bounds(slice_topology)) * TPU_V7X_CORES_PER_CHIP if slice_topology else 0
    if slice_topology and slice_devices == num_devices and slice_hosts == num_nodes:
        return f"{slice_topology},{TPU_V7X_CORES_PER_CHIP}"
    if not pool_chip_topology and pool_chip_topology_fn is not None:
        pool_chip_topology = pool_chip_topology_fn()
    if pool_chip_topology:
        pool_devices = math.prod(_bounds(pool_chip_topology)) * TPU_V7X_CORES_PER_CHIP
        if pool_devices != num_devices:
            raise ValueError(
                f"The pool's hosts form a {pool_chip_topology} block of chips ({pool_devices} devices), but the pool "
                f"has {num_devices} devices. Set TORCH_TPU_TOPOLOGY='x,y,z,cores' to override."
            )
        pool_topology = f"{pool_chip_topology},{TPU_V7X_CORES_PER_CHIP}"
        table = TPU_V7X_TOPOLOGY_MAP.get(num_devices)
        if table and table != pool_topology:
            logger.info("Using the %s mesh of the pool's hosts rather than the table's %s", pool_topology, table)
        return pool_topology
    if slice_topology:
        logger.info(
            "The pool (%d devices on %d hosts) is part of the %s slice (%d devices on %d hosts); using the "
            "built-in shape for its size",
            num_devices,
            num_nodes,
            slice_topology,
            slice_devices,
            slice_hosts,
        )
    topology = TPU_V7X_TOPOLOGY_MAP.get(num_devices)
    if not topology:
        raise ValueError(
            f"Cannot determine the TPU 7x mesh for {num_devices} devices on {num_nodes} hosts. Set "
            "TORCH_TPU_TOPOLOGY='x,y,z,cores' to override. "
            f"Known device counts: {sorted(TPU_V7X_TOPOLOGY_MAP)}."
        )
    return topology


def tpu_v7x_process_env(topology: str, rank: int, local_rank: int) -> dict[str, str]:
    """The per-process variables of a TPU 7x mesh with one process per TensorCore.

    libtpu lays the mesh out by process: the process bounds are the whole topology, every process holds one
    device, and ``CLOUD_TPU_TASK_ID`` is the process's global rank (on v6e it is the index of its host).
    ``TPU_VISIBLE_DEVICES`` selects the process's TensorCore device: torch_tpu treats it as the source of
    truth and rewrites ``TPU_VISIBLE_CHIPS`` to match it, so the chip Ray assigns through
    ``TPU_VISIBLE_CHIPS`` plays no part (and pinning that variable by hand, with
    ``RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS``, makes Ray 2.56's core worker abort).
    """
    return {
        "TPU_PROCESS_BOUNDS": topology,
        "TPU_CHIPS_PER_PROCESS_BOUNDS": TPU_V7X_PROCESS_BOUNDS,
        "CLOUD_TPU_TASK_ID": str(rank),
        "TPU_VISIBLE_DEVICES": str(local_rank),
    }


def ray_tpu_accelerator_name(node_ips: Optional[list[str]] = None, node_ids: Optional[list[str]] = None) -> str:
    """The pod type or accelerator type Ray reports for a TPU node (``""`` without Ray or TPU nodes).

    Reads ``ray.io/tpu-pod-type``, else ``ray.io/accelerator-type``, of the alive TPU nodes. With
    ``node_ips`` or ``node_ids`` (the hosts of the pool being configured, by IP or Ray node id) only those
    nodes count, so a cluster that mixes generations is read per pool; when none of them is a TPU node Ray
    knows, this warns and returns ``""`` rather than describing some other node, and the caller falls back
    to the environment.
    """
    try:
        if not ray.is_initialized():
            return ""
        tpu_nodes = [node for node in ray.nodes() if "TPU" in node.get("Resources", {}) and node.get("Alive")]
    except Exception as e:
        logger.debug("Could not read the TPU node labels from Ray: %s", e)
        return ""
    if node_ips or node_ids:
        ips, ids = set(node_ips or ()), set(node_ids or ())
        tpu_nodes = [node for node in tpu_nodes if node.get("NodeManagerAddress") in ips or node.get("NodeID") in ids]
        if not tpu_nodes:
            logger.warning(
                "None of the pool's hosts %s is a TPU node Ray knows; the TPU type comes from the environment",
                sorted(ips | ids),
            )
            return ""
    names = []
    for node in tpu_nodes:
        labels = node.get("Labels", {})
        names.append(labels.get("ray.io/tpu-pod-type") or labels.get("ray.io/accelerator-type") or "")
    if len(set(names)) > 1:
        logger.warning("The pool's TPU nodes report different types %s; using %r", sorted(set(names)), names[0])
    return names[0] if names else ""


def tpu_mesh_env(total_chips: int, num_nodes: int, rank: int, local_rank: int, pod_type: str = "") -> dict[str, str]:
    """The complete mesh environment of one process of a slice, for the rollout's vLLM workers.

    The topology and bounds of ``resolve_tpu_topology_bounds`` and, on TPU 7x, the per-process variables of
    ``tpu_v7x_process_env``. Callers apply it after their generic defaults, so that on TPU 7x the task id is
    the process's global rank rather than its host's index.

    The trainer does not use it: its processes start torch_tpu in multi-process mode, which derives these
    variables itself (see ``PlatformTPU.get_tpu_env_vars``). A TP=1 rollout worker starts torch_tpu in
    single-device mode (vllm-torchtpu unsets ``WORLD_SIZE``), which derives only the visible device.
    """
    topology, host_bounds, chips_per_host_bounds, chips_per_host = resolve_tpu_topology_bounds(
        total_chips=total_chips, num_nodes=num_nodes, pod_type=pod_type
    )
    env = {
        "TORCH_TPU_TOPOLOGY": topology,
        "TPU_HOST_BOUNDS": host_bounds,
        "TPU_CHIPS_PER_HOST_BOUNDS": chips_per_host_bounds,
        "CHIPS_PER_HOST": chips_per_host,
    }
    if is_tpu_v7x(pod_type):
        env.update(tpu_v7x_process_env(topology, rank=rank, local_rank=local_rank))
    return env


def single_host_tpu_topology(num_chips: int, pod_type: str = "") -> str:
    """The mesh of ``num_chips`` chips (TensorCore devices on TPU 7x) of one host, e.g. a rollout replica that uses
    one host of a multi-host slice, or ``""`` when no mesh of that size is known.

    Such a replica must not inherit the slice's ``TORCH_TPU_TOPOLOGY`` (set by the GKE TPU webhook or the job):
    vllm-torchtpu builds the slice-builder addresses of its local workers only, and libtpu then fails with
    "Expected <slice chips> worker addresses, got <host chips>". On TPU 7x a TP=2 or TP=4 replica, which uses
    full chips on part of a host, takes the sub-host path (``TPU_V7X_SUBHOST_TOPOLOGY_MAP``). Sizes without a known
    mesh (including unsupported sub-chip ``1`` on TPU 7x) return ``""`` so that the caller keeps the inherited
    environment or rejects the configuration explicitly.
    """
    if is_tpu_v7x(pod_type):
        return TPU_V7X_TOPOLOGY_MAP.get(num_chips) or TPU_V7X_SUBHOST_TOPOLOGY_MAP.get(num_chips, "")
    return DEFAULT_TPU_TOPOLOGY_MAP.get(num_chips, "")


def resolve_tpu_topology_bounds(
    total_chips: int,
    num_nodes: int,
    pod_type: str = "",
    pool_chip_topology: str = "",
    pool_chip_topology_fn: Optional[Callable[[], str]] = None,
) -> tuple[str, str, str, str]:
    """Resolve ``(topology, host_bounds, chips_per_host_bounds, chips_per_host)`` for a TPU slice.

    Resolution order for the topology is: the ``TORCH_TPU_TOPOLOGY`` escape hatch (when its chip
    count matches ``total_chips``, ignoring a GKE TPU webhook variable inherited from a different
    slice where the caller/driver process happens to run), then the pod type reported by Ray, then
    the chip count.

    On TPU 7x (``pod_type`` or ``TPU_ACCELERATOR_TYPE`` names it) ``total_chips`` counts TensorCore
    devices, the topology is the 4-D mesh of ``resolve_tpu_v7x_topology`` (given ``pool_chip_topology`` or
    ``pool_chip_topology_fn``, the block of chips the pool's hosts hold, when the caller knows it) and every
    process is its own cell of the mesh, whatever the slice size.

    Raises:
        ValueError: if the topology cannot be determined. Guessing here is worse than failing:
            a wrong mesh does not error, it silently trains on part of the slice.
    """
    inferred_chips_per_host = max(1, total_chips // max(1, num_nodes))
    chips_per_host = str(tpu_chips_per_host_override() or inferred_chips_per_host)

    if is_tpu_v7x(pod_type):
        v7x_topology = resolve_tpu_v7x_topology(
            total_chips,
            num_nodes,
            pool_chip_topology=pool_chip_topology,
            pool_chip_topology_fn=pool_chip_topology_fn,
        )
        return v7x_topology, v7x_topology, TPU_V7X_PROCESS_BOUNDS, chips_per_host

    env_topology = _topology_override(os.environ, expected_ndim=3, expected_count=total_chips)
    topology = (
        env_topology or TPU_POD_TYPE_TOPOLOGY_MAP.get(pod_type.lower()) or DEFAULT_TPU_TOPOLOGY_MAP.get(total_chips)
    )
    if not topology:
        raise ValueError(
            f"Cannot determine the TPU topology for total_chips={total_chips} "
            f"(pod_type={pod_type!r}). Set TORCH_TPU_TOPOLOGY='x,y,z' to override. "
            f"Known chip counts: {sorted(DEFAULT_TPU_TOPOLOGY_MAP)}."
        )

    if total_chips <= TPU_SINGLE_HOST_MAX_CHIPS:
        host_bounds = "1,1,1"
        chips_per_host_bounds = topology if num_nodes == 1 else "1,1,1"
    else:
        host_bounds = topology
        chips_per_host_bounds = "1,1,1"

    return topology, host_bounds, chips_per_host_bounds, chips_per_host


def tpu_profiler_config_cls() -> Optional[type]:
    """torch_tpu's ``TpuProfilerConfig`` (importing it also registers its PrivateUse1 Kineto backend), or None."""
    for mod_name in ("torch_tpu._internal.profiler", "torch.tpu.profiler"):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:  # noqa: BLE001 - absent off TPU
            continue
        config_cls = getattr(mod, "TpuProfilerConfig", None)
        if config_cls is not None:
            return config_cls
    return None


class DummyTpuDeviceModule:
    """Fallback device module for CPU-only nodes and driver processes.

    Provides no-op implementations for torch.tpu APIs on processes where torch_tpu is not imported
    or no TPU devices are attached.
    """

    def is_available(self) -> bool:
        return False

    def set_device(self, device_index: Any) -> None:
        pass

    def current_device(self) -> int:
        return 0

    def device_count(self) -> int:
        return 0

    def synchronize(self) -> None:
        pass

    def manual_seed(self, seed: int) -> None:
        torch.manual_seed(seed)

    def manual_seed_all(self, seed: int) -> None:
        torch.manual_seed(seed)


class TPUDeviceModuleProxy:
    """The device module verl uses on TPU (``get_torch_device()``): ``torch.tpu`` plus what verl needs from it.

    verl calls every accelerator through a CUDA-style device module. ``torch.tpu`` (torch_tpu >= 0.2.0) provides
    part of that surface itself, e.g. ``get_device_properties``, ``get_device_name``, ``manual_seed_all`` and
    ``set_rng_state``, and those are forwarded unchanged. This class serves the rest:

    * Device queries that torch_tpu made internal (they raise when called from outside torch / torch_tpu) go
      through ``torch.accelerator`` (see ``device_api``).
    * The memory statistics (``memory_allocated``, ``max_memory_allocated``, ``memory_reserved``,
      ``max_memory_reserved``, ``memory_stats``, ``reset_peak_memory_stats``, ``mem_get_info``) come from the
      PJRT allocator, which torch_tpu exposes through ``torch.accelerator`` only (see ``device_api``).
    * ``empty_cache`` does nothing. PJRT manages TPU HBM itself and torch_tpu has nothing to release
      (``torch.accelerator.empty_cache`` is a no-op on TPU, as vllm-torchtpu's ``torch.cuda.empty_cache`` shim
      is); ``torch.tpu._clear_cache()`` evicts every compiled executable, so calling it would make each
      ``empty_cache()`` force recompilations.

    The proxy never modifies ``torch.tpu``: torchtitan's TPU support patches the same module with its own memory
    shims (``torchtitan.tools.utils``), and two patches of one module depend on import order.
    """

    def __init__(self, original_module):
        self.__dict__["_original_module"] = original_module

    def __getattr__(self, name):
        return getattr(self._original_module, name)

    def __setattr__(self, name, value):
        if name.startswith("_"):
            super().__setattr__(name, value)
        else:
            setattr(self._original_module, name, value)

    def is_available(self) -> bool:
        return tpu_device_api.is_available()

    def set_device(self, device_index: Any) -> None:
        pass

    def current_device(self) -> int:
        try:
            return tpu_device_api.current_device()
        except Exception as e:
            logger.warning(f"TPU current_device() failed: {e}")
            return 0

    def device_count(self) -> int:
        try:
            return tpu_device_api.device_count()
        except Exception as e:
            logger.warning(f"TPU device_count() failed: {e}")
            return 0

    def synchronize(self, device_index: Optional[int] = None) -> None:
        tpu_device_api.synchronize(device_index)

    # torch_tpu >= 0.2.0 makes these torch.tpu functions internal (they raise when called from
    # outside torch / torch_tpu), so they are served through torch.accelerator instead of being
    # forwarded to torch.tpu by __getattr__.
    def current_stream(self, device: Any = None):
        return tpu_device_api.current_stream(device)

    def set_stream(self, stream: Any) -> None:
        tpu_device_api.set_stream(stream)

    def device(self, device_index: Any):
        return tpu_device_api.device(device_index)

    def get_rng_state(self, device: Any = None) -> torch.Tensor:
        return tpu_device_api.get_rng_state(device)

    def initial_seed(self) -> int:
        return tpu_device_api.initial_seed()

    # Memory statistics: torch.tpu has none, torch.accelerator reports the PJRT allocator's (see device_api).
    def memory_allocated(self, device: Any = None) -> int:
        return tpu_device_api.memory_allocated(device)

    def max_memory_allocated(self, device: Any = None) -> int:
        return tpu_device_api.max_memory_allocated(device)

    def memory_reserved(self, device: Any = None) -> int:
        return tpu_device_api.memory_reserved(device)

    def max_memory_reserved(self, device: Any = None) -> int:
        return tpu_device_api.max_memory_reserved(device)

    def memory_stats(self, device: Any = None) -> dict[str, Any]:
        return tpu_device_api.memory_stats(device)

    def reset_peak_memory_stats(self, device: Any = None) -> None:
        tpu_device_api.reset_peak_memory_stats(device)

    def mem_get_info(self, device: Any = None) -> tuple[int, int]:
        return tpu_device_api.mem_get_info(device)

    def empty_cache(self) -> None:
        """Nothing to release; see the class docstring (never ``torch.tpu._clear_cache()``)."""


def driver_tpu_env_for_workers() -> dict[str, str]:
    """The forwarded variables (``TPU_FORWARDED_ENV_VARS`` and ``*_PREFIXES``) that are set and not empty."""
    return {
        name: value
        for name, value in os.environ.items()
        if value and (name in TPU_FORWARDED_ENV_VARS or name.startswith(TPU_FORWARDED_ENV_PREFIXES))
    }


def configure_torchrun_tpu_env() -> None:
    """Populate the torch_tpu multi-process environment when launched via ``torchrun``.

    In Ray single-controller runs (``sft_trainer_ray`` / ``main_ppo``), ``get_worker_env_vars``
    populates ``TORCH_TPU_SLICEBUILDER_ADDRESSES`` and ``TORCH_TPU_TOPOLOGY`` on each worker actor.
    In ``torchrun`` multi-controller runs (``verl.trainer.sft_trainer``), ``PlatformTPU()`` is
    instantiated inside ``auto_set_device`` / ``initialize_global_process_group`` before
    ``torch.distributed.init_process_group(backend="cpu:gloo,tpu:tpu_dist")`` runs. Setting the
    two from ``LOCAL_WORLD_SIZE`` / ``WORLD_SIZE`` lets ``torchrun`` work out of the box without a
    wrapper script; torch_tpu derives libtpu's per-process variables from them and from torchrun's
    ``RANK`` / ``LOCAL_RANK`` (see ``PlatformTPU.get_tpu_env_vars``).
    """
    if "LOCAL_RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return
    if "TORCH_TPU_SLICEBUILDER_ADDRESSES" in os.environ:
        return
    try:
        if ray.is_initialized():
            return
    except Exception:
        pass

    try:
        world_size = int(os.environ["WORLD_SIZE"])
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
    except ValueError:
        return

    if world_size < 1 or local_world_size < 1:
        return

    num_nodes = max(1, world_size // local_world_size)
    raw_hosts = os.environ.get("TPU_WORKER_HOSTNAMES")
    if raw_hosts:
        hostnames = [h.strip() for h in raw_hosts.split(",") if h.strip()]
    elif num_nodes == 1:
        hostnames = [os.environ.get("MASTER_ADDR", "127.0.0.1")]
    else:
        return

    if len(hostnames) != num_nodes:
        return

    sb_addresses = [
        f"{hostnames[r // local_world_size]}:{TPU_PROCESS_BASE_PORT + (r % local_world_size)}"
        for r in range(world_size)
    ]

    os.environ.setdefault("PJRT_DEVICE", "TPU")
    os.environ.setdefault("TORCH_TPU_SLICEBUILDER_ADDRESSES", ",".join(sb_addresses))
    os.environ.setdefault("TPU_WORKER_HOSTNAMES", ",".join(hostnames))

    pod_type = os.environ.get("TPU_ACCELERATOR_TYPE", "")
    try:
        topology, _, _, chips_per_host = resolve_tpu_topology_bounds(
            total_chips=world_size, num_nodes=num_nodes, pod_type=pod_type
        )
    except ValueError:
        return
    mesh_env = {"TORCH_TPU_TOPOLOGY": topology, "CHIPS_PER_HOST": chips_per_host}
    if is_tpu_v7x(pod_type):
        # The 4-D mesh of TensorCore processes replaces any other preset value (resolve_tpu_v7x_topology already
        # returned a TORCH_TPU_TOPOLOGY that fits the world size).
        os.environ.update(mesh_env)
    else:
        for name, value in mesh_env.items():
            os.environ.setdefault(name, value)


@PlatformRegistry.register(platform="tpu")
class PlatformTPU(PlatformBase):
    """Platform backend for Google TPUs.

    Answers device queries, builds the Ray resource options for TPU actors, and supplies
    the PJRT environment a worker needs. The parts of ``PlatformBase`` modelled on a CUDA
    device are answered explicitly here rather than inherited.
    """

    def __init__(self):
        super().__init__()
        reduce_avg_allreduce_patch.apply()
        configure_torchrun_tpu_env()
        original_tpu = getattr(torch, "tpu", DummyTpuDeviceModule())
        # torch.tpu itself is left untouched; the proxy adds what verl needs (see TPUDeviceModuleProxy).
        self._device_module = TPUDeviceModuleProxy(original_tpu)
        self._claimed_slices: set[str] = set()
        # Per rollout replica kind (see rollout_replica_kind): {slice: replicas placed on it} for the slices its
        # replicas claimed, in claim order.
        self._rollout_slices: dict[str, dict[str, int]] = {}

    @property
    def vendor_name(self) -> str:
        return "google"

    @property
    def device_name(self) -> str:
        return "tpu"

    @property
    def device_module(self):
        return self._device_module

    def current_device(self) -> int:
        return self.device_module.current_device()

    def device_count(self) -> int:
        return self.device_module.device_count()

    def set_device(self, device_index: int) -> None:
        self.device_module.set_device(device_index)

    def synchronize(self, device_index: Optional[int] = None) -> None:
        self.device_module.synchronize(device_index)

    def manual_seed(self, seed: int) -> None:
        torch.manual_seed(seed)

    def manual_seed_all(self, seed: int) -> None:
        self.device_module.manual_seed_all(seed)

    def empty_cache(self) -> None:
        # PJRT manages TPU HBM itself: there is no CUDA-style caching allocator to drain, so this does nothing
        # (TPUDeviceModuleProxy.empty_cache explains why it must not call torch.tpu._clear_cache()).
        self.device_module.empty_cache()

    def set_allocator_settings(self, settings: str) -> None:
        # TPU exposes no configurable caching allocator equivalent to CUDA's.
        pass

    def get_device_capability(self, device_index: int = 0) -> tuple[Optional[int], Optional[int]]:
        # TPU does not use the CUDA compute capability model.
        return (None, None)

    def is_available(self) -> bool:
        if hasattr(torch, "tpu"):
            return tpu_device_api.is_available()
        return False

    def is_platform_available(self, use_smi_check=False) -> bool:
        if os.environ.get("VERL_PLATFORM") == "tpu":
            return True
        if "TPU_NAME" in os.environ or "TPU_VISIBLE_DEVICES" in os.environ:
            return True
        # The env vars come first because a CPU-only Ray driver process has no chip attached
        # yet still belongs to a TPU job. Falling back to the runtime lets a plain TPU VM,
        # where nothing sets TPU_NAME, detect itself instead of defaulting to CUDA.
        return self.is_available()

    def ray_resource_name(self) -> str:
        return "TPU"

    def ray_resource_options(self, num_gpus: float) -> dict[str, Any]:
        tpu_chips = int(num_gpus)
        return {"resources": {"TPU": tpu_chips}} if tpu_chips >= 1 else {}

    def communication_backend_name(self) -> str:
        return "tpu_dist"

    def visible_devices_envvar(self) -> str:
        # Deliberately CUDA_VISIBLE_DEVICES, not TPU_VISIBLE_CHIPS. verl assigns
        # os.environ[this key] when launching vLLM servers; pointing it at
        # TPU_VISIBLE_CHIPS would overwrite the chip index managed by Ray.
        return "CUDA_VISIBLE_DEVICES"

    def is_ipc_supported(self) -> bool:
        # TPU has no CUDA-style IPC handle. verl derives ``use_shm = not is_support_ipc()``,
        # so returning False routes weight transfer through shared memory instead.
        return False

    def cudart(self) -> Any:
        # There is no CUDA runtime on a TPU host; PlatformBase documents None for "not applicable".
        return None

    # No TPU profiler or NVTX equivalent. PlatformBase asks platforms without profiling
    # support to make these no-ops: yield immediately, and start/stop do nothing.
    @contextmanager
    def nvtx_range(self, msg: str):
        yield

    def profiler_start(self) -> None:
        pass

    def profiler_stop(self) -> None:
        pass

    # verl's torch profiler (global_profiler.tool=torch), via PlatformBase's profiler hooks: torch_tpu
    # records TPU activity as PrivateUse1 and writes <save_path>/plugins/profile/<ts>/<host>_<rank>.xplane.pb
    # for XProf when given its TpuProfilerConfig. Without torch_tpu, only CPU events are recorded.
    def torch_profiler_activity(self) -> Optional[Any]:
        if tpu_profiler_config_cls() is None:
            return None
        return torch.profiler.ProfilerActivity.PrivateUse1

    def torch_profiler_kwargs(self, save_path: str, rank: int) -> dict[str, Any]:
        config_cls = tpu_profiler_config_cls()
        if config_cls is None:
            return {}
        return {"experimental_config": config_cls(run_dir=save_path, worker_rank=str(rank))}

    def ray_noset_envvars(self) -> list[str]:
        return []

    def supports_colocated_worker_groups(self) -> bool:
        # A TPU chip belongs to one process and cannot be shared between colocated WorkerGroups.
        return False

    def get_ray_init_kwargs(self) -> dict[str, Any]:
        """Pin the TPU platform inside Ray workers and forward the driver's TPU environment to them.

        ``LIBTPU_INIT_ARGS``, ``XLA_FLAGS`` and the ``VERL_TPU_*`` knobs that a recipe
        exports are set in the driver process only; a Ray worker inherits the raylet's environment. Naming
        them in the job-level ``runtime_env`` delivers them to every actor of the job, including actors
        created with a ``runtime_env`` of their own: Ray merges ``env_vars`` per key between a child and its
        parent (``ray.runtime_env._merge_runtime_env``), so the rollout servers and vLLM's engine workers get
        them as well as the trainer workers. ``main_ppo`` applies this ``runtime_env`` through ``ray.init``,
        which under ``ray job submit`` needs ``RAY_OVERRIDE_JOB_RUNTIME_ENV=1`` (the recipes set it).

        A forwarded value replaces the one in a worker's own environment, so a flag meant for every process
        goes in the recipe, not in the pod spec. Variables that are unset or empty in the driver's
        environment are not forwarded and the workers keep their own.
        """
        return {
            "runtime_env": {
                "env_vars": {"VERL_PLATFORM": "tpu", **driver_tpu_env_for_workers()},
            }
        }

    def auto_assign_accelerator_type(self, name_prefix: str, accelerator_type: Optional[str]) -> Optional[str]:
        """Pin a resource pool to its own TPU slice on multi-slice clusters.

        Called from ``verl.single_controller.ray.base.RayResourcePool.get_placement_groups``
        whenever ``device_name == "tpu"``; ``PlatformBase`` does not declare it, so the TPU
        platform has to provide it.

        A KubeRay TPU cluster advertises one ``tpu-group-<n>`` custom resource per slice. Without
        an affinity label a pool can straddle two slices, which the TPU mesh cannot span. Each pool
        gets the first slice that no earlier pool claimed, so the trainer and rollout pools land on
        different slices. Once every slice is claimed, the pool of a rollout replica (e.g. the 5th to 8th
        of eight TP=4 replicas on four single-host rollout slices) goes to the least loaded of the slices
        that replicas of its own kind (policy, reward or teacher; ``rollout_replica_kind``) claimed: the
        one with the fewest of those replicas per TPU device, the first claimed on a tie. On equal slices
        that is round-robin; a 2-host slice takes twice the replicas of a 1-host one. This assumes that
        every replica of a kind asks for the same number of devices (the pool name carries no demand),
        which holds for verl's rollout replicas of one model. A replica never lands on a slice that a
        dedicated pool (the trainer's ``global_pool``, ``reward_pool``, ``teacher_pool``) or a replica of
        another kind holds. Other pools, and rollout replicas whose kind holds no slice, share the last
        slice.

        Slices that placement groups of other processes already reserve count as claimed too (see
        ``_claim_slices_held_elsewhere``), so a pool created in another process than the trainer's (e.g. rollout
        replicas started inside verl's ``LLMServerManager`` actor) does not claim the trainer's slice again.
        """
        if accelerator_type is not None:
            return accelerator_type

        try:
            if ray.is_initialized():
                tpu_slices = set()
                # TPU devices per slice: the "TPU" resource of its alive hosts, which placement-group bundles ask for.
                slice_devices: dict[str, float] = {}
                for node in ray.nodes():
                    if node.get("Alive"):
                        resources = node.get("Resources", {})
                        for res in resources:
                            if res.startswith("tpu-group-"):
                                tpu_slices.add(res)
                                slice_devices[res] = slice_devices.get(res, 0.0) + float(resources.get("TPU", 0.0))
                slices = sorted(
                    tpu_slices,
                    key=lambda s: (
                        int(s.removeprefix("tpu-group-")) if s.removeprefix("tpu-group-").isdigit() else float("inf"),
                        s,
                    ),
                )
                kind = rollout_replica_kind(name_prefix)
                self._claim_slices_held_elsewhere(tpu_slices)
                for tpu_slice in slices:
                    if tpu_slice not in self._claimed_slices:
                        self._claimed_slices.add(tpu_slice)
                        if kind is not None:
                            self._rollout_slices.setdefault(kind, {})[tpu_slice] = 1
                        return tpu_slice
                if kind is not None:
                    own_slices = {s: n for s, n in self._rollout_slices.get(kind, {}).items() if s in tpu_slices}
                    if own_slices:
                        # Stacking the remaining replicas on one slice would ask it for more devices than it has,
                        # and their placement groups would never be scheduled. min() keeps the first claimed on a tie.
                        tpu_slice = min(own_slices, key=lambda s: own_slices[s] / (slice_devices.get(s) or 1.0))
                        self._rollout_slices[kind][tpu_slice] += 1
                        return tpu_slice
                if slices:
                    return slices[-1]
        except Exception as e:
            logger.debug("Could not auto-assign a TPU slice for %r: %s", name_prefix, e)

        return accelerator_type

    def _claim_slices_held_elsewhere(self, tpu_slices: set[str]) -> None:
        """Record the slices that placement groups this process did not create already reserve.

        ``_claimed_slices`` and ``_rollout_slices`` only know the pools this process assigned, and each process has
        its own platform object. Without this, the first pool assigned in a second process gets ``tpu-group-0``, the
        trainer's slice, whose devices the trainer already holds, and its placement group is never scheduled.
        Rollout replica pools found this way count toward their kind, so later replicas of the kind still spread
        over its slices.
        """
        try:
            held = tpu_slices_held_by_placement_groups()
        except Exception as e:
            logger.debug("Could not read the placement group table: %s", e)
            return
        for tpu_slice, pools in held.items():
            if tpu_slice not in tpu_slices or tpu_slice in self._claimed_slices:
                continue
            self._claimed_slices.add(tpu_slice)
            for pool in pools:
                kind = rollout_replica_kind(pool)
                if kind is not None:
                    own = self._rollout_slices.setdefault(kind, {})
                    own[tpu_slice] = own.get(tpu_slice, 0) + 1

    def configure_placement_group_bundle(
        self,
        bundle: dict,
        use_gpu: bool,
        device_name: str,
        name_prefix: str,
        accelerator_type: Optional[str] = None,
    ) -> None:
        """Shape a placement-group bundle for GKE TPU.

        Called unconditionally from ``verl.single_controller.ray.base.RayResourcePool``
        whenever ``device_name == "tpu"``; ``PlatformBase`` does not declare it, so the TPU
        platform has to provide it.

        The slice affinity is requested as a fractional amount so it acts as a label rather
        than a real reservation.
        """
        if use_gpu:
            bundle[device_name] = 1
        if accelerator_type is not None:
            bundle[accelerator_type] = 1e-4

    def get_tpu_env_vars(
        self,
        rank: int,
        world_size: int,
        local_rank: int,
        local_world_size: int,
        name_prefix: str,
        pgs: list,
    ) -> dict[str, str]:
        """Generate TPU-specific distributed environment variables for PJRT mesh initialization.

        ``pgs`` are the placement groups of the worker's resource pool. A pool is pinned to one
        slice (see ``auto_assign_accelerator_type``), so its bundles, in placement-group and
        bundle order, are exactly the processes of the PJRT mesh. This runs in the process that
        creates the workers (the trainer's TaskRunner), so nothing here may depend on the IP of
        the calling process -- it can be the head node or any TPU host.

        Only the slice's process addresses and topology are set. verl sets ``WORLD_SIZE`` on every worker, so
        torch_tpu (>= 0.2.0) starts its runtime in multi-process mode: from ``RANK``, ``LOCAL_RANK``,
        ``TORCH_TPU_SLICEBUILDER_ADDRESSES`` and ``TORCH_TPU_TOPOLOGY`` it derives libtpu's per-process variables
        (``CLOUD_TPU_TASK_ID``, ``TPU_VISIBLE_DEVICES`` / ``TPU_VISIBLE_CHIPS``, ``TPU_PROCESS_ADDRESSES``,
        ``TPU_PROCESS_PORT``, and the host, process and chip bounds) and overwrites any value set before, on TPU 7x
        as on v6e.

        Raises:
            RuntimeError: if Ray placed one placement group of a rollout replica on more than one host.
        """
        node_ip_map = {node["NodeID"]: node["NodeManagerAddress"] for node in ray.nodes() if node.get("Alive", False)}
        bundle_ips = []

        for pg in pgs:
            specs = ray._private.state.state.placement_group_table(pg.id)
            if specs.get("state") != "CREATED":
                continue
            bundles_map = specs.get("bundles_to_node_id", {})
            pg_hosts = sorted({node_ip_map.get(node_id, node_id) for node_id in bundles_map.values()})
            if len(pg_hosts) > 1 and (name_prefix or "").startswith(ROLLOUT_REPLICA_POOL_PREFIX):
                # verl creates one placement group per host of a rollout replica (a single-host replica has one), with
                # Ray's best-effort PACK (bin_pack=False), which can split it over hosts. Say so here, rather than fail
                # later on a mesh for devices of several hosts.
                raise RuntimeError(
                    f"Ray placed the {len(bundles_map)} bundles of one placement group of rollout worker group "
                    f"{name_prefix!r} on {len(pg_hosts)} hosts ({', '.join(pg_hosts)}), but a rollout replica's "
                    "placement group must hold the devices of one host: a replica on one host is a single-host mesh. "
                    "verl places rollout workers with Ray's best-effort PACK strategy (bin_pack=False), which can "
                    "split a placement group over partly used hosts."
                )
            for b_idx in sorted(bundles_map.keys()):
                node_id = bundles_map[b_idx]
                if node_id in node_ip_map:
                    bundle_ips.append(node_ip_map[node_id])

        base_port = TPU_PROCESS_BASE_PORT
        sb_addresses = [f"{ip}:{base_port + (b_idx % local_world_size)}" for b_idx, ip in enumerate(bundle_ips)]

        # Extract unique worker hostnames preserving rank order
        unique_hostnames = list(dict.fromkeys(bundle_ips))

        # Derive the mesh from the pod type Ray reports for this pool's hosts, falling back to the chip count.
        # A single-host rollout replica's worker group (rollout_[reward_|teacher_]standalone_<rank>) may be TP=2 or
        # TP=4 on TPU 7x, whose mesh comes from single_host_tpu_topology (TPU_V7X_SUBHOST_TOPOLOGY_MAP).
        tpu_type = ray_tpu_accelerator_name(node_ips=unique_hostnames)
        topology = (
            single_host_tpu_topology(world_size, pod_type=tpu_type)
            if len(unique_hostnames) == 1 and (name_prefix or "").startswith(ROLLOUT_REPLICA_POOL_PREFIX)
            else ""
        )
        if topology:
            chips_per_host = str(tpu_chips_per_host_override() or max(1, world_size))
        else:
            # On TPU 7x a pool of whole hosts takes the block of hosts it holds in its slice, from the hosts' Ray
            # labels, evaluated lazily so TORCH_TPU_TOPOLOGY and whole-slice GKE webhook topologies win before
            # ray_tpu_pool_chip_topology inspects host coordinates.
            whole_hosts = world_size == len(unique_hostnames) * TPU_V7X_DEVICES_PER_HOST
            pool_chip_topology_fn = (
                (lambda: ray_tpu_pool_chip_topology(unique_hostnames)) if is_tpu_v7x(tpu_type) and whole_hosts else None
            )
            topology, _, _, chips_per_host = resolve_tpu_topology_bounds(
                total_chips=world_size,
                num_nodes=len(unique_hostnames),
                pod_type=tpu_type,
                pool_chip_topology_fn=pool_chip_topology_fn,
            )

        return {
            "TORCH_TPU_SLICEBUILDER_ADDRESSES": ",".join(sb_addresses),
            "TORCH_TPU_TOPOLOGY": topology,
            "TPU_WORKER_HOSTNAMES": ",".join(unique_hostnames),
            "LOCAL_RANK": str(local_rank),
            "LOCAL_WORLD_SIZE": str(local_world_size),
            "CHIPS_PER_HOST": chips_per_host,
        }

    def get_worker_env_vars(
        self,
        resource_pool,
        rank: int,
        world_size: int,
        local_rank: int,
        local_world_size: int,
        name_prefix: str,
        device_name: str,
    ) -> dict[str, str]:
        """Return platform-specific TPU environment variables for worker nodes."""
        env_vars = {}
        if "VERL_PLATFORM" in os.environ:
            env_vars["VERL_PLATFORM"] = os.environ["VERL_PLATFORM"]
        trainer_libtpu = os.environ.get(TRAINER_EXTRA_LIBTPU_INIT_ARGS_ENV, "").strip()
        if trainer_libtpu:
            base_libtpu = os.environ.get("LIBTPU_INIT_ARGS", "").strip()
            env_vars["LIBTPU_INIT_ARGS"] = f"{base_libtpu} {trainer_libtpu}".strip()
        trainer_xla = os.environ.get(TRAINER_EXTRA_XLA_FLAGS_ENV, "").strip()
        if trainer_xla:
            base_xla = os.environ.get("XLA_FLAGS", "").strip()
            env_vars["XLA_FLAGS"] = f"{base_xla} {trainer_xla}".strip()
        for var in self.ray_noset_envvars():
            env_vars[var] = "1"
        # Everything but LOCAL_RANK is the same for every worker of a pool, and computing it costs one ray.nodes() plus
        # one GCS placement_group_table lookup per placement group (128 for a 512-chip trainer pool): ~131K RPCs and
        # 15-40 minutes of sequential actor creation for 1,024 workers. Cache it on the pool object, so it is computed
        # once per pool and cannot leak to another pool.
        pool_cache = (
            vars(resource_pool).setdefault("_verl_tpu_pool_env_cache", {}) if hasattr(resource_pool, "__dict__") else {}
        )
        cache_key = (world_size, local_world_size, name_prefix, device_name)
        cached = pool_cache.get(cache_key)
        if cached is not None:
            tpu_env = {**cached, "LOCAL_RANK": str(local_rank)}
        else:
            pgs = resource_pool.get_placement_groups(device_name=device_name)
            tpu_env = self.get_tpu_env_vars(
                rank=rank,
                world_size=world_size,
                local_rank=local_rank,
                local_world_size=local_world_size,
                name_prefix=name_prefix,
                pgs=pgs,
            )
            addresses = tpu_env.get("TORCH_TPU_SLICEBUILDER_ADDRESSES", "")
            if addresses and len(addresses.split(",")) == world_size:  # every bundle resolved to a host
                pool_cache[cache_key] = {k: v for k, v in tpu_env.items() if k != "LOCAL_RANK"}
        env_vars.update(tpu_env)
        return env_vars
