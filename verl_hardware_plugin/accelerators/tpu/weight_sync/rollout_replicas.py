# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""The rollout replicas a TPU weight sync talks to, also when verl keeps them in its rollout pool actor.

The ``tpu-sync`` and ``ray-plasma-store`` checkpoint engines call each rollout replica (``server_handle``,
``abort_all_requests``, ``resume_generation``, ...). verl's ``CheckpointEngineManager`` used to hold those replicas in
``manager.replicas``. Since verl-project/verl#8855 the V1 trainers build it with a ``RolloutPoolHandle`` instead
(``manager.replicas`` is ``None``): the replicas live in the ``LLMServerManager`` actor, and the manager asks the pool
for ``RolloutPoolTargets`` (the replicas' worker and server actors) before every weight update.

``refresh_rollout_replicas`` returns ``manager.replicas`` when the manager has them, and otherwise builds a
``PoolReplica`` per replica of the pool from its current targets. Call it once at the start of a sync; the other
helpers of the sync then read the same list through ``rollout_replicas``.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

_POOL_REPLICAS_ATTR = "_verl_tpu_pool_replicas"


@dataclass
class PoolReplica:
    """A rollout replica of verl's rollout pool, seen from the driver through its actors.

    Has the attributes and methods of ``RolloutReplica`` that the TPU weight syncs use. The calls go to the replica's
    main server (node rank 0), which owns its vLLM engine: the other servers of a multi-host replica own none, and
    their abort, pause and resume are no-ops.
    """

    replica_rank: int
    """Position of the replica in its pool, stable across syncs while the pool keeps its replicas."""

    world_size: int
    """Number of rollout workers (one per chip)."""

    server_handle: Any
    """The replica's main server actor."""

    workers: list = field(default_factory=list)
    """The replica's worker actors."""

    server_address: Optional[str] = None
    """The replica's address in the rollout load balancer, if the pool's owner reported it."""

    async def abort_all_requests(self, reject_request: bool = False) -> None:
        if reject_request:
            await self.server_handle.abort_all_requests.remote(reject_request=True)
        else:
            await self.server_handle.abort_all_requests.remote()

    async def resume_generation(self) -> None:
        await self.server_handle.resume_generation.remote()

    async def pause_generation_keep_kv(self) -> int:
        return await self.server_handle.pause_generation_keep_kv.remote()


def rollout_pool(manager: Any) -> Any:
    """The manager's ``RolloutPoolHandle`` (verl >= #8855), or ``None`` when it keeps its own replicas."""
    if getattr(manager, "replicas", None) is not None:
        return None
    return getattr(manager, "_rollout", None)


def rollout_replicas(manager: Any) -> list:
    """``manager.replicas``, or the ``PoolReplica`` list of the last ``refresh_rollout_replicas``."""
    replicas = getattr(manager, "replicas", None)
    if replicas is not None:
        return replicas
    return getattr(manager, _POOL_REPLICAS_ATTR, None) or []


def _actor_key(handle: Any) -> Any:
    to_hex = getattr(getattr(handle, "_actor_id", None), "hex", None)
    return to_hex() if callable(to_hex) else id(handle)


async def refresh_rollout_replicas(manager: Any) -> list:
    """Returns the replicas a sync must reach now, building ``PoolReplica`` views when verl keeps them in a pool.

    ``RolloutPoolTargets`` lists one server per replica (``server_handles``, with ``replica_world_sizes``) and the
    workers of all replicas one replica after the other (``worker_handles``), which this splits by world size.
    """
    pool = rollout_pool(manager)
    if pool is None:
        return rollout_replicas(manager)
    targets = await pool.weight_transfer_targets()
    servers, world_sizes = list(targets.server_handles), [int(n) for n in targets.replica_world_sizes]
    if len(servers) != len(world_sizes):
        raise RuntimeError(
            f"The rollout pool reported {len(servers)} servers but {len(world_sizes)} replica world sizes"
        )
    workers = list(targets.worker_handles)
    if workers and sum(world_sizes) != len(workers):
        logger.warning(
            "The rollout pool reported %d workers for replica world sizes %s; not assigning workers to replicas",
            len(workers),
            world_sizes,
        )
        workers = []
    addresses = await _server_addresses(pool)
    replicas, offset = [], 0
    for index, (server, world_size) in enumerate(zip(servers, world_sizes, strict=True)):
        replicas.append(
            PoolReplica(
                replica_rank=index,
                world_size=world_size,
                server_handle=server,
                workers=workers[offset : offset + world_size] if workers else [],
                server_address=addresses.get(_actor_key(server)),
            )
        )
        offset += world_size
    setattr(manager, _POOL_REPLICAS_ATTR, replicas)
    return replicas


async def _server_addresses(pool: Any) -> dict:
    """``{server actor: load-balancer address}`` from the pool's owner (``LLMServerManager.get_server_registry``)."""
    owner = getattr(pool, "_manager", None)
    if owner is None or not hasattr(owner, "get_server_registry"):
        return {}
    try:
        registry = await asyncio.wait_for(owner.get_server_registry.remote(), timeout=60)
    except Exception as e:
        logger.warning("Could not read the rollout server registry: %s", e)
        return {}
    return {_actor_key(handle): address for address, handle in (registry or {}).items()}


async def remove_from_load_balancer(manager: Any, addresses: list[str]) -> bool:
    """Takes servers out of request routing through the pool's owner; returns whether there was one to ask."""
    owner = getattr(rollout_pool(manager), "_manager", None)
    if owner is None or not addresses:
        return False
    await asyncio.wait_for(owner.remove_servers.remote(list(addresses)), timeout=60)
    return True
