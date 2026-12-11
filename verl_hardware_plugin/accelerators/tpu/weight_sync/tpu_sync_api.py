# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""The parts of the tpu-sync library API that the plugin uses, under tpu-sync names.

The tpu-sync library (https://github.com/google/tpu-sync) still names its controller, unit ids, memory types and
metadata protos after its former code name. This module is the only place in the plugin that spells those names; the
rest of the plugin calls everything tpu-sync. The imports are lazy: tpu-sync is only needed once a weight sync
starts, and the CPU tests install a fake ``tpu_sync`` package.
"""

from __future__ import annotations

from typing import Any


def _controller_module() -> Any:
    from tpu_sync.rpc import raiden_controller

    return raiden_controller


def new_controller_server() -> tuple[Any, Any]:
    """``(controller, server)``: a tpu-sync controller on a free port and its (not yet started) RPC server."""
    module = _controller_module()
    controller = module.RaidenController(port=0)
    return controller, module.RaidenControllerServer(controller)


def controller_client(address: str) -> Any:
    """A client of the tpu-sync controller at ``host:port`` (``register_shards`` / ``unregister_shards``)."""
    return _controller_module().RaidenControllerClientFacade(address)


def unit_id(job_name: str, job_replica_id: str, data_name: str = "weights") -> Any:
    """The id of one transfer unit (a rank of a job) on the tpu-sync controller."""
    from tpu_sync.api.common import RaidenId

    return RaidenId(job_name=job_name, job_replica_id=job_replica_id, data_name=data_name)


def dram_memory_type() -> Any:
    """The destination memory type of a transfer into host DRAM."""
    return _controller_module().RaidenMemoryType.DRAM


def variable_metadata(**fields: Any) -> Any:
    """The metadata proto of one registered tensor (name, shape, layout, sharding)."""
    from tpu_sync.rpc import raiden_service_pb2

    return raiden_service_pb2.VariableMetadataProto(**fields)


def installed_version() -> str:
    """The installed ``tpu-sync-torch`` distribution's version, or ``\"unknown\"``."""
    try:
        from importlib import metadata

        return metadata.version("tpu-sync-torch")
    except Exception:
        return "unknown"


def nd_block_support() -> tuple[bool, str]:
    """``(ok, detail)``: whether the installed tpu-sync controller places n-D source blocks.

    The trainer registers an n-D block as ``mesh_shape`` (blocks per dim) plus ``global_shard_indices`` = its row-major
    index in that grid (``weight_export.NdShard``). This runs the controller's own index and slice math, the functions
    its planner calls (``get_global_indices``, ``to_physical``, ``nd_slice_math.compute_nd_shard_slices``), on block 5
    of a (2, 3, 1) grid of a [4, 6, 8] tensor, which must be rows [2, 4) x cols [4, 6) x all of dim 2. Cheap and local:
    no controller or network. tpu-sync supports explicit ``global_shard_indices`` since 2026-09 (cl/984208803).
    """
    try:
        controller = _controller_module()
        from tpu_sync.api.common import RaidenId
        from tpu_sync.rpc import raiden_service_pb2

        # The controller module imports the slice math its planner uses; else import it by its package path.
        nd_slice_math = getattr(controller, "nd_slice_math", None)
        if nd_slice_math is None:
            from tpu_sync.kv_cache import nd_slice_math
        if not callable(getattr(nd_slice_math, "compute_nd_shard_slices", None)):
            raise ImportError("no nd_slice_math.compute_nd_shard_slices")
    except Exception as e:
        return False, f"cannot import tpu-sync's controller or slice math ({type(e).__name__}: {e})"
    version = installed_version()
    try:
        fields = raiden_service_pb2.VariableMetadataProto.DESCRIPTOR.fields_by_name
    except AttributeError:  # not a protobuf message class (a test stub): nothing to check
        fields = None
    if fields is not None and "global_shard_indices" not in fields:
        return False, f"tpu-sync-torch {version}: VariableMetadataProto has no global_shard_indices"
    get_indices = getattr(controller, "_get_global_indices", None) or getattr(controller, "get_global_indices", None)
    to_physical = getattr(controller, "to_physical", None)
    if get_indices is None:
        return False, f"tpu-sync-torch {version}: the controller has no get_global_indices"
    shape, mesh, layout = [4, 6, 8], [2, 3, 1], [2, 1, 0]  # layout as registered: minor-to-major, row-major tensors
    try:
        unit = RaidenId(job_name="trainer", job_replica_id="0", data_name="weights")
        indices = list(get_indices(unit, ["probe:0"], mesh, layout, 1, global_shard_indices=[5]))
        phys_shape, phys_mesh = to_physical(shape, mesh, layout) if to_physical else (tuple(shape), tuple(mesh))
        slices = nd_slice_math.compute_nd_shard_slices(tuple(phys_shape), tuple(phys_mesh))
        bounds = [(int(d.start), int(d.end)) for d in slices[indices[0][1]].dimensions]
    except Exception as e:
        return False, f"tpu-sync-torch {version}: n-D block probe failed ({type(e).__name__}: {e})"
    if [tuple(i) for i in indices] != [(0, 5)] or bounds != [(2, 4), (4, 6), (0, 8)]:
        return False, f"tpu-sync-torch {version}: block 5 of (2, 3, 1) mapped to {indices} {bounds}"
    return True, f"tpu-sync-torch {version}: n-D blocks with global_shard_indices are supported"
