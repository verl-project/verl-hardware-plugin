# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""GPU-side tpu-sync producer for heterogeneous GPU-trainer -> TPU-sampler weight sync.

Serves PyTorch FSDP2 (DTensor ``Shard(0)``) local shards directly to TPU samplers via
``tpu-sync`` (Raiden) without an FSDP all-gather:

* Derives ``VariableMetadataProto`` descriptors (global shape, ``mesh_shape=[world * K, 1]``,
  global shard index) from each parameter's local shard so ``RaidenController`` reshards
  directly into each TPU sampler's tensor-parallel layout.
* Splits each rank's local shard into ``streams_per_rank`` (``K``) contiguous row sub-shards,
  each served by its own host-only ``WeightSynchronizer`` endpoint to open parallel TCP
  connections over high-RTT links.
* Pins the staging buffers with ``cudaHostRegister`` and copies weights asynchronously on a
  dedicated CUDA stream (``stage()``).
"""

from __future__ import annotations

import dataclasses
import functools
import time
from typing import Any

import torch

SRC_JOB = "gpu_trainer"
UNIT = "weights"


@dataclasses.dataclass
class ParamSpec:
    name: str
    shape: tuple[int, ...]  # global shape
    dtype: torch.dtype
    layer_idx: int


def item_size(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def select_params(
    named_params,
    world: int,
    streams_per_rank: int,
    min_bytes: int = 1 << 20,
) -> tuple[list[tuple[str, Any]], list[str]]:
    """Selects 2-D parameters divisible by ``world * streams_per_rank`` in deterministic sorted order."""
    chosen, skipped = [], []
    for name, p in sorted(named_params, key=lambda kv: kv[0]):
        shape = tuple(p.shape)
        nbytes = p.numel() * item_size(p.dtype)
        if len(shape) == 2 and shape[0] % (world * streams_per_rank) == 0 and nbytes >= min_bytes:
            chosen.append((name, p))
        else:
            skipped.append(name)
    return chosen, skipped


class TpuSyncGpuProducer:
    """Stages GPU FSDP2 local shards into pinned host buffers and pushes them via tpu-sync."""

    def __init__(
        self,
        named_params,
        *,
        rank: int,
        world: int,
        self_ip: str,
        controller_addr: str,
        streams_per_rank: int = 8,
        parallelism: int = 32,
        host_controller: bool = False,
        controller_port: int = 29590,
        tiling: str = "host",
    ):
        from tpu_sync.api.torch import weight_synchronizer as wsm
        from tpu_sync.rpc import raiden_controller, raiden_service_pb2

        self.rank, self.world, self.k = rank, world, streams_per_rank
        chosen, self.skipped = select_params(named_params, world, streams_per_rank)
        self.params = [p for _, p in chosen]
        self.specs = [ParamSpec(n, tuple(p.shape), p.dtype, i) for i, (n, p) in enumerate(chosen)]
        self.local = [p.to_local() if hasattr(p, "to_local") else p for p in self.params]
        for spec, loc in zip(self.specs, self.local, strict=True):
            if loc.shape[0] * world != spec.shape[0]:
                raise ValueError(f"Expected Shard(0) over world={world} for {spec.name}: {loc.shape} vs {spec.shape}")
        self.sub_rows = [loc.shape[0] // self.k for loc in self.local]
        self.sub_bytes = [r * s.shape[1] * item_size(s.dtype) for r, s in zip(self.sub_rows, self.specs, strict=True)]
        self.total_bytes = sum(self.sub_bytes) * self.k * world

        self.server = None
        if host_controller:
            rpc = raiden_controller.WeightSyncWorkerRpcClient(name_resolver=None)

            async def _noop(*unused_args, **unused_kw):
                return None

            rpc.shutdown_workers = _noop
            controller = raiden_controller.RaidenController(port=controller_port, worker_rpc_client=rpc)
            controller.start_transfer = functools.partial(
                controller.start_transfer,
                parallelism=parallelism,
                skip_d2h=True,
                skip_tiling={i: tiling == "skip" for i in range(len(self.specs))},
            )
            self.server = raiden_controller.RaidenControllerServer(controller)
            self.server.start()
        self.client = raiden_controller.RaidenControllerClientFacade(controller_addr, name_resolver=None)

        self.endpoints, self.staging = [], []
        cudart = torch.cuda.cudart()
        for j in range(self.k):
            g = rank * self.k + j
            ws = wsm.WeightSynchronizer.test_only_create_cpu_instance(
                num_layers=len(self.specs),
                num_shards=1,
                slice_byte_size=self.sub_bytes,
                local_port=0,
                listener_port=0,
                parallelism=parallelism,
                bind_ip=self_ip,
                global_shard_indices=[g],
            )
            bufs = [ws.get_host_buffer(layer_idx, 0) for layer_idx in range(len(self.specs))]
            for b in bufs:
                cudart.cudaHostRegister(b.data_ptr(), b.numel(), 0)
            self.endpoints.append(ws)
            self.staging.append(bufs)
            variables = [
                raiden_service_pb2.VariableMetadataProto(
                    name=s.name,
                    shape=list(s.shape),
                    mesh_shape=[world * self.k, 1],
                    layout=[1, 0],
                    item_size=item_size(s.dtype),
                    layer_idx=s.layer_idx,
                    global_shard_indices=[g],
                )
                for s in self.specs
            ]
            self.client.register_work_unit(
                raiden_controller.RaidenId(SRC_JOB, f"{rank}_{j}", UNIT),
                [f"{self_ip}:{ws.local_port}"],
                f"{self_ip}:{ws.listener_port}",
                variables=variables,
            )
        self.src_units = [
            raiden_controller.RaidenId(SRC_JOB, f"{r}_{j}", UNIT) for r in range(world) for j in range(self.k)
        ]
        self.stream = torch.cuda.Stream()

    @torch.no_grad()
    def stage(self) -> float:
        """Async CUDA D2H: copy this rank's local shards into pinned tpu-sync staging buffers."""
        t0 = time.perf_counter()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for layer_idx, loc in enumerate(self.local):
                rows = self.sub_rows[layer_idx]
                flat = loc.contiguous()
                for j in range(self.k):
                    src = flat[j * rows : (j + 1) * rows].reshape(-1).view(torch.uint8)
                    self.staging[j][layer_idx][: self.sub_bytes[layer_idx]].copy_(src, non_blocking=True)
        self.stream.synchronize()
        return time.perf_counter() - t0

    def push(self, dst_units, version: int, req_id: str | None = None):
        """Triggers a resharded tpu-sync push of the staged weights to ``dst_units`` (call on rank 0)."""
        return self.client.coordinate_transfer(
            src_units=self.src_units,
            dst_units=dst_units,
            req_id=req_id or f"v{version}",
            use_block_chunks=True,
            uuid=version,
        )

    def shutdown(self) -> None:
        if self.server is not None:
            self.server.stop()
