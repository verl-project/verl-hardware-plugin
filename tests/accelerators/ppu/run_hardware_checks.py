# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Check PPU registration and the SGLang IPC patch on real devices without a model.

registration: verify plugin selection and adapter resolution in the driver and a Ray worker.
tp2: use two torchrun ranks and a separate IPC reader to check tensor contents,
one barrier per bucket, one final cleanup per rank and a single leader cache flush."""

import argparse
import asyncio
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[3]
BUCKET_MIB = 64
BUCKETS = 3
ELEMENTS = (BUCKET_MIB << 20) // 4  # float32


def configure():
    paths = [str(ROOT)]
    if os.getenv("VERL_SOURCE"):
        paths.append(str(Path(os.environ["VERL_SOURCE"]).resolve()))
    sys.path[:0] = paths
    os.environ.update(
        PYTHONPATH=os.pathsep.join(paths + list(filter(None, [os.getenv("PYTHONPATH")]))),
        VERL_PLATFORM="ppu",
        VERL_USE_EXTERNAL_MODULES="verl_hardware_plugin",
        VERL_USE_EXTERNAL_PLUGINS="none",
        VERL_USE_UV="0",
        RAY_USAGE_STATS_ENABLED="0",
        SGLANG_SAIL_FLA_CUDA="0",
        NCCL_CUMEM_ENABLE="0",
    )


def check_platform(role):
    import torch

    import verl
    from verl.plugin.platform import PlatformRegistry, get_platform
    from verl.workers.rollout.base import _ROLLOUT_REGISTRY, get_rollout_class

    # Importing the plugin manually here would mask an auto-loading failure.
    plugin = sys.modules.get("verl_hardware_plugin")
    assert plugin and Path(plugin.__file__).resolve().is_relative_to(ROOT), plugin
    if os.getenv("VERL_SOURCE"):
        assert Path(verl.__file__).resolve().is_relative_to(Path(os.environ["VERL_SOURCE"]).resolve()), verl.__file__
    platform = get_platform()
    assert type(platform) is PlatformRegistry.get("ppu"), platform
    identity = (
        platform.vendor_name,
        platform.device_name,
        platform.ray_resource_name(),
        platform.communication_backend_name(),
    )
    assert identity == ("zhenwu_ppu", "cuda", "GPU", "nccl"), identity
    assert platform.is_platform_available(use_smi_check=True), "ppu-smi failed"
    assert platform.is_available() and torch.cuda.device_count() > 0, "No visible PPU or vendor PyTorch"
    target = _ROLLOUT_REGISTRY.get(("sglang", "async"))
    assert target == "verl_hardware_plugin.accelerators.ppu.patches.sglang_ipc_patch.ServerAdapter", target
    adapter = get_rollout_class("sglang")  # Resolve the lazy adapter and run its real version check.
    assert adapter.__name__ == "ServerAdapter", adapter
    print(f"{role} PASS {identity} verl={verl.__version__} adapter={adapter.__module__}", flush=True)
    return adapter


def check_worker():
    import ray

    check_platform("Ray worker")
    return os.getpid(), ray.get_gpu_ids()


def registration():
    import ray

    check_platform("Driver")
    ray.init(address="local", include_dashboard=False)
    try:
        assert ray.cluster_resources().get("GPU", 0) >= 1, "Ray did not detect any GPU resources"
        worker = ray.remote(num_gpus=1, max_retries=0)(check_worker)
        pid, devices = ray.get(worker.remote(), timeout=180)
        assert pid != os.getpid() and len(devices) == 1, (pid, devices)
        print(f"Ray registration PASS pid={pid} devices={devices}")
    finally:
        ray.shutdown()


def read_bucket(payloads, index):
    """Read IPC handles outside both producer processes, before the leader acknowledges the request."""
    import torch
    from sglang.srt.utils import MultiprocessingSerializer
    from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

    monkey_patch_torch_reductions()
    assert len(payloads) == 2
    for rank, payload in enumerate(payloads):
        torch.cuda.set_device(rank)
        [(name, shards)] = MultiprocessingSerializer.deserialize(payload)
        assert name == f"layer.{index}.weight", name
        tensor = shards.get(rank)
        assert tensor.device == torch.device("cuda", rank) and tensor.shape == (ELEMENTS,)
        assert torch.all(tensor == 100 * rank + index + 1).item(), (rank, index)
        del tensor


class IPCReader:
    """Replace only the HTTP endpoint. Use the actual SGLang requests and PPU device memory."""

    def __init__(self, pool):
        self.pool = pool
        self.received = 0

    async def update_weights_from_tensor(self, req):
        job = self.pool.submit(read_bucket, req.serialized_named_tensors, self.received)
        job.result(timeout=180)
        self.received += 1


def tp2():
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    assert os.getenv("WORLD_SIZE") == os.getenv("LOCAL_WORLD_SIZE") == "2", "Use torchrun --nproc-per-node=2"
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    adapter = check_platform(f"TP rank {rank}")
    # Match the CPU device mesh used for gathering serialized handles by verl's SGLang adapter.
    dist.init_process_group("gloo", timeout=timedelta(seconds=240))
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("infer_tp",))
        config = SimpleNamespace(
            checkpoint_engine=SimpleNamespace(update_weights_bucket_megabytes=BUCKET_MIB),
            get=lambda key, default: default,
        )
        with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
            reader = IPCReader(pool)
            # Exercise the installed adapter's named-tensor loop without launching a model server.
            endpoint = SimpleNamespace(
                config=config,
                model_config=SimpleNamespace(hf_config=None),
                device_mesh=mesh,
                _init_server_adapter=AsyncMock(),
                _engine=reader if rank == 0 else None,
                _is_server_tp_leader=lambda: rank == 0,
            )
            reader.flush_cache = AsyncMock()
            weights = (
                (f"layer.{i}.weight", torch.full((ELEMENTS,), 100 * rank + i + 1, dtype=torch.float32, device="cuda"))
                for i in range(BUCKETS)
            )
            with (
                patch.object(dist, "barrier", wraps=dist.barrier) as barrier,
                patch.object(torch.cuda, "ipc_collect", wraps=torch.cuda.ipc_collect) as collect,
            ):
                asyncio.run(adapter.update_weights(endpoint, weights))
                assert barrier.call_count == BUCKETS, barrier.call_count
                collect.assert_called_once_with()
            if rank == 0:
                assert reader.received == BUCKETS, reader.received
                reader.flush_cache.assert_awaited_once()
            dist.barrier()
            print(f"TP{rank} PASS {BUCKETS} x {BUCKET_MIB} MiB, {BUCKETS} barriers, one IPC cleanup", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("registration", "tp2"))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without Python optimization so assertions are enabled")
    configure()
    if args.check == "registration":
        registration()
    else:
        tp2()
