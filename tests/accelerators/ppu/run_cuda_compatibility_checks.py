# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Check the CUDA APIs inherited by PlatformPPU on a Linux PPU host.

Default: one-device selection, allocation, expandable segments, NVTX/profiler,
host registration, graph replay and cross-process tensor IPC. Each probe runs
in isolation so a driver failure or hang does not mask other results.
Use --checks pccl for two-rank PyTorch collectives, or --checks cupy only
for the optional direct NCCL binding. Neither check needs model weights."""

import argparse
import os
import signal
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

SINGLE = ("device", "memory", "expandable", "nvtx", "profiler", "cudart", "graph", "ipc")
DUAL = ("pccl", "cupy")


def read_tensor(tensor):
    # Spawned consumer: finish reading before the producer frees the storage.
    if tensor.sum().item() != 1024:
        raise RuntimeError("IPC readback mismatch")


def distributed(torch, platform, case, rank):
    import torch.distributed as dist

    backend = platform.communication_backend_name() if case == "pccl" else "gloo"
    if case == "pccl" and backend != "nccl":
        raise RuntimeError("Unset USE_FLAGCX for the NCCL/PCCL check")
    dist.init_process_group(backend, timeout=timedelta(seconds=90))
    try:
        x = torch.full((1,), float(rank + 1), device="cuda")
        if case == "cupy":
            import cupy

            nccl = platform.get_collective_module()
            if nccl is None:
                raise RuntimeError("CuPy NCCL module unavailable")
            cupy.cuda.Device(rank).use()
            uid = [nccl.get_unique_id() if rank == 0 else None]
            dist.broadcast_object_list(uid, src=0)
            comm = nccl.NcclCommunicator(2, uid[0], rank)
            try:
                comm.allReduce(x.data_ptr(), x.data_ptr(), 1, nccl.NCCL_FLOAT32, nccl.NCCL_SUM,
                               torch.cuda.current_stream().cuda_stream)
                torch.cuda.synchronize()
            finally:
                comm.destroy()
        else:
            gathered = [torch.empty_like(x) for _ in range(2)]
            dist.all_gather(gathered, x)
            torch.testing.assert_close(torch.cat(gathered), x.new_tensor([1.0, 2.0]))
            out = torch.empty_like(x)
            dist.reduce_scatter_tensor(out, x.repeat(2))
            torch.testing.assert_close(out, x.new_tensor([3.0]))
            dist.all_reduce(x)
        torch.testing.assert_close(x, x.new_tensor([3.0]))
        print(f"{case} rank={rank} sum={x.item()}", flush=True)
    finally:
        dist.destroy_process_group()


def probe(case):
    import torch

    from verl.plugin.platform import get_platform

    p = get_platform()
    if p.vendor_name != "zhenwu_ppu" or not p.is_available():
        raise RuntimeError("Expected a visible PPU and vendor PyTorch")
    rank = int(os.environ["LOCAL_RANK"]) if case in DUAL else 0
    p.set_device(rank)
    if case in DUAL:
        return distributed(torch, p, case, rank)
    if case == "device":
        print(torch.__version__, torch.version.cuda, p.device_count(), p.get_device_capability(),
              torch.cuda.get_device_name(), p.communication_backend_name(), p.rollout_env_vars())
        if p.current_device() != rank:
            raise RuntimeError("Wrong current device")
        p.manual_seed(42)
        p.manual_seed_all(42)
        p.synchronize()
    elif case in ("memory", "expandable"):
        if case == "expandable":
            p.set_allocator_settings("expandable_segments:True")
        x = torch.ones(1024 * 1024, device="cuda")
        torch.testing.assert_close(x.sum(), x.new_tensor(float(x.numel())))
        print(torch.cuda.mem_get_info(), torch.cuda.memory_allocated(), torch.cuda.memory_reserved())
        del x
        p.empty_cache()
    elif case == "nvtx":
        with p.nvtx_range("ppu-check"):
            p.synchronize()
    elif case == "profiler":
        p.profiler_start()
        try:
            torch.ones(1024, device="cuda")
            p.synchronize()
        finally:
            p.profiler_stop()
    elif case == "cudart":
        buf = torch.empty(4096, dtype=torch.uint8, device="cpu")
        rt = p.cudart()
        status = int(rt.cudaHostRegister(buf.data_ptr(), buf.numel(), 1))  # cudaHostRegisterPortable, as in verl
        if status:
            raise RuntimeError(f"cudaHostRegister returned {status}")
        try:
            p.synchronize()
        finally:
            status = int(rt.cudaHostUnregister(buf.data_ptr()))
            if status:
                raise RuntimeError(f"cudaHostUnregister returned {status}")
    elif case == "graph":
        x = torch.ones(16, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                _ = x + 1
        p.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = x + 1
        x.fill_(4)
        graph.replay()
        torch.testing.assert_close(y, torch.full_like(x, 5))
    elif case == "ipc":
        x = torch.ones(1024, device="cuda")
        child = torch.multiprocessing.get_context("spawn").Process(target=read_tensor, args=(x,))
        child.start()
        child.join()
        if child.exitcode != 0:
            raise RuntimeError(f"IPC consumer exited {child.exitcode}")
        del x
        torch.cuda.ipc_collect()


def run(case, timeout):
    cmd = [sys.executable]
    if case in DUAL:
        cmd += ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    cmd += [str(Path(__file__).resolve()), "--probe", case]
    print(f"RUN {case}", flush=True)
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        code = proc.wait(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        if isinstance(exc, KeyboardInterrupt):
            raise
        return "TIMEOUT"
    return "PASS" if not code else f"FAIL (exit {code})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checks", nargs="+", choices=SINGLE + DUAL, default=SINGLE)
    parser.add_argument("--timeout", type=int, default=180, help="seconds per check")
    parser.add_argument("--probe", choices=SINGLE + DUAL, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.probe:
        probe(args.probe)
        return 0
    paths = [str(Path(__file__).resolve().parents[3]), os.getenv("VERL_SOURCE"), os.getenv("PYTHONPATH")]
    os.environ.update(PYTHONPATH=os.pathsep.join(filter(None, paths)), VERL_PLATFORM="ppu",
                      VERL_USE_EXTERNAL_MODULES="verl_hardware_plugin", VERL_USE_EXTERNAL_PLUGINS="none",
                      VERL_USE_UV="0", PYTHONUNBUFFERED="1")
    results = {case: run(case, args.timeout) for case in dict.fromkeys(args.checks)}
    for case, status in results.items():
        print(f"{case}: {status}")
    return int(any(status != "PASS" for status in results.values()))


if __name__ == "__main__":
    sys.exit(main())
