# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Fast HuggingFace safetensors loading for torchtitan's initial load: exact byte ranges.

torch's ``HuggingFaceStorageReader`` reads every DCP ``ReadItem`` through ``safe_open(...).get_slice()``, i.e. mmap page
faults; on a gcsfuse mount each fault is a small, latency-bound GCS read (~6 MB/s per reader). This module replaces it
(``install_fast_hf_load``, hooked in by ``torchtitan_tpu._use_threaded_hf_reader``) and, in order of impact at
Qwen3.8-2.4T-A95B scale (4.84 TB of bf16 on 1,024 ranks):

1. Every rank reads only what it keeps. torchtitan's ``StateDictAdapter.to_hf`` concatenates FSDP-sharded DTensors along
   their sharded dim: Qwen3.5's MoE ``gate_up_proj = cat(w1, w3, dim=-2)`` with ``w1/w3`` ``(Shard(1)@efsdp,
   Shard(0)@ep)``, GatedDeltaNet ``in_proj_qkv`` / ``conv1d = cat(q, k, v, dim=0)`` with ``Shard(0)``. DTensor unshards
   the cat dim, so DCP plans each rank to read the whole ``[experts per EP rank, 4096, 8192]`` slab of every layer
   (2 GiB per layer at EP=16) instead of its 1/64 of it: ~245 GB per rank, ~2 TB per host, 52x the model in total.
   ``_LoadContext`` (wrapped around torchtitan's ``_load_checkpoint``) instead hands DCP the torchtitan parts under
   virtual keys ``<hf key>#part<i>``, which this reader maps to the matching byte ranges of the fused HF tensor: each
   rank reads exactly its own shard, straight into the parameter (``VERL_TPU_HF_SPLIT_FUSED``, default on).
2. Replicated targets (``q/k/v_proj``, which ``FusedQKVLinear._split_qkv_on_save`` gathers to ``Replicate``; router and
   other weights with fewer rows than FSDP ranks) and targets whose contiguous runs are tiny (the embedding / lm_head,
   sharded on the hidden dim because the vocabulary does not divide 1,024) are read as a contiguous dim-0 shard per rank
   (a "twin" DTensor) and all-gathered on device after the load (``VERL_TPU_HF_SHARDED_REPLICAS``, default on, for
   tensors of ``VERL_TPU_HF_SHARDED_REPLICAS_MIN_MB`` (1) to ``..._MAX_MB`` (8192) MiB).
3. Each box is read as exact contiguous byte runs, or as one covering block when that is cheaper (one request costs
   ``VERL_TPU_HF_REQUEST_COST_KB`` (2048) bytes in that trade-off), with ``os.preadv``.
4. Headers are read once per file per process, ``VERL_TPU_HF_HEADER_THREADS`` (32) at a time, and shared by
   ``read_metadata`` and ``read_data``. Files are read ``threads`` at a time (bounded host RAM), in a per-host shuffled
   order so that 128 hosts do not all hit the same objects at once.

TODO: Upstream this reader (and the fused-tensor split) to ``torchtitan`` (``StateDictAdapter.get_hf_storage_reader``)
so both GPU and TPU benefit natively, then remove this plugin shim.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import logging
import math
import os
import random
import socket
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

SPLIT_FUSED_ENV = "VERL_TPU_HF_SPLIT_FUSED"
# Fail the load (instead of reading fused tensors whole, ~245 GB per rank for Qwen3.8-2.4T) when a rank cannot split.
SPLIT_REQUIRED_ENV = "VERL_TPU_HF_SPLIT_REQUIRED"
SHARDED_REPLICAS_ENV = "VERL_TPU_HF_SHARDED_REPLICAS"
SHARDED_REPLICAS_MIN_MB_ENV = "VERL_TPU_HF_SHARDED_REPLICAS_MIN_MB"
SHARDED_REPLICAS_MAX_MB_ENV = "VERL_TPU_HF_SHARDED_REPLICAS_MAX_MB"
# Row reads for targets sharded on a trailing dim when dim 0 is taken (torchtitan's native expert layout: efsdp shards
# HF dim 2): read the contiguous dim-1 shard instead and all-gather efsdp on device (see _twin_placements).
EXPERT_ROW_READ_ENV = "VERL_TPU_HF_EXPERT_ROW_READ"
TWIN_REDISTRIBUTE_ENV = "VERL_TPU_HF_TWIN_REDISTRIBUTE"
REQUEST_COST_KB_ENV = "VERL_TPU_HF_REQUEST_COST_KB"
HEADER_THREADS_ENV = "VERL_TPU_HF_HEADER_THREADS"
# Comma-separated substrings of HF tensor names: after the load, ranks 0 and N-1 log ``HFNORM`` lines (the HF box each
# loaded tensor covers and the L2 norm of what landed on the device) to check against the checkpoint offline.
LOG_NORMS_ENV = "VERL_TPU_HF_LOG_NORMS"

_SUFFIX = ".safetensors"
_VIRTUAL_SEP = "#part"
# First range read of a file over GCS (1,024 ranks x 213 files: keep it small); a longer header costs one more request.
_HEAD_PROBE_BYTES = 16 << 10
# A sharded target whose contiguous byte runs are shorter than this is read through a twin.
_SMALL_RUN_BYTES = 64 << 10
_GCS_FAILURES_BEFORE_DISABLE = 3

_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
for _name, _attr in (("F8_E4M3", "float8_e4m3fn"), ("F8_E5M2", "float8_e5m2"), ("U16", "uint16"), ("U32", "uint32")):
    if hasattr(torch, _attr):
        _DTYPES[_name] = getattr(torch, _attr)


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value is not None and value.strip() else default


def _request_cost() -> int:
    return max(0, _env_int(REQUEST_COST_KB_ENV, 2048)) << 10


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return int(os.environ.get("RANK", "0"))


# ----------------------------------------------------------------------------------------------------------------------
# Safetensors headers


def _parse_header(raw: bytes) -> tuple[dict[str, Any], int]:
    (size,) = struct.unpack("<Q", raw[:8])
    if len(raw) < 8 + size:
        raise ValueError(f"truncated safetensors header: need {8 + size} bytes, have {len(raw)}")
    return json.loads(raw[8 : 8 + size]), 8 + size


def _header(path: str) -> tuple[dict[str, Any], int]:
    """The safetensors header of ``path`` and the file offset where its tensor data starts."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(size)), 8 + size


# path -> (header, data start). Filled by read_metadata / _LoadContext, cleared after a load.
_HEADER_LOCK = threading.Lock()
_HEADER_CACHE: dict[str, tuple[dict[str, Any], int]] = {}


def _file_header(path: str) -> tuple[dict[str, Any], int]:
    with _HEADER_LOCK:
        hit = _HEADER_CACHE.get(path)
    if hit is not None:
        return hit
    value = _header_with_retries(path)
    with _HEADER_LOCK:
        return _HEADER_CACHE.setdefault(path, value)


def _header_with_retries(path: str, attempts: int = 6) -> tuple[dict[str, Any], int]:
    """``_header`` retried with backoff: 1,024 ranks open all 213 files through gcsfuse at the same moment."""
    for attempt in range(attempts):
        try:
            return _header(path)
        except (OSError, ValueError, struct.error) as e:  # I/O errors, or a short read truncating the header
            if attempt == attempts - 1:
                raise
            delay = min(8.0, 0.5 * 2**attempt) * random.uniform(0.5, 1.5)
            logger.warning("reading the header of %s failed (%s); retrying in %.1f s", path, e, delay)
            time.sleep(delay)
    raise AssertionError("unreachable")


def _read_headers(files: list[str]) -> dict[str, tuple[dict[str, Any], int]]:
    if not files:
        return {}
    workers = max(1, min(len(files), _env_int(HEADER_THREADS_ENV, 32)))
    with ThreadPoolExecutor(workers, thread_name_prefix="hf-header") as ex:
        return dict(zip(files, ex.map(_file_header, files), strict=True))


def _clear_header_cache() -> None:
    with _HEADER_LOCK:
        _HEADER_CACHE.clear()


def _list_safetensors(path: str) -> list[str]:
    """Same strings as ``FileSystemReader.fs.ls`` (``str(Path(path) / name)``), so they match ``relative_path``."""
    return sorted(str(p) for p in Path(path).iterdir() if str(p).endswith(_SUFFIX))


# ----------------------------------------------------------------------------------------------------------------------
# Read plans: box -> byte runs


@dataclass
class _BoxPlan:
    """How to read box ``[offsets, offsets + lengths)`` of one tensor: ``runs`` fill a buffer of ``buf_bytes``.

    With ``block_shape`` the buffer holds a covering block of that shape and ``block_index`` cuts the box out of it.
    """

    dtype: torch.dtype
    lengths: tuple[int, ...]
    buf_bytes: int
    runs: list[tuple[int, int, int]]  # (file offset, bytes, buffer offset)
    block_shape: tuple[int, ...] | None = None
    block_index: tuple[slice, ...] | None = None


def plan_box(meta: dict[str, Any], data_start: int, offsets, lengths, request_cost: int) -> _BoxPlan:
    """Byte runs that read box ``[offsets, offsets + lengths)`` of a row-major safetensors tensor.

    Runs are cut at dim ``k``: dims after ``k`` are read whole (and sliced in RAM when ``k`` is left of the rightmost
    partial dim), one run per index of dims ``< k``. ``k`` minimizes ``bytes + runs * request_cost``, e.g. an expert
    stack ``[512, 4096, 8192]`` box ``[32, 32, 8192]`` reads 32 exact 512 KiB runs, while a hidden-dim shard
    ``[248320, 8]`` of an embedding reads the covering block in one run.
    """
    dtype = _DTYPES[meta["dtype"]]
    shape = [int(s) for s in meta["shape"]]
    offsets = [int(o) for o in offsets]
    lengths = [int(n) for n in lengths]
    if len(offsets) != len(shape) or len(lengths) != len(shape):
        raise ValueError(f"box rank {len(offsets)}/{len(lengths)} != tensor rank {len(shape)}")
    for o, n, s in zip(offsets, lengths, shape, strict=True):
        if o < 0 or n < 0 or o + n > s:
            raise ValueError(f"box offsets {offsets} lengths {lengths} out of bounds for shape {shape}")
    itemsize = torch.empty((), dtype=dtype).element_size()
    begin = data_start + int(meta["data_offsets"][0])
    if not shape:
        return _BoxPlan(dtype, (), itemsize, [(begin, itemsize, 0)])
    if any(n == 0 for n in lengths):
        return _BoxPlan(dtype, tuple(lengths), 0, [])
    strides = [itemsize] * len(shape)
    for j in range(len(shape) - 2, -1, -1):
        strides[j] = strides[j + 1] * shape[j + 1]
    # Rightmost dim that the box does not cover whole; all dims after it are whole.
    d = len(shape) - 1
    while d > 0 and offsets[d] == 0 and lengths[d] == shape[d]:
        d -= 1
    k = min(range(d + 1), key=lambda c: (math.prod(lengths[:c]) * (lengths[c] * strides[c] + request_cost), -c))
    run_bytes = lengths[k] * strides[k]
    base = begin + offsets[k] * strides[k]
    runs: list[tuple[int, int, int]] = []
    pos = 0
    for idx in itertools.product(*(range(offsets[j], offsets[j] + lengths[j]) for j in range(k))):
        src = base + sum(i * strides[j] for j, i in enumerate(idx))
        if runs and runs[-1][0] + runs[-1][1] == src:  # adjacent in the file and in the buffer: one run
            runs[-1] = (runs[-1][0], runs[-1][1] + run_bytes, runs[-1][2])
        else:
            runs.append((src, run_bytes, pos))
        pos += run_bytes
    if k == d:
        return _BoxPlan(dtype, tuple(lengths), pos, runs)
    block_shape = tuple(lengths[: k + 1]) + tuple(shape[k + 1 :])
    block_index = (slice(None),) * (k + 1) + tuple(
        slice(offsets[j], offsets[j] + lengths[j]) for j in range(k + 1, len(shape))
    )
    return _BoxPlan(dtype, tuple(lengths), pos, runs, block_shape, block_index)


def _plan_tensor(plan: _BoxPlan, buf: bytearray) -> torch.Tensor:
    if plan.buf_bytes == 0:
        return torch.empty(plan.lengths, dtype=plan.dtype)
    tensor = torch.frombuffer(buf, dtype=plan.dtype)
    if plan.block_shape is None:
        return tensor.reshape(plan.lengths)
    return tensor.reshape(plan.block_shape)[plan.block_index].contiguous()


def _pread_into(fd: int, buf: memoryview, offset: int) -> None:
    done = 0
    while done < len(buf):
        n = os.preadv(fd, [buf[done:]], offset + done)
        if n <= 0:
            raise OSError(f"short read at offset {offset + done}")
        done += n


class _PreadSource:
    """Runs read with ``os.preadv`` through the (gcsfuse) mount, in file order, one stream per file."""

    name = "pread"

    def __init__(self, path: str):
        self.path = path

    def read_runs(self, runs: list[tuple[int, int, memoryview]]) -> None:
        fd = os.open(self.path, os.O_RDONLY)
        try:
            for offset, _, dst in sorted(runs, key=lambda r: r[0]):
                _pread_into(fd, dst, offset)
        finally:
            os.close(fd)


def _read_plans(source: Any, plans: list[_BoxPlan]) -> list[torch.Tensor]:
    bufs = [bytearray(p.buf_bytes) for p in plans]
    runs = []
    for plan, buf in zip(plans, bufs, strict=True):
        view = memoryview(buf)
        runs.extend((offset, nbytes, view[pos : pos + nbytes]) for offset, nbytes, pos in plan.runs)
    source.read_runs(runs)
    return [_plan_tensor(p, b) for p, b in zip(plans, bufs, strict=True)]


def _read_file_plans(path: str, plans: list[_BoxPlan]) -> tuple[list[torch.Tensor], str]:
    """Reads ``plans`` of one file using ``os.preadv``."""
    return _read_plans(_PreadSource(path), plans), _PreadSource.name


def read_item(fd: int, header: dict[str, Any], data_start: int, fqn: str, offsets, lengths) -> torch.Tensor:
    """The ``[offsets, offsets + lengths)`` block of tensor ``fqn`` of an open safetensors file."""
    plan = plan_box(header[fqn], data_start, offsets, lengths, _request_cost())
    buf = bytearray(plan.buf_bytes)
    view = memoryview(buf)
    for offset, nbytes, pos in plan.runs:
        _pread_into(fd, view[pos : pos + nbytes], offset)
    return _plan_tensor(plan, buf)


# Summary of this process's last ``read_data`` (also logged as ``[hf-load] rank ...``).
_LAST_READ_STATS: dict[str, Any] = {}


@dataclass
class _ReadStats:
    files: int = 0
    items: int = 0
    runs: int = 0
    bytes_by_source: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, source: str, items: int, runs: int, nbytes: int) -> None:
        with self._lock:
            self.files += 1
            self.items += items
            self.runs += runs
            self.bytes_by_source[source] = self.bytes_by_source.get(source, 0) + nbytes


# ----------------------------------------------------------------------------------------------------------------------
# The storage reader


def _read_hf_metadata(reader: Any, base_cls: type, context: _LoadContext | None) -> Any:
    from torch.distributed.checkpoint._hf_utils import CUSTOM_METADATA_KEY, _HFStorageInfo
    from torch.distributed.checkpoint.metadata import (
        ChunkStorageMetadata,
        Metadata,
        MetadataIndex,
        StorageMeta,
        TensorProperties,
        TensorStorageMetadata,
    )

    files = _list_safetensors(reader.path)
    headers = _read_headers(files)
    if any(CUSTOM_METADATA_KEY in (h.get("__metadata__") or {}) for h, _ in headers.values()):
        # DCP-saved sharded HF checkpoint: keep torch's chunk handling (the split is off for these, see _LoadContext).
        return base_cls.read_metadata(reader)

    state_dict_metadata: dict[str, Any] = {}
    storage_data: dict[Any, Any] = {}

    def add(key: str, path: str, shape, dtype: torch.dtype) -> None:
        size = torch.Size(shape)
        zeros = [0] * len(size)
        state_dict_metadata[key] = TensorStorageMetadata(
            properties=TensorProperties(dtype=dtype),
            size=size,
            chunks=[ChunkStorageMetadata(offsets=torch.Size(zeros), sizes=size)],
        )
        storage_data[MetadataIndex(fqn=key, offset=zeros)] = _HFStorageInfo(relative_path=path, shape=size, dtype=dtype)

    real_files: dict[str, str] = {}
    for path in files:
        for key, meta in headers[path][0].items():
            if key == "__metadata__":
                continue
            if key in real_files:
                raise ValueError(f"tensor {key!r} is in both {real_files[key]} and {path}")
            real_files[key] = path
            add(key, path, meta["shape"], _DTYPES[meta["dtype"]])
    for vkey, (hf_key, _, _, part_shape) in (context.virtual if context is not None else {}).items():
        add(vkey, real_files[hf_key], part_shape, state_dict_metadata[hf_key].properties.dtype)

    metadata = Metadata(state_dict_metadata=state_dict_metadata, storage_data=storage_data)
    if getattr(metadata, "storage_meta", None) is None:
        metadata.storage_meta = StorageMeta()
    metadata.storage_meta.load_id = getattr(reader, "load_id", None)
    return metadata


def _log_plan(per_file: dict[str, list[Any]], plans_by_file: dict[str, list[_BoxPlan]]) -> int:
    """Logs this rank's read plan (total, covering blocks, largest items) and returns its planned bytes."""
    rows = [
        (p.buf_bytes, len(p.runs), p.block_shape is not None, req)
        for f, items in per_file.items()
        for req, p in zip(items, plans_by_file[f], strict=True)
    ]
    planned = sum(r[0] for r in rows)
    blocks = [r for r in rows if r[2]]
    largest = sorted(rows, key=lambda r: -r[0])[:5]
    logger.warning(
        "[hf-load] rank %d plan: %d items in %d files, %.3f GB in %d runs; %d covering-block items (%.3f GB); "
        "largest: %s",
        _rank(),
        len(rows),
        len(per_file),
        planned / 1e9,
        sum(r[1] for r in rows),
        len(blocks),
        sum(r[0] for r in blocks) / 1e9,
        "; ".join(
            f"{r[3].storage_index.fqn} {list(r[3].storage_offsets)}+{list(r[3].lengths)} {r[0] / 1e6:.1f} MB "
            f"{r[1]} runs{' BLOCK' if r[2] else ''}"
            for r in largest
        ),
    )
    return planned


def _read_hf_data(reader: Any, plan: Any, planner: Any, threads: int, context: _LoadContext | None) -> Any:
    begin = time.monotonic()
    virtual = context.virtual if context is not None else {}
    request_cost = _request_cost()
    stats = _ReadStats()
    per_file: dict[str, list[Any]] = {}
    for item in plan.items:
        per_file.setdefault(reader.storage_data[item.storage_index].relative_path, []).append(item)

    # Plan every item up front (headers are cached) so that the plan size is logged before the first byte is read.
    headers = _read_headers(list(per_file))
    plans_by_file: dict[str, list[_BoxPlan]] = {}
    for file_name, items in per_file.items():
        header, data_start = headers[file_name]
        plans_by_file[file_name] = []
        for req in items:
            fqn, offsets = req.storage_index.fqn, list(req.storage_offsets)
            if fqn in virtual:  # a torchtitan part of a fused HF tensor: shift into the fused tensor
                fqn, dim, shift, _ = virtual[fqn]
                offsets[dim] += shift
            plans_by_file[file_name].append(plan_box(header[fqn], data_start, offsets, req.lengths, request_cost))
    planned = _log_plan(per_file, plans_by_file)
    file_bytes = {f: sum(p.buf_bytes for p in plans) for f, plans in plans_by_file.items()}

    def one_file(file_name: str, items: list[Any]) -> list[tuple[Any, torch.Tensor]]:
        plans = plans_by_file[file_name]
        tensors, source = _read_file_plans(file_name, plans)
        stats.add(source, len(items), sum(len(p.runs) for p in plans), file_bytes[file_name])
        return list(zip(items, tensors, strict=True))

    # Spread the hosts over all objects (avoids per-object hot spots), with all ranks of a host in the same order.
    file_items = list(per_file.items())
    random.Random(socket.gethostname()).shuffle(file_items)

    # Host reads in threads; the device copies stay on the calling thread. At most ``threads`` files are in flight,
    # so finished reads cannot pile up in host RAM.
    max_workers = max(1, min(threads, len(file_items)))
    file_iter = iter(file_items)
    verbose = _rank() == 0 or os.environ.get("LOCAL_RANK", "0") == "0"
    done_files, done_bytes, last_log = 0, 0, time.monotonic()
    with ThreadPoolExecutor(max_workers, thread_name_prefix="hf-file") as ex:
        in_flight = {ex.submit(one_file, f, items): f for f, items in itertools.islice(file_iter, max_workers)}
        while in_flight:
            fut = next(as_completed(in_flight))
            file_name = in_flight.pop(fut)
            for req, tensor in fut.result():
                target = planner.resolve_tensor(req).detach()
                if target.size() != tensor.size():
                    raise AssertionError(f"req {req.storage_index} mismatch sizes {target.size()} vs {tensor.size()}")
                target.copy_(tensor)
                planner.commit_tensor(req, target)
            del fut
            done_files += 1
            done_bytes += file_bytes[file_name]
            if verbose and time.monotonic() - last_log >= 30:
                last_log = time.monotonic()
                logger.warning(
                    "[hf-load] rank %d progress: %d/%d files, %.3f/%.3f GB, %.0f s",
                    _rank(),
                    done_files,
                    len(file_items),
                    done_bytes / 1e9,
                    planned / 1e9,
                    last_log - begin,
                )
            for f, items in itertools.islice(file_iter, 1):
                in_flight[ex.submit(one_file, f, items)] = f

    seconds = time.monotonic() - begin
    total = sum(stats.bytes_by_source.values())
    global _LAST_READ_STATS
    _LAST_READ_STATS = {
        "files": stats.files,
        "items": stats.items,
        "runs": stats.runs,
        "bytes": total,
        "planned_bytes": planned,
        "bytes_by_source": dict(stats.bytes_by_source),
        "seconds": seconds,
    }
    logger.warning(
        "[hf-load] rank %d read %d items from %d files: %.3f GB (%s) in %d runs, %.1f s (%.0f MB/s)",
        _rank(),
        stats.items,
        stats.files,
        total / 1e9,
        ", ".join(f"{k} {v / 1e9:.3f} GB" for k, v in sorted(stats.bytes_by_source.items())) or "-",
        stats.runs,
        seconds,
        total / 1e6 / max(seconds, 1e-9),
    )
    done: torch.futures.Future = torch.futures.Future()  # DCP calls .wait() on it
    done.set_result(None)
    return done


def make_range_read_hf_storage_reader(
    base_cls: type, path: str, threads: int, context: _LoadContext | None = None
) -> Any:
    """An instance of a ``base_cls`` (torch's ``HuggingFaceStorageReader``) subclass that reads exact byte ranges."""

    class RangeReadHFStorageReader(base_cls):  # type: ignore[misc, valid-type]
        def read_metadata(self):
            return _read_hf_metadata(self, base_cls, context)

        def read_data(self, plan, planner):
            try:
                return _read_hf_data(self, plan, planner, threads, context)
            finally:
                if context is None:
                    _clear_header_cache()

    return RangeReadHFStorageReader(path)


# ----------------------------------------------------------------------------------------------------------------------
# Load plan: read fused HF tensors as their torchtitan parts, replicated / tiny-run targets through twins


def _find_fused_parts(
    to_hf: Any, state_dict: dict[str, Any], index: dict[str, dict[str, Any]]
) -> dict[str, tuple[str, str, int, int, tuple[int, ...]]]:
    """``{tt key: (virtual key, hf key, cat dim, offset on it, part shape)}`` for HF tensors ``to_hf`` concatenates.

    Probes ``to_hf`` with one-element tensors holding each key's index: an output that is a 1-D run of distinct indices
    along one dim is a concatenation of those keys along that dim (in that order). Only fusions that match the shapes
    in the checkpoint are returned.
    """
    keys = [k for k, v in state_dict.items() if isinstance(v, torch.Tensor)]
    probes = {k: torch.full([1] * state_dict[k].dim(), float(i), dtype=torch.float64) for i, k in enumerate(keys)}
    probe_ids = {id(t) for t in probes.values()}
    try:
        out = to_hf(dict(probes))
    except Exception as e:  # noqa: BLE001 - an adapter that cannot take probes is loaded the old way
        logger.warning("could not probe %s for fused tensors (%s); loading them unsplit", to_hf, e)
        return {}
    parts: dict[str, tuple[str, str, int, int, tuple[int, ...]]] = {}
    for hf_key, t in out.items():
        if not isinstance(t, torch.Tensor) or id(t) in probe_ids or t.dim() == 0 or hf_key not in index:
            continue
        dims = [d for d, n in enumerate(t.shape) if n != 1]
        if len(dims) != 1:
            continue
        dim = dims[0]
        values = t.flatten().tolist()
        if len(values) < 2 or len(set(values)) != len(values):
            continue
        if any(v != int(v) or not 0 <= int(v) < len(keys) for v in values):
            continue
        members = [keys[int(v)] for v in values]
        shapes = [tuple(int(s) for s in state_dict[m].shape) for m in members]
        hf_shape = tuple(int(s) for s in index[hf_key]["shape"])
        if any(len(s) != len(hf_shape) for s in shapes) or any(m in parts for m in members):
            continue
        if any(s[j] != hf_shape[j] for s in shapes for j in range(len(s)) if j != dim):
            continue
        if sum(s[dim] for s in shapes) != hf_shape[dim]:
            continue
        offset = 0
        for i, (member, shape) in enumerate(zip(members, shapes, strict=True)):
            parts[member] = (f"{hf_key}{_VIRTUAL_SEP}{i}", hf_key, dim, offset, shape)
            offset += shape[dim]
    return parts


def _metadata_preflight() -> None:
    """Raises if this torch lacks the DCP metadata classes that ``_read_hf_metadata`` builds the virtual keys with."""
    from torch.distributed.checkpoint._hf_utils import CUSTOM_METADATA_KEY, _HFStorageInfo  # noqa: F401
    from torch.distributed.checkpoint.metadata import ChunkStorageMetadata, MetadataIndex, TensorStorageMetadata

    size = torch.Size([2, 3])
    TensorStorageMetadata(
        properties=None, size=size, chunks=[ChunkStorageMetadata(offsets=torch.Size([0, 0]), sizes=size)]
    )
    MetadataIndex(fqn="x", offset=[0, 0])
    _HFStorageInfo(relative_path="x", shape=size, dtype=torch.bfloat16)


def _twin_placements(value: Any, min_bytes: int, max_bytes: int, row_read: bool = True) -> tuple[Any, ...] | None:
    """Placements to read ``value`` (a DTensor) with instead of its own, or ``None`` to read it as it is.

    Mesh dims on which ``value`` is replicated (every rank would read the whole tensor), or sharded on a dim > 0 whose
    contiguous runs are tiny (the reader would read the covering block), get a twin placement with contiguous reads:
    ``Shard(0)`` when no other mesh dim shards dim 0 (embedding / lm_head / router), else, with ``row_read``, the
    leftmost dim that divides evenly and is not sharded elsewhere. That is the expert row read: torchtitan's native
    expert layout gives ``(Shard(2)@efsdp, Shard(0)@ep)`` in HF coordinates (64 B / 256 B runs, i.e. a 1 GiB covering
    block per part per rank); the twin ``(Shard(1)@efsdp, Shard(0)@ep)`` reads 32 runs of 512 KiB instead.
    ``_LoadContext._finish_twins`` all-gathers only the changed mesh dims and slices out the target's shard, so the
    transient device memory (local shard x changed mesh sizes, 1 GiB for an expert part) must fit ``max_bytes``.
    """
    from torch.distributed.tensor import Replicate, Shard

    shape = tuple(int(s) for s in value.shape)
    if not shape or shape[0] < 2:
        return None
    itemsize = value.element_size()
    if math.prod(shape) * itemsize < min_bytes:
        return None
    mesh, placements = value.device_mesh, value.placements
    if any(type(p) not in (Shard, Replicate) for p in placements):  # _StridedShard, Partial, ...
        return None
    twin = list(placements)
    used = {p.dim for p in placements if isinstance(p, Shard)}
    changed_size = 1
    for i, p in enumerate(placements):
        n = mesh.size(i)
        if n == 1:
            continue
        if isinstance(p, Replicate):
            candidates = range(len(shape))
        elif (
            p.dim > 0
            and math.prod(shape[: p.dim]) > 1
            and -(-shape[p.dim] // n) * math.prod(shape[p.dim + 1 :]) * itemsize < _SMALL_RUN_BYTES
        ):
            candidates = range(p.dim)
        else:
            continue
        new = next(
            (j for j in candidates if j not in used and (j == 0 or (row_read and shape[j] % n == 0 and shape[j] >= n))),
            None,
        )
        if new is None:
            continue
        used.discard(p.dim if isinstance(p, Shard) else -1)
        used.add(new)
        twin[i] = Shard(new)
        changed_size *= n
    if changed_size == 1:
        return None
    local = math.prod(
        -(-s // math.prod(mesh.size(i) for i, p in enumerate(twin) if isinstance(p, Shard) and p.dim == d))
        for d, s in enumerate(shape)
    )
    if local * changed_size * itemsize > max_bytes:  # the partial all-gather in _finish_twins
        return None
    return tuple(twin)


class _LoadContext:
    """State of one HF load: the fused-tensor split (virtual keys) and the twins, see the module docstring."""

    def __init__(self, checkpoint_id: Any, threads: int):
        self.checkpoint_id = str(checkpoint_id)
        self.threads = threads
        self.split = _env_flag(SPLIT_FUSED_ENV, True)
        self.use_twins = _env_flag(SHARDED_REPLICAS_ENV, True)
        self.row_read = _env_flag(EXPERT_ROW_READ_ENV, True)
        # "gather" (default): all-gather the changed mesh dims, then slice; "direct": DTensor.redistribute straight to
        # the target placements (an all-to-all for the expert row read: 64x less traffic, needs all_to_all support).
        self.twin_direct = os.environ.get(TWIN_REDISTRIBUTE_ENV, "gather").strip().lower() == "direct"
        self.twin_min_bytes = max(0, _env_int(SHARDED_REPLICAS_MIN_MB_ENV, 1)) << 20
        self.twin_max_bytes = max(0, _env_int(SHARDED_REPLICAS_MAX_MB_ENV, 8192)) << 20
        self.virtual: dict[str, tuple[str, int, int, tuple[int, ...]]] = {}  # vkey -> (hf key, dim, offset, shape)
        self.virtual_tt: dict[str, str] = {}  # vkey -> torchtitan key
        self.twins: list[tuple[str, Any, Any]] = []  # (hf key, target, twin)

    def _hf_index(self) -> tuple[dict[str, dict[str, Any]], bool]:
        from torch.distributed.checkpoint._hf_utils import CUSTOM_METADATA_KEY

        files = _list_safetensors(self.checkpoint_id)
        index: dict[str, dict[str, Any]] = {}
        dcp_sharded = False
        for header, _ in _read_headers(files).values():
            dcp_sharded |= CUSTOM_METADATA_KEY in (header.get("__metadata__") or {})
            index.update((k, m) for k, m in header.items() if k != "__metadata__")
        return index, dcp_sharded

    def to_hf(self, orig_to_hf: Any, state_dict: dict[str, Any]) -> dict[str, Any]:
        parts: dict[str, tuple[str, str, int, int, tuple[int, ...]]] = {}
        if self.split:
            for attempt in range(3):
                try:
                    _metadata_preflight()
                    index, dcp_sharded = self._hf_index()
                    if not dcp_sharded:
                        parts = _find_fused_parts(orig_to_hf, state_dict, index)
                    break
                except Exception as e:  # noqa: BLE001
                    # Every rank decides on its own: a rank that cannot split reads fused tensors the slow way
                    # (~245 GB per rank for Qwen3.8-2.4T), so say so on every rank.
                    logger.warning(
                        "[hf-load] rank %d: not splitting fused HF tensors (attempt %d/3, %s: %s)",
                        _rank(),
                        attempt + 1,
                        type(e).__name__,
                        e,
                    )
                    parts = {}
                    if attempt < 2:
                        time.sleep(2.0 * (attempt + 1))
            if not parts:
                logger.warning("[hf-load] rank %d: no fused HF tensor is split; they are read whole", _rank())
                if _env_flag(SPLIT_REQUIRED_ENV, False):
                    raise RuntimeError(
                        f"rank {_rank()}: {SPLIT_REQUIRED_ENV}=1 but no fused HF tensor could be split (see warnings)"
                    )
        hf_state_dict = orig_to_hf({k: v for k, v in state_dict.items() if k not in parts})
        for tt_key, (vkey, hf_key, dim, offset, shape) in parts.items():
            hf_state_dict[vkey] = state_dict[tt_key]
            self.virtual[vkey] = (hf_key, dim, offset, shape)
            self.virtual_tt[vkey] = tt_key
        if self.use_twins:
            self._make_twins(hf_state_dict)
        (logger.warning if _rank() == 0 else logger.info)(
            "[hf-load] %d fused HF tensors read as %d torchtitan parts, %d replicated/strided targets read as twins",
            len({v[0] for v in self.virtual.values()}),
            len(self.virtual),
            len(self.twins),
        )
        return hf_state_dict

    def _make_twins(self, hf_state_dict: dict[str, Any]) -> None:
        """Swaps eligible targets for twins; any failure (the same on every rank) keeps all targets as they are."""
        try:
            self._make_twins_unchecked(hf_state_dict)
        except Exception as e:  # noqa: BLE001
            logger.warning("reading replicated targets unsharded (%s: %s)", type(e).__name__, e)
            for key, target, _ in self.twins:
                hf_state_dict[key] = target
            self.twins = []

    def _make_twins_unchecked(self, hf_state_dict: dict[str, Any]) -> None:
        from torch.distributed.tensor import DTensor
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

        for key, value in list(hf_state_dict.items()):
            # Virtual keys (torchtitan parts of fused HF tensors, e.g. expert gate/up halves) get row-read twins too.
            if (key in self.virtual_tt and not self.row_read) or not isinstance(value, DTensor):
                continue
            placements = _twin_placements(value, self.twin_min_bytes, self.twin_max_bytes, self.row_read)
            mesh = value.device_mesh
            if placements is None or mesh.get_coordinate() is None:
                continue
            local_shape, _ = compute_local_shape_and_global_offset(value.shape, mesh, placements)
            local = torch.empty(local_shape, dtype=value.dtype, device=value.to_local().device)
            twin = DTensor.from_local(
                local, mesh, placements, run_check=False, shape=value.shape, stride=value.stride()
            )
            self.twins.append((key, value, twin))
            hf_state_dict[key] = twin

    def _finish_twins(self, hf_state_dict: dict[str, Any]) -> None:
        """Moves every twin into its target, one at a time and in the same order on all ranks.

        Only the mesh dims where twin and target placements differ are all-gathered (e.g. efsdp for an expert row
        read: ``(Shard(1), Shard(0)) -> (Replicate, Shard(0))``, 1 GiB transient), then this rank's target shard is
        sliced out of the gathered local tensor and copied into the target.
        """
        from torch.distributed.tensor import Replicate
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

        try:
            from verl_hardware_plugin.accelerators.tpu.device_api import tpu_synchronize
        except Exception:  # noqa: BLE001
            tpu_synchronize = None
        pending = 0
        with torch.no_grad():
            for key, target, twin in self.twins:
                mesh = twin.device_mesh
                if self.twin_direct:  # DTensor picks the collective (all-to-all for Shard(1) -> Shard(2))
                    target.to_local().copy_(twin.redistribute(mesh, target.placements).to_local())
                    hf_state_dict[key] = target
                    continue
                gathered = [
                    Replicate() if t != p else p for t, p in zip(twin.placements, target.placements, strict=True)
                ]
                full = twin.redistribute(mesh, gathered)
                f_shape, f_off = compute_local_shape_and_global_offset(full.shape, mesh, gathered)
                t_shape, t_off = compute_local_shape_and_global_offset(target.shape, mesh, target.placements)
                index = tuple(slice(t - f, t - f + n) for t, f, n in zip(t_off, f_off, t_shape, strict=True))
                target.to_local().copy_(full.to_local()[index])
                hf_state_dict[key] = target
                pending += math.prod(f_shape) * full.element_size()
                del full
                if tpu_synchronize is not None and pending >= (4 << 30):  # bound the transient gathers in flight
                    tpu_synchronize(target.to_local(), wait=True)
                    pending = 0
        self.twins = []

    def from_hf(self, orig_from_hf: Any, hf_state_dict: dict[str, Any]) -> dict[str, Any]:
        self._finish_twins(hf_state_dict)
        self._log_norms(hf_state_dict)
        tt_state_dict = {self.virtual_tt[k]: v for k, v in hf_state_dict.items() if k in self.virtual_tt}
        tt_state_dict.update(orig_from_hf({k: v for k, v in hf_state_dict.items() if k not in self.virtual_tt}))
        return tt_state_dict

    def _log_norms(self, hf_state_dict: dict[str, Any]) -> None:
        """``HFNORM`` lines for ``VERL_TPU_HF_LOG_NORMS`` (no collectives: local shards of ranks 0 and N-1 only)."""
        patterns = [p.strip() for p in os.environ.get(LOG_NORMS_ENV, "").split(",") if p.strip()]
        world = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        if not patterns or _rank() not in (0, world - 1):
            return
        from torch.distributed.tensor import DTensor
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

        for key, value in hf_state_dict.items():
            if not isinstance(value, torch.Tensor) or not any(p in key for p in patterns):
                continue
            if isinstance(value, DTensor):
                lengths, offsets = compute_local_shape_and_global_offset(
                    value.shape, value.device_mesh, value.placements
                )
                local = value.to_local()
            else:
                lengths, offsets, local = tuple(value.shape), (0,) * value.dim(), value
            offsets = list(offsets)
            hf_key = key
            if key in self.virtual:
                hf_key, dim, shift, _ = self.virtual[key]
                offsets[dim] += shift
            norm = float(local.detach().float().norm()) if local.numel() else 0.0
            logger.warning(
                "[hf-load] HFNORM rank=%d key=%s offsets=%s lengths=%s norm=%.8e",
                _rank(),
                hf_key,
                json.dumps(offsets),
                json.dumps(list(lengths)),
                norm,
            )

    @contextlib.contextmanager
    def patched(self, sd_adapter: Any):
        """Routes ``sd_adapter.to_hf`` / ``from_hf`` (and new HF readers) through this context while it is open."""
        global _ACTIVE_CONTEXT
        saved = {name: vars(sd_adapter).get(name, _MISSING) for name in ("to_hf", "from_hf")}
        orig_to_hf, orig_from_hf = sd_adapter.to_hf, sd_adapter.from_hf
        sd_adapter.to_hf = lambda state_dict: self.to_hf(orig_to_hf, state_dict)
        sd_adapter.from_hf = lambda hf_state_dict: self.from_hf(orig_from_hf, hf_state_dict)
        previous, _ACTIVE_CONTEXT = _ACTIVE_CONTEXT, self
        try:
            yield self
        finally:
            _ACTIVE_CONTEXT = previous
            for name, old in saved.items():
                if old is _MISSING:
                    delattr(sd_adapter, name)
                else:
                    setattr(sd_adapter, name, old)
            self.twins = []
            _clear_header_cache()


_MISSING = object()
_ACTIVE_CONTEXT: _LoadContext | None = None


def install_fast_hf_load(checkpointer: Any, threads: int) -> None:
    """Makes ``checkpointer``'s HF loads use this module's reader and, around ``_load_checkpoint``, its load plan."""
    sd_adapter = getattr(checkpointer, "sd_adapter", None)
    if sd_adapter is None or threads < 1 or not hasattr(sd_adapter, "get_hf_storage_reader"):
        return
    original = sd_adapter.get_hf_storage_reader

    def get_hf_storage_reader(path: str, from_quantized: bool = False, *args: Any, **kwargs: Any):
        reader = original(path, from_quantized, *args, **kwargs)
        if from_quantized or type(reader).__name__ != "HuggingFaceStorageReader":
            return reader
        context = (
            _ACTIVE_CONTEXT if _ACTIVE_CONTEXT is not None and _ACTIVE_CONTEXT.checkpoint_id == str(path) else None
        )
        return make_range_read_hf_storage_reader(type(reader), path, threads, context)

    sd_adapter.get_hf_storage_reader = get_hf_storage_reader

    load = getattr(checkpointer, "_load_checkpoint", None)
    if (
        not callable(load)
        or getattr(load, "_verl_fast_hf_load", False)  # already wrapped (installed twice on this checkpointer)
        or not (_env_flag(SPLIT_FUSED_ENV, True) or _env_flag(SHARDED_REPLICAS_ENV, True))
    ):
        return

    def _load_checkpoint(states: Any, checkpoint_id: Any, *args: Any, **kwargs: Any):
        if not kwargs.get("from_hf", False) or kwargs.get("from_quantized", False):
            return load(states, checkpoint_id, *args, **kwargs)
        with _LoadContext(checkpoint_id, threads).patched(sd_adapter):
            return load(states, checkpoint_id, *args, **kwargs)

    _load_checkpoint._verl_fast_hf_load = True  # type: ignore[attr-defined]
    checkpointer._load_checkpoint = _load_checkpoint
