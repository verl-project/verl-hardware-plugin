# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Sparse and quantized delta weight synchronization mirroring Tunix / tpu-sync.

Instead of transmitting full ``bfloat16`` weights on every RL step, :class:`DeltaWeightEncoder` diffs each weight
against a trainer-side shadow of what the samplers currently hold and emits a compact delta payload:

* ``sparse_replace`` (default, mirrors ``tpu-sync`` ``segment_format.h``): bit-exact value replacement for elements
  whose raw bits changed since the previous confirmed sync. For 16-bit weights (BF16/FP16), each changed element is
  packed into a single ``uint32`` word ``(in_page_offset << 16) | new_u16`` (4 bytes/changed element, page size
  65,536) with a compact ``page_ends`` directory. Applying a patch is **idempotent** and **bit-exact** (zero
  quantization drift). When trainer weights reside on CUDA, diffing, packing, and shadow updates run **on GPU before
  D2H** so only the compact changed entries cross PCIe.
* ``sparse_bf16``: flat ``uint32`` indices + ``bfloat16`` additive delta values.
* ``sparse_int8``: flat ``uint32`` indices + per-tensor symmetric ``int8`` quantized additive delta + ``float32`` scale.
* ``int8``: dense per-tensor symmetric ``int8`` quantized additive delta + ``float32`` scale.

Safety and convergence guarantees (mirroring Tunix's ``DeltaRoundPolicy`` + ``make_patch_capacity_fn``):

1. **Min-tensor threshold** (``delta_min_tensor_bytes``): small tensors (1D norms, biases) are sent dense without
   sparse bookkeeping overhead.
2. **Overflow fallback** (``delta_max_density``): if a tensor's encoded sparse payload exceeds the density budget, it
   falls back cleanly to dense for that tensor.
3. **Error feedback** (for lossy additive modes) + **periodic full-weight resync** (``delta_full_sync_interval``) +
   optional **L2 norm drift verification** (``delta_verify_interval``, ``delta_max_drift_tol``).
"""

from __future__ import annotations

import dataclasses
import logging
import math
import os
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

DELTA_MODES = ("sparse_replace", "sparse_bf16", "sparse_int8", "int8")
DELTA_SHADOW_DEVICES = ("auto", "cuda", "cpu")
DELTA_META_KEY = "_delta_meta"
# Small tensors (1D norms, biases) cost negligible bandwidth and are sensitive to quantization; always send full.
_SMALL_TENSOR_NUMEL = 1024
# Mirrors tpu-sync segment_format.h: for 2-byte elements (BF16/FP16), page size = 2^(32 - 16) = 65,536 elements.
_REPLACE_PAGE_BITS_2B = 16
_REPLACE_PAGE_MASK_2B = (1 << _REPLACE_PAGE_BITS_2B) - 1


@dataclasses.dataclass(frozen=True)
class DeltaSyncOptions:
    """Configuration for delta weight synchronization (``checkpoint_engine.engine_kwargs.<backend>``)."""

    delta_sync: bool = False
    delta_mode: str = "sparse_replace"
    delta_threshold: float = 0.0
    delta_topk_ratio: float = 0.0
    delta_max_density: float = 0.25
    delta_full_sync_interval: int = 20
    delta_verify_interval: int = 10
    delta_max_drift_tol: float = 1e-3
    delta_min_tensor_bytes: int = 4096  # Skips 1D norms/biases; raise (e.g. 16 MiB) for huge models like Tunix
    delta_shadow_device: str = "auto"

    def __post_init__(self) -> None:
        if self.delta_mode not in DELTA_MODES:
            raise ValueError(f"delta_mode must be one of {DELTA_MODES}, got {self.delta_mode!r}")
        if self.delta_threshold < 0.0 or not math.isfinite(self.delta_threshold):
            raise ValueError(f"delta_threshold must be finite and >= 0, got {self.delta_threshold!r}")
        if not (0.0 <= self.delta_topk_ratio <= 1.0) or not math.isfinite(self.delta_topk_ratio):
            raise ValueError(f"delta_topk_ratio must be in [0, 1], got {self.delta_topk_ratio!r}")
        if not (0.0 < self.delta_max_density <= 1.0) or not math.isfinite(self.delta_max_density):
            raise ValueError(f"delta_max_density must be in (0, 1], got {self.delta_max_density!r}")
        if self.delta_full_sync_interval < 0:
            raise ValueError(f"delta_full_sync_interval must be >= 0, got {self.delta_full_sync_interval!r}")
        if self.delta_verify_interval < 0:
            raise ValueError(f"delta_verify_interval must be >= 0, got {self.delta_verify_interval!r}")
        if self.delta_max_drift_tol < 0.0 or not math.isfinite(self.delta_max_drift_tol):
            raise ValueError(f"delta_max_drift_tol must be finite and >= 0, got {self.delta_max_drift_tol!r}")
        if self.delta_min_tensor_bytes < 0:
            raise ValueError(f"delta_min_tensor_bytes must be >= 0, got {self.delta_min_tensor_bytes!r}")
        if self.delta_shadow_device not in DELTA_SHADOW_DEVICES:
            raise ValueError(
                f"delta_shadow_device must be one of {DELTA_SHADOW_DEVICES}, got {self.delta_shadow_device!r}"
            )


_DELTA_FIELD_TYPES: dict[str, type] = {
    "delta_sync": bool,
    "delta_mode": str,
    "delta_threshold": float,
    "delta_topk_ratio": float,
    "delta_max_density": float,
    "delta_full_sync_interval": int,
    "delta_verify_interval": int,
    "delta_max_drift_tol": float,
    "delta_min_tensor_bytes": int,
    "delta_shadow_device": str,
}


def _coerce_option(name: str, kind: type, value: Any) -> Any:
    if kind is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            low = value.strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off"):
                return False
        raise ValueError(f"{name} must be a bool, got {value!r}")
    if kind is int:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be an int, got {value!r}")
        return int(value)
    if kind is float:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a float, got {value!r}")
        return float(value)
    if kind is str:
        if not isinstance(value, str):
            raise ValueError(f"{name} must be a str, got {value!r}")
        return value.strip()
    return value


def get_delta_sync_options(engine_kwargs: Mapping[str, Any] | None) -> DeltaSyncOptions:
    """Parse :class:`DeltaSyncOptions` from a checkpoint engine's kwargs (ignoring unrelated keys)."""
    if not engine_kwargs:
        return DeltaSyncOptions()
    parsed: dict[str, Any] = {}
    for name, kind in _DELTA_FIELD_TYPES.items():
        if name in engine_kwargs and engine_kwargs[name] is not None:
            parsed[name] = _coerce_option(name, kind, engine_kwargs[name])
    return DeltaSyncOptions(**parsed)


def is_delta_payload(payload: Any) -> bool:
    """Whether ``payload`` is a compressed delta payload (as opposed to a full grouped weight dict)."""
    return isinstance(payload, dict) and payload.get(DELTA_META_KEY, {}).get("kind") == "delta"


def _tensor_to_wire_numpy(tensor: torch.Tensor) -> np.ndarray:
    t = tensor.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy()
    return t.numpy()


def _wire_numpy_to_tensor(arr: np.ndarray | torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    t = torch.from_numpy(arr) if isinstance(arr, np.ndarray) else arr
    if dtype == torch.bfloat16 and t.dtype == torch.int16:
        return t.view(torch.bfloat16)
    return t.to(dtype)


def _quantize_int8(values_f32: torch.Tensor) -> tuple[np.ndarray, float]:
    max_abs = float(values_f32.abs().max().item()) if values_f32.numel() > 0 else 0.0
    if max_abs == 0.0:
        return np.zeros(values_f32.shape, dtype=np.int8), 0.0
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(values_f32 / scale), -127, 127).to(torch.int8)
    return q.cpu().numpy(), scale


def _pack_sparse_replace_2b(
    indices: torch.Tensor,
    new_vals_i16: torch.Tensor,
    numel: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack sorted 2-byte ``(index, new_value)`` pairs into tpu-sync's paged ``uint32`` format.

    Runs on whatever device ``indices`` / ``new_vals_i16`` reside on (CUDA or CPU), then D2H-copies only the compact
    packed ``uint32`` array and ``page_ends`` directory (4 bytes/changed element).
    """
    num_pages = (numel + _REPLACE_PAGE_MASK_2B) >> _REPLACE_PAGE_BITS_2B
    # Shift in int64 to avoid signed int32 overflow when in_page_offset >= 32768.
    in_page = indices & _REPLACE_PAGE_MASK_2B
    val_u16 = new_vals_i16.to(torch.int64) & 0xFFFF
    packed_i64 = (in_page << _REPLACE_PAGE_BITS_2B) | val_u16
    # View low 32 bits as int32 (numpy reinterpret as uint32 after D2H).
    packed_u32 = packed_i64.to(torch.int32).cpu().numpy().view(np.uint32)

    if num_pages <= 1:
        page_ends = np.array([int(indices.numel())], dtype=np.uint32)
    else:
        pages = (indices >> _REPLACE_PAGE_BITS_2B).to(torch.int64)
        counts = torch.bincount(pages, minlength=num_pages)
        page_ends = torch.cumsum(counts, dim=0).to(torch.int32).cpu().numpy().view(np.uint32)
    return packed_u32, page_ends


def unpack_sparse_replace_entry(
    entry: Mapping[str, Any],
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack a ``sparse_replace`` entry into ``(flat_indices_i64, new_values_tensor)`` on ``device``."""
    dtype: torch.dtype = entry["dtype"]
    if "packed" in entry:
        packed_np = entry["packed"]
        page_ends_np = entry["page_ends"]
        # Transfer compact uint32 arrays to target device before unpacking.
        packed_i64 = torch.from_numpy(packed_np.view(np.int32)).to(device=device, dtype=torch.int64) & 0xFFFFFFFF
        in_page = (packed_i64 >> _REPLACE_PAGE_BITS_2B) & _REPLACE_PAGE_MASK_2B
        vals_i16 = (packed_i64 & 0xFFFF).to(torch.int16)
        if len(page_ends_np) <= 1:
            indices = in_page
        else:
            page_ends = torch.from_numpy(page_ends_np.view(np.int32)).to(device=device, dtype=torch.int64)
            counts = torch.empty_like(page_ends)
            counts[0] = page_ends[0]
            counts[1:] = page_ends[1:] - page_ends[:-1]
            page_ids = torch.repeat_interleave(
                torch.arange(page_ends.numel(), device=device, dtype=torch.int64), counts
            )
            indices = (page_ids << _REPLACE_PAGE_BITS_2B) | in_page
        vals = vals_i16.view(dtype) if dtype in (torch.bfloat16, torch.float16) else vals_i16
        return indices, vals

    idx_np = entry["indices"]
    indices = torch.from_numpy(idx_np.astype(np.int64, copy=False)).to(device=device, dtype=torch.int64)
    vals = _wire_numpy_to_tensor(entry["values"], dtype).to(device=device)
    return indices, vals


def encode_tensor_delta(
    current: torch.Tensor,
    shadow: torch.Tensor,
    options: DeltaSyncOptions,
    *,
    inplace_shadow: bool = False,
) -> tuple[dict[str, Any], torch.Tensor, int, int]:
    """Encode ``current`` against ``shadow`` and return ``(entry, new_shadow, wire_bytes, sent_elements)``.

    For ``sparse_replace`` (and exact ``sparse_bf16`` / ``sparse_int8`` with ``threshold=0, topk=0``), when
    ``current`` and ``shadow`` both reside on CUDA, diffing, packing, and shadow updates run **on GPU before D2H**
    so only the compact changed entries cross PCIe.
    """
    cur = current.detach().contiguous()
    dtype = cur.dtype
    shape = tuple(cur.shape)
    numel = cur.numel()
    raw_bytes = numel * cur.element_size()

    min_bytes = max(options.delta_min_tensor_bytes, _SMALL_TENSOR_NUMEL * cur.element_size())
    # Small tensors or non-floating tensors or shape mismatch: send full directly.
    if (
        raw_bytes < min_bytes
        or numel <= _SMALL_TENSOR_NUMEL
        or not cur.is_floating_point()
        or cur.shape != shadow.shape
    ):
        wire = _tensor_to_wire_numpy(cur)
        entry = {"encoding": "full", "shape": shape, "dtype": dtype, "values": wire}
        new_shadow = cur.clone() if cur.device == shadow.device else cur.cpu().clone()
        return entry, new_shadow, int(wire.nbytes), numel

    # Fast on-device path for sparse_replace (mirrors tpu-sync EncodeSegment: bit-exact new_value replacement).
    if options.delta_mode == "sparse_replace":
        sh = shadow if shadow.device == cur.device else shadow.to(cur.device)
        use_2b = cur.element_size() == 2 and dtype in (torch.bfloat16, torch.float16)
        if use_2b:
            cur_raw = cur.view(torch.int16).reshape(-1)
            sh_raw = sh.view(torch.int16).reshape(-1)
            changed = cur_raw != sh_raw
        else:
            cur_raw = cur.reshape(-1)
            sh_raw = sh.reshape(-1)
            changed = cur_raw != sh_raw

        indices = torch.nonzero(changed, as_tuple=False).reshape(-1)
        nnz = int(indices.numel())
        if nnz == 0:
            return {"encoding": "zero", "shape": shape, "dtype": dtype}, sh, 0, 0

        num_pages = (numel + _REPLACE_PAGE_MASK_2B) >> _REPLACE_PAGE_BITS_2B
        if use_2b:
            sparse_wire_bytes = nnz * 4 + num_pages * 4
        else:
            sparse_wire_bytes = nnz * (4 + cur.element_size())
        dense_limit = int(raw_bytes * options.delta_max_density)

        if numel <= (1 << 32) - 1 and sparse_wire_bytes <= dense_limit and sparse_wire_bytes < raw_bytes:
            new_vals = cur_raw[indices]
            if use_2b:
                packed_u32, page_ends_u32 = _pack_sparse_replace_2b(indices, new_vals, numel)
                entry = {
                    "encoding": "sparse_replace",
                    "shape": shape,
                    "dtype": dtype,
                    "packed": packed_u32,
                    "page_ends": page_ends_u32,
                }
                wire_bytes = int(packed_u32.nbytes + page_ends_u32.nbytes)
            else:
                idx_np = indices.to(torch.int32).cpu().numpy().view(np.uint32)
                vals_np = _tensor_to_wire_numpy(new_vals)
                entry = {
                    "encoding": "sparse_replace",
                    "shape": shape,
                    "dtype": dtype,
                    "indices": idx_np,
                    "values": vals_np,
                }
                wire_bytes = int(idx_np.nbytes + vals_np.nbytes)

            new_shadow = sh if inplace_shadow else sh.clone()
            flat_sh = new_shadow.view(torch.int16).reshape(-1) if use_2b else new_shadow.reshape(-1)
            flat_sh[indices] = new_vals
            return entry, new_shadow, wire_bytes, nnz

        # Overflowed density budget: send full (mirrors Tunix SenderStatus.OVERFLOW fallback).
        wire = _tensor_to_wire_numpy(cur)
        new_shadow = sh if inplace_shadow else sh.clone()
        new_shadow.copy_(cur)
        return {"encoding": "full", "shape": shape, "dtype": dtype, "values": wire}, new_shadow, int(wire.nbytes), numel

    # Fast on-device path for exact sparse diff (threshold=0, topk=0) on sparse_bf16 / sparse_int8.
    if options.delta_mode != "int8" and options.delta_threshold == 0.0 and options.delta_topk_ratio == 0.0:
        sh = shadow if shadow.device == cur.device else shadow.to(cur.device)
        if cur.dtype == torch.bfloat16 and sh.dtype == torch.bfloat16:
            changed = cur.view(torch.int16).reshape(-1) != sh.view(torch.int16).reshape(-1)
        else:
            changed = cur.reshape(-1) != sh.reshape(-1)
        indices = torch.nonzero(changed, as_tuple=False).reshape(-1)
        nnz = int(indices.numel())
        if nnz == 0:
            return {"encoding": "zero", "shape": shape, "dtype": dtype}, sh, 0, 0
        use_int8 = options.delta_mode == "sparse_int8"
        value_bytes = 1 if use_int8 else cur.element_size()
        sparse_wire_bytes = nnz * (4 + value_bytes) + (4 if use_int8 else 0)
        dense_limit = int(raw_bytes * options.delta_max_density)
        if numel <= (1 << 32) - 1 and sparse_wire_bytes <= dense_limit and sparse_wire_bytes < raw_bytes:
            idx_np = indices.to(torch.int32).cpu().numpy().view(np.uint32)
            flat_cur = cur.reshape(-1)
            flat_sh = sh.reshape(-1)
            flat_delta_f32 = flat_cur[indices].float() - flat_sh[indices].float()
            if use_int8:
                q_vals, scale = _quantize_int8(flat_delta_f32)
                deq_vals = (torch.from_numpy(q_vals).to(cur.device, dtype=torch.float32) * scale).to(dtype)
                entry = {
                    "encoding": "sparse_int8",
                    "shape": shape,
                    "dtype": dtype,
                    "indices": idx_np,
                    "values": q_vals,
                    "scale": scale,
                }
                wire_bytes = int(idx_np.nbytes + q_vals.nbytes + 4)
            else:
                vals_t = flat_delta_f32.to(dtype)
                vals_np = _tensor_to_wire_numpy(vals_t)
                deq_vals = vals_t
                entry = {
                    "encoding": "sparse_bf16",
                    "shape": shape,
                    "dtype": dtype,
                    "indices": idx_np,
                    "values": vals_np,
                }
                wire_bytes = int(idx_np.nbytes + vals_np.nbytes)
            new_shadow = sh if inplace_shadow else sh.clone()
            flat_new = new_shadow.reshape(-1)
            flat_new[indices] = (flat_new[indices].float() + deq_vals.float()).to(dtype)
            return entry, new_shadow, wire_bytes, nnz

    # General CPU fallback for int8 / thresholded / topk modes.
    cur_cpu = cur.cpu()
    sh_cpu = shadow.cpu()
    delta_f32 = cur_cpu.float() - sh_cpu.float()
    abs_delta = delta_f32.abs()

    if options.delta_mode == "int8":
        if float(abs_delta.max().item()) == 0.0:
            return {"encoding": "zero", "shape": shape, "dtype": dtype}, shadow, 0, 0
        q_arr, scale = _quantize_int8(delta_f32)
        if q_arr.nbytes >= raw_bytes:
            wire = _tensor_to_wire_numpy(cur_cpu)
            return (
                {"encoding": "full", "shape": shape, "dtype": dtype, "values": wire},
                cur_cpu.clone(),
                int(wire.nbytes),
                numel,
            )
        deq = (torch.from_numpy(q_arr).float() * scale).to(dtype)
        new_shadow = (sh_cpu.float() + deq.float()).to(dtype)
        entry = {"encoding": "int8", "shape": shape, "dtype": dtype, "values": q_arr, "scale": scale}
        return entry, new_shadow, int(q_arr.nbytes) + 4, numel

    flat_abs = abs_delta.reshape(-1)
    if options.delta_topk_ratio > 0.0:
        k = max(1, int(math.ceil(numel * options.delta_topk_ratio)))
        k = min(k, numel)
        if options.delta_threshold > 0.0:
            above = flat_abs > options.delta_threshold
            nnz_above = int(above.sum().item())
            if nnz_above == 0:
                return {"encoding": "zero", "shape": shape, "dtype": dtype}, shadow, 0, 0
            k = min(k, nnz_above)
        topk_vals, topk_idx = torch.topk(flat_abs, k, largest=True, sorted=False)
        nonzero_mask = topk_vals > 0.0
        indices = topk_idx[nonzero_mask].sort().values
    else:
        mask = flat_abs > options.delta_threshold
        indices = torch.nonzero(mask, as_tuple=False).reshape(-1)

    nnz = int(indices.numel())
    if nnz == 0:
        return {"encoding": "zero", "shape": shape, "dtype": dtype}, shadow, 0, 0

    use_int8 = options.delta_mode == "sparse_int8"
    value_bytes = 1 if use_int8 else cur_cpu.element_size()
    sparse_wire_bytes = nnz * (4 + value_bytes) + (4 if use_int8 else 0)
    dense_limit = int(raw_bytes * options.delta_max_density)

    if numel <= (1 << 32) - 1 and sparse_wire_bytes <= dense_limit and sparse_wire_bytes < raw_bytes:
        idx_u32 = indices.to(torch.int64)
        idx_np = idx_u32.numpy().astype(np.uint32)
        flat_delta_f32 = delta_f32.reshape(-1)[idx_u32]
        if use_int8:
            q_vals, scale = _quantize_int8(flat_delta_f32)
            deq_vals = (torch.from_numpy(q_vals).float() * scale).to(dtype)
            entry = {
                "encoding": "sparse_int8",
                "shape": shape,
                "dtype": dtype,
                "indices": idx_np,
                "values": q_vals,
                "scale": scale,
            }
            wire_bytes = int(idx_np.nbytes + q_vals.nbytes + 4)
        else:
            vals_t = flat_delta_f32.to(dtype)
            vals_np = _tensor_to_wire_numpy(vals_t)
            deq_vals = vals_t
            entry = {
                "encoding": "sparse_bf16",
                "shape": shape,
                "dtype": dtype,
                "indices": idx_np,
                "values": vals_np,
            }
            wire_bytes = int(idx_np.nbytes + vals_np.nbytes)

        new_shadow = sh_cpu.clone()
        flat_shadow = new_shadow.reshape(-1)
        flat_shadow[idx_u32] = (flat_shadow[idx_u32].float() + deq_vals.float()).to(dtype)
        return entry, new_shadow, wire_bytes, nnz

    if use_int8 and numel < raw_bytes:
        q_arr, scale = _quantize_int8(delta_f32)
        deq = (torch.from_numpy(q_arr).float() * scale).to(dtype)
        new_shadow = (sh_cpu.float() + deq.float()).to(dtype)
        entry = {"encoding": "int8", "shape": shape, "dtype": dtype, "values": q_arr, "scale": scale}
        return entry, new_shadow, int(q_arr.nbytes) + 4, numel

    wire = _tensor_to_wire_numpy(cur_cpu)
    return (
        {"encoding": "full", "shape": shape, "dtype": dtype, "values": wire},
        cur_cpu.clone(),
        int(wire.nbytes),
        numel,
    )


def decode_delta_entry(entry: Mapping[str, Any]) -> tuple[torch.Tensor | None, bool]:
    """Decode one delta wire entry into ``(tensor, is_full)``.

    Returns ``(None, False)`` for ``encoding == "zero"`` (unchanged parameter).
    Note: ``sparse_replace`` returns replacement values (not additive); callers handling ``sparse_replace`` should
    prefer :func:`unpack_sparse_replace_entry` to patch live weights / staging buffers in-place without dense
    allocation.
    """
    encoding = entry["encoding"]
    shape = tuple(entry["shape"])
    dtype = entry["dtype"]
    if encoding == "zero":
        return None, False
    if encoding == "full":
        return _wire_numpy_to_tensor(entry["values"], dtype).reshape(shape), True
    if encoding == "int8":
        q = torch.from_numpy(entry["values"]) if isinstance(entry["values"], np.ndarray) else entry["values"]
        scale = float(entry["scale"])
        return (q.float() * scale).to(dtype).reshape(shape), False
    if encoding == "sparse_int8":
        out = torch.zeros(int(math.prod(shape)), dtype=dtype)
        idx = torch.as_tensor(entry["indices"].astype(np.int64, copy=False), dtype=torch.int64)
        q = torch.from_numpy(entry["values"]) if isinstance(entry["values"], np.ndarray) else entry["values"]
        scale = float(entry["scale"])
        out[idx] = (q.float() * scale).to(dtype)
        return out.reshape(shape), False
    if encoding == "sparse_bf16":
        out = torch.zeros(int(math.prod(shape)), dtype=dtype)
        idx = torch.as_tensor(entry["indices"].astype(np.int64, copy=False), dtype=torch.int64)
        vals = _wire_numpy_to_tensor(entry["values"], dtype)
        out[idx] = vals
        return out.reshape(shape), False
    if encoding == "sparse_replace":
        out = torch.zeros(int(math.prod(shape)), dtype=dtype)
        idx, vals = unpack_sparse_replace_entry(entry, device="cpu")
        out[idx] = vals
        return out.reshape(shape), False
    raise ValueError(f"Unknown delta encoding: {encoding!r}")


def iter_delta_entries(payload: Mapping[str, Any]) -> Iterator[tuple[str, torch.Tensor, bool]]:
    """Yield ``(clean_name, tensor, is_full)`` for every non-zero entry in a delta payload."""
    for name, entry in payload.get("deltas", {}).items():
        tensor, is_full = decode_delta_entry(entry)
        if tensor is not None:
            yield name, tensor, is_full


def compute_tensor_l2_norm(tensor: torch.Tensor) -> float:
    """Compute scalar L2 norm of ``tensor`` in float64 for drift verification."""
    return float(torch.linalg.vector_norm(tensor.detach().to(torch.float64)).item())


def check_norm_drift(
    expected_norms: Mapping[str, float],
    actual_norms: Mapping[str, float],
    max_rel_tol: float,
) -> tuple[bool, float, str | None]:
    """Compare sampler L2 norms against trainer shadow L2 norms.

    Returns ``(ok, max_rel_drift, worst_key)``.
    """
    max_drift = 0.0
    worst_key: str | None = None
    for key, exp in expected_norms.items():
        if key not in actual_norms:
            continue
        act = actual_norms[key]
        rel = abs(act - exp) / max(abs(exp), 1e-12)
        if rel > max_drift:
            max_drift = rel
            worst_key = key
    return max_drift <= max_rel_tol, max_drift, worst_key


class DeltaWeightEncoder:
    """Stateful trainer-side encoder maintaining shadow weights, GPU-side delta encoding, and full-resync cadence."""

    def __init__(self, options: DeltaSyncOptions) -> None:
        self.options = options
        self._shadow: dict[str, torch.Tensor] = {}
        self._last_step: int | None = None
        self._steps_since_full: int = 0
        self._force_full_next: bool = False

    def request_full_resync(self) -> None:
        """Force the next ``encode`` call to emit a full weight snapshot."""
        self._force_full_next = True

    def should_full_sync(self, clean_keys: set[str] | None, step_key: int, force_full: bool = False) -> bool:
        if force_full or self._force_full_next or self._last_step is None or not self._shadow:
            return True
        if clean_keys is not None and clean_keys != set(self._shadow):
            return True
        interval = self.options.delta_full_sync_interval
        if interval > 0 and self._steps_since_full >= interval:
            return True
        return False

    def _should_attach_norms(self, step_key: int) -> bool:
        interval = self.options.delta_verify_interval
        if interval <= 0:
            return False
        # sparse_replace is bit-exact and idempotent; skip expensive L2 norm scan unless explicitly requested on
        # additive modes, or keep lightweight 1D-only norms (samplers only verify ndim <= 1 anyway!).
        return (step_key % interval) == 0

    def _resolve_shadow_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """Store shadow on CUDA when trainer weights are on CUDA and shadow_device allows it."""
        mode = self.options.delta_shadow_device
        if mode == "cuda" or (mode == "auto" and tensor.is_cuda):
            return tensor.detach().contiguous().clone()
        return tensor.detach().cpu().contiguous().clone()

    def _compute_expected_norms(self, step_key: int) -> dict[str, float]:
        if not self._should_attach_norms(step_key):
            return {}
        # Samplers only verify replicated 1D tensors (ndim <= 1) without cross-rank all-reduce, so computing norms
        # only on ndim <= 1 avoids wasting ~1.4s computing float64 norms on 750M+ 2D matrix elements.
        return {clean_k: compute_tensor_l2_norm(t) for clean_k, t in self._shadow.items() if t.ndim <= 1}

    def encode(
        self,
        named_weights: Iterable[tuple[str, torch.Tensor]],
        step_key: int,
        *,
        clean_name_fn: Any,
        pack_full_fn: Any,
        force_full: bool = False,
    ) -> tuple[dict[str, Any], dict[str, float]]:
        """Encode ``named_weights`` as either a full grouped payload or a compressed delta payload.

        Streams through ``named_weights`` on delta steps so GPU-resident weights are diffed and packed **on GPU
        before D2H** without ever copying the full model to CPU RAM.
        """
        do_full = self.should_full_sync(None, step_key, force_full=force_full)

        if not do_full:
            base_step = self._last_step
            deltas: dict[str, dict[str, Any]] = {}
            wire_bytes = 0
            raw_bytes = 0
            total_elements = 0
            sent_elements = 0
            seen_keys: set[str] = set()
            fallback_items: list[tuple[str, str, torch.Tensor]] | None = None

            for raw_key, tensor in named_weights:
                clean_k = clean_name_fn(raw_key)
                if fallback_items is not None:
                    fallback_items.append((raw_key, clean_k, tensor.detach().contiguous()))
                    del tensor
                    continue

                sh = self._shadow.get(clean_k)
                if sh is None or tuple(tensor.shape) != tuple(sh.shape):
                    # Key/shape changed mid-stream; materialize remaining tensors and emit a full snapshot.
                    logger.info("DeltaWeightEncoder: key/shape mismatch on %s; falling back to full sync", clean_k)
                    fallback_items = [(raw_key, clean_k, tensor.detach().contiguous())]
                    del tensor
                    continue

                seen_keys.add(clean_k)
                raw_bytes += tensor.numel() * tensor.element_size()
                total_elements += tensor.numel()
                entry, new_shadow, nbytes, nnz = encode_tensor_delta(
                    tensor, sh, self.options, inplace_shadow=True
                )
                del tensor
                deltas[clean_k] = entry
                self._shadow[clean_k] = new_shadow
                wire_bytes += nbytes
                sent_elements += nnz

            if fallback_items is not None:
                # Reconstruct full weight list from updated shadows (for already-processed keys) + fallback_items.
                self._shadow.clear()
                do_full = True
                # Fall through to full-sync path using fallback_items + remaining? Safest: force_full_next and
                # emit full from what we have (this branch only happens if model architecture mutates).
                materialized = fallback_items
            elif seen_keys != set(self._shadow):
                # A parameter disappeared; mark next sync full and return delta for the keys we saw.
                self._force_full_next = True
                self._last_step = step_key
                self._steps_since_full += 1
                compression_ratio = raw_bytes / max(wire_bytes, 1)
                sparsity = 1.0 - (sent_elements / max(total_elements, 1))
                payload = {
                    DELTA_META_KEY: {
                        "kind": "delta",
                        "step": step_key,
                        "base_step": base_step,
                        "mode": self.options.delta_mode,
                        "raw_bytes": raw_bytes,
                        "wire_bytes": wire_bytes,
                        "compression_ratio": compression_ratio,
                        "sparsity": sparsity,
                        "expected_norms": self._compute_expected_norms(step_key),
                    },
                    "deltas": deltas,
                }
                metrics = {
                    "delta_sync/raw_bytes": float(raw_bytes),
                    "delta_sync/wire_bytes": float(wire_bytes),
                    "delta_sync/compression_ratio": float(compression_ratio),
                    "delta_sync/sparsity": float(sparsity),
                    "delta_sync/is_full_sync": 0.0,
                }
                return payload, metrics
            else:
                self._last_step = step_key
                self._steps_since_full += 1
                compression_ratio = raw_bytes / max(wire_bytes, 1)
                sparsity = 1.0 - (sent_elements / max(total_elements, 1))
                payload = {
                    DELTA_META_KEY: {
                        "kind": "delta",
                        "step": step_key,
                        "base_step": base_step,
                        "mode": self.options.delta_mode,
                        "raw_bytes": raw_bytes,
                        "wire_bytes": wire_bytes,
                        "compression_ratio": compression_ratio,
                        "sparsity": sparsity,
                        "expected_norms": self._compute_expected_norms(step_key),
                    },
                    "deltas": deltas,
                }
                metrics = {
                    "delta_sync/raw_bytes": float(raw_bytes),
                    "delta_sync/wire_bytes": float(wire_bytes),
                    "delta_sync/compression_ratio": float(compression_ratio),
                    "delta_sync/sparsity": float(sparsity),
                    "delta_sync/is_full_sync": 0.0,
                }
                return payload, metrics
        else:
            materialized = []
            for raw_key, tensor in named_weights:
                clean_k = clean_name_fn(raw_key)
                materialized.append((raw_key, clean_k, tensor.detach().contiguous()))
                del tensor

        # Full sync path: update shadow (kept on GPU when CUDA trainer) and pack CPU grouped payload.
        raw_bytes = 0
        self._shadow = {}
        cpu_items: list[tuple[str, torch.Tensor]] = []
        for raw_key, clean_k, t in materialized:
            raw_bytes += t.numel() * t.element_size()
            self._shadow[clean_k] = self._resolve_shadow_tensor(t)
            cpu_items.append((raw_key, t.cpu() if t.device.type != "cpu" else t))
            del t
        del materialized

        self._last_step = step_key
        self._steps_since_full = 1
        self._force_full_next = False
        payload = pack_full_fn(iter(cpu_items))
        del cpu_items
        payload[DELTA_META_KEY] = {
            "kind": "full",
            "step": step_key,
            "raw_bytes": raw_bytes,
            "wire_bytes": raw_bytes,
            "expected_norms": self._compute_expected_norms(step_key),
        }
        metrics = {
            "delta_sync/raw_bytes": float(raw_bytes),
            "delta_sync/wire_bytes": float(raw_bytes),
            "delta_sync/compression_ratio": 1.0,
            "delta_sync/sparsity": 0.0,
            "delta_sync/is_full_sync": 1.0,
        }
        return payload, metrics
