# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Sparse and quantized delta weight synchronization with error feedback and periodic full resync.

Instead of transmitting full ``bfloat16`` weights on every RL step, :class:`DeltaWeightEncoder` diffs each weight
against a trainer-side shadow of what the samplers currently hold and emits a compact delta payload:

* ``sparse_bf16``: flat ``uint32`` indices + ``bfloat16`` delta values (lossless when ``delta_threshold=0`` and
  ``delta_topk_ratio=0``).
* ``sparse_int8``: flat ``uint32`` indices + per-tensor symmetric ``int8`` quantized delta values + ``float32`` scale.
* ``int8``: dense per-tensor symmetric ``int8`` quantized delta + ``float32`` scale.

To prevent unbounded numerical drift across hundreds of steps:

1. **Error feedback**: after encoding each step, the trainer updates its shadow with the *exact dequantized delta*
   that samplers will apply, so quantization/sparsity residuals carry forward to the next step.
2. **Periodic full-weight resync**: every ``delta_full_sync_interval`` steps (and on step 0, key/shape changes, or
   sampler base-step mismatch), a full weight snapshot resets the shadow and every sampler's live weights.
3. **Norm/checksum verification**: every ``delta_verify_interval`` steps, the trainer attaches per-tensor L2 norms
   and samplers verify their reconstructed weights against ``delta_max_drift_tol``; exceeding the tolerance triggers
   an automatic full resync.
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

DELTA_MODES = ("sparse_bf16", "sparse_int8", "int8")
DELTA_META_KEY = "_delta_meta"
# Small tensors (1D norms, biases) cost negligible bandwidth and are sensitive to quantization; always send full.
_SMALL_TENSOR_NUMEL = 1024


@dataclasses.dataclass(frozen=True)
class DeltaSyncOptions:
    """Configuration for delta weight synchronization (``checkpoint_engine.engine_kwargs.<backend>``)."""

    delta_sync: bool = False
    delta_mode: str = "sparse_int8"
    delta_threshold: float = 0.0
    delta_topk_ratio: float = 0.0
    delta_max_density: float = 0.25
    delta_full_sync_interval: int = 20
    delta_verify_interval: int = 10
    delta_max_drift_tol: float = 1e-3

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


_DELTA_FIELD_TYPES: dict[str, type] = {
    "delta_sync": bool,
    "delta_mode": str,
    "delta_threshold": float,
    "delta_topk_ratio": float,
    "delta_max_density": float,
    "delta_full_sync_interval": int,
    "delta_verify_interval": int,
    "delta_max_drift_tol": float,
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


def encode_tensor_delta(
    current: torch.Tensor,
    shadow: torch.Tensor,
    options: DeltaSyncOptions,
    *,
    inplace_shadow: bool = False,
) -> tuple[dict[str, Any], torch.Tensor, int, int]:
    """Encode ``current - shadow`` into a wire entry and return ``(entry, new_shadow, wire_bytes, sent_elements)``."""
    cur_cpu = current.detach().cpu().contiguous()
    dtype = cur_cpu.dtype
    shape = tuple(cur_cpu.shape)
    numel = cur_cpu.numel()
    raw_bytes = numel * cur_cpu.element_size()

    # Small tensors or non-floating tensors: send full directly.
    if numel <= _SMALL_TENSOR_NUMEL or not cur_cpu.is_floating_point() or cur_cpu.shape != shadow.shape:
        wire = _tensor_to_wire_numpy(cur_cpu)
        entry = {"encoding": "full", "shape": shape, "dtype": dtype, "values": wire}
        return entry, cur_cpu.clone(), int(wire.nbytes), numel

    # Fast path for exact sparse diff (threshold=0, topk=0): compare in native dtype (int16 view for bf16)
    # without allocating a full-size float32 tensor, then only cast changed elements to float32.
    if options.delta_mode != "int8" and options.delta_threshold == 0.0 and options.delta_topk_ratio == 0.0:
        if cur_cpu.dtype == torch.bfloat16 and shadow.dtype == torch.bfloat16:
            changed = cur_cpu.view(torch.int16).reshape(-1) != shadow.view(torch.int16).reshape(-1)
        else:
            changed = cur_cpu.reshape(-1) != shadow.reshape(-1)
        indices = torch.nonzero(changed, as_tuple=False).reshape(-1)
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
            flat_cur = cur_cpu.reshape(-1)
            flat_sh = shadow.reshape(-1)
            flat_delta_f32 = flat_cur[idx_u32].float() - flat_sh[idx_u32].float()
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
            new_shadow = shadow if inplace_shadow else shadow.clone()
            flat_new = new_shadow.reshape(-1)
            flat_new[idx_u32] = (flat_new[idx_u32].float() + deq_vals.float()).to(dtype)
            return entry, new_shadow, wire_bytes, nnz

    delta_f32 = cur_cpu.float() - shadow.float()
    abs_delta = delta_f32.abs()

    if options.delta_mode == "int8":
        if float(abs_delta.max().item()) == 0.0:
            return {"encoding": "zero", "shape": shape, "dtype": dtype}, shadow, 0, 0
        q_arr, scale = _quantize_int8(delta_f32)
        if q_arr.nbytes >= raw_bytes:
            wire = _tensor_to_wire_numpy(cur_cpu)
            return {"encoding": "full", "shape": shape, "dtype": dtype, "values": wire}, cur_cpu.clone(), int(wire.nbytes), numel
        deq = (torch.from_numpy(q_arr).float() * scale).to(dtype)
        new_shadow = (shadow.float() + deq.float()).to(dtype)
        entry = {"encoding": "int8", "shape": shape, "dtype": dtype, "values": q_arr, "scale": scale}
        return entry, new_shadow, int(q_arr.nbytes) + 4, numel

    # Sparse modes: sparse_bf16 / sparse_int8.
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
    # uint32 flat index (4 bytes) + value (1 byte for int8, element_size for bf16/fp32).
    # uint32 holds up to 2^32 - 1 elements (~4.29B per tensor); fall back to dense if larger.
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

        new_shadow = shadow.clone()
        flat_shadow = new_shadow.reshape(-1)
        flat_shadow[idx_u32] = (flat_shadow[idx_u32].float() + deq_vals.float()).to(dtype)
        return entry, new_shadow, wire_bytes, nnz

    # Sparse exceeded density budget: fall back to dense int8 (for sparse_int8) or full (for sparse_bf16).
    if use_int8 and numel < raw_bytes:
        q_arr, scale = _quantize_int8(delta_f32)
        deq = (torch.from_numpy(q_arr).float() * scale).to(dtype)
        new_shadow = (shadow.float() + deq.float()).to(dtype)
        entry = {"encoding": "int8", "shape": shape, "dtype": dtype, "values": q_arr, "scale": scale}
        return entry, new_shadow, int(q_arr.nbytes) + 4, numel

    wire = _tensor_to_wire_numpy(cur_cpu)
    return {"encoding": "full", "shape": shape, "dtype": dtype, "values": wire}, cur_cpu.clone(), int(wire.nbytes), numel


def decode_delta_entry(entry: Mapping[str, Any]) -> tuple[torch.Tensor | None, bool]:
    """Decode one delta wire entry into ``(tensor, is_full)``.

    Returns ``(None, False)`` for ``encoding == "zero"`` (unchanged parameter).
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
    """Stateful trainer-side encoder maintaining shadow weights, error feedback, and full-resync cadence."""

    def __init__(self, options: DeltaSyncOptions) -> None:
        self.options = options
        self._shadow: dict[str, torch.Tensor] = {}
        self._last_step: int | None = None
        self._steps_since_full: int = 0
        self._force_full_next: bool = False

    def request_full_resync(self) -> None:
        """Force the next ``encode`` call to emit a full weight snapshot."""
        self._force_full_next = True

    def should_full_sync(self, clean_keys: set[str], step_key: int, force_full: bool = False) -> bool:
        if force_full or self._force_full_next or self._last_step is None or not self._shadow:
            return True
        if clean_keys != set(self._shadow):
            return True
        interval = self.options.delta_full_sync_interval
        if interval > 0 and self._steps_since_full >= interval:
            return True
        return False

    def _should_attach_norms(self, step_key: int) -> bool:
        interval = self.options.delta_verify_interval
        if interval <= 0:
            return False
        return (step_key % interval) == 0

    def encode(
        self,
        named_weights: Iterable[tuple[str, torch.Tensor]],
        step_key: int,
        *,
        clean_name_fn: Any,
        pack_full_fn: Any,
        force_full: bool = False,
    ) -> tuple[dict[str, Any], dict[str, float]]:
        """Encode ``named_weights`` as either a full grouped payload or a compressed delta payload."""
        materialized: list[tuple[str, str, torch.Tensor]] = []
        raw_bytes = 0
        total_elements = 0
        for raw_key, tensor in named_weights:
            cpu_t = tensor.detach().cpu().contiguous()
            del tensor
            clean_k = clean_name_fn(raw_key)
            materialized.append((raw_key, clean_k, cpu_t))
            raw_bytes += cpu_t.numel() * cpu_t.element_size()
            total_elements += cpu_t.numel()

        clean_keys = {clean_k for _, clean_k, _ in materialized}
        do_full = self.should_full_sync(clean_keys, step_key, force_full=force_full)

        if do_full:
            self._shadow = {clean_k: cpu_t.clone() for _, clean_k, cpu_t in materialized}
            self._last_step = step_key
            self._steps_since_full = 1
            self._force_full_next = False
            payload = pack_full_fn((raw_k, cpu_t) for raw_k, _, cpu_t in materialized)
            expected_norms = (
                {clean_k: compute_tensor_l2_norm(t) for clean_k, t in self._shadow.items()}
                if self._should_attach_norms(step_key)
                else {}
            )
            payload[DELTA_META_KEY] = {
                "kind": "full",
                "step": step_key,
                "raw_bytes": raw_bytes,
                "wire_bytes": raw_bytes,
                "expected_norms": expected_norms,
            }
            metrics = {
                "delta_sync/raw_bytes": float(raw_bytes),
                "delta_sync/wire_bytes": float(raw_bytes),
                "delta_sync/compression_ratio": 1.0,
                "delta_sync/sparsity": 0.0,
                "delta_sync/is_full_sync": 1.0,
            }
            return payload, metrics

        base_step = self._last_step
        deltas: dict[str, dict[str, Any]] = {}
        wire_bytes = 0
        sent_elements = 0
        for _, clean_k, cpu_t in materialized:
            entry, new_shadow, nbytes, nnz = encode_tensor_delta(
                cpu_t, self._shadow[clean_k], self.options, inplace_shadow=True
            )
            deltas[clean_k] = entry
            self._shadow[clean_k] = new_shadow
            wire_bytes += nbytes
            sent_elements += nnz

        self._last_step = step_key
        self._steps_since_full += 1
        compression_ratio = raw_bytes / max(wire_bytes, 1)
        sparsity = 1.0 - (sent_elements / max(total_elements, 1))
        expected_norms = (
            {clean_k: compute_tensor_l2_norm(t) for clean_k, t in self._shadow.items()}
            if self._should_attach_norms(step_key)
            else {}
        )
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
                "expected_norms": expected_norms,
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
