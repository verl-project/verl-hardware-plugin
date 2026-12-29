# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Apply LoRA adapters by merging them into the resident native vLLM weights in place.

The pinned vLLM-Neuron has no LoRA path for Qwen3, so the trainer sends only the
adapters and each TP worker rebuilds its own shard of ``W0 + B @ A`` on its device,
from a device copy of the loaded checkpoint. The resident tensors keep their storage,
so the compiled vLLM graphs are unchanged.
"""

import re
from math import prod

import torch

from ..weight_sync.weight_layout import Bucket, BucketEntry, plan_box

_ADAPTER = re.compile(r"(.+)\.lora_([AB])\.weight")


def adapter_bases(schedule):
    """Map each LoRA base weight to its HF shape, or return None for a full-weight schedule."""
    matches = [(_ADAPTER.fullmatch(name), tuple(shape)) for name, shape, dtype in schedule]
    if not any(match for match, shape in matches):
        return None
    if not all(match for match, shape in matches):
        raise ValueError("A weight schedule cannot mix LoRA adapters and full weights")
    pairs = {}
    for match, shape in matches:
        if len(shape) != 2:
            raise ValueError(f"LoRA adapter {match[0]} must be a matrix")
        pairs.setdefault(match[1], {})[match[2]] = shape
    bases, ranks = {}, set()
    for prefix, factors in pairs.items():
        if factors.keys() != {"A", "B"}:
            raise ValueError(f"LoRA adapter {prefix} needs both lora_A and lora_B")
        (rank, columns), (rows, rank_b) = factors["A"], factors["B"]
        if rank != rank_b:
            raise ValueError(f"LoRA adapter {prefix} has mismatched ranks")
        ranks.add(rank)
        bases[prefix + ".weight"] = (rows, columns)
    if len(ranks) != 1:
        raise ValueError("All LoRA adapters must share one rank")
    return bases


def _slices(box):
    return tuple(slice(start, end) for start, end in box)


def _merge_function(geometry):
    """W0 + B @ A for each piece of one resident tensor; the factors arrive packed in one flat tensor.

    ``geometry`` holds, per piece, the destination box, whether the resident tensor is transposed,
    and the A and B shapes. One flat input keeps each update to one host-to-device copy per tensor.
    """

    def merged(base, factors):
        result = base.float()
        offset = 0
        for box, transposed, a_shape, b_shape in geometry:
            lora_a = factors.narrow(0, offset, prod(a_shape)).view(a_shape).float()
            offset += prod(a_shape)
            lora_b = factors.narrow(0, offset, prod(b_shape)).view(b_shape).float()
            offset += prod(b_shape)
            delta = lora_b @ lora_a
            region = _slices(box)
            result[region] = result[region] + (delta.T if transposed else delta)
        return result.to(base.dtype)

    return merged


class AdapterMerge:
    """A device copy of the frozen base and this TP rank's merge plan for each adapted weight."""

    def __init__(self, bases, tensors, inventory, tp_rank, tp_size):
        self.tensors = tensors
        pieces = {}
        for name, shape in bases.items():
            numel = prod(shape)
            bucket = Bucket(numel, (BucketEntry(name, shape, numel, 0, 0),))
            plan = plan_box(bucket, bases, inventory, tp_rank, tp_size)
            if plan.skipped or not plan.pieces:
                raise ValueError(f"Rollout has no resident weight for the LoRA base {name}")
            for piece in plan.pieces:
                pieces.setdefault(piece.name, []).append((name[: -len(".weight")], piece))
        self.pieces = {name: pieces[name] for name in sorted(pieces)}
        # Taken before the first update, so these hold the checkpoint the rollout loaded. The copy
        # goes through the host so that the device copy is a fresh tensor at storage offset 0.
        self.base = {name: tensors[name].detach().to("cpu", copy=True).to(tensors[name].device) for name in self.pieces}
        self.kernels = {}

    def _factors(self, adapters, target):
        """This rank's A and B slices for every piece of ``target``: one flat BF16 tensor and its geometry."""
        parts, geometry = [], []
        for prefix, piece in self.pieces[target]:
            (row_start, row_end), (column_start, column_end) = piece.src_box
            lora_a = adapters[prefix + ".lora_A.weight"][:, column_start:column_end]
            lora_b = adapters[prefix + ".lora_B.weight"][row_start:row_end]
            parts += [lora_a.reshape(-1), lora_b.reshape(-1)]
            geometry.append((piece.dst_box, piece.transposed, tuple(lora_a.shape), tuple(lora_b.shape)))
        return torch.cat(parts).to(torch.bfloat16), tuple(geometry)

    def _kernel(self, base, factors, geometry):
        if base.device.type != "neuron":
            return _merge_function(geometry)
        key = (tuple(base.shape), base.dtype, geometry)
        if key not in self.kernels:
            # Compiled once per resident shape and piece layout (layers share them); the vLLM
            # model graphs are separate and their inputs keep their storage.
            from libtorch_neuronx_lite.compile.native_backend import register

            merge = torch.compile(_merge_function(geometry), backend=register(), fullgraph=True, dynamic=False)
            self.kernels[key] = merge.aot_compile(((base, factors), {}))
        return self.kernels[key]

    def apply(self, adapters):
        """Write W0 + B @ A into every adapted resident tensor; returns the merged piece count."""
        applied = 0
        with torch.no_grad():
            for target, pieces in self.pieces.items():
                base = self.base[target]
                factors, geometry = self._factors(adapters, target)
                factors = factors.to(base.device)
                self.tensors[target].copy_(self._kernel(base, factors, geometry)(base, factors))
                applied += len(pieces)
        return applied
