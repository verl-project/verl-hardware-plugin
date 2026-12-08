# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Apply LoRA adapters by merging them into the resident native vLLM weights in place.

The pinned vLLM-Neuron has no LoRA path for Qwen3, so the trainer sends only the
adapters and each TP worker rebuilds its own shard of ``W0 + B @ A`` on the host.
The resident tensors keep their storage, so the compiled graphs are unchanged.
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


class AdapterMerge:
    """Host copies of the frozen base and this TP rank's merge plan for each adapted weight."""

    def __init__(self, bases, tensors, inventory, tp_rank, tp_size):
        self.tensors = tensors
        self.pieces = {}
        for name, shape in bases.items():
            numel = prod(shape)
            bucket = Bucket(numel, (BucketEntry(name, shape, numel, 0, 0),))
            plan = plan_box(bucket, bases, inventory, tp_rank, tp_size)
            if plan.skipped or not plan.pieces:
                raise ValueError(f"Rollout has no resident weight for the LoRA base {name}")
            for piece in plan.pieces:
                self.pieces.setdefault(piece.name, []).append((name[: -len(".weight")], piece))
        # Taken before the first update, so these hold the checkpoint the rollout loaded.
        self.base = {name: tensors[name].detach().to("cpu", copy=True) for name in sorted(self.pieces)}

    def apply(self, adapters):
        """Write W0 + B @ A into every adapted resident tensor; returns the merged piece count."""
        applied = 0
        with torch.no_grad():
            for target, pieces in self.pieces.items():
                base = self.base[target]
                staged = base.clone()
                for prefix, piece in pieces:
                    (row_start, row_end), (column_start, column_end) = piece.src_box
                    lora_a = adapters[prefix + ".lora_A.weight"][:, column_start:column_end].float()
                    lora_b = adapters[prefix + ".lora_B.weight"][row_start:row_end].float()
                    delta = lora_b @ lora_a
                    if piece.transposed:
                        delta = delta.T
                    region = _slices(piece.dst_box)
                    staged[region] = base[region].float() + delta
                    applied += 1
                self.tensors[target].copy_(staged)
        return applied
