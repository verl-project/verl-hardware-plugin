# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Elected owners of live TorchTitan shards, and tiled sums over the training mesh."""

from dataclasses import dataclass
from math import prod

import torch.distributed as dist
from torch.distributed.tensor import DTensor

# The pinned Trainium2 runtime rejects large all-reduces on multi-device groups
# (40 MiB channel limit). Tile the collective independently of the NIXL slot.
ALL_REDUCE_TILE_BYTES = 32 * 1024 * 1024


def mesh_axis_groups(parallel_dims):
    """Groups of the training mesh axes; summing along each in turn reduces over the whole actor pool.

    A full actor pool can span a set of cores for which Neuron has no single collective.
    """
    axes = (parallel_dims.get_optional_mesh(axis) for axis in ("tp", "fsdp", "dp_replicate"))
    return [mesh.get_group() for mesh in axes if mesh is not None and mesh.size() > 1]


def sum_int32(words, groups):
    """All-reduce INT32 words along each group in tiles that start at storage offset zero."""
    for tile in words.split(ALL_REDUCE_TILE_BYTES // 4):
        source = tile.clone() if tile.storage_offset() else tile
        for group in groups:
            dist.all_reduce(source, group=group)
        if source is not tile:
            tile.copy_(source)


@dataclass(frozen=True)
class Shard:
    shape: tuple
    offsets: tuple
    sizes: tuple


def describe(parameter):
    shape = tuple(parameter.shape)
    if isinstance(parameter, DTensor):
        # DCP accounts for uneven chunks and FSDP's strided placement over TP.
        (chunk,) = parameter.__create_chunk_list__()
        return Shard(shape, tuple(chunk.offsets), tuple(chunk.sizes))
    return Shard(shape, (0,) * len(shape), shape)


def owned_shards(metadata, rank):
    """Elect one contributor for each box, including replicas on distinct submeshes."""
    result = {}
    if any(item.keys() != metadata[0].keys() for item in metadata):
        raise ValueError("Actor ranks disagree on live parameter names")
    for name, local in metadata[rank].items():
        owners = {}
        for peer, descriptions in enumerate(metadata):
            shard = descriptions[name]
            if shard.shape != local.shape or any(
                start < 0 or size < 0 or start + size > extent
                for start, size, extent in zip(shard.offsets, shard.sizes, shard.shape, strict=True)
            ):
                raise ValueError(f"Invalid actor shard for {name}")
            if prod(shard.sizes):
                owners.setdefault(shard, peer)
        boxes = []
        for shard in owners:
            box = tuple((start, start + size) for start, size in zip(shard.offsets, shard.sizes, strict=True))
            if any(
                all(lo < end and start < hi for (lo, hi), (start, end) in zip(box, other, strict=True))
                for other in boxes
            ):
                raise ValueError(f"Overlapping actor shards for {name}")
            boxes.append(box)
        if sum(prod(shard.sizes) for shard in owners) != prod(local.shape):
            raise ValueError(f"Incomplete actor shards for {name}")
        if owners.get(local) == rank:
            result[name] = local
    return result
