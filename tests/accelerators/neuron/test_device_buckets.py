# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Shard ownership for gathers that sum one owner's values with zeros from every other rank."""

import pytest

from verl_hardware_plugin.accelerators.neuron.weight_sync.device_buckets import Shard, owned_shards


def test_one_owner_per_replicated_box():
    replicated = Shard((10,), (0,), (10,))
    metadata = [{"norm": replicated}, {"norm": replicated}]
    assert owned_shards(metadata, 0) == {"norm": replicated}
    assert owned_shards(metadata, 1) == {}


@pytest.mark.parametrize("end", [4, 6])
def test_incomplete_or_overlapping_actor_coverage(end):
    shards = [Shard((10,), (0,), (end,)), Shard((10,), (5,), (5,))]
    with pytest.raises(ValueError, match="actor shards"):
        owned_shards([{"norm": s} for s in shards], 0)
