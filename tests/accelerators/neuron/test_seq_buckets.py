# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""The sequence-width ladder: an empty ladder is a no-op, and every rung respects the grid."""

import pytest

from verl_hardware_plugin.accelerators.neuron.engines.config import NeuronTorchtitanEngineConfig
from verl_hardware_plugin.accelerators.neuron.engines.seq_buckets import (
    resolve_seq_ladder,
    seq_grid,
    seq_width_for,
)

BASE = dict(strategy="torchtitan", dtype="bfloat16", tensor_parallel_size=4)


def config(**overrides):
    return NeuronTorchtitanEngineConfig(**{**BASE, **overrides})


def test_empty_ladder_is_a_strict_no_op():
    assert resolve_seq_ladder(config(max_seq_len=8192, seq_buckets="")) == (8192,)
    # Off by default, and an unusable frame is not validated when bucketing is off.
    assert resolve_seq_ladder(config(max_seq_len=8192)) == (8192,)


def test_grid_is_the_lcm_of_the_applicable_constraints():
    # The flash tile subsumes 2 x tp and the sequence-parallel slice at every practical tp.
    assert seq_grid(config(max_seq_len=8192)) == 512
    assert seq_grid(config(max_seq_len=8192, tensor_parallel_size=8, enable_sequence_parallel=True)) == 512
    # A tp whose shard width does not divide the tile widens the grid.
    assert seq_grid(config(max_seq_len=8192, tensor_parallel_size=3)) == 1536
    # The chunked log-prob head walks the sequence with a ragged tail, so it does not constrain widths.
    assert seq_grid(config(max_seq_len=8192, log_prob_chunk_size=1000)) == 512


def test_cp_bucket_splits_evenly_across_context_and_sequence_parallel_ranks():
    assert seq_grid(config(max_seq_len=6144, context_parallel_size=3)) == 1536
    with pytest.raises(ValueError, match="multiple of the grid"):
        resolve_seq_ladder(config(max_seq_len=6144, context_parallel_size=3, seq_buckets="512,3072"))


def test_auto_derives_powers_of_two_up_to_the_frame():
    # The 8192-frame recipe's shape.
    assert resolve_seq_ladder(config(max_seq_len=8192, seq_buckets="auto")) == (4096, 8192)
    # A frame at or below the floor collapses to one rung.
    assert resolve_seq_ladder(config(max_seq_len=2560, seq_buckets="auto")) == (2560,)
    assert resolve_seq_ladder(config(max_seq_len=4096, seq_buckets="auto")) == (4096,)
    # Off the powers of two, the frame is still the top rung.
    assert resolve_seq_ladder(config(max_seq_len=10240, seq_buckets="auto")) == (4096, 8192, 10240)


def test_explicit_ladder_is_parsed_sealed_and_checked():
    resolved = resolve_seq_ladder(config(max_seq_len=8192, seq_buckets="2048, 4096"))
    assert resolved == (2048, 4096, 8192), "max_seq_len is always the top rung"
    assert resolve_seq_ladder(config(max_seq_len=2560, seq_buckets="[1536,2048]")) == (1536, 2048, 2560)
    for bad in ("1000", "9216", "0", "-512"):
        with pytest.raises(ValueError):
            resolve_seq_ladder(config(max_seq_len=8192, seq_buckets=bad))


def test_a_frame_off_the_grid_is_rejected_only_when_bucketing_is_on():
    off_grid = dict(max_seq_len=1024, tensor_parallel_size=3)
    assert resolve_seq_ladder(config(**off_grid)) == (1024,)
    with pytest.raises(ValueError, match="multiple of the sequence-width grid"):
        resolve_seq_ladder(config(**off_grid, seq_buckets="auto"))


def test_width_is_the_narrowest_rung_that_holds_the_longest_row():
    ladder = (1024, 2048, 4096, 8192)
    assert seq_width_for(ladder, 1) == 1024
    assert seq_width_for(ladder, 1024) == 1024
    assert seq_width_for(ladder, 1025) == 2048
    assert seq_width_for(ladder, 8192) == 8192
    with pytest.raises(ValueError, match="widest frame"):
        seq_width_for(ladder, 8193)
