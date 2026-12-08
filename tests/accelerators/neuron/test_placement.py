# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Sender assignment for NIXL receivers on one or several Trainium hosts."""

from collections import Counter

import pytest

from verl_hardware_plugin.accelerators.neuron.weight_sync.placement import assign_receivers


def balanced(owners, ranks):
    loads = Counter(owners)
    return max(loads[rank] for rank in range(ranks)) - min(loads[rank] for rank in range(ranks)) <= 1


@pytest.mark.parametrize("ranks,receivers", [(32, 32), (2, 2), (3, 8), (8, 2), (64, 64), (2, 64)])
def test_single_host_keeps_round_robin(ranks, receivers):
    assert assign_receivers(["host"] * ranks, ["host"] * receivers) == [index % ranks for index in range(receivers)]


@pytest.mark.parametrize("ranks,receivers", [(2, 2), (64, 64), (4, 16), (16, 4), (3, 8)])
def test_rollout_host_apart_from_trainer_is_covered_evenly(ranks, receivers):
    owners = assign_receivers(["trainer"] * ranks, ["rollout"] * receivers)
    assert len(owners) == receivers and set(owners) <= set(range(ranks))
    assert balanced(owners, ranks)


def test_cross_host_receivers_are_spread_over_trainer_hosts():
    actors = ["trainer-a"] * 4 + ["trainer-b"] * 4
    owners = assign_receivers(actors, ["rollout"] * 6)
    assert Counter(actors[owner] for owner in owners) == {"trainer-a": 3, "trainer-b": 3}
    assert balanced(owners, len(actors))


def test_receivers_prefer_a_sender_on_their_own_host():
    actors = ["a"] * 4 + ["b"] * 4
    receivers = ["b"] * 4 + ["a"] * 4
    owners = assign_receivers(actors, receivers)
    assert [actors[owner] for owner in owners] == receivers
    assert sorted(owners) == list(range(8))


def test_local_receivers_beyond_local_capacity_go_to_another_host():
    actors = ["a", "a", "b", "b"]
    receivers = ["a"] * 6 + ["b"] * 2
    owners = assign_receivers(actors, receivers)
    assert balanced(owners, len(actors))
    assert sum(actors[owner] == node for owner, node in zip(owners, receivers, strict=True)) == 6


@pytest.mark.parametrize("actors,receivers", [([], ["a"]), (["a"], [])])
def test_empty_pools_are_rejected(actors, receivers):
    with pytest.raises(ValueError, match="at least one"):
        assign_receivers(actors, receivers)
