# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Assign NIXL rollout receivers to trainer senders across Trainium hosts."""

from collections import Counter


def assign_receivers(actor_nodes, receiver_nodes):
    """Return the sending actor rank for each receiver.

    Every rank sends to floor or ceil(receivers / ranks) receivers. Receivers are first paired with
    senders on their own host; the rest go to the sender host with the fewest cross-host receivers so
    far. On a single host this reduces to receiver i -> rank i % ranks.
    """
    if not actor_nodes or not receiver_nodes:
        raise ValueError("NIXL placement needs at least one trainer rank and one rollout receiver")
    quota, extra = divmod(len(receiver_nodes), len(actor_nodes))
    loads = [0] * len(actor_nodes)
    remote = Counter()
    owners = [None] * len(receiver_nodes)

    def eligible(rank):
        # `extra` ranks may take one receiver more than `quota`; capacity always covers the receivers left.
        return loads[rank] < quota or (loads[rank] == quota and sum(load > quota for load in loads) < extra)

    def take(index, ranks):
        rank = min(ranks, key=lambda rank: (loads[rank], rank))
        loads[rank] += 1
        owners[index] = rank
        return rank

    for index, node in enumerate(receiver_nodes):
        local = [rank for rank, actor_node in enumerate(actor_nodes) if actor_node == node and eligible(rank)]
        if local:
            take(index, local)
    for index, node in enumerate(receiver_nodes):
        if owners[index] is not None:
            continue
        ranks = [rank for rank in range(len(actor_nodes)) if eligible(rank)]
        fewest = min(remote[actor_nodes[rank]] for rank in ranks)
        rank = take(index, [rank for rank in ranks if remote[actor_nodes[rank]] == fewest])
        remote[actor_nodes[rank]] += 1
    return owners
