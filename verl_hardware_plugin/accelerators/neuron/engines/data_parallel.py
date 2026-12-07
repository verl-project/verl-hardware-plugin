# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Host collectives for verl batch metadata on context-parallel actor meshes."""

import torch
import torch.distributed as dist


class BatchProcessGroup(dist.ProcessGroup):
    """Route verl's scalar reductions through Gloo on sparse DP groups.

    On Trainium2 the DP group can skip whole chips when both CP and TP are
    enabled. Native collectives cannot form a ring on those ranks. Only verl
    batch counts, scheduling constraints and metrics use this group.
    """

    def __init__(self, store, rank, size, timeout):
        super().__init__(rank, size)
        gloo = dist.ProcessGroupGloo(store, rank, size, timeout)
        self._register_backend(torch.device("cpu"), dist.ProcessGroup.BackendType.GLOO, gloo)

    def allreduce(self, tensors, opts):
        host = [tensor.to("cpu") for tensor in tensors]
        average = opts.reduceOp == dist.ReduceOp.AVG
        options = dist.AllreduceOptions()
        options.reduceOp = dist.ReduceOp.SUM if average else opts.reduceOp
        work = super().allreduce(host, options)
        work.wait()
        for source, target in zip(host, tensors, strict=True):
            if average:
                source.div_(self.size())
            target.copy_(source)
        return work


def batch_backend():
    name = "neuron_batch_gloo"
    if name not in dist.Backend.backend_list:
        dist.Backend.register_backend(name, BatchProcessGroup, devices=["cpu"])
    return name
