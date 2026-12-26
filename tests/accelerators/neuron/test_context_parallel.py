# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Check the production RL token-statistics/loss path with contiguous Gloo shards."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch.distributed.device_mesh import DeviceMesh

pytest.importorskip("torchtitan.components.lr_scheduler")

from verl.utils import tensordict_utils as tu
from verl_hardware_plugin.accelerators.neuron.engines.data_parallel import batch_backend
from verl_hardware_plugin.accelerators.neuron.engines.torchtitan_neuron import TorchTitanNeuronEngineWithLMHead


def _compare_cp(rank, peers, store):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=peers)
    try:
        mesh = DeviceMesh("cpu", list(range(peers)), mesh_dim_names=("cp",))
        input_ids = torch.nested.nested_tensor(
            [torch.tensor([2, 3, 4, 5, 6, 2, 1]), torch.tensor([4, 1, 5])], layout=torch.jagged
        )
        batch = TensorDict({"input_ids": input_ids, "temperature": torch.ones(2)}, batch_size=[2])
        tu.assign_non_tensor(batch, calculate_entropy=True)
        torch.manual_seed(71)
        weights = torch.randn(9, 7, requires_grad=True)

        def run(cp_mesh):
            def model(*, inputs, extra_inputs, extra_kwargs):
                positions = extra_inputs["positions"]
                start = rank * 4 if cp_mesh is not None else 0
                assert positions[0].tolist() == list(range(start, start + positions.size(1)))
                return weights[inputs] + positions.unsqueeze(-1) * weights[8]

            def loss_fn(model_output, **kwargs):
                # Position 3 predicts next token 6, on the far side of the CP boundary.
                log_probs, entropy = (model_output[key].values() for key in ("log_probs", "entropy"))
                return (-log_probs[[0, 3, 4, 7]] + 0.1 * entropy[[0, 3, 4, 7]]).mean(), {}

            engine = SimpleNamespace(
                seq_ladder=(8,),
                trainer=SimpleNamespace(device=torch.device("cpu")),
                parallel_dims=SimpleNamespace(get_optional_mesh=lambda name: cp_mesh),
                engine_config=SimpleNamespace(log_prob_chunk_size=0),
                model_forward_step=model,
                get_data_parallel_group=lambda: None,
            )
            with patch.object(torch, "autocast", lambda **kwargs: nullcontext()):
                loss, output = TorchTitanNeuronEngineWithLMHead.forward_step(engine, batch, loss_fn, False)
            (grad,) = torch.autograd.grad(loss, weights)
            return output["model_output"], grad

        full, expected = run(None)
        sharded, actual = run(mesh)
        for name in full:
            torch.testing.assert_close(sharded[name].values(), full[name].values())
        # TorchTitan FSDP sums the gradient contributions of all CP shards.
        dist.all_reduce(actual)
        torch.testing.assert_close(actual, expected)
    finally:
        dist.destroy_process_group()


def test_cp_stats_and_parameter_gradients_match_full_sequence(tmp_path):
    torch.multiprocessing.start_processes(_compare_cp, (2, f"file://{tmp_path}/store"), nprocs=2, start_method="fork")


def _check_batch_collectives(rank, store):
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=4)
    try:
        for first in (0, 1):
            ranks = [first, first + 2]
            group = dist.new_group(ranks, backend=batch_backend())
            if rank not in ranks:
                continue
            for op, expected in (
                (dist.ReduceOp.SUM, sum(ranks)),
                (dist.ReduceOp.AVG, sum(ranks) / 2),
                (dist.ReduceOp.MAX, max(ranks)),
                (dist.ReduceOp.MIN, min(ranks)),
            ):
                metric = torch.tensor(float(rank))
                dist.all_reduce(metric, op, group)
                assert metric.item() == expected
            gathered = [None, None]
            dist.all_gather_object(gathered, {"worker": rank}, group)
            assert gathered == [{"worker": peer} for peer in ranks]
    finally:
        dist.destroy_process_group()


def test_sparse_batch_metadata_collectives(tmp_path):
    torch.multiprocessing.start_processes(
        _check_batch_collectives, (f"file://{tmp_path}/store",), nprocs=4, start_method="fork"
    )
