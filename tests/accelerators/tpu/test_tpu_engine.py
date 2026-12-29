# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Unit tests for the TPU TorchTitan engine utilities on CPU."""

import ast
import dataclasses
import functools
import importlib
import json
import os
import sys
import types
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any, Optional
from unittest import mock

import pytest
import torch
import torch._dynamo
from safetensors.torch import load_file as load_safetensors_file
from tensordict import TensorDict

from verl.trainer.config import CheckpointConfig
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config import TorchtitanEngineConfig
from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import TorchTitanTPUEngine, write_hf_safetensors
from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import (
    TPUVarlenAttention,
    bucket_length,
    compute_global_batch_num_tokens,
    configure_torch_compile_for_tpu,
    extend_torchtitan_engine_config,
    get_tpu_seq_bucket_size,
    get_tpu_simple_fsdp_parallelize_fn,
    init_states_without_simple_fsdp_parametrization,
    install_tpu_attention,
    pad_packed_inputs_for_tpu,
    resolve_tpu_torchtitan_options,
    tpu_eager_mode_context,
    unwrap_metadata,
)
from verl_hardware_plugin.accelerators.tpu.options import TPUEngineOptions, get_tpu_engine_options
from verl_hardware_plugin.accelerators.tpu.platform_tpu import (
    PlatformTPU,
    configure_torchrun_tpu_env,
    gke_tpu_slice_topology,
    is_tpu_v7x,
    ray_tpu_accelerator_name,
    ray_tpu_pool_chip_topology,
    resolve_tpu_topology_bounds,
    resolve_tpu_v7x_topology,
    tpu_generation,
    tpu_mesh_env,
    tpu_pool_chip_topology,
    tpu_v7x_process_env,
)


def _fake_torchtitan_modules() -> dict[str, types.ModuleType]:
    """Stand-ins for the torchtitan modules these CPU tests touch, for ``mock.patch.dict(sys.modules, ...)``.

    The TPU engine imports google-pytorch/torchtitan lazily, and this repo's CPU test workflow does not install it.
    """
    attention = types.ModuleType("torchtitan.models.common.attention")
    attention.VarlenInnerAttention = type("VarlenInnerAttention", (torch.nn.Module,), {})  # type: ignore[attr-defined]
    # Same as torchtitan's: documents restart at position 0.
    attention.segment_ids_from_positions = lambda positions: (torch.cumsum((positions == 0).int(), dim=-1) - 1).int()  # type: ignore[attr-defined]

    simple_fsdp = types.ModuleType("torchtitan.experiments.graph_trainer.simple_fsdp")
    simple_fsdp._active_parametrization = True  # type: ignore[attr-defined]

    @contextmanager
    def disable_active_parametrization():
        # Like torchtitan's: not reentrant, it always re-enables the parametrization on exit.
        try:
            simple_fsdp._active_parametrization = False  # type: ignore[attr-defined]
            yield
        finally:
            simple_fsdp._active_parametrization = True  # type: ignore[attr-defined]

    simple_fsdp.disable_active_parametrization = disable_active_parametrization  # type: ignore[attr-defined]
    graph_trainer = types.ModuleType("torchtitan.experiments.graph_trainer")
    graph_trainer.simple_fsdp = simple_fsdp  # type: ignore[attr-defined]

    class SplashAttention(torch.nn.Module):
        """Stand-in for torchtitan's TPU SplashAttention: on CPU it always uses the fallback."""

        def __init__(self, is_causal=True, local_window_size=None, original_module=None, auto_block_size=False):
            super().__init__()
            self.is_causal = is_causal
            self.local_window_size = local_window_size
            self.original_module = original_module
            self.auto_block_size = auto_block_size

        def forward(self, q, k, v, **kwargs):
            return self.original_module(q, k, v, **kwargs)

    splash_attention = types.ModuleType("torchtitan.experiments.tpu.kernels.splash_attention")
    splash_attention.SplashAttention = SplashAttention  # type: ignore[attr-defined]

    class KVAllGatherCPInnerAttention(torch.nn.Module):
        def set_local_attention(self, fn):
            self._local_attn_override = fn

        def local_forward(self, q, k, v, **kwargs):
            return q

    cp_attention = types.ModuleType("torchtitan.experiments.tpu.cp_attention")
    cp_attention.KVAllGatherCPInnerAttention = KVAllGatherCPInnerAttention  # type: ignore[attr-defined]
    return {
        attention.__name__: attention,
        graph_trainer.__name__: graph_trainer,
        simple_fsdp.__name__: simple_fsdp,
        splash_attention.__name__: splash_attention,
        cp_attention.__name__: cp_attention,
    }


def test_bucket_length_and_env_override():
    assert get_tpu_seq_bucket_size() == 256
    assert bucket_length(1) == 256
    assert bucket_length(256) == 256
    assert bucket_length(257) == 512
    assert bucket_length(70, bucket_size=64) == 128

    with mock.patch.dict(os.environ, {"VERL_TPU_SEQ_BUCKET_SIZE": "64"}):
        assert get_tpu_seq_bucket_size() == 64
        assert bucket_length(65) == 128


def test_unwrap_metadata():
    assert unwrap_metadata([torch.tensor(3.5)]) == 3.5
    assert unwrap_metadata((True, False)) is True
    assert unwrap_metadata("flex") == "flex"


def test_pad_packed_inputs_for_tpu_pads_to_bucket_and_aligned_length():
    # Two packed documents of lengths 3 and 2 -> orig_seq_len = 5
    input_ids = torch.nested.nested_tensor([torch.tensor([10, 11, 12]), torch.tensor([20, 21])], layout=torch.jagged)
    position_ids = torch.nested.nested_tensor([torch.tensor([0, 1, 2]), torch.tensor([0, 1])], layout=torch.jagged)

    with mock.patch.dict(os.environ, {"VERL_TPU_SEQ_BUCKET_SIZE": "8"}):
        ids, pos, labels, orig_seq_len = pad_packed_inputs_for_tpu(
            input_ids=input_ids,
            position_ids=position_ids,
            micro_batch=TensorDict({}, batch_size=[]),
            device=torch.device("cpu"),
        )
    assert orig_seq_len == 5
    # Pad tokens cycle real input_ids so MoE routers spread pad traffic across experts.
    assert ids.tolist() == [10, 11, 12, 20, 21, 10, 11, 12]
    # Pad tokens get position 0: each one is its own document for the attention.
    assert pos.tolist() == [0, 1, 2, 0, 1, 0, 0, 0]
    assert labels.tolist() == [11, 12, 20, 21, 10, 0, 0, 0]

    # The common cross-rank length from align_micro_batch_shapes_across_ranks wins over the local bucket.
    micro_batch = TensorDict({}, batch_size=[])
    tu.assign_non_tensor_data(micro_batch, "tpu_padded_seq_len", 16)
    with mock.patch.dict(os.environ, {"VERL_TPU_SEQ_BUCKET_SIZE": "8"}):
        ids, pos, labels, _ = pad_packed_inputs_for_tpu(input_ids, position_ids, micro_batch, torch.device("cpu"))
    assert ids.shape == pos.shape == labels.shape == (16,)


def test_tpu_varlen_attention_masks_documents_and_padding():
    torch.manual_seed(0)
    q, k, v = torch.randn(3, 8, 4, 16).unbind(0)  # [T=8, H=4, D=16], packed docs of lengths 3 and 2 + 3 pads
    k, v = k[:, :2], v[:, :2]  # GQA: 2 kv heads
    positions = torch.tensor([0, 1, 2, 0, 1, 0, 0, 0])
    with mock.patch.dict(sys.modules, _fake_torchtitan_modules()):
        out = TPUVarlenAttention()(q, k, v, positions=positions)
    assert out.shape == (8, 4, 16)

    def reference(lo, hi):  # causal attention restricted to tokens [lo, hi)
        qd, kd, vd = (t[lo:hi].transpose(0, 1) for t in (q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1)))
        return torch.nn.functional.scaled_dot_product_attention(qd, kd, vd, is_causal=True).transpose(0, 1)

    for lo, hi in [(0, 3), (3, 5), (5, 6), (6, 7), (7, 8)]:
        torch.testing.assert_close(out[lo:hi], reference(lo, hi))
    with pytest.raises(NotImplementedError, match="out_transform"):
        TPUVarlenAttention()(q, k, v, positions=positions, out_transform=lambda o, lse: o)
    with pytest.raises(ValueError, match="local_forward"):  # Q shorter than K/V belongs to KV all-gather CP
        TPUVarlenAttention()(q[:4], k, v)


def test_install_tpu_attention_splash_with_dense_cpu_fallback():
    class _DummyInnerAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.window_size = (256, 0)

    class _DummyAttnBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner_attention = _DummyInnerAttn()

    model = torch.nn.Sequential(_DummyAttnBlock(), _DummyAttnBlock())
    fake_modules = _fake_torchtitan_modules()
    SplashAttention = fake_modules["torchtitan.experiments.tpu.kernels.splash_attention"].SplashAttention
    with mock.patch.dict(sys.modules, fake_modules):
        assert install_tpu_attention([model], use_splash=True) == 2
        # torchtitan's SplashAttention, with per-call block sizes for verl's bucketed lengths and the dense fallback.
        splash = model[0].inner_attention
        assert isinstance(splash, SplashAttention)
        assert splash.auto_block_size and splash.local_window_size == 256
        assert isinstance(splash.original_module, TPUVarlenAttention)
        assert splash.original_module.local_window_size == 256
        assert install_tpu_attention([model], use_splash=True) == 0  # already installed

        # On CPU the splash module runs its dense fallback.
        q = torch.randn(256, 2, 4)
        positions = torch.cat([torch.arange(100), torch.arange(156)])
        torch.testing.assert_close(
            splash(q, q, q, positions=positions), splash.original_module(q, q, q, positions=positions)
        )

        with pytest.raises(ValueError, match="inner_attention"):
            install_tpu_attention([torch.nn.Linear(2, 2)], use_splash=True)


def test_configure_torch_compile_for_tpu():
    configure_torch_compile_for_tpu(recompile_limit=64)
    assert torch._dynamo.config.automatic_dynamic_shapes is False
    assert torch._dynamo.config.assume_static_by_default is True
    assert torch._dynamo.config.capture_scalar_outputs is True
    assert torch._dynamo.config.recompile_limit >= 64


def test_tpu_eager_mode_context_uses_the_public_torch_tpu_api():
    """torch.tpu.set_eager_mode / torch.tpu.EagerMode (torch_tpu >= 0.2.0), not torch_tpu._internal."""
    entered = []

    @contextmanager
    def set_eager_mode(mode):
        entered.append(mode)
        yield

    tpu = SimpleNamespace(
        set_eager_mode=set_eager_mode, EagerMode=SimpleNamespace(DEFER_AND_FUSE="fuse", DEFER_NEVER="never")
    )
    with mock.patch.object(torch, "tpu", tpu, create=True):
        with tpu_eager_mode_context("DEFER_AND_FUSE"):
            assert entered == ["fuse"]
        assert isinstance(tpu_eager_mode_context(None), nullcontext)
    # Without torch_tpu (e.g. these CPU tests) the context does nothing.
    with mock.patch.object(torch, "tpu", SimpleNamespace(), create=True):
        assert isinstance(tpu_eager_mode_context("DEFER_AND_FUSE"), nullcontext)
    assert entered == ["fuse"]


def test_resolve_tpu_torchtitan_options_and_config_extension():
    extend_torchtitan_engine_config()
    cfg_compiled = TorchtitanEngineConfig(use_torch_compile=True, attn_type="varlen")
    assert resolve_tpu_torchtitan_options(cfg_compiled) == (True, True, "DEFER_AND_FUSE")

    cfg_eager = TorchtitanEngineConfig(use_torch_compile=False, attn_type="varlen")
    assert resolve_tpu_torchtitan_options(cfg_eager) == (False, False, None)

    cfg_invalid = SimpleNamespace(
        use_torch_compile=True,
        use_splash_attention=False,
        use_simple_fsdp=None,
        tpu_eager_mode=None,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        expert_parallel_size=1,
    )
    with pytest.raises(ValueError, match="use_splash_attention=True"):
        resolve_tpu_torchtitan_options(cfg_invalid)

    cfg_tp = SimpleNamespace(
        use_torch_compile=True,
        use_splash_attention=True,
        use_simple_fsdp=None,
        tpu_eager_mode="DEFER_AND_FUSE",
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        expert_parallel_size=1,
    )
    assert resolve_tpu_torchtitan_options(cfg_tp) == (True, True, "DEFER_AND_FUSE")

    cfg_pp = SimpleNamespace(
        use_torch_compile=True,
        use_splash_attention=True,
        use_simple_fsdp=True,
        tpu_eager_mode="DEFER_AND_FUSE",
        tensor_parallel_size=1,
        pipeline_parallel_size=2,
        context_parallel_size=1,
        expert_parallel_size=1,
    )
    with pytest.raises(ValueError, match="use_simple_fsdp supports FSDP/HSDP"):
        resolve_tpu_torchtitan_options(cfg_pp)

    # CP: splash defaults on (CP inner attentions run it as their local attention); SimpleFSDP shards over (dp, cp).
    cfg_cp = SimpleNamespace(
        use_torch_compile=False,
        use_splash_attention=None,
        use_simple_fsdp=True,
        tpu_eager_mode="DEFER_AND_FUSE",
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        context_parallel_size=2,
        expert_parallel_size=1,
    )
    assert resolve_tpu_torchtitan_options(cfg_cp) == (True, True, "DEFER_AND_FUSE")

    # EP: SimpleFSDP composes with expert_parallel_size > 1 when pipeline_parallel_size == 1.
    cfg_ep = SimpleNamespace(
        use_torch_compile=True,
        use_splash_attention=None,
        use_simple_fsdp=None,
        tpu_eager_mode=None,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        expert_parallel_size=8,
    )
    assert resolve_tpu_torchtitan_options(cfg_ep) == (True, True, "DEFER_AND_FUSE")


def test_install_tpu_attention_dense():
    class _DummyAttnBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner_attention = torch.nn.Identity()

    model = torch.nn.Sequential(_DummyAttnBlock(), _DummyAttnBlock())
    assert install_tpu_attention([model], use_splash=False) == 2
    assert all(isinstance(block.inner_attention, TPUVarlenAttention) for block in model)
    assert install_tpu_attention([model], use_splash=False) == 0


def test_resolve_tpu_topology_bounds_multi_host():
    # v6e-8 across two hosts: the mesh spans hosts, so the bounds are the host bounds.
    topology, host_bounds, chips_per_host_bounds, chips_per_host = resolve_tpu_topology_bounds(
        total_chips=8, num_nodes=2
    )
    assert (topology, host_bounds, chips_per_host_bounds, chips_per_host) == ("2,4,1", "2,4,1", "1,1,1", "4")

    # v6e-16 used to fall through to "1,1,1", which silently trains on one chip.
    assert resolve_tpu_topology_bounds(total_chips=16, num_nodes=4)[:2] == ("4,4,1", "4,4,1")


def test_single_host_tpu_topology_for_one_host_replicas():
    from verl_hardware_plugin.accelerators.tpu.platform_tpu import single_host_tpu_topology

    with mock.patch.dict(os.environ, {"TPU_ACCELERATOR_TYPE": "v5p", "TORCH_TPU_TOPOLOGY": "2,2,4"}):
        # The slice's TORCH_TPU_TOPOLOGY does not leak into a replica on one host.
        assert single_host_tpu_topology(4) == "2,2,1"
        assert single_host_tpu_topology(8) == "2,4,1"  # v6e-8 host
        assert single_host_tpu_topology(3) == ""  # unknown size: the caller keeps the inherited environment
    with mock.patch.dict(os.environ, {"TPU_ACCELERATOR_TYPE": "tpu7x"}):
        assert single_host_tpu_topology(8) == "2,2,1,2"  # 4 chips x 2 TensorCores
        # TP=2 / TP=4 replicas on part of a host: 1 chip x 2 TensorCores, 2 chips x 2 TensorCores.
        assert single_host_tpu_topology(2) == "1,1,1,2"
        assert single_host_tpu_topology(4) == "1,2,1,2"
        assert single_host_tpu_topology(1) == ""  # standalone sub-chip TP=1 is unsupported on TPU 7x
        assert single_host_tpu_topology(6) == ""  # unknown size: the caller keeps the inherited environment


def test_resolve_tpu_topology_bounds_single_host():
    # A 4-chip slice on one host is addressed inside the host, not across hosts.
    assert resolve_tpu_topology_bounds(total_chips=4, num_nodes=1) == ("2,2,1", "1,1,1", "2,2,1", "4")
    # Same chip count spread over two hosts cannot use in-host bounds.
    assert resolve_tpu_topology_bounds(total_chips=4, num_nodes=2) == ("2,2,1", "1,1,1", "1,1,1", "2")


def test_resolve_tpu_topology_bounds_pod_type_and_env_override():
    # Pod type wins over the chip count: this job holds 8 of a 16-chip slice.
    assert resolve_tpu_topology_bounds(total_chips=8, num_nodes=2, pod_type="v6e-16")[0] == "4,4,1"

    # The env var wins over everything, including an unknown chip count, when its chip count matches total_chips.
    with mock.patch.dict(os.environ, {"TORCH_TPU_TOPOLOGY": "2,3,1"}):
        assert resolve_tpu_topology_bounds(total_chips=6, num_nodes=2)[0] == "2,3,1"

    # When TaskRunner lands on a different TPU slice (e.g. a 4-chip v6e-4 pod with TORCH_TPU_TOPOLOGY=2,2,1),
    # that pod's webhook variable must not bleed into an 8-chip v6e-8 pool's topology.
    with mock.patch.dict(os.environ, {"TORCH_TPU_TOPOLOGY": "2,2,1"}):
        assert resolve_tpu_topology_bounds(total_chips=8, num_nodes=2, pod_type="v6e-8") == (
            "2,4,1",
            "2,4,1",
            "1,1,1",
            "4",
        )

    with mock.patch.dict(os.environ, {"VERL_TPU_CHIPS_PER_HOST": "2"}):
        assert resolve_tpu_topology_bounds(total_chips=8, num_nodes=2)[3] == "2"


_WEBHOOK_VARS = ("TORCH_TPU_TOPOLOGY", "TPU_ACCELERATOR_TYPE", "TPU_HOST_BOUNDS", "TPU_CHIPS_PER_HOST_BOUNDS")


def _env_without_webhook():
    return {k: v for k, v in os.environ.items() if k not in _WEBHOOK_VARS}


def test_tpu_generation_reads_every_spelling():
    # GKE's TPU_ACCELERATOR_TYPE, Ray's pod-type and accelerator-type labels, gcloud's pod type.
    assert tpu_generation("tpu7x") == tpu_generation("v7x-16") == tpu_generation("TPU-V7X") == "v7x"
    assert tpu_generation("tpu7x-16") == "v7x"
    assert tpu_generation("v6e-8") == tpu_generation("tpu-v6e-slice") == tpu_generation("TPU-V6E") == "v6e"
    assert tpu_generation("v5p-16") == "v5p"
    assert tpu_generation("") == ""
    with mock.patch.dict(os.environ, {**_env_without_webhook(), "TPU_ACCELERATOR_TYPE": "tpu7x"}, clear=True):
        assert is_tpu_v7x()  # the pod's own variable, as torchtitan's launcher tests it
        assert not is_tpu_v7x("v6e-8")  # the pool's pod type wins over the pod's variable
    with mock.patch.dict(os.environ, _env_without_webhook(), clear=True):
        assert not is_tpu_v7x()
        assert is_tpu_v7x("v7x-16") and is_tpu_v7x("tpu7x-8")


def test_resolve_tpu_topology_bounds_tpu7x_one_process_per_core():
    env = _env_without_webhook()
    with mock.patch.dict(os.environ, {**env, "TPU_ACCELERATOR_TYPE": "tpu7x"}, clear=True):
        # One host: 4 chips = 8 TensorCore devices, each its own process, so the mesh is laid out by process.
        assert resolve_tpu_topology_bounds(total_chips=8, num_nodes=1) == ("2,2,1,2", "2,2,1,2", "1,1,1,1", "8")
        # An 8-host 2x4x4 slice: 64 devices.
        assert resolve_tpu_topology_bounds(total_chips=64, num_nodes=8) == ("2,4,4,2", "2,4,4,2", "1,1,1,1", "8")
        with pytest.raises(ValueError, match="TPU 7x mesh"):
            resolve_tpu_topology_bounds(total_chips=24, num_nodes=3)
        with pytest.raises(ValueError, match="TPU 7x mesh"):  # standalone sub-chip 1,1,1,1 is unsupported on TPU 7x
            resolve_tpu_topology_bounds(total_chips=1, num_nodes=1)
        with pytest.raises(ValueError, match="TPU 7x mesh"):  # a sub-host trainer pool: not validated
            resolve_tpu_topology_bounds(total_chips=4, num_nodes=1)
    # The pod type alone selects the TPU 7x path too.
    with mock.patch.dict(os.environ, env, clear=True):
        assert resolve_tpu_topology_bounds(total_chips=16, num_nodes=2, pod_type="v7x-8")[0] == "2,2,2,2"
        assert resolve_tpu_topology_bounds(total_chips=16, num_nodes=4)[0] == "4,4,1"  # v6e as before


def test_resolve_tpu_v7x_topology_prefers_the_webhook_slice_shape():
    """Inside a GKE TPU pod the mesh is the slice's own shape (host bounds x chip bounds, plus the core axis),
    computed as torchtitan's launcher does; the table is only for a pool that uses part of the slice."""
    webhook = {"TPU_HOST_BOUNDS": "1,2,4", "TPU_CHIPS_PER_HOST_BOUNDS": "2,2,1"}  # an 8-host 2x4x4 slice
    assert gke_tpu_slice_topology(webhook) == ("2,4,4", 8)
    assert gke_tpu_slice_topology({}) == ("", 0)
    assert resolve_tpu_v7x_topology(64, 8, webhook) == "2,4,4,2"
    # A 4-host pool inside that slice: the table's whole-host shape for 32 devices.
    assert resolve_tpu_v7x_topology(32, 4, webhook) == "2,2,4,2"
    # A slice shape the table does not list is still resolved from the webhook.
    bigger = {"TPU_HOST_BOUNDS": "4,4,2", "TPU_CHIPS_PER_HOST_BOUNDS": "2,2,2"}
    assert resolve_tpu_v7x_topology(512, 32, bigger) == "8,8,4,2"
    assert resolve_tpu_v7x_topology(64, 8, {**webhook, "TORCH_TPU_TOPOLOGY": "4,4,2,2"}) == "4,4,2,2"
    # Part of a larger slice with no host coordinates: the table's fallback shape, 4x4x8 for 32 hosts.
    larger = {"TPU_HOST_BOUNDS": "2,4,8", "TPU_CHIPS_PER_HOST_BOUNDS": "2,2,1"}  # a 64-host 4x8x8 v7x slice
    assert resolve_tpu_v7x_topology(256, 32, larger) == "4,4,8,2"
    # With the block of hosts the pool holds, that block's shape wins over the table.
    assert resolve_tpu_v7x_topology(256, 32, larger, pool_chip_topology="4,8,4") == "4,8,4,2"
    assert resolve_tpu_v7x_topology(64, 8, webhook, pool_chip_topology="4,4,2") == "2,4,4,2"  # whole slice first
    with pytest.raises(ValueError, match="block of chips"):
        resolve_tpu_v7x_topology(256, 32, larger, pool_chip_topology="4,4,4")
    with pytest.raises(ValueError, match="TPU 7x mesh"):
        resolve_tpu_v7x_topology(24, 3, webhook)
    assert tpu_v7x_process_env("2,2,1,2", rank=13, local_rank=5) == {
        "TPU_PROCESS_BOUNDS": "2,2,1,2",
        "TPU_CHIPS_PER_PROCESS_BOUNDS": "1,1,1,1",
        "CLOUD_TPU_TASK_ID": "13",
        "TPU_VISIBLE_DEVICES": "5",
    }


def test_tpu_pool_chip_topology_from_worker_ids():
    """The block of hosts a pool holds in its slice (hosts numbered x-fastest over the host grid) times the chips per
    host; hosts that do not fill a block are rejected rather than given a mesh that does not match the ICI."""
    # A 64-host 4x8x8 v7x slice is a 2x4x8 grid of 2x2x1 hosts.
    assert tpu_pool_chip_topology(range(64), "4x8x8") == "4,8,8"
    assert tpu_pool_chip_topology(range(32), "4x8x8") == "4,8,4"  # z = 0..3: a 4x8x4 block
    assert tpu_pool_chip_topology(range(32, 64), "4,8,8") == "4,8,4"
    # Half of each z plane (y = 0..1, x = 0..1, every z): a 4x4x8 block, as the 256-device pool of the PR.
    lower_half = [x + 2 * y + 8 * z for z in range(8) for y in range(2) for x in range(2)]
    assert tpu_pool_chip_topology(lower_half, "4x8x8") == "4,4,8"
    assert tpu_pool_chip_topology([5], "4x8x8") == "2,2,1"  # one host
    assert tpu_pool_chip_topology(range(4), "2x2x4", "2,2,1") == "2,2,4"
    with pytest.raises(ValueError, match="not a sub-mesh"):
        tpu_pool_chip_topology([0, 1, 2, 4], "4x8x8")  # an L shape
    with pytest.raises(ValueError, match="distinct hosts"):
        tpu_pool_chip_topology([0, 0], "4x8x8")
    with pytest.raises(ValueError, match="distinct hosts"):
        tpu_pool_chip_topology([64], "4x8x8")
    with pytest.raises(ValueError, match="not a grid"):
        tpu_pool_chip_topology([0], "3x8x8")


def _v7x_nodes(worker_ids, slice_name="slice-a", topology="4x8x8", labels=True):
    return [
        {
            "NodeID": f"node-{i}",
            "NodeManagerAddress": f"10.0.0.{i}",
            "Alive": True,
            "Resources": {"TPU": 8.0},
            "Labels": {"ray.io/tpu-pod-type": "v7x-512"}
            | (
                {
                    "ray.io/tpu-slice-name": slice_name,
                    "ray.io/tpu-worker-id": str(worker_id),
                    "ray.io/tpu-topology": topology,
                }
                if labels
                else {}
            ),
        }
        for i, worker_id in enumerate(worker_ids)
    ]


def test_ray_tpu_pool_chip_topology_reads_the_hosts_slice_coordinates():
    lower_half = [x + 2 * y + 8 * z for z in range(8) for y in range(2) for x in range(2)]
    ips = [f"10.0.0.{i}" for i in range(32)]
    with mock.patch("ray.is_initialized", return_value=True):
        with mock.patch("ray.nodes", return_value=_v7x_nodes(lower_half)):
            assert ray_tpu_pool_chip_topology(ips) == "4,4,8"
        with mock.patch("ray.nodes", return_value=_v7x_nodes(lower_half, labels=False)):
            assert ray_tpu_pool_chip_topology(ips) == ""  # no coordinates: the caller falls back to the table
        two_slices = _v7x_nodes(range(16)) + _v7x_nodes(range(16), slice_name="slice-b")
        for i, node in enumerate(two_slices):
            node["NodeManagerAddress"] = f"10.0.0.{i}"
        with mock.patch("ray.nodes", return_value=two_slices):
            assert ray_tpu_pool_chip_topology(ips) == ""
        with mock.patch("ray.nodes", return_value=_v7x_nodes([0, 1, 2, 4])):
            with pytest.raises(ValueError, match="TORCH_TPU_TOPOLOGY"):
                ray_tpu_pool_chip_topology(ips[:4])
    with mock.patch("ray.is_initialized", return_value=False):
        assert ray_tpu_pool_chip_topology(ips) == ""


def test_get_tpu_env_vars_derives_the_v7x_mesh_of_a_partial_slice_pool():
    """A Ray trainer pool of 32 hosts of a 64-host slice gets the block its hosts hold; without labels, the table."""
    platform = PlatformTPU()
    pg = SimpleNamespace(id="pg-0")
    lower_half = [x + 2 * y + 8 * z for z in range(8) for y in range(2) for x in range(2)]
    pg_table = {"state": "CREATED", "bundles_to_node_id": {b: f"node-{b // 8}" for b in range(256)}}
    for nodes, expected in ((_v7x_nodes(range(32)), "4,8,4,2"), (_v7x_nodes(lower_half), "4,4,8,2")):
        with (
            mock.patch("ray.is_initialized", return_value=True),
            mock.patch("ray.nodes", return_value=nodes),
            mock.patch("ray._private.state.state.placement_group_table", return_value=pg_table),
            mock.patch.dict(os.environ, _env_without_webhook(), clear=True),
        ):
            env = platform.get_tpu_env_vars(
                rank=0, world_size=256, local_rank=0, local_world_size=8, name_prefix="ActorRolloutRefWorker", pgs=[pg]
            )
        assert env["TORCH_TPU_TOPOLOGY"] == expected
    with (
        mock.patch("ray.is_initialized", return_value=True),
        mock.patch("ray.nodes", return_value=_v7x_nodes(range(32), labels=False)),
        mock.patch("ray._private.state.state.placement_group_table", return_value=pg_table),
        mock.patch.dict(os.environ, _env_without_webhook(), clear=True),
    ):
        env = platform.get_tpu_env_vars(
            rank=0, world_size=256, local_rank=0, local_world_size=8, name_prefix="ActorRolloutRefWorker", pgs=[pg]
        )
    assert env["TORCH_TPU_TOPOLOGY"] == "4,4,8,2"


def test_get_tpu_env_vars_topology_override_and_lws_per_host_labels():
    """TORCH_TPU_TOPOLOGY wins before probing L-shaped pools; per-host LWS 2x2x1 and non-int worker IDs fall back."""
    platform = PlatformTPU()
    pg = SimpleNamespace(id="pg-0")
    l_shaped_nodes = _v7x_nodes([0, 1, 2, 4])
    pg_table_4 = {"state": "CREATED", "bundles_to_node_id": {b: f"node-{b // 8}" for b in range(32)}}
    for raw_override in ("2x2x4x2", "2X2X4X2", "2,2,4,2"):
        with (
            mock.patch("ray.is_initialized", return_value=True),
            mock.patch("ray.nodes", return_value=l_shaped_nodes),
            mock.patch("ray._private.state.state.placement_group_table", return_value=pg_table_4),
            mock.patch.dict(os.environ, {**_env_without_webhook(), "TORCH_TPU_TOPOLOGY": raw_override}, clear=True),
        ):
            env = platform.get_tpu_env_vars(
                rank=0, world_size=32, local_rank=0, local_world_size=8, name_prefix="ActorRolloutRefWorker", pgs=[pg]
            )
        assert env["TORCH_TPU_TOPOLOGY"] == "2,2,4,2"

    # Per-host LWS label (2x2x1 on a multi-host pool) and non-integer worker-id fall back to "" instead of raising.
    ips_4 = [f"10.0.0.{i}" for i in range(4)]
    with mock.patch("ray.is_initialized", return_value=True):
        with mock.patch("ray.nodes", return_value=_v7x_nodes([0, 0, 0, 0], topology="2x2x1")):
            assert ray_tpu_pool_chip_topology(ips_4) == ""
        with mock.patch("ray.nodes", return_value=_v7x_nodes(["host-a", "host-b", "host-c", "host-d"])):
            assert ray_tpu_pool_chip_topology(ips_4) == ""

    # Uppercase 'X' separator in webhook bounds is parsed case-insensitively.
    with mock.patch.dict(
        os.environ,
        {**_env_without_webhook(), "TPU_HOST_BOUNDS": "1X1X2", "TPU_CHIPS_PER_HOST_BOUNDS": "2X2X1"},
        clear=True,
    ):
        assert resolve_tpu_topology_bounds(total_chips=16, num_nodes=2, pod_type="tpu7x")[0] == "2,2,2,2"


def test_tpu_mesh_env_applies_the_process_layout_on_tpu7x_only():
    env = _env_without_webhook()
    with mock.patch.dict(os.environ, env, clear=True):
        assert tpu_mesh_env(8, 1, rank=5, local_rank=5, pod_type="tpu7x") == {
            "TORCH_TPU_TOPOLOGY": "2,2,1,2",
            "TPU_HOST_BOUNDS": "2,2,1,2",
            "TPU_CHIPS_PER_HOST_BOUNDS": "1,1,1,1",
            "CHIPS_PER_HOST": "8",
            "TPU_PROCESS_BOUNDS": "2,2,1,2",
            "TPU_CHIPS_PER_PROCESS_BOUNDS": "1,1,1,1",
            "CLOUD_TPU_TASK_ID": "5",
            "TPU_VISIBLE_DEVICES": "5",
        }
        assert tpu_mesh_env(8, 2, rank=5, local_rank=1) == {  # v6e: no per-process variables
            "TORCH_TPU_TOPOLOGY": "2,4,1",
            "TPU_HOST_BOUNDS": "2,4,1",
            "TPU_CHIPS_PER_HOST_BOUNDS": "1,1,1",
            "CHIPS_PER_HOST": "4",
        }


def test_configure_torchrun_tpu_env_tpu7x_takes_the_mesh_from_the_webhook_slice():
    """torchrun on TPU 7x lays the mesh out by process: the slice the GKE webhook describes, plus the core axis.
    The webhook's own 3-D variables are left as they are; torch_tpu replaces them, the task id, the visible
    device and the process port with the per-process layout when it starts."""
    keep = {k: v for k, v in os.environ.items() if not k.startswith(("TPU_", "TORCH_TPU_", "CLOUD_TPU_", "CHIPS_"))}
    keep.pop("PJRT_DEVICE", None)
    torchrun = {
        "LOCAL_RANK": "5",
        "RANK": "13",
        "WORLD_SIZE": "16",
        "LOCAL_WORLD_SIZE": "8",
        "TPU_WORKER_HOSTNAMES": "10.0.0.1,10.0.0.2",
        "TPU_ACCELERATOR_TYPE": "tpu7x",
        "TPU_HOST_BOUNDS": "1,1,2",  # the webhook's 3-D values
        "TPU_CHIPS_PER_HOST_BOUNDS": "2,2,1",
    }
    with mock.patch.dict(os.environ, {**keep, **torchrun}, clear=True):
        configure_torchrun_tpu_env()
        assert os.environ["TORCH_TPU_TOPOLOGY"] == "2,2,2,2"
        assert os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"].split(",")[13] == "10.0.0.2:8476"
        assert os.environ["TPU_HOST_BOUNDS"] == "1,1,2" and os.environ["TPU_CHIPS_PER_HOST_BOUNDS"] == "2,2,1"
        derived = {"CLOUD_TPU_TASK_ID", "TPU_PROCESS_BOUNDS", "TPU_VISIBLE_DEVICES", "TPU_PROCESS_PORT"}
        assert not derived & set(os.environ)
    # A preset 3-D topology is replaced on TPU 7x.
    with mock.patch.dict(os.environ, {**keep, **torchrun, "TORCH_TPU_TOPOLOGY": "2,2,2"}, clear=True):
        configure_torchrun_tpu_env()
        assert os.environ["TORCH_TPU_TOPOLOGY"] == "2,2,2,2"
    with mock.patch.dict(os.environ, {**keep, **torchrun, "TPU_ACCELERATOR_TYPE": "v6e-16"}, clear=True):
        configure_torchrun_tpu_env()
        assert os.environ["TORCH_TPU_TOPOLOGY"] == "4,4,1"


def test_ray_tpu_accelerator_name_prefers_the_pools_own_nodes(caplog):
    nodes = [
        {
            "Alive": True,
            "Resources": {"TPU": 4.0},
            "NodeID": "node-1",
            "NodeManagerAddress": "10.0.0.1",
            "Labels": {"ray.io/tpu-pod-type": "v6e-4"},
        },
        {
            "Alive": True,
            "Resources": {"TPU": 8.0},
            "NodeID": "node-2",
            "NodeManagerAddress": "10.0.0.2",
            "Labels": {"ray.io/accelerator-type": "TPU7X"},
        },
        {
            "Alive": False,
            "Resources": {"TPU": 8.0},
            "NodeID": "node-3",
            "NodeManagerAddress": "10.0.0.3",
            "Labels": {"ray.io/tpu-pod-type": "dead"},
        },
    ]
    with mock.patch("ray.is_initialized", return_value=True), mock.patch("ray.nodes", return_value=nodes):
        assert ray_tpu_accelerator_name() == "v6e-4"
        assert ray_tpu_accelerator_name(node_ips=["10.0.0.2"]) == "TPU7X"
        assert ray_tpu_accelerator_name(node_ids=["node-2"]) == "TPU7X"
        assert ray_tpu_accelerator_name(node_ids=["node-3"]) == ""  # dead node: not counted
        assert ray_tpu_accelerator_name(node_ips=["10.0.0.9"]) == ""  # unknown hosts: no guess from another node
    assert "None of the pool's hosts ['10.0.0.9']" in caplog.text
    with mock.patch("ray.is_initialized", return_value=False):
        assert ray_tpu_accelerator_name() == ""


def test_tpu7x_trainer_env_is_the_slice_addresses_and_mesh():
    """A trainer worker on a 2-host TPU 7x pool gets the processes' addresses and the 4-D mesh. torch_tpu derives
    the per-process layout (task id = rank, visible device = local rank, process bounds = the mesh) itself."""
    nodes = [
        {
            "NodeID": f"n{h}",
            "NodeManagerAddress": f"10.0.0.{h}",
            "Alive": True,
            "Resources": {"TPU": 8.0},
            "Labels": {"ray.io/tpu-pod-type": "v7x-16"},
        }
        for h in (1, 2)
    ]
    tables = {f"pg{h}": {"state": "CREATED", "bundles_to_node_id": {i: f"n{h}" for i in range(8)}} for h in (1, 2)}
    platform = PlatformTPU()
    with (
        mock.patch.dict(os.environ, _env_without_webhook(), clear=True),
        mock.patch("ray.is_initialized", return_value=True),
        mock.patch("ray.nodes", return_value=nodes),
        mock.patch("ray._private.state.state.placement_group_table", side_effect=tables.__getitem__),
    ):
        env = platform.get_tpu_env_vars(
            rank=13,
            world_size=16,
            local_rank=5,
            local_world_size=8,
            name_prefix="actor_rollout",
            pgs=[mock.Mock(id="pg1"), mock.Mock(id="pg2")],
        )
    assert env == {
        "TORCH_TPU_SLICEBUILDER_ADDRESSES": ",".join(f"10.0.0.{h}:{8471 + c}" for h in (1, 2) for c in range(8)),
        "TORCH_TPU_TOPOLOGY": "2,2,2,2",
        "TPU_WORKER_HOSTNAMES": "10.0.0.1,10.0.0.2",
        "LOCAL_RANK": "5",
        "LOCAL_WORLD_SIZE": "8",
        "CHIPS_PER_HOST": "8",
    }


def test_resolve_tpu_topology_bounds_raises_on_unknown_slice():
    # Guessing "1,1,1" here would train on a subset of the slice without any error.
    with pytest.raises(ValueError, match="TORCH_TPU_TOPOLOGY"):
        resolve_tpu_topology_bounds(total_chips=6, num_nodes=2)


def _two_slice_nodes():
    return [
        {"Alive": True, "Resources": {"TPU": 4.0, "tpu-group-1": 1.0}},
        {"Alive": True, "Resources": {"TPU": 4.0, "tpu-group-0": 1.0}},
        {"Alive": False, "Resources": {"TPU": 4.0, "tpu-group-9": 1.0}},
    ]


def test_auto_assign_accelerator_type_splits_trainer_and_rollout_slices():
    platform = PlatformTPU()
    with (
        mock.patch("ray.is_initialized", return_value=True),
        mock.patch("ray.nodes", return_value=_two_slice_nodes()),
    ):
        assert platform.auto_assign_accelerator_type("global_pool", None) == "tpu-group-0"
        assert platform.auto_assign_accelerator_type("rollout_pool_0", None) == "tpu-group-1"
        assert platform.auto_assign_accelerator_type("rollout_pool_reward_0", None) == "tpu-group-1"
        assert platform.auto_assign_accelerator_type("rollout_pool_0", "tpu-group-7") == "tpu-group-7"


def test_auto_assign_accelerator_type_single_slice_shares_slice():
    platform = PlatformTPU()
    nodes = [{"Alive": True, "Resources": {"TPU": 4.0, "tpu-group-0": 1.0}}]
    with mock.patch("ray.is_initialized", return_value=True), mock.patch("ray.nodes", return_value=nodes):
        assert platform.auto_assign_accelerator_type("rollout_pool_0", None) == "tpu-group-0"
        assert platform.auto_assign_accelerator_type("rollout_pool_1", None) == "tpu-group-0"


@pytest.mark.parametrize("tp, replicas", [(8, 4), (4, 8), (2, 16)])
def test_auto_assign_accelerator_type_spreads_extra_rollout_pools_round_robin(tp, replicas):
    # A 4-host trainer slice (tpu-group-0) and four single-host rollout slices of 8 TPU 7x devices: 4 x TP=8,
    # 8 x TP=4 or 16 x TP=2 rollout replicas, one pool each. Every rollout host gets 8 // tp replicas, and none
    # lands on the trainer's slice.
    platform = PlatformTPU()
    nodes = [{"Alive": True, "Resources": {"TPU": 8.0, f"tpu-group-{g}": 1.0}} for g in (0, 0, 0, 0, 3, 1, 4, 2)]
    with mock.patch("ray.is_initialized", return_value=True), mock.patch("ray.nodes", return_value=nodes):
        assert platform.auto_assign_accelerator_type("global_pool", None) == "tpu-group-0"
        claimed = [platform.auto_assign_accelerator_type(f"rollout_pool_{r}", None) for r in range(replicas)]
    assert claimed == [f"tpu-group-{1 + r % 4}" for r in range(replicas)]
    assert {s: claimed.count(s) for s in set(claimed)} == {f"tpu-group-{g}": 8 // tp for g in (1, 2, 3, 4)}


def test_auto_assign_accelerator_type_never_shares_a_dedicated_pool_slice():
    # Three slices of 8 devices: the trainer (8) and a dedicated reward model pool (8) take one each, so the second
    # TP=4 rollout replica must join the first on tpu-group-2, not the full reward slice (its placement group would
    # never be scheduled).
    platform = PlatformTPU()
    nodes = [{"Alive": True, "Resources": {"TPU": 8.0, f"tpu-group-{g}": 1.0}} for g in (0, 1, 2)]
    with mock.patch("ray.is_initialized", return_value=True), mock.patch("ray.nodes", return_value=nodes):
        assert platform.auto_assign_accelerator_type("global_pool", None) == "tpu-group-0"
        assert platform.auto_assign_accelerator_type("reward_pool", None) == "tpu-group-1"
        assert platform.auto_assign_accelerator_type("rollout_pool_0", None) == "tpu-group-2"
        assert platform.auto_assign_accelerator_type("rollout_pool_1", None) == "tpu-group-2"


def test_auto_assign_accelerator_type_shares_slices_only_within_a_replica_kind():
    # Three slices of 8 devices: the trainer takes tpu-group-0 and a TP=8 reward model rollout replica claims
    # tpu-group-1 whole, so the second TP=4 policy replica must join the first on tpu-group-2.
    platform = PlatformTPU()
    nodes = [{"Alive": True, "Resources": {"TPU": 8.0, f"tpu-group-{g}": 1.0}} for g in (0, 1, 2)]
    with mock.patch("ray.is_initialized", return_value=True), mock.patch("ray.nodes", return_value=nodes):
        assert platform.auto_assign_accelerator_type("global_pool", None) == "tpu-group-0"
        assert platform.auto_assign_accelerator_type("rollout_pool_reward_0", None) == "tpu-group-1"
        assert platform.auto_assign_accelerator_type("rollout_pool_0", None) == "tpu-group-2"
        assert platform.auto_assign_accelerator_type("rollout_pool_1", None) == "tpu-group-2"
        # A further reward replica round-robins over the reward slices only.
        assert platform.auto_assign_accelerator_type("rollout_pool_reward_1", None) == "tpu-group-1"


def _pg(name: str, tpu_slice: str, state: str = "CREATED") -> dict:
    return {"name": name, "state": state, "bundles": {0: {"CPU": 1.0, "TPU": 1.0, tpu_slice: 0.0001}}}


def _ray_placement_group_module() -> types.ModuleType:
    """``ray.util.placement_group`` the module: ``ray.util`` also exports a function of that name, which a dotted
    ``mock.patch`` target resolves to on Python < 3.11 (it walks attributes, not ``sys.modules``)."""
    return importlib.import_module("ray.util.placement_group")


def test_auto_assign_accelerator_type_skips_slices_held_by_another_process():
    # The trainer's pool was assigned in another process (verl's RLTrainer), and this process (e.g. verl's
    # LLMServerManager actor) assigns the rollout replicas with a fresh platform object. Without reading the placement
    # group table, the first replica would claim tpu-group-0 again and never be scheduled. Removed groups do not count.
    platform = PlatformTPU()
    nodes = [{"Alive": True, "Resources": {"TPU": 8.0, f"tpu-group-{g}": 1.0}} for g in (0, 0, 1, 2)]
    table = {
        "a": _pg("global_poolverl_group_8_8:0", "tpu-group-0"),
        "b": _pg("global_poolverl_group_8_8:1", "tpu-group-0"),
        "c": _pg("rollout_pool_9verl_group_8:0", "tpu-group-1", state="REMOVED"),
    }
    with (
        mock.patch("ray.is_initialized", return_value=True),
        mock.patch("ray.nodes", return_value=nodes),
        mock.patch.object(_ray_placement_group_module(), "placement_group_table", return_value=table),
    ):
        assert platform.auto_assign_accelerator_type("rollout_pool_0", None) == "tpu-group-1"
        assert platform.auto_assign_accelerator_type("rollout_pool_1", None) == "tpu-group-2"


def test_auto_assign_accelerator_type_spreads_over_rollout_slices_held_by_another_process():
    # Another process placed the trainer on tpu-group-0 and a policy replica on tpu-group-1, and every slice is now
    # claimed: a further policy replica joins its own kind on tpu-group-1, never the trainer's slice.
    platform = PlatformTPU()
    nodes = [{"Alive": True, "Resources": {"TPU": 8.0, f"tpu-group-{g}": 1.0}} for g in (0, 1)]
    table = {
        "a": _pg("global_poolverl_group_8:0", "tpu-group-0"),
        "b": _pg("rollout_pool_0verl_group_8:0", "tpu-group-1"),
    }
    with (
        mock.patch("ray.is_initialized", return_value=True),
        mock.patch("ray.nodes", return_value=nodes),
        mock.patch.object(_ray_placement_group_module(), "placement_group_table", return_value=table),
    ):
        assert platform.auto_assign_accelerator_type("rollout_pool_1", None) == "tpu-group-1"


@pytest.mark.parametrize(
    "trainer, slice_a, slice_b",
    [("tpu-group-0", "tpu-group-1", "tpu-group-2"), ("tpu-group-0", "tpu-group-a-0", "tpu-group-b-0")],
)
def test_auto_assign_accelerator_type_fills_unequal_rollout_slices_by_capacity(trainer, slice_a, slice_b):
    # Rollout slice A is 1 host (8 devices), B is 2 hosts (16): three TP=8 policy replicas fit as A, B, B. Going
    # round-robin would put the third on the full A, whose placement group would never be scheduled.
    platform = PlatformTPU()
    hosts = [trainer] * 4 + [slice_a] + [slice_b] * 2
    nodes = [{"Alive": True, "Resources": {"TPU": 8.0, group: 1.0}} for group in hosts]
    with mock.patch("ray.is_initialized", return_value=True), mock.patch("ray.nodes", return_value=nodes):
        assert platform.auto_assign_accelerator_type("global_pool", None) == trainer
        claimed = [platform.auto_assign_accelerator_type(f"rollout_pool_{r}", None) for r in range(3)]
    assert claimed == [slice_a, slice_b, slice_b]


def test_rollout_replica_kind_is_the_pool_name_without_the_rank():
    from verl_hardware_plugin.accelerators.tpu.platform_tpu import rollout_replica_kind

    assert rollout_replica_kind("rollout_pool_0") == rollout_replica_kind("rollout_pool_12") == "rollout_pool"
    assert rollout_replica_kind("rollout_pool_reward_3") == "rollout_pool_reward"
    assert rollout_replica_kind("rollout_pool_teacher_1_org_teacher") == "rollout_pool_teacher_org_teacher"
    assert rollout_replica_kind("rollout_pool_teacher_1_org_teacher") != rollout_replica_kind("rollout_pool_teacher_1")
    assert rollout_replica_kind("global_pool") is None and rollout_replica_kind("reward_pool") is None


@pytest.mark.parametrize("tp, expected_topology", [(2, "1,1,1,2"), (4, "1,2,1,2"), (8, "2,2,1,2")])
def test_get_tpu_env_vars_resolves_single_host_subhost_rollout_worker_group(tp, expected_topology):
    platform = PlatformTPU()
    pg = SimpleNamespace(id="pg-0")
    nodes = [
        {
            "NodeID": "node-ro-0",
            "NodeManagerAddress": "10.0.0.10",
            "Alive": True,
            "Resources": {"TPU": 8.0},
            "Labels": {"ray.io/tpu-pod-type": "v7x-8"},
        }
    ]
    pg_table = {"state": "CREATED", "bundles_to_node_id": {i: "node-ro-0" for i in range(tp)}}
    with (
        mock.patch("ray.is_initialized", return_value=True),
        mock.patch("ray.nodes", return_value=nodes),
        mock.patch("ray._private.state.state.placement_group_table", return_value=pg_table),
        mock.patch.dict(os.environ, {"TPU_HOST_BOUNDS": "1,1,4", "TPU_CHIPS_PER_HOST_BOUNDS": "2,2,1"}, clear=False),
    ):
        env = platform.get_tpu_env_vars(
            rank=0,
            world_size=tp,
            local_rank=0,
            local_world_size=tp,
            name_prefix="rollout_standalone_0",
            pgs=[pg],
        )
        assert env["TORCH_TPU_TOPOLOGY"] == expected_topology
        assert env["CHIPS_PER_HOST"] == str(tp)
        if tp in (2, 4):
            with pytest.raises(ValueError, match="TPU 7x mesh"):
                platform.get_tpu_env_vars(
                    rank=0,
                    world_size=tp,
                    local_rank=0,
                    local_world_size=tp,
                    name_prefix="ActorRolloutRefWorker",
                    pgs=[pg],
                )


def test_get_tpu_env_vars_rejects_a_rollout_replica_split_across_hosts():
    # verl places rollout workers with Ray's best-effort PACK, which can split a placement group over hosts. A TP=4
    # replica split 2 + 2 fails with that, not with a mesh error for 4 devices on 2 hosts.
    platform = PlatformTPU()
    nodes = [
        {
            "NodeID": f"node-ro-{h}",
            "NodeManagerAddress": f"10.0.0.1{h}",
            "Alive": True,
            "Resources": {"TPU": 8.0},
            "Labels": {"ray.io/tpu-pod-type": "v7x-16"},
        }
        for h in (0, 1)
    ]
    tables = {
        "split": {
            "state": "CREATED",
            "bundles_to_node_id": {0: "node-ro-0", 1: "node-ro-0", 2: "node-ro-1", 3: "node-ro-1"},
        },
        "host-0": {"state": "CREATED", "bundles_to_node_id": {i: "node-ro-0" for i in range(8)}},
        "host-1": {"state": "CREATED", "bundles_to_node_id": {i: "node-ro-1" for i in range(8)}},
    }

    def env(name_prefix, pg_ids, world_size, local_world_size):
        pgs = [SimpleNamespace(id=pg_id) for pg_id in pg_ids]
        return platform.get_tpu_env_vars(0, world_size, 0, local_world_size, name_prefix=name_prefix, pgs=pgs)

    with (
        mock.patch.dict(os.environ, _env_without_webhook(), clear=True),
        mock.patch("ray.is_initialized", return_value=True),
        mock.patch("ray.nodes", return_value=nodes),
        mock.patch("ray._private.state.state.placement_group_table", side_effect=tables.__getitem__),
    ):
        with pytest.raises(RuntimeError, match=r"'rollout_standalone_0' on 2 hosts \(10\.0\.0\.10, 10\.0\.0\.11\)"):
            env("rollout_standalone_0", ["split"], world_size=4, local_world_size=4)
        # A replica over two hosts has one placement group per host, each on its own host.
        assert env("rollout_standalone_1", ["host-0", "host-1"], 16, 8)["TORCH_TPU_TOPOLOGY"] == "2,2,2,2"


def _clear_forwarded_tpu_env(monkeypatch):
    """Unset the variables the platform forwards, so the test shell's own exports do not leak in."""
    from verl_hardware_plugin.accelerators.tpu.platform_tpu import TPU_FORWARDED_ENV_VARS

    for name in list(os.environ):
        if name in TPU_FORWARDED_ENV_VARS or name.startswith("VERL_TPU_"):
            monkeypatch.delenv(name)


def test_get_ray_init_kwargs_pins_tpu_platform(monkeypatch):
    _clear_forwarded_tpu_env(monkeypatch)
    assert PlatformTPU().get_ray_init_kwargs() == {"runtime_env": {"env_vars": {"VERL_PLATFORM": "tpu"}}}


def test_driver_tpu_env_is_forwarded_to_ray_workers(monkeypatch):
    """The recipe's exports are set in the driver only; the platform names them in the job's runtime_env."""
    _clear_forwarded_tpu_env(monkeypatch)
    flags = "--xla_tpu_use_enhanced_launch_barrier=false --xla_tpu_bf16_emission_mode=PROMOTE_F32"
    monkeypatch.setenv("LIBTPU_INIT_ARGS", flags)
    monkeypatch.setenv("XLA_FLAGS", "")  # empty: not forwarded, it would replace the workers' own value
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "4,4,8,2")
    monkeypatch.setenv("VERL_TPU_EAGER_MODE", "DEFER_AND_FUSE")
    monkeypatch.setenv("VERL_TPU_SYNC_RELEASE_BUFFERS", "0")
    monkeypatch.setenv("VERL_LOGGING_LEVEL", "DEBUG")  # not a TPU knob: not forwarded
    env_vars = PlatformTPU().get_ray_init_kwargs()["runtime_env"]["env_vars"]
    assert env_vars == {
        "VERL_PLATFORM": "tpu",
        "LIBTPU_INIT_ARGS": flags,
        "TORCH_TPU_TOPOLOGY": "4,4,8,2",
        "VERL_TPU_EAGER_MODE": "DEFER_AND_FUSE",
        "VERL_TPU_SYNC_RELEASE_BUFFERS": "0",
    }
    monkeypatch.setenv("XLA_FLAGS", "--xla_dump_to=/tmp/xla")
    assert PlatformTPU().get_ray_init_kwargs()["runtime_env"]["env_vars"]["XLA_FLAGS"] == "--xla_dump_to=/tmp/xla"


def test_get_tpu_seq_bucket_size_respects_pad_to_length_config():
    cfg_enabled = SimpleNamespace(pad_to_length=True, pad_to_length_bucket=512)
    cfg_disabled = SimpleNamespace(pad_to_length=False, pad_to_length_bucket=512)
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("VERL_TPU_SEQ_BUCKET_SIZE", None)
        assert get_tpu_seq_bucket_size(cfg_enabled) == 512
        assert get_tpu_seq_bucket_size(cfg_disabled) == 256

    with mock.patch.dict(os.environ, {"VERL_TPU_SEQ_BUCKET_SIZE": "128"}):
        assert get_tpu_seq_bucket_size(cfg_enabled) == 128


@mock.patch.dict(sys.modules, _fake_torchtitan_modules())
def test_get_tpu_simple_fsdp_parallelize_fn_uses_torchtitan_tpu_recipe():
    from torchtitan.experiments.graph_trainer import simple_fsdp

    calls = []
    init_flags = []

    class _Model(torch.nn.Module):
        def init_states(self, *, buffer_device=None):
            init_flags.append(simple_fsdp._active_parametrization)

    def _recipe(model, **kwargs):
        calls.append(kwargs)
        return model

    fake_recipe_module = SimpleNamespace(parallelize_qwen3=_recipe)
    with mock.patch("importlib.import_module", return_value=fake_recipe_module) as import_module:
        parallelize_fn = get_tpu_simple_fsdp_parallelize_fn("qwen3")
    import_module.assert_called_once_with("torchtitan.experiments.tpu.qwen3.infra.parallelize")

    model = parallelize_fn(_Model(), parallel_dims="pd", parallelism="cfg", skip_dp=False)
    assert calls == [{"parallel_dims": "pd", "parallelism": "cfg", "skip_dp": False}]
    # torchtitan's Trainer initializes after parallelizing: init must see SimpleFSDP's parametrization disabled.
    model.init_states(buffer_device=None)
    assert init_flags == [False]
    assert simple_fsdp._active_parametrization is True

    with pytest.raises(ValueError, match="use_simple_fsdp=True needs a torchtitan TPU recipe"):
        get_tpu_simple_fsdp_parallelize_fn("deepseek_v3")


@mock.patch.dict(sys.modules, _fake_torchtitan_modules())
def test_init_states_without_simple_fsdp_parametrization_is_reentrant():
    from torchtitan.experiments.graph_trainer import simple_fsdp

    flags = []

    class _Model(torch.nn.Module):
        def init_states(self, *, buffer_device=None):
            flags.append(simple_fsdp._active_parametrization)

    model = _Model()
    init_states_without_simple_fsdp_parametrization(model)
    model.init_states(buffer_device=None)
    # A caller that already disabled the parametrization keeps it disabled after init returns.
    with simple_fsdp.disable_active_parametrization():
        model.init_states(buffer_device=None)
        flags.append(simple_fsdp._active_parametrization)
    assert flags == [False, False, False]
    assert simple_fsdp._active_parametrization is True


def _imported_modules(nodes) -> set[str]:
    names = set()
    for node in nodes:
        if isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
        elif isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
    return names


def test_standalone_torchtitan_tpu_engine_decoupled_from_core_torchtitan():
    """TorchTitanTPUEngine subclasses BaseEngine directly without importing verl.workers.engine.torchtitan."""
    from torch.distributed.fsdp import FSDPModule

    from verl.workers.engine.base import BaseEngine
    from verl_hardware_plugin.accelerators.tpu.engines import gdn_slot_schedule, torchtitan_tpu, tpu_utils
    from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import (
        derive_torchtitan_name_and_flavor,
        enable_fsdp_gradient_division,
    )

    assert issubclass(torchtitan_tpu.TorchTitanTPUEngine, BaseEngine)
    assert issubclass(torchtitan_tpu.TorchTitanTPUEngineWithLMHead, torchtitan_tpu.TorchTitanTPUEngine)

    # Nothing in the engine imports core verl's GPU TorchTitan engine, and torchtitan is only imported inside
    # functions, so the plugin registers on machines without torchtitan.
    for module in (torchtitan_tpu, tpu_utils, gdn_slot_schedule):
        tree = ast.parse(open(module.__file__).read())
        assert not any(n.startswith("verl.workers.engine.torchtitan") for n in _imported_modules(ast.walk(tree)))
        assert not any(n.startswith("torchtitan") for n in _imported_modules(tree.body))

    hf_cfg = SimpleNamespace(
        model_type="qwen3",
        hidden_size=1024,
        num_hidden_layers=28,
        vocab_size=151936,
    )
    fake_cfg = SimpleNamespace(dim=1024, n_layers=28, vocab_size=151936)
    fake_qwen3 = SimpleNamespace(
        model_registry=lambda flavor_name: SimpleNamespace(model=fake_cfg),
        qwen3_configs={"0.6B": fake_cfg},
    )
    with mock.patch("importlib.import_module", return_value=fake_qwen3):
        assert derive_torchtitan_name_and_flavor(hf_cfg) == ("qwen3", "0.6B")

    fsdp_child = mock.MagicMock(spec=FSDPModule)
    root = SimpleNamespace(modules=lambda: [torch.nn.Linear(2, 2), fsdp_child])
    enable_fsdp_gradient_division(root, 4)
    fsdp_child.set_gradient_divide_factor.assert_called_once_with(4.0)


def test_fused_linear_cross_entropy_tpu_and_logprobs():
    from verl_hardware_plugin.accelerators.tpu.engines import fused_logprob
    from verl_hardware_plugin.accelerators.tpu.engines.fused_logprob import fused_linear_logprobs_tpu
    from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import resolve_tpu_use_fused_linear_cross_entropy

    class _FakeFusedLossLinearWrapper(torch.nn.Linear):
        def forward(self, x: torch.Tensor):
            return x, self.weight.t()

    seen_calls = []

    def _fake_loss(x, labels, weight_t, *, reduction, implementation, b_block_size, h_block_size, v_block_size):
        seen_calls.append(
            (x.shape, labels.shape, labels.dtype, weight_t.shape, reduction, (b_block_size, h_block_size, v_block_size))
        )
        return torch.full((x.shape[0],), 0.5)

    lm_head = _FakeFusedLossLinearWrapper(16, 32, bias=False)
    x = torch.randn(2, 5, 16)
    out_fused = lm_head(x)
    assert isinstance(out_fused, tuple) and len(out_fused) == 2
    assert out_fused[0] is x
    assert out_fused[1].shape == (16, 32)
    assert (
        resolve_tpu_use_fused_linear_cross_entropy(
            SimpleNamespace(use_fused_linear_cross_entropy=None, use_torch_compile=True)
        )
        is True
    )
    assert (
        resolve_tpu_use_fused_linear_cross_entropy(
            SimpleNamespace(use_fused_linear_cross_entropy=False, use_torch_compile=True)
        )
        is False
    )
    labels = torch.randint(0, 32, (2, 5))
    loss_mod = SimpleNamespace(linear_softmax_cross_entropy_loss=_fake_loss)
    with mock.patch.object(fused_logprob, "_loss_module", return_value=loss_mod):
        logprobs = fused_linear_logprobs_tpu(out_fused[0], labels, out_fused[1])
    assert logprobs.shape == (10,)
    assert torch.allclose(logprobs, torch.full((10,), -0.5))
    # torchtitan's per-row op gets T padded to a multiple of 1024, int32 labels and the (H, V) weight_t as is.
    assert seen_calls == [
        (torch.Size([1024, 16]), torch.Size([1024]), torch.int32, torch.Size([16, 32]), "none", (1024, 512, 2048))
    ]


def test_fused_logprob_gradients_match_autograd():
    """Temperature scaling, row padding and the sign around torchtitan's per-row op give the gradients of
    log_softmax(x @ W / t)[label]; padded rows get no gradient."""
    from verl_hardware_plugin.accelerators.tpu.engines import fused_logprob

    def _reference_loss(x, labels, weight_t, *, reduction, **_):
        # Dense stand-in for torchtitan's linear_softmax_cross_entropy_loss(reduction="none"): -log p(label) per row.
        assert reduction == "none"
        logits = x.float() @ weight_t.float()
        return torch.logsumexp(logits, -1) - logits.gather(-1, labels.long().unsqueeze(-1)).squeeze(-1)

    torch.manual_seed(0)
    x = torch.randn(10, 8)
    weight_t = torch.randn(8, 30) * 0.3
    labels = torch.randint(0, 30, (10,))
    cotangent = torch.randn(10)
    loss_mod = SimpleNamespace(linear_softmax_cross_entropy_loss=_reference_loss)
    for temperature in (1.0, 2.0):
        xr, wr = x.clone().requires_grad_(), weight_t.clone().requires_grad_()
        expected = torch.log_softmax(xr @ wr / temperature, -1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        (expected * cotangent).sum().backward()

        xk, wk = x.clone().requires_grad_(), weight_t.clone().requires_grad_()
        with mock.patch.object(fused_logprob, "_loss_module", return_value=loss_mod):
            logp = fused_logprob.fused_linear_logprobs_tpu(xk, labels, wk, temperature=temperature, b_block_size=16)
        (logp * cotangent).sum().backward()
        torch.testing.assert_close(logp, expected.detach())
        torch.testing.assert_close(xk.grad, xr.grad, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(wk.grad, wr.grad, rtol=1e-4, atol=1e-5)


def test_fused_log_prob_is_required_for_moe():
    from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import resolve_tpu_use_fused_linear_cross_entropy

    def cfg(tp=1, compile_=False, **tpu):
        return SimpleNamespace(
            tensor_parallel_size=tp, use_torch_compile=compile_, engine_kwargs={"tpu": tpu} if tpu else {}
        )

    # Required: on without torch.compile; an explicit False still turns it off.
    assert resolve_tpu_use_fused_linear_cross_entropy(cfg(), required=True) is True
    assert resolve_tpu_use_fused_linear_cross_entropy(cfg(use_fused_linear_cross_entropy=False), required=True) is False
    # Required with TP > 1 raises instead of silently materializing the logits.
    with pytest.raises(ValueError, match="tensor_parallel_size=2"):
        resolve_tpu_use_fused_linear_cross_entropy(cfg(tp=2), required=True)
    assert (
        resolve_tpu_use_fused_linear_cross_entropy(cfg(tp=2, use_fused_linear_cross_entropy=False), required=True)
        is False
    )
    # Not required: the previous defaults (torch.compile and TP 1).
    assert resolve_tpu_use_fused_linear_cross_entropy(cfg()) is False
    assert resolve_tpu_use_fused_linear_cross_entropy(cfg(compile_=True)) is True
    assert resolve_tpu_use_fused_linear_cross_entropy(cfg(tp=2, compile_=True)) is False


def test_fp32_logits_interaction_with_fused_linear_cross_entropy(caplog):
    """fp32_logits expresses logit precision without silently disabling the fused FP32 log-prob kernel."""
    import logging

    from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import (
        resolve_tpu_use_fused_linear_cross_entropy as resolve,
    )

    def cfg(tp=1, compile_=False, **tpu):
        return SimpleNamespace(
            tensor_parallel_size=tp, use_torch_compile=compile_, engine_kwargs={"tpu": tpu} if tpu else {}
        )

    # fp32_logits=True preserves fused FP32 log-probs when active (no-op on kernel selection).
    assert resolve(cfg(fp32_logits=True), required=True) is True
    assert resolve(cfg(compile_=True, fp32_logits=True)) is True
    assert resolve(cfg(use_fused_linear_cross_entropy=True, fp32_logits=True)) is True
    assert resolve(cfg(use_fused_linear_cross_entropy=True, fp32_logits=True), required=True) is True

    # fp32_logits=True leaves fused off when inactive (eager LM head is patched by apply_fp32_logits_tpu).
    assert resolve(cfg(fp32_logits=True)) is False
    assert resolve(cfg(use_fused_linear_cross_entropy=False, fp32_logits=True)) is False
    assert resolve(cfg(use_fused_linear_cross_entropy=False, fp32_logits=True), required=True) is False

    # fp32_logits=True still rejects tensor_parallel_size > 1 regardless of fused setting.
    for extra in ({}, {"use_fused_linear_cross_entropy": True}, {"use_fused_linear_cross_entropy": False}):
        with pytest.raises(ValueError, match="tensor_parallel_size=1 only"):
            resolve(cfg(tp=2, fp32_logits=True, **extra))

    # fp32_logits=False requests materialized BF16 logits:
    # - fails fast with explicit use_fused_linear_cross_entropy=True or required=True (MoE).
    with pytest.raises(ValueError, match="use_fused_linear_cross_entropy=True"):
        resolve(cfg(use_fused_linear_cross_entropy=True, fp32_logits=False))
    with pytest.raises(ValueError, match="required by this model"):
        resolve(cfg(fp32_logits=False), required=True)
    # - explicit opt-out on required=True still works; non-required compile=True warns before opting out.
    assert resolve(cfg(use_fused_linear_cross_entropy=False, fp32_logits=False), required=True) is False
    with caplog.at_level(logging.WARNING, logger="verl_hardware_plugin.accelerators.tpu.engines.tpu_utils"):
        assert resolve(cfg(compile_=True, fp32_logits=False)) is False
    assert any(
        "fp32_logits=False disables the automatic use_torch_compile fused log-prob kernel" in r.message
        for r in caplog.records
    )
    assert resolve(cfg(fp32_logits=False)) is False
    assert resolve(cfg(tp=2, fp32_logits=False)) is False


def test_chunked_entropy_from_hidden_matches_full_logits():
    import verl.utils.tensor.torch_functional as verl_F
    from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import (
        chunked_entropy_from_hidden_tpu,
        fused_entropy_chunk_size,
    )

    hidden = torch.randn(1, 768, 8)
    weight_t = torch.randn(8, 50)
    expected = verl_F.entropy_from_logits(((hidden.squeeze(0) @ weight_t) / 0.7).float())
    torch.testing.assert_close(chunked_entropy_from_hidden_tpu(hidden, weight_t, 0.7, chunk_size=256), expected)
    torch.testing.assert_close(chunked_entropy_from_hidden_tpu(hidden, weight_t, 0.7), expected)
    assert fused_entropy_chunk_size(768) == 768
    assert fused_entropy_chunk_size(24576) == 4096
    assert fused_entropy_chunk_size(5120) == 2560
    assert fused_entropy_chunk_size(4100) == 4100  # no 256-aligned divisor <= 4096: one chunk


def test_fused_path_entropy_honors_fp32_logits():
    """Both chunked no-grad entropy and differentiated entropy matmul honor fp32_logits=True."""
    import verl.utils.tensor.torch_functional as verl_F
    from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import (
        chunked_entropy_from_hidden_tpu,
        fp32_logits_matmul_tpu,
    )

    torch.manual_seed(0)
    # Large hidden values amplify BF16 matmul rounding vs FP32 accumulation of BF16 operands.
    hidden = (torch.randn(1, 32, 64) * 3.0).bfloat16()
    weight_t = (torch.randn(64, 50) * 1.5).bfloat16()
    expected_fp32 = verl_F.entropy_from_logits((hidden.squeeze(0).float() @ weight_t.float()) / 0.7)
    got_fp32 = chunked_entropy_from_hidden_tpu(hidden, weight_t, 0.7, chunk_size=8, fp32_logits=True)
    torch.testing.assert_close(got_fp32, expected_fp32, rtol=1e-5, atol=1e-5)

    # Differentiated entropy matmul returns FP32 logits and propagates BF16-dtype gradients cleanly.
    x = hidden.clone().requires_grad_(True)
    wt = weight_t.clone().requires_grad_(True)
    logits = fp32_logits_matmul_tpu(x, wt)
    assert logits.dtype == torch.float32
    torch.testing.assert_close(logits, hidden.float() @ weight_t.float(), rtol=1e-5, atol=1e-5)
    verl_F.entropy_from_logits(logits / 0.7).sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape and x.grad.dtype == x.dtype
    assert wt.grad is not None and wt.grad.shape == wt.shape and wt.grad.dtype == wt.dtype


@pytest.mark.parametrize("fp32_logits", [False, True])
@pytest.mark.parametrize("grad_enabled", [True, False])
@pytest.mark.parametrize("calculate_entropy", [False, True])
def test_prepare_model_outputs_takes_log_probs_from_the_fused_kernel_on_every_pass(
    calculate_entropy, grad_enabled, fp32_logits
):
    """With the fused LM head, log-probs come from the fused kernel also when entropy is requested.

    The reference, old-log-prob (entropy) and update passes then compute log-probs the same way, so an on-policy
    PPO ratio is exactly 1. Entropy honors ``fp32_logits`` on both the chunked no-grad and differentiated paths.
    """
    import verl.utils.tensor.torch_functional as verl_F
    from verl_hardware_plugin.accelerators.tpu.engines import torchtitan_tpu
    from verl_hardware_plugin.accelerators.tpu.options import TPUEngineOptions

    seq_lens, hidden_dim, vocab = [3, 5], 4, 6
    total = sum(seq_lens)
    hidden = torch.randn(1, total, hidden_dim).bfloat16()
    weight_t = torch.randn(hidden_dim, vocab).bfloat16()
    labels = torch.randint(0, vocab, (1, total))
    fused_values = torch.full((total,), -0.25)

    engine = object.__new__(torchtitan_tpu.TorchTitanTPUEngineWithLMHead)
    engine.parallel_dims = SimpleNamespace(tp_enabled=False, cp_enabled=False)
    engine.engine_config = SimpleNamespace(entropy_checkpointing=False, entropy_from_logits_with_chunking=False)
    engine.compute_entropy_from_logits = verl_F.entropy_from_logits
    engine._tpu_options = TPUEngineOptions(fp32_logits=fp32_logits)

    micro_batch = TensorDict(
        {
            "input_ids": torch.nested.as_nested_tensor(
                [torch.zeros(n, dtype=torch.int64) for n in seq_lens], layout=torch.jagged
            )
        },
        batch_size=[len(seq_lens)],
    )
    tu.assign_non_tensor(micro_batch, use_remove_padding=True, calculate_entropy=calculate_entropy, temperature=1.0)

    with (
        mock.patch.object(torchtitan_tpu, "fused_linear_logprobs_tpu", return_value=fused_values) as fused,
        mock.patch.object(
            torchtitan_tpu, "chunked_entropy_from_hidden_tpu", wraps=torchtitan_tpu.chunked_entropy_from_hidden_tpu
        ) as chunked_entropy,
        mock.patch.object(
            torchtitan_tpu, "fp32_logits_matmul_tpu", wraps=torchtitan_tpu.fp32_logits_matmul_tpu
        ) as fp32_matmul,
        torch.set_grad_enabled(grad_enabled),
    ):
        output = engine.prepare_model_outputs((hidden, weight_t), {"labels": labels}, micro_batch)

    fused.assert_called_once()
    # Without gradient (old log-probs) the entropy is computed in token chunks, never from the full logits.
    assert chunked_entropy.called == (calculate_entropy and not grad_enabled)
    if calculate_entropy and not grad_enabled:
        assert chunked_entropy.call_args.kwargs.get("fp32_logits") is fp32_logits
    assert fp32_matmul.called == (calculate_entropy and grad_enabled and fp32_logits)
    torch.testing.assert_close(output["log_probs"].values(), fused_values)
    if calculate_entropy:
        if fp32_logits:
            expected_entropy = verl_F.entropy_from_logits(hidden.squeeze(0).float() @ weight_t.float())
        else:
            expected_entropy = verl_F.entropy_from_logits((hidden.squeeze(0) @ weight_t).float())
        torch.testing.assert_close(output["entropy"].values(), expected_entropy)
    else:
        assert "entropy" not in output


def test_offload_and_reload_tpu_model_reuses_cached_cpu_copy_for_frozen_models(tmp_path):
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor, Shard, init_device_mesh

    from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import move_tpu_params_

    owns_group = not dist.is_initialized()
    if owns_group:
        dist.init_process_group("gloo", init_method=f"file://{tmp_path}/pg", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        model = torch.nn.Linear(4, 3, bias=False)
        local = model.weight.detach().clone()
        model.weight = torch.nn.Parameter(DTensor.from_local(local, mesh, [Shard(0)]), requires_grad=False)
        weight = model.weight

        # First offload of a frozen model caches the host shard on the parameter.
        move_tpu_params_(model, "cpu", cache_cpu_copy=True)
        cached = weight._tpu_cpu_offload_tensor
        assert weight._local_tensor is cached

        # "meta" stands in for the TPU: the reload swaps the local shard in place, keeping the DTensor and its mesh.
        move_tpu_params_(model, "meta")
        assert model.weight is weight
        assert weight._local_tensor.device.type == "meta"
        assert weight.device_mesh is mesh

        # Offloading again reuses the cached host shard (a device-to-host copy from "meta" would raise).
        move_tpu_params_(model, "cpu", cache_cpu_copy=True)
        assert weight._local_tensor is cached
        assert torch.equal(weight._local_tensor, local)
    finally:
        if owns_group:
            dist.destroy_process_group()


def test_compute_tpu_logprobs_chunked_matches_naive_and_propagates_grad():
    from verl.utils.tensor.torch_functional import logprobs_from_logits_naive
    from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import compute_tpu_logprobs_chunked

    torch.manual_seed(0)
    logits_ref = torch.randn(1, 20, 32, dtype=torch.bfloat16, requires_grad=True)
    logits_chk = logits_ref.detach().clone().requires_grad_(True)
    labels = torch.randint(0, 32, (20,), dtype=torch.int64)

    lp_ref = logprobs_from_logits_naive((logits_ref.squeeze(0) / 1.25).float(), labels)
    lp_chk = compute_tpu_logprobs_chunked(logits_chk, labels, temperature=1.25, chunk_size=7)

    assert torch.allclose(lp_ref, lp_chk, atol=1e-3, rtol=1e-3)
    grad_out = torch.randn_like(lp_ref)
    lp_ref.backward(grad_out)
    lp_chk.backward(grad_out)
    assert logits_ref.grad is not None and logits_chk.grad is not None
    assert torch.allclose(logits_ref.grad, logits_chk.grad, atol=1e-3, rtol=1e-3)


def test_install_sync_dtensor_redistribute_for_tpu_forces_sync_only_in_eager():
    import torch.distributed.tensor._api as dt_api
    import torch.distributed.tensor._dispatch as dt_disp
    import torch.distributed.tensor._redistribute as redist_mod

    from verl_hardware_plugin.accelerators.tpu.engines import tpu_utils

    seen = []

    def _fake_rlt(local_tensor, current_spec, target_spec, *, async_op=False, **kwargs):
        seen.append(async_op)
        return local_tensor

    with (
        mock.patch.object(redist_mod, "redistribute_local_tensor", _fake_rlt),
        mock.patch.object(dt_api, "redistribute_local_tensor", _fake_rlt),
        mock.patch.object(dt_disp, "redistribute_local_tensor", _fake_rlt),
        mock.patch.object(tpu_utils, "_SYNC_DTENSOR_REDISTRIBUTE_PATCHED", False),
    ):
        tpu_utils.install_sync_dtensor_redistribute_for_tpu()
        x = torch.ones(2, 2)
        with mock.patch("torch.compiler.is_compiling", return_value=False):
            redist_mod.redistribute_local_tensor(x, None, None, async_op=True)
        with mock.patch("torch.compiler.is_compiling", return_value=True):
            redist_mod.redistribute_local_tensor(x, None, None, async_op=True)
        assert seen == [False, True]


def test_build_dp_gloo_group_creates_host_gloo_subgroups_when_tp_enabled():
    from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import TorchTitanTPUEngine

    engine = object.__new__(TorchTitanTPUEngine)
    engine.engine_config = SimpleNamespace(
        data_parallel_shard_size=2,
        data_parallel_replicate_size=1,
    )
    engine.parallel_dims = SimpleNamespace(
        pp=1,
        cp=1,
        tp=2,
        _global_meshes={"dataloading": SimpleNamespace(mesh=torch.tensor([[0, 1], [2, 3]]))},
    )
    created_groups = []

    def _fake_new_group(ranks=None, backend=None):
        pg = f"gloo_pg_{tuple(ranks)}"
        created_groups.append((list(ranks), backend, pg))
        return pg

    with (
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch("torch.distributed.get_world_size", return_value=4),
        mock.patch("torch.distributed.get_backend", return_value="cpu:gloo,tpu:tpu_dist"),
        mock.patch("torch.distributed.get_rank", return_value=2),
        mock.patch("torch.distributed.new_group", side_effect=_fake_new_group),
    ):
        my_pg = engine._build_dp_gloo_group()
        assert my_pg == "gloo_pg_(0, 2)"
        assert [(r, b) for r, b, _ in created_groups] == [([0, 2], "gloo"), ([1, 3], "gloo")]
        assert engine._build_dp_gloo_group() == "gloo_pg_(0, 2)"
        assert len(created_groups) == 2


def _trainer_weights_worker(rank: int, world: int, init_file: str) -> None:
    """One trainer rank of ``test_trainer_weights_exports_local_fsdp_shards_or_gathers``."""
    import torch.distributed as dist
    from torch.distributed.tensor import Replicate, Shard, distribute_tensor, init_device_mesh

    from verl_hardware_plugin.accelerators.tpu.engines.weight_export import TrainerWeights, fsdp_dim0_shard

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        mesh = init_device_mesh("cpu", (world,))
        generator = torch.Generator().manual_seed(0)  # the same full tensors on every rank
        full = {
            "a.even": torch.randn(8, 4, generator=generator).to(torch.bfloat16),  # bf16 already: .to() is a no-op
            "b.uneven": torch.randn(5, 4, generator=generator),
            "c.cols": torch.randn(4, 6, generator=generator),
            "d.replicated": torch.randn(4, generator=generator),
            "e.plain": torch.randn(3, generator=generator),
            "f.norm": torch.randn(8, generator=generator),  # 1-D: always exported whole
            "model.embed_tokens.weight": torch.randn(6, 4, generator=generator),
        }
        full["lm_head.weight"] = full["model.embed_tokens.weight"]
        stack = torch.randn(2, 3, 4, generator=generator)
        placements = {
            "a.even": Shard(0),
            "b.uneven": Shard(0),
            "c.cols": Shard(1),
            "d.replicated": Replicate(),
            "f.norm": Shard(0),
        }
        placements["model.embed_tokens.weight"] = Shard(0)
        params = {name: distribute_tensor(full[name], mesh, [p]) for name, p in placements.items()}
        params["e.plain"] = full["e.plain"]
        params["lm_head.weight"] = params["model.embed_tokens.weight"]  # tied: one DTensor under two names
        stack_dt = distribute_tensor(stack, mesh, [Shard(0)])

        assert fsdp_dim0_shard(params["a.even"]) == (world, rank)
        for name in ("b.uneven", "c.cols", "d.replicated", "e.plain", "f.norm"):
            assert fsdp_dim0_shard(params[name]) is None, name

        def weights() -> TrainerWeights:
            return TrainerWeights(dict(params), [(stack_dt, [("x.0", (3, 4)), ("x.1", (3, 4))])], "cpu")

        local_names = {"a.even", "model.embed_tokens.weight", "lm_head.weight"}
        exported = list(weights().local_shards())
        assert [name for name, _, _ in exported] == [*params, "x.0", "x.1"]
        for name, tensor, shard in exported:
            assert tensor.dtype == torch.bfloat16, name
            expected = (stack[int(name[-1])] if name.startswith("x.") else full[name]).to(torch.bfloat16)
            if name in local_names:
                assert shard == (world, rank), name
                assert torch.equal(tensor, expected.chunk(world, dim=0)[rank]), name
            else:
                assert shard is None, name
                assert torch.equal(tensor, expected), name
        # The exported block is a copy: an optimizer step after the export must not change what is sent.
        assert exported[0][1].data_ptr() != params["a.even"].to_local().data_ptr()

        # Single use: the parameters are released as they are exported.
        once = weights()
        list(once.local_shards())
        try:
            list(once)
            raise AssertionError("a second export must raise")
        except RuntimeError as e:
            assert "only be exported once" in str(e)

        # The dense parameters may come as several dicts (one per layer), consumed lazily; same export.
        names = list(params)
        chunks = iter([{n: params[n] for n in names[:2]}, {n: params[n] for n in names[2:]}])
        chunked = list(TrainerWeights(chunks, [(stack_dt, [("x.0", (3, 4)), ("x.1", (3, 4))])], "cpu").local_shards())
        assert [(n, s) for n, _, s in chunked] == [(n, s) for n, _, s in exported]
        for (name, tensor, _), (_, ref, _) in zip(chunked, exported, strict=True):
            assert torch.equal(tensor, ref), name

        gathered = list(weights())  # plain iteration: every tensor full, as verl expects
        assert [name for name, _ in gathered] == [*params, "x.0", "x.1"]
        for name, tensor in gathered:
            expected = (stack[int(name[-1])] if name.startswith("x.") else full[name]).to(torch.bfloat16)
            assert torch.equal(tensor, expected), name
    finally:
        dist.destroy_process_group()


def test_trainer_weights_exports_local_fsdp_shards_or_gathers(tmp_path):
    """``local_shards()`` keeps even dim-0 FSDP shards local and gathers the rest; iteration gathers everything."""
    torch.multiprocessing.start_processes(
        _trainer_weights_worker, args=(2, str(tmp_path / "pg")), nprocs=2, join=True, start_method="fork"
    )


def _expert_stacks_worker(rank: int, world: int, init_file: str) -> None:
    """One trainer rank of ``test_trainer_weights_sends_expert_stacks_locally_or_gathers``."""
    import torch.distributed as dist
    from torch.distributed.tensor import Replicate, Shard, distribute_tensor, init_device_mesh

    from verl_hardware_plugin.accelerators.tpu.engines.weight_export import TrainerWeights
    from verl_hardware_plugin.accelerators.tpu.rollout.qwen3_moe_layout import expert_stack_wire_name

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        mesh = init_device_mesh("cpu", (world,))
        generator = torch.Generator().manual_seed(0)  # the same full stacks on every rank
        # layer -> (experts, placement): whole experts per rank; torchtitan's dim-1 expert sharding (FSDP degree above
        # the expert count, torchtitan 73ebc5f2); an uneven expert split; replicated.
        layouts = {0: (4, Shard(0)), 1: (4, Shard(1)), 2: (3, Shard(0)), 3: (4, Replicate())}
        stacks, full = [], {}
        for layer, (num_experts, placement) in layouts.items():
            stack = torch.randn(num_experts, 6, 4, generator=generator)
            slots = [(f"model.layers.{layer}.mlp.experts.{e}.gate_proj.weight", (6, 4)) for e in range(num_experts)]
            stacks.append((distribute_tensor(stack, mesh, [placement]), slots))
            full[layer] = stack

        def weights() -> TrainerWeights:
            return TrainerWeights({}, list(stacks), "cpu", expert_stack_wire=expert_stack_wire_name)

        exported = list(weights().local_shards())
        assert [name for name, _, _ in exported] == [
            f"model.layers.{layer}.mlp.experts.gate_proj.weight" for layer in layouts
        ]
        for layer, (name, tensor, shard) in enumerate(exported):
            stack = full[layer].to(torch.bfloat16)
            assert tensor.dtype == torch.bfloat16 and tensor.ndim == 3, name
            if layer == 0:  # a dim-0 block of whole experts of the 3-D stack: no gather
                assert shard == (world, rank), name
                assert tensor._base is None, name  # a copy in its own buffer, as tpu-sync needs
                assert torch.equal(tensor, stack.chunk(world, dim=0)[rank]), name
            else:  # gathered (or already whole) and sent full
                assert shard is None, name
                assert torch.equal(tensor, stack), name

        gathered = dict(weights())  # plain iteration keeps one HF tensor per expert
        assert len(gathered) == sum(n for n, _ in layouts.values())
        assert torch.equal(gathered["model.layers.1.mlp.experts.3.gate_proj.weight"], full[1][3].to(torch.bfloat16))
    finally:
        dist.destroy_process_group()


def test_trainer_weights_sends_expert_stacks_locally_or_gathers(tmp_path):
    """Expert stacks go out as 3-D tensors: whole-expert dim-0 FSDP shards locally, every other layout gathered."""
    torch.multiprocessing.start_processes(
        _expert_stacks_worker, args=(2, str(tmp_path / "pg")), nprocs=2, join=True, start_method="fork"
    )


def test_install_tpu_attention_keeps_cp_wrappers():
    """CP inner attentions keep their communication and take the TPU attention as their local attention."""

    class _DummyCPInnerAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.window_size = (256, 0)

        def set_local_attention(self, fn):
            self._local_attn_override = fn

    class _DummyAttnBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner_attention = _DummyCPInnerAttn()

    fake_modules = _fake_torchtitan_modules()
    SplashAttention = fake_modules["torchtitan.experiments.tpu.kernels.splash_attention"].SplashAttention
    model = torch.nn.Sequential(_DummyAttnBlock(), _DummyAttnBlock())
    with mock.patch.dict(sys.modules, fake_modules):
        assert install_tpu_attention([model], use_splash=True) == 2
        assert isinstance(model[0].inner_attention, _DummyCPInnerAttn)
        local = model[0].inner_attention._local_attn_override
        assert isinstance(local, SplashAttention) and local.local_window_size == 256
        assert isinstance(local.original_module, TPUVarlenAttention)
        assert install_tpu_attention([model], use_splash=True) == 0

    model_dense = torch.nn.Sequential(_DummyAttnBlock())
    assert install_tpu_attention([model_dense], use_splash=False) == 1
    assert isinstance(model_dense[0].inner_attention._local_attn_override, TPUVarlenAttention)
    assert install_tpu_attention([model_dense], use_splash=False) == 0


def test_kv_all_gather_cp_keeps_torchtitan_reference_attention():
    """KV all-gather CP uses torchtitan's local_forward (Q shorter than K/V), not TPUVarlenAttention."""
    fake_modules = _fake_torchtitan_modules()
    KVAllGatherCP = fake_modules["torchtitan.experiments.tpu.cp_attention"].KVAllGatherCPInnerAttention

    class _AttnBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner_attention = KVAllGatherCP()

    model = torch.nn.Sequential(_AttnBlock())
    with mock.patch.dict(sys.modules, fake_modules):
        # Dense path: nothing to replace, the CP inner attention keeps its own local_forward.
        assert install_tpu_attention([model], use_splash=False) == 0
        assert not hasattr(model[0].inner_attention, "_local_attn_override")
        # Splash path: the kernel falls back to torchtitan's local_forward.
        assert install_tpu_attention([model], use_splash=True) == 1
    assert model[0].inner_attention._local_attn_override.original_module == model[0].inner_attention.local_forward


def test_cp_bucket_size_and_token_count():
    # Sequence bucket size aligns to 2 * cp_size when needed
    cfg_cp3 = SimpleNamespace(pad_to_length=True, pad_to_length_bucket=256, context_parallel_size=3)
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("VERL_TPU_SEQ_BUCKET_SIZE", None)
        assert get_tpu_seq_bucket_size(cfg_cp3) == 768

    # Under all_gather CP, bucket aligns to 128 * cp_size so local Q shard (S // cp_size) is a multiple of 128
    cfg_ag_cp4 = SimpleNamespace(
        pad_to_length=False,
        pad_to_length_bucket=256,
        context_parallel_size=4,
        engine_kwargs={"tpu": {"context_parallel_strategy": "all_gather"}},
    )
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("VERL_TPU_SEQ_BUCKET_SIZE", None)
        assert get_tpu_seq_bucket_size(cfg_ag_cp4) == 512

    # compute_global_batch_num_tokens divides by tp_size * cp_size when distributed is initialized
    data = TensorDict({"loss_mask": torch.ones(4, 10, dtype=torch.int64)}, batch_size=[4])
    with (
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch("torch.distributed.all_reduce", side_effect=lambda t, op=None: t.mul_(4)),
    ):
        assert compute_global_batch_num_tokens(data, None, tp_size=1, cp_size=2) == 80


def _fake_cp_modules(
    calls: list, *, inner_attention=None, layer_modules: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """``sys.modules`` fakes of the torchtitan CP API ``_enable_context_parallel`` imports.

    ``ContextParallelTransform`` / ``transform_model_config_`` / the cp_attention helpers record into ``calls``;
    ``layer_modules`` adds more fake modules (e.g. a GatedDeltaNet layer and its CP transform).
    """

    class _ContextParallelTransform:
        def __init__(self, inner_attention):
            self.inner_attention = inner_attention

    def _transform_model_config_(model, transforms):
        calls.append(("transform", list(transforms)))
        return model

    fake_transform = SimpleNamespace(
        ContextParallelTransform=_ContextParallelTransform, transform_model_config_=_transform_model_config_
    )
    fake_cp_attention = SimpleNamespace(
        install_tpu_cp_patches=lambda: calls.append("patches"),
        tpu_cp_inner_attention=lambda base, strat: calls.append(("inner", base, strat)) or (inner_attention or base),
        tpu_cp_load_balancer=lambda strat: "headtail" if strat == "all_gather" else None,
        validate_tpu_context_parallel=lambda model, parallelism: calls.append(
            ("validate", parallelism.context_parallel_load_balancer)
        ),
    )
    return {
        "torchtitan": SimpleNamespace(),
        "torchtitan.config": SimpleNamespace(transform=fake_transform),
        "torchtitan.config.transform": fake_transform,
        "torchtitan.experiments": SimpleNamespace(),
        "torchtitan.experiments.tpu": SimpleNamespace(cp_attention=fake_cp_attention),
        "torchtitan.experiments.tpu.cp_attention": fake_cp_attention,
        **(layer_modules or {}),
    }


def _cp_engine(strategy: str, **tpu_options: Any) -> SimpleNamespace:
    return SimpleNamespace(
        engine_config=SimpleNamespace(engine_kwargs={"tpu": {"context_parallel_strategy": strategy, **tpu_options}}),
        _use_splash_attention=True,
    )


def _cp_parallelism() -> SimpleNamespace:
    return SimpleNamespace(context_parallel_degree=2, context_parallel_load_balancer="headtail")


_GDN_LAYER_MODULE = "torchtitan.models.qwen3_5.gdn"
_GDN_CP_MODULE = "torchtitan.experiments.tpu.qwen3_5.cp_gated_delta"


def _fake_gdn_layer_module() -> types.ModuleType:
    """A fake ``torchtitan.models.qwen3_5.gdn`` with a ``GatedDeltaNet.Config`` layer config type."""
    module = types.ModuleType(_GDN_LAYER_MODULE)

    class GatedDeltaNet:
        class Config:
            pass

    module.GatedDeltaNet = GatedDeltaNet
    return module


def _model_with_layers(layer_config_cls: Optional[type] = None, n_layers: int = 0) -> SimpleNamespace:
    """A model config whose ``traverse(cls)`` yields ``n_layers`` instances of ``layer_config_cls``."""

    def traverse(cls):
        if cls is layer_config_cls:
            return [(f"layers.{i}.linear_attn", cls(), None, None) for i in range(n_layers)]
        return []

    return SimpleNamespace(first_full_attention_backend=SimpleNamespace(_owner=object), traverse=traverse)


def _fake_gdn_cp_module(*, with_options: bool) -> types.ModuleType:
    """A fake ``cp_gated_delta`` whose transform is a dataclass like torchtitan's (optionally with the new fields)."""
    module = types.ModuleType(_GDN_CP_MODULE)
    fields: list[Any] = [("load_balancer", Optional[str])]
    if with_options:
        fields += [("strategy", str, dataclasses.field(default="all_to_all")), ("reduce_dtype", str, "float32")]
    module.GatedDeltaNetContextParallelTransform = dataclasses.make_dataclass(
        "GatedDeltaNetContextParallelTransform", fields, kw_only=True
    )
    return module


@pytest.mark.parametrize(
    ("strategy", "expected_lb"),
    [("all_gather", "headtail"), ("ulysses", None)],
)
def test_enable_context_parallel_follows_torchtitan_cp_recipe(strategy, expected_lb):
    """Sets the load balancer, applies ContextParallelTransform, validates, patches."""

    class _SDPA:
        pass

    class _CPSDPA:
        pass

    calls: list = []
    model = SimpleNamespace(first_full_attention_backend=SimpleNamespace(_owner=_SDPA))
    parallelism = _cp_parallelism()
    with mock.patch.dict(sys.modules, _fake_cp_modules(calls, inner_attention=_CPSDPA)):
        sys.modules.pop(_GDN_LAYER_MODULE, None)  # a model without GatedDeltaNet layers: traverse is never needed
        TorchTitanTPUEngine._enable_context_parallel(_cp_engine(strategy), parallelism, model)

    assert parallelism.context_parallel_load_balancer == expected_lb
    assert [c if c[0] != "transform" else ("transform", [t.inner_attention for t in c[1]]) for c in calls] == [
        ("inner", _SDPA, strategy),
        ("transform", [_CPSDPA]),
        ("validate", expected_lb),
        "patches",
    ]


@pytest.mark.parametrize(
    ("strategy", "expected_lb"),
    [("all_gather", "headtail"), ("ulysses", None)],
)
def test_enable_context_parallel_adds_gated_delta_net_cp_transform(strategy, expected_lb):
    """A model with GatedDeltaNet layers also gets torchtitan's GDN CP transform, after ContextParallelTransform
    and before validation, with the CP strategy's load balancer (``None`` under Ulysses)."""
    layer_module = _fake_gdn_layer_module()
    calls: list = []
    modules = _fake_cp_modules(
        calls,
        layer_modules={_GDN_LAYER_MODULE: layer_module, _GDN_CP_MODULE: _fake_gdn_cp_module(with_options=False)},
    )
    with mock.patch.dict(sys.modules, modules):
        TorchTitanTPUEngine._enable_context_parallel(
            _cp_engine(strategy), _cp_parallelism(), _model_with_layers(layer_module.GatedDeltaNet.Config, 3)
        )

    assert [c if isinstance(c, str) else c[0] for c in calls] == ["inner", "transform", "validate", "patches"]
    transforms = calls[1][1]
    assert [type(t).__name__ for t in transforms] == [
        "_ContextParallelTransform",
        "GatedDeltaNetContextParallelTransform",
    ]
    assert transforms[1].load_balancer == expected_lb


def test_enable_context_parallel_fails_loudly_without_the_gated_delta_net_cp_transform():
    """A GatedDeltaNet model under CP with a torchtitan that lacks the GDN CP transform raises instead of running
    the recurrence on token shards; nothing is transformed."""
    layer_module = _fake_gdn_layer_module()
    calls: list = []
    with mock.patch.dict(sys.modules, _fake_cp_modules(calls, layer_modules={_GDN_LAYER_MODULE: layer_module})):
        sys.modules.pop(_GDN_CP_MODULE, None)
        sys.modules.pop("torchtitan.experiments.tpu.qwen3_5", None)
        with pytest.raises(RuntimeError, match=r"2 Qwen3\.5 GatedDeltaNet layer\(s\).*torchtitan#201"):
            TorchTitanTPUEngine._enable_context_parallel(
                _cp_engine("all_gather"), _cp_parallelism(), _model_with_layers(layer_module.GatedDeltaNet.Config, 2)
            )
    assert [c[0] for c in calls if not isinstance(c, str)] == ["inner"]


def test_enable_context_parallel_skips_the_gdn_transform_for_models_without_gdn_layers():
    """The GatedDeltaNet module being imported is not enough: a model without its layers gets no GDN transform, so
    an old torchtitan without cp_gated_delta still runs plain attention CP."""
    layer_module = _fake_gdn_layer_module()
    calls: list = []
    with mock.patch.dict(sys.modules, _fake_cp_modules(calls, layer_modules={_GDN_LAYER_MODULE: layer_module})):
        sys.modules.pop(_GDN_CP_MODULE, None)
        TorchTitanTPUEngine._enable_context_parallel(
            _cp_engine("ulysses"), _cp_parallelism(), _model_with_layers(layer_module.GatedDeltaNet.Config, 0)
        )
    assert [type(t).__name__ for t in calls[1][1]] == ["_ContextParallelTransform"]


def test_enable_context_parallel_passes_gdn_options_to_the_transform():
    """engine_kwargs.tpu.context_parallel_gdn_{strategy,reduce_dtype} reach the transform's fields; with a torchtitan
    whose transform lacks them, setting them is an error, and leaving them unset keeps the transform's defaults."""
    layer_module = _fake_gdn_layer_module()
    model = _model_with_layers(layer_module.GatedDeltaNet.Config, 1)
    options = {
        "context_parallel_gdn_strategy": "AllGather_ReduceScatter",
        "context_parallel_gdn_reduce_dtype": "bfloat16",
    }

    calls: list = []
    modules = {_GDN_LAYER_MODULE: layer_module, _GDN_CP_MODULE: _fake_gdn_cp_module(with_options=True)}
    with mock.patch.dict(sys.modules, _fake_cp_modules(calls, layer_modules=modules)):
        TorchTitanTPUEngine._enable_context_parallel(_cp_engine("all_gather", **options), _cp_parallelism(), model)
        gdn = calls[1][1][1]
        assert (gdn.load_balancer, gdn.strategy, gdn.reduce_dtype) == (
            "headtail",
            "allgather_reducescatter",
            "bfloat16",
        )
        calls.clear()
        TorchTitanTPUEngine._enable_context_parallel(_cp_engine("all_gather"), _cp_parallelism(), model)
        gdn = calls[1][1][1]
        assert (gdn.strategy, gdn.reduce_dtype) == ("all_to_all", "float32")

    modules = {_GDN_LAYER_MODULE: layer_module, _GDN_CP_MODULE: _fake_gdn_cp_module(with_options=False)}
    with mock.patch.dict(sys.modules, _fake_cp_modules([], layer_modules=modules)):
        with pytest.raises(ValueError, match="context_parallel_gdn_strategy.*no 'strategy' field"):
            TorchTitanTPUEngine._enable_context_parallel(_cp_engine("all_gather", **options), _cp_parallelism(), model)

    with pytest.raises(ValueError, match="context_parallel_gdn_strategy must be one of"):
        get_tpu_engine_options(SimpleNamespace(engine_kwargs={"tpu": {"context_parallel_gdn_strategy": "ring"}}))
    with pytest.raises(ValueError, match="context_parallel_gdn_reduce_dtype must be one of"):
        get_tpu_engine_options(SimpleNamespace(engine_kwargs={"tpu": {"context_parallel_gdn_reduce_dtype": "fp8"}}))


@pytest.mark.parametrize("strategy", ["all_gather", "ulysses"])
def test_enable_context_parallel_rejects_gdn_row_slots(strategy):
    """Static gdn_row_slot_len does not permute labels before cp_shard or post-gather-unpermute outputs under CP:
    rejected for every context_parallel_strategy when context_parallel_size > 1."""
    layer_module = _fake_gdn_layer_module()
    modules = {_GDN_LAYER_MODULE: layer_module, _GDN_CP_MODULE: _fake_gdn_cp_module(with_options=False)}
    engine = _cp_engine(strategy, gdn_row_slot_len=4096)
    model = _model_with_layers(layer_module.GatedDeltaNet.Config, 1)
    parallelism = _cp_parallelism()
    with mock.patch.dict(sys.modules, _fake_cp_modules([], layer_modules=modules)):
        with pytest.raises(ValueError, match="gdn_row_slot_len is not supported"):
            TorchTitanTPUEngine._enable_context_parallel(engine, parallelism, model)
    assert parallelism.context_parallel_load_balancer == "headtail"  # rejected before the CP setup


def test_cp_layer_module_available_does_not_hide_broken_imports(tmp_path, monkeypatch):
    """Only a missing module (or parent package) counts as unavailable; an ImportError raised inside an existing
    package (a broken dependency) propagates instead of silently disabling the transform."""
    from verl_hardware_plugin.accelerators.tpu.engines.cp_layer_transforms import module_available

    pkg = tmp_path / "cp_broken_pkg_for_test"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("import cp_missing_dependency_for_test  # noqa: F401\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert not module_available("cp_no_such_pkg_for_test.cp_gated_delta")
    with pytest.raises(ModuleNotFoundError, match="cp_missing_dependency_for_test"):
        module_available("cp_broken_pkg_for_test.cp_gated_delta")


def test_cp_layer_transform_registry_names_real_torchtitan_paths():
    """The built-in GatedDeltaNet entry points at torchtitan#201's layer config and transform."""
    from verl_hardware_plugin.accelerators.tpu.engines import cp_layer_transforms

    spec = cp_layer_transforms.QWEN3_5_GATED_DELTA_NET
    assert spec in cp_layer_transforms.registered_cp_layer_transforms()
    assert spec.layer_config == "torchtitan.models.qwen3_5.gdn:GatedDeltaNet.Config"
    assert spec.transform == "torchtitan.experiments.tpu.qwen3_5.cp_gated_delta:GatedDeltaNetContextParallelTransform"
    assert set(spec.option_fields) <= {f.name for f in dataclasses.fields(TPUEngineOptions)}
    assert cp_layer_transforms.register_cp_layer_transform(spec) is spec
    assert cp_layer_transforms.registered_cp_layer_transforms().count(spec) == 1


def test_enable_context_parallel_all_gather_requires_splash():
    """KV all-gather CP fails before the model is built when splash is off; torchtitan would refuse it on TPU."""
    from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import TorchTitanTPUEngine

    fake_transform = SimpleNamespace(
        ContextParallelTransform=lambda inner_attention: inner_attention,
        transform_model_config_=lambda model, transforms: model,
    )
    fake_cp_attention = SimpleNamespace(
        install_tpu_cp_patches=lambda: None,
        tpu_cp_inner_attention=lambda base, strat: base,
        tpu_cp_load_balancer=lambda strat: "headtail" if strat == "all_gather" else None,
        validate_tpu_context_parallel=lambda model, parallelism: None,
    )
    model = SimpleNamespace(first_full_attention_backend=SimpleNamespace(_owner=object))
    with mock.patch.dict(
        sys.modules,
        {
            "torchtitan": SimpleNamespace(),
            "torchtitan.config": SimpleNamespace(transform=fake_transform),
            "torchtitan.config.transform": fake_transform,
            "torchtitan.experiments": SimpleNamespace(),
            "torchtitan.experiments.tpu": SimpleNamespace(cp_attention=fake_cp_attention),
            "torchtitan.experiments.tpu.distributed": None,
            "torchtitan.experiments.tpu.distributed.cp_attention": None,
            "torchtitan.experiments.tpu.cp_attention": fake_cp_attention,
        },
    ):
        for strategy, raises in (("all_gather", True), ("ulysses", False)):
            engine = SimpleNamespace(
                engine_config=SimpleNamespace(engine_kwargs={"tpu": {"context_parallel_strategy": strategy}}),
                _use_splash_attention=False,
            )
            parallelism = SimpleNamespace(context_parallel_degree=2, context_parallel_load_balancer="unset")
            if raises:
                with pytest.raises(ValueError, match="needs use_splash_attention=True"):
                    TorchTitanTPUEngine._enable_context_parallel(engine, parallelism, model)
                assert parallelism.context_parallel_load_balancer == "unset"
            else:
                TorchTitanTPUEngine._enable_context_parallel(engine, parallelism, model)
                assert parallelism.context_parallel_load_balancer is None


def test_headtail_restore_indices_cpu_matches_load_balancer():
    from torch.distributed.tensor.experimental._context_parallel._load_balancer import _HeadTailLoadBalancer

    from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import _headtail_restore_indices_cpu

    for seq_len, cp in ((16, 2), (64, 4)):
        expected = _HeadTailLoadBalancer(seq_len, cp, "cpu")._generate_indices(restore=True)[0]
        restore = _headtail_restore_indices_cpu(seq_len, cp)
        assert restore.dtype == torch.int64 and restore.device.type == "cpu"
        assert torch.equal(restore, expected.to(torch.int64))
        # Restoring the head-tail shard order gives back the original token order.
        shard_order = _HeadTailLoadBalancer(seq_len, cp, "cpu")._generate_indices(restore=False)[0]
        tokens = torch.arange(seq_len)
        assert torch.equal(tokens[shard_order].index_select(0, restore), tokens)


def test_gather_context_parallel_headtail_restores_order_with_one_index_tensor_per_shape():
    from verl_hardware_plugin.accelerators.tpu.engines import torchtitan_tpu
    from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import TorchTitanTPUEngine

    cp = 2
    engine = object.__new__(TorchTitanTPUEngine)
    engine.trainer = SimpleNamespace(
        config=SimpleNamespace(parallelism=SimpleNamespace(context_parallel_load_balancer="headtail"))
    )
    engine.parallel_dims = SimpleNamespace(cp=cp)
    engine.get_context_parallel_group = lambda: None
    engine._cp_restore_idx_cache = {}

    def gather(seq_len):
        shard_order = torchtitan_tpu._HeadTailLoadBalancer(seq_len, cp, "cpu")._generate_indices(restore=False)[0]
        return engine._gather_context_parallel(torch.arange(seq_len)[shard_order].float(), seq_len)

    with mock.patch.object(torchtitan_tpu.ContextParallelGather, "apply", side_effect=lambda t, g: t):
        assert torch.equal(gather(16), torch.arange(16).float())
        first = engine._cp_restore_idx_cache[(16, cp, torch.device("cpu"))]
        assert torch.equal(gather(16), torch.arange(16).float())
        assert engine._cp_restore_idx_cache[(16, cp, torch.device("cpu"))] is first  # reused, not rebuilt
        assert torch.equal(gather(32), torch.arange(32).float())
    assert set(engine._cp_restore_idx_cache) == {(16, cp, torch.device("cpu")), (32, cp, torch.device("cpu"))}


def test_cp_restore_indices_uses_non_blocking_transfer():
    from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import TorchTitanTPUEngine

    engine = object.__new__(TorchTitanTPUEngine)
    engine.parallel_dims = SimpleNamespace(cp=2)
    engine._cp_restore_idx_cache = {}

    to_calls = []
    orig_to = torch.Tensor.to

    def spy_to(self, *args, **kwargs):
        if "device" in kwargs:
            to_calls.append((kwargs["device"], kwargs.get("non_blocking", False)))
        return orig_to(self, *args, **kwargs)

    dev = torch.device("cpu")
    with mock.patch.object(torch.Tensor, "to", spy_to):
        idx = engine._cp_restore_indices(16, dev)
        idx_again = engine._cp_restore_indices(16, dev)
    assert idx_again is idx
    assert to_calls == [(dev, True)]


def test_bucket_num_sequences_and_packed_document_budget():
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_model_kernels

    assert [tpu_model_kernels.bucket_num_sequences(n) for n in (0, 1, 2, 3, 4, 5, 8, 9)] == [1, 1, 2, 4, 4, 8, 8, 16]
    # Unchanged document budget: one per sequence plus the padding tail, a power of two, at least the minimum.
    minimum = tpu_model_kernels.MIN_PACKED_DOCUMENT_BUDGET
    assert tpu_model_kernels.packed_document_budget(3) == minimum
    assert tpu_model_kernels.packed_document_budget(minimum) == 2 * minimum
    assert tpu_model_kernels.packed_document_budget(2 * minimum - 1) == 2 * minimum


def _rows_mb(num_seqs):
    ids = torch.nested.as_nested_tensor([torch.zeros(5, dtype=torch.int64)] * num_seqs, layout=torch.jagged)
    return TensorDict({"input_ids": ids, "responses": ids}, batch_size=[num_seqs])


def test_align_micro_batch_shapes_num_seqs_bucketing():
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_utils

    def padded_rows(mbs):
        return [tu.get_non_tensor_data(m, "tpu_padded_num_seqs", None) for m in mbs]

    # Off by default: no row target.
    mbs = [_rows_mb(3), _rows_mb(2)]
    tpu_utils.align_micro_batch_shapes_across_ranks(mbs, bucket_size=16)
    assert padded_rows(mbs) == [None, None]
    # Single process: the mini-batch's largest micro-batch, bucketed, for every micro-batch; at least the static rows.
    tpu_utils.align_micro_batch_shapes_across_ranks(mbs, bucket_size=16, num_seqs_bucketing=True)
    assert padded_rows(mbs) == [4, 4]
    tpu_utils.align_micro_batch_shapes_across_ranks(mbs, bucket_size=16, num_seqs_bucketing=True, static_num_seqs=6)
    assert padded_rows(mbs) == [6, 6]

    # Several ranks: the row count joins the same all-reduce(MAX) as the lengths (one extra trailing entry).
    reduced = []

    def fake_all_reduce(tensor, op=None):
        reduced.append(tensor.tolist())
        other_rank = torch.zeros_like(tensor)
        other_rank[-1] = 5  # another rank's micro-batch holds 5 sequences
        tensor.copy_(torch.maximum(tensor, other_rank))

    with (
        mock.patch.object(torch.distributed, "is_initialized", return_value=True),
        mock.patch.object(torch.distributed, "get_world_size", return_value=2),
        mock.patch.object(torch.distributed, "all_reduce", side_effect=fake_all_reduce),
    ):
        mbs = [_rows_mb(3), _rows_mb(2)]
        tpu_utils.align_micro_batch_shapes_across_ranks(mbs, bucket_size=16, num_seqs_bucketing=True)
        assert len(reduced) == 1 and len(reduced[0]) == 2 * len(mbs) + 1 and reduced[0][-1] == 3
        assert padded_rows(mbs) == [8, 8]
        mbs = [_rows_mb(3), _rows_mb(2)]
        tpu_utils.align_micro_batch_num_seqs(mbs, static_num_seqs=0)
        assert reduced[-1] == [3] and padded_rows(mbs) == [8, 8]


class _RecordingEngine:
    """Records what ``forward_backward_batch`` hands each micro-batch's ``forward_step``."""

    def __init__(self):
        self.calls = []

    def __call__(self, micro_batch, loss_function, forward_only, loss_scalars=None):
        self.calls.append(
            (
                int(micro_batch.batch_size[0]),
                tu.get_non_tensor_data(micro_batch, "tpu_padded_num_seqs", None),
                loss_scalars,
            )
        )
        return torch.tensor(0.0), {"loss": 0.0, "metrics": {}, "model_output": {}}


def _fwd_bwd_engine(tpu_kwargs, *, simple_fsdp=False):
    from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import TorchTitanTPUEngineWithLMHead

    engine = object.__new__(TorchTitanTPUEngineWithLMHead)
    engine.engine_config = SimpleNamespace(
        tensor_parallel_size=1, context_parallel_size=1, engine_kwargs={"tpu": tpu_kwargs}, seq_bucket_size=None
    )
    engine.get_data_parallel_group = lambda: None
    engine.get_data_parallel_size = lambda: 1
    engine._use_simple_fsdp = simple_fsdp
    engine.parallel_dims = SimpleNamespace(cp_enabled=False)
    engine._tpu_kernels = frozenset()
    engine._tpu_eager_mode = None
    engine.trainer = SimpleNamespace(train_context=nullcontext)
    engine.forward_step = _RecordingEngine()
    return engine


@pytest.mark.parametrize("simple_fsdp", [False, True])
@pytest.mark.parametrize(
    "loss_mode,tpu_kwargs,on_tpu,expected_rows",
    [
        ("vanilla", {}, True, 4),  # default on TPU: bucketed rows and a 0-D device batch_num_tokens
        ("vanilla", {"static_micro_batch_num_seqs": 6}, True, 6),
        ("vanilla", {"loss_row_bucketing": False}, True, None),  # opt-out
        ("geo_mean", {}, True, None),  # pad rows would rescale geo_mean
        ("vanilla", {}, False, 4),  # off TPU: rows still bucketed, batch_num_tokens stays a host number
    ],
)
def test_forward_backward_batch_row_bucketing_and_loss_scalars(
    simple_fsdp, loss_mode, tpu_kwargs, on_tpu, expected_rows
):
    from verl.workers.config import ActorConfig
    from verl.workers.config.actor import PolicyLossConfig
    from verl.workers.utils.losses import ppo_loss
    from verl_hardware_plugin.accelerators.tpu.engines import torchtitan_tpu
    from verl_hardware_plugin.accelerators.tpu.losses import loss_inputs

    config = ActorConfig(
        strategy="fsdp", rollout_n=1, ppo_micro_batch_size_per_gpu=4, policy_loss=PolicyLossConfig(loss_mode=loss_mode)
    )
    loss_fn = functools.partial(ppo_loss, config=config)
    data = TensorDict({"loss_mask": torch.ones(5, 4, dtype=torch.int64)}, batch_size=[5])
    micro_batches = [_rows_mb(3), _rows_mb(2)]
    engine = _fwd_bwd_engine(tpu_kwargs, simple_fsdp=simple_fsdp)
    with (
        mock.patch.object(torchtitan_tpu, "prepare_micro_batches", return_value=(micro_batches, None)),
        mock.patch.object(torchtitan_tpu, "postprocess_batch_func", side_effect=lambda output_lst, **kw: output_lst),
        mock.patch.object(torchtitan_tpu, "get_device_id", return_value=torch.device("cpu")),
        mock.patch.object(loss_inputs, "accelerator_is_tpu", return_value=on_tpu),
    ):
        engine.forward_backward_batch(data, loss_fn, forward_only=True)
    calls = engine.forward_step.calls
    assert [(rows, padded) for rows, padded, _ in calls] == [(3, expected_rows), (2, expected_rows)]
    scalars = calls[0][2]
    assert all(call[2] is scalars for call in calls)  # computed once per mini-batch
    if on_tpu:
        assert set(scalars) == {"batch_num_tokens"}
        assert scalars["batch_num_tokens"].shape == torch.Size([]) and float(scalars["batch_num_tokens"]) == 20.0
    else:
        assert scalars == {}


def test_cp_attention_owner_dispatches_to_inner_attention_cp_shard():
    from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import TorchTitanTPUEngine

    class _CPAttention:
        @classmethod
        def cp_shard(cls, input_dict, input_shardings, cp_mesh, load_balancer_type, ptrr_mask_key):
            return input_dict

    def _engine(inner_attention):
        model = SimpleNamespace(first_full_attention_backend=inner_attention)
        return SimpleNamespace(config=SimpleNamespace(model_spec=SimpleNamespace(model=model)))

    cp_inner = SimpleNamespace(_owner=_CPAttention)
    assert TorchTitanTPUEngine._cp_attention_owner(_engine(cp_inner)) is _CPAttention

    # A non-CP inner attention means _enable_context_parallel did not run: fail loudly
    # instead of falling back to sharding that ignores the CP strategy.
    plain_inner = SimpleNamespace(_owner=object)
    with pytest.raises(RuntimeError, match="has no cp_shard"):
        TorchTitanTPUEngine._cp_attention_owner(_engine(plain_inner))


def test_chunked_optimizer_step_matches_unchunked_adamw():
    """Chunked ``optimizer_step`` produces the exact same grad_norm and parameter updates as un-chunked AdamW."""
    from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import (
        TorchTitanTPUEngine,
        _partition_params_into_chunks,
    )

    torch.manual_seed(0)
    names = ["tok_embeddings.weight"] + [f"layers.{i}.wq.weight" for i in range(8)] + ["norm.weight"]
    params_a = [torch.nn.Parameter(torch.randn(4, 4)) for _ in names]
    params_b = [torch.nn.Parameter(p.detach().clone()) for p in params_a]
    for pa, pb in zip(params_a, params_b, strict=True):
        g = torch.randn_like(pa) * 2.0
        pa.grad = g.clone()
        pb.grad = g.clone()

    chunks = _partition_params_into_chunks(params_a, names, layers_per_chunk=4)
    # 2 four-layer chunks (layers 0..3, layers 4..7) + 1 non-layer chunk (tok_embeddings, norm)
    assert [len(c) for c in chunks] == [4, 4, 2]

    opt_a = torch.optim.AdamW([{"params": params_a, "param_names": names, "lr": 1e-2, "foreach": True}])
    opt_b = torch.optim.AdamW([{"params": params_b, "param_names": names, "lr": 1e-2, "foreach": True}])

    ref_norm = torch.nn.utils.clip_grad_norm_(params_b, max_norm=1.0, foreach=False).item()
    opt_b.step()

    fake_engine = SimpleNamespace(
        _tpu_eager_mode=None,
        module=[SimpleNamespace(named_parameters=lambda: list(zip(names, params_a, strict=True)))],
        optimizer=SimpleNamespace(optimizers=[opt_a], zero_grad=opt_a.zero_grad),
        parallel_dims=SimpleNamespace(ep_enabled=False, get_optional_mesh=lambda _: None),
        config=SimpleNamespace(training=SimpleNamespace(max_norm=1.0)),
    )
    for helper in ("_optimizer_param_chunks", "_chunked_grad_norm", "_chunked_clip_and_step"):
        setattr(fake_engine, helper, getattr(TorchTitanTPUEngine, helper).__get__(fake_engine))
    chunked_norm = TorchTitanTPUEngine.optimizer_step(fake_engine)
    assert chunked_norm == pytest.approx(ref_norm, rel=1e-6, abs=1e-6)
    for pa, pb in zip(params_a, params_b, strict=True):
        torch.testing.assert_close(pa, pb, rtol=1e-6, atol=1e-6)
        assert pa.grad is None
    assert opt_a.param_groups[0]["params"] == params_a


def test_optimizer_step_skips_frozen_params():
    """``frozen_param_regex`` parameters stay unchanged and are left out of the gradient norm."""
    from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import TorchTitanTPUEngine

    gen = torch.Generator().manual_seed(0)
    names = [f"layers.{i}.moe.router.gate.weight" for i in range(2)] + [f"layers.{i}.wq.weight" for i in range(2)]
    params_a = [torch.nn.Parameter(torch.randn(4, 4, generator=gen)) for _ in names]
    params_b = [torch.nn.Parameter(p.detach().clone()) for p in params_a[2:]]
    for i, pa in enumerate(params_a):
        pa.grad = torch.randn(4, 4, generator=gen)
        if i >= 2:
            params_b[i - 2].grad = pa.grad.clone()
    frozen_before = [p.detach().clone() for p in params_a[:2]]

    opt_a = torch.optim.AdamW([{"params": params_a, "param_names": names, "lr": 1e-2}])
    opt_b = torch.optim.AdamW([{"params": params_b, "lr": 1e-2}])
    ref_norm = torch.nn.utils.clip_grad_norm_(params_b, max_norm=1.0, foreach=False).item()
    opt_b.step()

    fake_engine = SimpleNamespace(
        _tpu_eager_mode=None,
        _frozen_params=params_a[:2],
        module=[SimpleNamespace(named_parameters=lambda: list(zip(names, params_a, strict=True)))],
        optimizer=SimpleNamespace(optimizers=[opt_a], zero_grad=opt_a.zero_grad),
        parallel_dims=SimpleNamespace(ep_enabled=False, get_optional_mesh=lambda _: None),
        config=SimpleNamespace(training=SimpleNamespace(max_norm=1.0)),
    )
    for helper in ("_optimizer_param_chunks", "_chunked_grad_norm", "_chunked_clip_and_step"):
        setattr(fake_engine, helper, getattr(TorchTitanTPUEngine, helper).__get__(fake_engine))
    assert TorchTitanTPUEngine.optimizer_step(fake_engine) == pytest.approx(ref_norm, rel=1e-6)
    for p, before in zip(params_a[:2], frozen_before, strict=True):
        torch.testing.assert_close(p.detach(), before, rtol=0, atol=0)
    for pa, pb in zip(params_a[2:], params_b, strict=True):
        torch.testing.assert_close(pa, pb, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("host_offload", [False, True])
def test_chunked_optimizer_step_fp32_master(host_offload):
    """``fp32_master``: bf16 params follow an FP32 AdamW run (cast to bf16) and keep tiny updates bf16 alone loses."""
    from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import TorchTitanTPUEngine
    from verl_hardware_plugin.accelerators.tpu.options import TPUEngineOptions

    torch.manual_seed(0)
    names = [f"layers.{i}.wq.weight" for i in range(6)] + ["norm.weight"]
    ref = [torch.nn.Parameter(torch.randn(8, 8)) for _ in names]
    params = [torch.nn.Parameter(p.detach().to(torch.bfloat16)) for p in ref]
    for p in ref:  # the reference starts from the same (bf16-representable) weights
        p.data.copy_(p.data.to(torch.bfloat16).float())
    lr = 1e-6  # ~3 orders of magnitude below a bf16 ulp of these weights
    opt_ref = torch.optim.AdamW([{"params": ref, "lr": lr, "foreach": True}])
    opt = torch.optim.AdamW([{"params": params, "param_names": names, "lr": lr, "foreach": True}])

    fake_engine = SimpleNamespace(
        _tpu_eager_mode=None,
        _tpu_options=TPUEngineOptions(param_dtype="bfloat16", fp32_master=True, optimizer_host_offload=host_offload),
        module=[SimpleNamespace(named_parameters=lambda: list(zip(names, params, strict=True)))],
        optimizer=SimpleNamespace(optimizers=[opt], zero_grad=opt.zero_grad),
        parallel_dims=SimpleNamespace(ep_enabled=False, get_optional_mesh=lambda _: None),
        config=SimpleNamespace(training=SimpleNamespace(max_norm=1e9)),
    )
    for helper in ("_optimizer_param_chunks", "_chunked_grad_norm", "_chunked_clip_and_step"):
        setattr(fake_engine, helper, getattr(TorchTitanTPUEngine, helper).__get__(fake_engine))

    initial = [p.detach().clone() for p in params]
    for _ in range(300):
        for p, r in zip(params, ref, strict=True):
            g = torch.randn_like(r)
            r.grad = g.clone()
            p.grad = g.to(torch.bfloat16)
        opt_ref.step()
        TorchTitanTPUEngine.optimizer_step(fake_engine)
    store = fake_engine._fp32_master_store
    for p, r in zip(params, ref, strict=True):
        assert p.dtype == torch.bfloat16 and p.grad is None
        master, state = store._entries[id(p)]
        assert master.dtype == torch.float32 and state["exp_avg"].dtype == torch.float32
        torch.testing.assert_close(master, r.detach(), rtol=1e-3, atol=1e-6)  # bf16 grads, fp32 everything else
        torch.testing.assert_close(p.detach(), master.to(torch.bfloat16), rtol=0, atol=0)
    # 300 steps x 1e-6 move the masters by ~3e-4, enough to flip some bf16 weights.
    assert any(not torch.equal(p.detach(), i) for p, i in zip(params, initial, strict=True))
    assert opt.state == {} and opt.param_groups[0]["params"] == params


def test_fp32_master_host_offload_cpu_fused_adamw_bitwise_parity_and_buffer_reuse():
    """CPU ``fused=True`` host-offload matches fused FP32 AdamW to 0 ULP, matches device masters, & reuses RAM."""
    from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import (
        TorchTitanTPUEngine,
        _cpu_fused_adamw_supported,
        _move_optimizer_state,
    )
    from verl_hardware_plugin.accelerators.tpu.options import TPUEngineOptions

    # 12 layers -> 3 chunks (> 2 double-buffer slots) + 2 param groups (decayed & non-decayed).
    names_decayed = [f"layers.{i}.wq.weight" for i in range(12)]
    names_nodecay = [f"layers.{i}.norm.weight" for i in range(12)]
    all_names = names_decayed + names_nodecay

    def _build(host_offload: bool):
        gen = torch.Generator().manual_seed(42)
        p_dec = [torch.nn.Parameter(torch.randn(16, 8, generator=gen, dtype=torch.bfloat16)) for _ in names_decayed]
        p_nod = [torch.nn.Parameter(torch.randn(8, generator=gen, dtype=torch.bfloat16)) for _ in names_nodecay]
        all_p = p_dec + p_nod
        opt = torch.optim.AdamW(
            [
                {"params": p_dec, "param_names": names_decayed, "lr": 3e-4, "weight_decay": 0.05, "foreach": True},
                {"params": p_nod, "param_names": names_nodecay, "lr": 1e-4, "weight_decay": 0.0, "foreach": True},
            ]
        )
        eng = SimpleNamespace(
            _tpu_eager_mode=None,
            _tpu_options=TPUEngineOptions(
                param_dtype="bfloat16", fp32_master=True, optimizer_host_offload=host_offload
            ),
            module=[SimpleNamespace(named_parameters=lambda: list(zip(all_names, all_p, strict=True)))],
            optimizer=SimpleNamespace(optimizers=[opt], zero_grad=opt.zero_grad),
            parallel_dims=SimpleNamespace(ep_enabled=False, get_optional_mesh=lambda _: None),
            config=SimpleNamespace(training=SimpleNamespace(max_norm=0.25)),
        )
        for helper in ("_optimizer_param_chunks", "_chunked_grad_norm", "_chunked_clip_and_step"):
            setattr(eng, helper, getattr(TorchTitanTPUEngine, helper).__get__(eng))
        return eng, opt, all_p

    eng_dev, opt_dev, p_dev = _build(host_offload=False)
    eng_cpu, opt_cpu, p_cpu = _build(host_offload=True)

    # Pure FP32 reference using the exact same CPU ``fused`` kernel selection as ``_Fp32Masters`` (0-ULP oracle).
    ref_p = [torch.nn.Parameter(p.detach().to(torch.float32)) for p in p_cpu]
    use_fused = _cpu_fused_adamw_supported()
    opt_ref = torch.optim.AdamW(
        [
            {"params": ref_p[:12], "lr": 3e-4, "weight_decay": 0.05, "fused": use_fused, "foreach": not use_fused},
            {"params": ref_p[12:], "lr": 1e-4, "weight_decay": 0.0, "fused": use_fused, "foreach": not use_fused},
        ]
    )

    master_ptrs_step1: dict[int, tuple[int, int, int]] = {}
    slot_ptrs_step1: tuple[dict, dict] = ({}, {})

    for step in range(1, 9):
        lr_scale = 0.5 + 0.1 * step
        for opt in (opt_dev, opt_cpu, opt_ref):
            opt.param_groups[0]["lr"] = 3e-4 * lr_scale
            opt.param_groups[1]["lr"] = 1e-4 * lr_scale
        g_gen = torch.Generator().manual_seed(1000 + step)
        raw_grads = [torch.randn(pd.shape, generator=g_gen, dtype=torch.bfloat16) for pd in p_dev]
        for pd, pc, g in zip(p_dev, p_cpu, raw_grads, strict=True):
            pd.grad = g.clone()
            pc.grad = g.clone()

        norm_dev = TorchTitanTPUEngine.optimizer_step(eng_dev)
        norm_cpu = TorchTitanTPUEngine.optimizer_step(eng_cpu)
        assert torch.equal(torch.as_tensor(norm_dev), torch.as_tensor(norm_cpu))
        # Apply the exact same bf16 gradient clipping before FP32 cast as ``_Fp32Masters``:
        ref_bf16 = [torch.nn.Parameter(torch.empty_like(g), requires_grad=False) for g in raw_grads]
        for rb, g in zip(ref_bf16, raw_grads, strict=True):
            rb.grad = g.clone()
        torch.nn.utils.clip_grads_with_norm_(
            ref_bf16, 0.25, torch.as_tensor(norm_cpu, dtype=torch.bfloat16), foreach=False
        )
        for pr, rb in zip(ref_p, ref_bf16, strict=True):
            pr.grad = rb.grad.to(torch.float32)
        opt_ref.step()
        opt_ref.zero_grad(set_to_none=True)

        store_cpu = eng_cpu._fp32_master_store
        if step == 1:
            for pc in p_cpu:
                m, st = store_cpu._entries[id(pc)]
                master_ptrs_step1[id(pc)] = (m.data_ptr(), st["exp_avg"].data_ptr(), st["exp_avg_sq"].data_ptr())
            slot_ptrs_step1 = (
                {k: b.data_ptr() for k, b in store_cpu._staging_slots[0].items()},
                {k: b.data_ptr() for k, b in store_cpu._staging_slots[1].items()},
            )

    store_dev = eng_dev._fp32_master_store
    store_cpu = eng_cpu._fp32_master_store
    for pd, pc, pr in zip(p_dev, p_cpu, ref_p, strict=True):
        md, sd = store_dev._entries[id(pd)]
        mc, sc = store_cpu._entries[id(pc)]
        sr = opt_ref.state[pr]
        # Exact 0-ULP bitwise parity against reference fused FP32 AdamW across all CPU ISAs:
        assert torch.equal(mc, pr.detach())
        assert torch.equal(pc.detach(), pr.detach().to(torch.bfloat16))
        assert torch.equal(sc["exp_avg"], sr["exp_avg"])
        assert torch.equal(sc["exp_avg_sq"], sr["exp_avg_sq"])
        # Device ``foreach=True`` vs CPU ``fused=True`` differs only by single-rounding FMA (~1 FP32 ULP):
        torch.testing.assert_close(pc.detach(), pd.detach(), rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(mc, md, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(sc["exp_avg"], sd["exp_avg"], rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(sc["exp_avg_sq"], sd["exp_avg_sq"], rtol=1e-6, atol=1e-7)
        # Zero per-step reallocation of FP32 masters or moments across steps 1..8:
        assert (mc.data_ptr(), sc["exp_avg"].data_ptr(), sc["exp_avg_sq"].data_ptr()) == master_ptrs_step1[id(pc)]

    assert {k: b.data_ptr() for k, b in store_cpu._staging_slots[0].items()} == slot_ptrs_step1[0]
    assert {k: b.data_ptr() for k, b in store_cpu._staging_slots[1].items()} == slot_ptrs_step1[1]

    # Verify ``_move_optimizer_state`` initializes and reuses ``_tpu_pinned_host_state`` cache.
    p_plain = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
    p_plain.grad = torch.ones_like(p_plain)
    opt_plain = torch.optim.AdamW([p_plain], lr=1e-3)
    opt_plain.step()
    _move_optimizer_state(opt_plain, [p_plain], "cpu")
    assert isinstance(opt_plain._tpu_pinned_host_state, dict)


def _fp32_master_host_offload_dtensor_worker(rank: int, world: int, init_file: str) -> None:
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor, init_device_mesh

    from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import TorchTitanTPUEngine
    from verl_hardware_plugin.accelerators.tpu.options import TPUEngineOptions

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        mesh = init_device_mesh("cpu", (world,))

        def _make(host_offload: bool):
            gen = torch.Generator().manual_seed(17)
            params = [
                torch.nn.Parameter(
                    distribute_tensor(torch.randn(8, 4, generator=gen, dtype=torch.bfloat16), mesh, [Shard(0)])
                ),
                torch.nn.Parameter(
                    distribute_tensor(torch.randn(5, 4, generator=gen, dtype=torch.bfloat16), mesh, [Shard(0)])
                ),
                torch.nn.Parameter(
                    distribute_tensor(torch.randn(4, generator=gen, dtype=torch.bfloat16), mesh, [Replicate()])
                ),
            ]
            names = ["layers.0.wq.weight", "layers.4.wo.weight", "norm.weight"]
            opt = torch.optim.AdamW([{"params": params, "param_names": names, "lr": 2e-4, "foreach": True}])
            eng = SimpleNamespace(
                _tpu_eager_mode=None,
                _tpu_options=TPUEngineOptions(
                    param_dtype="bfloat16", fp32_master=True, optimizer_host_offload=host_offload
                ),
                module=[SimpleNamespace(named_parameters=lambda: list(zip(names, params, strict=True)))],
                optimizer=SimpleNamespace(optimizers=[opt], zero_grad=opt.zero_grad),
                parallel_dims=SimpleNamespace(ep_enabled=False, get_optional_mesh=lambda _: None),
                config=SimpleNamespace(training=SimpleNamespace(max_norm=0.5)),
            )
            for helper in ("_optimizer_param_chunks", "_chunked_grad_norm", "_chunked_clip_and_step"):
                setattr(eng, helper, getattr(TorchTitanTPUEngine, helper).__get__(eng))
            return eng, params

        eng_dev, p_dev = _make(host_offload=False)
        eng_cpu, p_cpu = _make(host_offload=True)
        for step in range(1, 5):
            g_gen = torch.Generator().manual_seed(200 + step)
            grads = [
                distribute_tensor(torch.randn(8, 4, generator=g_gen, dtype=torch.bfloat16), mesh, [Shard(0)]),
                distribute_tensor(torch.randn(5, 4, generator=g_gen, dtype=torch.bfloat16), mesh, [Shard(0)]),
                distribute_tensor(torch.randn(4, generator=g_gen, dtype=torch.bfloat16), mesh, [Replicate()]),
            ]
            for pd, pc, g in zip(p_dev, p_cpu, grads, strict=True):
                pd.grad = g
                pc.grad = g.clone()
            TorchTitanTPUEngine.optimizer_step(eng_dev)
            TorchTitanTPUEngine.optimizer_step(eng_cpu)

        for pd, pc in zip(p_dev, p_cpu, strict=True):
            md, sd = eng_dev._fp32_master_store._entries[id(pd)]
            mc, sc = eng_cpu._fp32_master_store._entries[id(pc)]
            assert isinstance(mc, DTensor) and isinstance(sc["exp_avg"], DTensor)
            torch.testing.assert_close(pc._local_tensor, pd._local_tensor, rtol=1e-2, atol=1e-3)
            torch.testing.assert_close(mc._local_tensor, md._local_tensor, rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(sc["exp_avg"]._local_tensor, sd["exp_avg"]._local_tensor, rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(
                sc["exp_avg_sq"]._local_tensor, sd["exp_avg_sq"]._local_tensor, rtol=1e-6, atol=1e-7
            )
    finally:
        dist.destroy_process_group()


def test_fp32_master_host_offload_dtensor_shards(tmp_path):
    """2-rank ``DTensor`` shards match 0-ULP between CPU ``fused=True`` host-offload and device ``fp32_master``."""
    torch.multiprocessing.start_processes(
        _fp32_master_host_offload_dtensor_worker,
        args=(2, str(tmp_path / "pg_dt")),
        nprocs=2,
        join=True,
        start_method="fork",
    )


def test_to_hf_named_param_chunks_converts_one_layer_at_a_time():
    """``get_per_tensor_param`` converts the state dict to HF names one transformer layer at a time, lazily."""
    from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import TorchTitanTPUEngine

    calls = []

    class _Adapter:
        def to_hf(self, sd):
            calls.append(sorted(sd))
            return {f"hf.{k}": v for k, v in sd.items()}

    engine = SimpleNamespace(checkpointer=SimpleNamespace(sd_adapter=_Adapter()))
    engine._to_hf_named_params = lambda params: TorchTitanTPUEngine._to_hf_named_params(engine, params)
    names = [
        "tok_embeddings.weight",
        "layers.0.attn.wq.weight",
        "layers.0.moe.w1",
        "layers.1.attn.wq.weight",
        "layers.10.attn.wq.weight",
        "vision_encoder.layers.0.attn.wq.weight",
        "norm.weight",
    ]
    params = {n: torch.zeros(1) for n in names}
    chunks = TorchTitanTPUEngine._to_hf_named_param_chunks(engine, params)
    assert params == {} and calls == []  # nothing is converted before the export asks for it
    first = next(chunks)
    assert calls == [["norm.weight", "tok_embeddings.weight"]] and set(first) == {
        "hf.norm.weight",
        "hf.tok_embeddings.weight",
    }
    rest = list(chunks)
    assert calls[1:] == [
        ["layers.0.attn.wq.weight", "layers.0.moe.w1"],
        ["layers.1.attn.wq.weight"],
        ["layers.10.attn.wq.weight"],
        ["vision_encoder.layers.0.attn.wq.weight"],
    ]
    assert sum(len(c) for c in rest) == 5


def test_resolve_tpu_model_kernels(monkeypatch):
    """``engine_kwargs.tpu.model_kernels`` selects (or auto-detects from torchtitan) the optional TPU kernels."""
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_model_kernels as kernels_mod

    resolve = kernels_mod.resolve_tpu_model_kernels
    # torchtitan main: no optional kernels, so "auto" (the default) enables none and explicit requests fail.
    monkeypatch.setattr(kernels_mod, "_available_kernels", lambda name: frozenset())
    assert resolve("qwen3_5") == frozenset()
    assert resolve("qwen3_5", "auto") == frozenset()
    assert resolve("qwen3_5", "none") == frozenset()
    with pytest.raises(ValueError, match="not provided by the installed torchtitan"):
        resolve("qwen3_5", "all")

    # An optimized torchtitan build (google-pytorch/torchtitan#73-#80) with Tokamax.
    available = frozenset({"moe", "kda", "lce"})
    monkeypatch.setattr(kernels_mod, "_available_kernels", lambda name: available if name == "qwen3_5" else frozenset())
    assert resolve("qwen3_5") == available
    assert resolve("qwen3_5", "all") == available
    assert resolve("qwen3_5", "none") == frozenset()
    assert resolve("qwen3") == frozenset()
    kernels = resolve("qwen3_5", "moe, lce")
    assert kernels == {"moe", "lce"}
    assert kernels_mod.override_imports(kernels) == []
    lce = {"b_block_size": 1024, "h_block_size": 2048, "v_block_size": 640}
    assert kernels_mod.lce_block_sizes(kernels, hidden_size=2048, vocab_size=248320) == lce
    assert kernels_mod.lce_block_sizes(kernels, hidden_size=2560, vocab_size=248320) == {}
    assert kernels_mod.lce_block_sizes(frozenset(), hidden_size=2048, vocab_size=248320) == {}
    with pytest.raises(ValueError, match="not supported"):
        resolve("qwen3_5", "bogus")


def test_override_imports_gdn_fused_chunk_size(monkeypatch):
    """``engine_kwargs.tpu.gdn_fused_chunk_size`` swaps the KDA override for torchtitan's fused conv1d + GDN one."""
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_model_kernels as kernels_mod

    fake_reg = SimpleNamespace(TOKAMAX_GATED_DELTA_OVERRIDE="kda_override")
    monkeypatch.setattr(kernels_mod, "_qwen3_5_config_registry", lambda: fake_reg)
    with_kda = frozenset({"moe", "kda", "lce"})
    fused = "torchtitan.experiments.tpu.qwen3_5.tokamax_gated_delta.tokamax_fused_gdn_kernel"

    # Default is unchanged: the Mosaic KDA override with kda, nothing without.
    assert kernels_mod.override_imports(with_kda) == ["kda_override"]
    assert kernels_mod.override_imports(with_kda, gdn_fused_chunk_size=None) == ["kda_override"]
    assert kernels_mod.override_imports(frozenset({"moe", "lce"})) == []

    assert kernels_mod.override_imports(with_kda, gdn_fused_chunk_size=64) == [fused]
    assert kernels_mod.override_imports(with_kda, gdn_fused_chunk_size=128) == [f"{fused}_128"]

    # Set without kda (e.g. model_kernels excludes it): fail instead of silently ignoring the option.
    for kernels in (frozenset({"moe", "lce"}), frozenset()):
        with pytest.raises(ValueError, match="gdn_fused_chunk_size=128 replaces the kda kernel"):
            kernels_mod.override_imports(kernels, gdn_fused_chunk_size=128)
    for bad in (32, True):
        with pytest.raises(ValueError, match="gdn_fused_chunk_size must be one of"):
            kernels_mod.override_imports(with_kda, gdn_fused_chunk_size=bad)


def test_moe_override_imports():
    """``engine_kwargs.tpu.moe_*`` become torchtitan's TPU MoE ``override.imports`` entries (torchtitan#282/#283)."""
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_model_kernels as kernels_mod

    dispatcher = "torchtitan.experiments.tpu.components.token_dispatcher"
    assert kernels_mod.moe_override_imports() == []
    off = {"reuse_inverse_perm": False, "bf16_combine": False, "router_vpu_gather_bwd": False}
    assert kernels_mod.moe_override_imports(**off, paired_fused_dinput=None) == []
    assert kernels_mod.moe_override_imports(bf16_combine=True) == [
        (f"{dispatcher}.tpu_moe_dispatch_options", {"reuse_inverse_perm": False, "bf16_combine": True})
    ]
    assert kernels_mod.moe_override_imports(
        reuse_inverse_perm=True, bf16_combine=True, router_vpu_gather_bwd=True, paired_fused_dinput=True
    ) == [
        (f"{dispatcher}.tpu_moe_dispatch_options", {"reuse_inverse_perm": True, "bf16_combine": True}),
        (f"{dispatcher}.tpu_moe_router_vpu_gather_bwd", {"enabled": True}),
        ("torchtitan.experiments.tpu.components.grouped_experts.paired_grouped_mm_fused_dinput", {"enabled": True}),
    ]


@dataclasses.dataclass
class _FakeSplashAttentionKernelConfig:
    """Stand-in for torchtitan's ``SplashAttentionKernelConfig`` (a subset of its fields, torchtitan#281)."""

    use_splash_attention_kernel: bool = False
    sa_block_q: int = 512
    sa_use_tokamax: bool = False
    sa_max_block: Optional[int] = None
    sa_tokamax_num_stacked_q_heads: Optional[int] = None
    use_transposed_bwd: bool = False


def _fake_splash_knob_modules() -> dict[str, types.ModuleType]:
    job_config = types.ModuleType("torchtitan.experiments.tpu.tpu_job_config")
    job_config.SplashAttentionKernelConfig = _FakeSplashAttentionKernelConfig  # type: ignore[attr-defined]
    workarounds = types.ModuleType("torchtitan.experiments.tpu.workarounds")

    def splash_knobs_from_config(sa_config):
        return SimpleNamespace(
            use_tokamax=sa_config.sa_use_tokamax,
            max_block=sa_config.sa_max_block,
            tokamax_num_stacked_q_heads=sa_config.sa_tokamax_num_stacked_q_heads,
            use_transposed_bwd=sa_config.use_transposed_bwd,
        )

    workarounds.splash_knobs_from_config = splash_knobs_from_config  # type: ignore[attr-defined]
    return {job_config.__name__: job_config, workarounds.__name__: workarounds}


class _FakeKnobSplash(torch.nn.Module):
    """torchtitan ``SplashAttention`` with ``knobs`` (torchtitan#281)."""

    def __init__(
        self, is_causal=True, local_window_size=None, original_module=None, auto_block_size=False, knobs=None, **kw
    ):
        super().__init__()
        self.auto_block_size, self.knobs, self.sa_kwargs = auto_block_size, knobs, kw

    def forward(self, q, k, v, **kwargs):
        return q


class _FakeOldSplash(torch.nn.Module):
    """torchtitan ``SplashAttention`` before torchtitan#281: ``**sa_kwargs`` but no ``knobs``."""

    def __init__(self, is_causal=True, local_window_size=None, original_module=None, auto_block_size=False, **kw):
        super().__init__()
        self.auto_block_size, self.sa_kwargs = auto_block_size, kw

    def forward(self, q, k, v, **kwargs):
        return q


def test_build_splash_knobs_from_engine_kwargs():
    """``engine_kwargs.tpu.splash_attention`` -> ``SplashAttentionKernelConfig`` -> ``splash_knobs_from_config``."""
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_utils

    assert tpu_utils.build_splash_knobs(None) is None
    assert tpu_utils.build_splash_knobs({}) is None
    with (
        mock.patch.dict(sys.modules, _fake_splash_knob_modules()),
        mock.patch.object(tpu_utils, "_splash_attention_cls", return_value=_FakeKnobSplash),
    ):
        knobs = tpu_utils.build_splash_knobs({"sa_use_tokamax": True, "sa_tokamax_num_stacked_q_heads": 4})
        assert knobs == SimpleNamespace(
            use_tokamax=True, max_block=None, tokamax_num_stacked_q_heads=4, use_transposed_bwd=False
        )
        with pytest.raises(ValueError, match=r"Unknown engine_kwargs\.tpu\.splash_attention field\(s\) \['sa_bogus'\]"):
            tpu_utils.build_splash_knobs({"sa_use_tokamax": True, "sa_bogus": 1})
        # A SplashAttentionKernelConfig field that only torchtitan's own splash patch reads would be ignored.
        for ignored in ("sa_block_q", "use_splash_attention_kernel"):
            with pytest.raises(ValueError, match=rf"\['{ignored}'\] do not tune the engine's SplashAttention"):
                tpu_utils.build_splash_knobs({ignored: 1024})
    with (
        mock.patch.dict(sys.modules, _fake_splash_knob_modules()),
        mock.patch.object(tpu_utils, "_splash_attention_cls", return_value=_FakeOldSplash),
        pytest.raises(ValueError, match="SplashAttention takes knobs="),
    ):
        tpu_utils.build_splash_knobs({"sa_use_tokamax": True})
    with (
        mock.patch.dict(sys.modules, {"torchtitan.experiments.tpu.workarounds": None}),
        pytest.raises(ValueError, match="torchtitan#281"),
    ):
        tpu_utils.build_splash_knobs({"sa_use_tokamax": True})


def test_tpu_attention_passes_splash_knobs(monkeypatch):
    """SplashKnobs reach every installed SplashAttention; the 1024-tile path follows the knobs, not TT_* env vars."""
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_utils

    monkeypatch.setenv("VERL_TPU_TRAINER_LIBTPU_INIT_ARGS", "--xla_tpu_scoped_vmem_limit_kib=65472")
    # The removed TT_* env knobs no longer change what the engine installs.
    monkeypatch.setenv("TT_SPLASH_USE_TOKAMAX", "1")
    monkeypatch.setenv("TT_SPLASH_MAX_BLOCK", "2048")
    with mock.patch.object(tpu_utils, "_splash_attention_cls", return_value=_FakeKnobSplash):
        plain = tpu_utils._tpu_attention(torch.nn.Identity(), use_splash=True, local_window_size=None)
        assert plain.knobs is None and plain._splash_1024.knobs is None  # 64 MiB VMEM: 1024 tiles

        knobs = SimpleNamespace(use_tokamax=False, max_block=None)
        attn = tpu_utils._tpu_attention(torch.nn.Identity(), True, None, splash_knobs=knobs)
        assert attn.knobs is knobs and attn._splash_1024.knobs is knobs
        assert attn._splash_1024.sa_kwargs["block_q"] == 1024

        for knobs in (
            SimpleNamespace(use_tokamax=True, max_block=None),
            SimpleNamespace(use_tokamax=False, max_block=2048),
            SimpleNamespace(use_tokamax=False, max_block=512),
        ):
            attn = tpu_utils._tpu_attention(torch.nn.Identity(), True, None, splash_knobs=knobs)
            assert not hasattr(attn, "_splash_1024")
            assert attn.knobs is knobs and attn.auto_block_size is True

    with mock.patch.object(tpu_utils, "_splash_attention_cls", return_value=_FakeOldSplash):
        assert "knobs" not in tpu_utils._tpu_attention(torch.nn.Identity(), True, None)._splash_1024.sa_kwargs
        with pytest.raises(ValueError, match="SplashAttention takes knobs="):
            tpu_utils._tpu_attention(torch.nn.Identity(), True, None, splash_knobs=SimpleNamespace(use_tokamax=True))


def test_lce_fwd_block_sizes_reach_the_loss_kernel():
    """``engine_kwargs.tpu.lce_fwd_block_sizes`` -> ``fwd_block_sizes`` of torchtitan's LCE kernel (torchtitan#283)."""
    from verl_hardware_plugin.accelerators.tpu.engines import fused_logprob, tpu_model_kernels

    lce = {"b_block_size": 1024, "h_block_size": 2048, "v_block_size": 640}
    assert tpu_model_kernels.lce_block_sizes(frozenset({"lce"}), 2048, 248320, fwd_block_sizes=None) == lce
    assert tpu_model_kernels.lce_block_sizes(frozenset({"lce"}), 2048, 248320, fwd_block_sizes=[1024, 2048, 2560]) == {
        **lce,
        "fwd_block_sizes": (1024, 2048, 2560),
    }
    assert tpu_model_kernels.lce_block_sizes(frozenset(), 2048, 248320, fwd_block_sizes=(8, 16, 32)) == {
        "fwd_block_sizes": (8, 16, 32)
    }

    calls = []

    def new_loss(x, labels, weights, reduction="sum", implementation="mosaic_tpu", fwd_block_sizes=None, **blocks):
        calls.append(fwd_block_sizes)
        return torch.zeros(x.shape[0])

    def old_loss(x, labels, weights, reduction="sum", implementation="mosaic_tpu", **blocks):
        calls.append("old")
        return torch.zeros(x.shape[0])

    x, w, labels = torch.randn(4, 8), torch.randn(8, 16), torch.randint(0, 16, (4,))
    with mock.patch.object(
        fused_logprob, "_loss_module", return_value=SimpleNamespace(linear_softmax_cross_entropy_loss=new_loss)
    ):
        fused_logprob.fused_linear_logprobs_tpu(x, labels, w, b_block_size=4)
        fused_logprob.fused_linear_logprobs_tpu(x, labels, w, b_block_size=4, fwd_block_sizes=[4, 8, 16])
    assert calls == [None, (4, 8, 16)]
    with mock.patch.object(
        fused_logprob, "_loss_module", return_value=SimpleNamespace(linear_softmax_cross_entropy_loss=old_loss)
    ):
        fused_logprob.fused_linear_logprobs_tpu(x, labels, w, b_block_size=4)  # unset: older torchtitan is fine
        with pytest.raises(RuntimeError, match="torchtitan#283"):
            fused_logprob.fused_linear_logprobs_tpu(x, labels, w, b_block_size=4, fwd_block_sizes=(4, 8, 16))


def _fake_torchtitan_moe_modules() -> dict[str, types.ModuleType]:
    """Stand-ins for torchtitan's MoE config classes and TPU MoE converters (fields as in torchtitan ``ea7fec0f``)."""

    @dataclasses.dataclass
    class _ConverterConfig:
        pass

    class MoE:
        @dataclasses.dataclass
        class Config:
            router: Any
            routed_experts: Any
            load_balance_coeff: Optional[float] = 1e-3

    class GroupedExperts:
        @dataclasses.dataclass
        class Config:
            num_experts: int = 128

    class TpuGroupedExperts(GroupedExperts):
        @dataclasses.dataclass
        class Config(GroupedExperts.Config):
            use_pallas_grouped_mm: bool = False
            use_pallas_paired_grouped_mm: bool = False
            pallas_grouped_mm_tile_m: int = 1024
            pallas_grouped_mm_tgmm_tiling: tuple[int, int, int] = (128, 128, 128)
            use_kernel_native_weight_layout: bool = False

    moe_mod = types.ModuleType("torchtitan.models.common.moe")
    moe_mod.MoE = MoE  # type: ignore[attr-defined]
    moe_mod.GroupedExperts = GroupedExperts  # type: ignore[attr-defined]
    grouped_experts = types.ModuleType("torchtitan.experiments.tpu.grouped_experts")
    grouped_experts.TpuGroupedExperts = TpuGroupedExperts  # type: ignore[attr-defined]
    grouped_experts.TpuGroupedExpertsConverter = type(  # type: ignore[attr-defined]
        "TpuGroupedExpertsConverter", (), {"Config": type("Config", (_ConverterConfig,), {})}
    )
    token_dispatcher = types.ModuleType("torchtitan.experiments.tpu.token_dispatcher")
    token_dispatcher.TpuTokenDispatcherConverter = type(  # type: ignore[attr-defined]
        "TpuTokenDispatcherConverter", (), {"Config": type("Config", (_ConverterConfig,), {})}
    )
    return {m.__name__: m for m in (moe_mod, grouped_experts, token_dispatcher)}


def _fake_qwen3_moe_model_spec(modules, *, n_layers=2, top_k=8, tpu_experts=True):
    """A ``ModelSpec`` stand-in whose model config ``traverse``s like torchtitan (``(fqn, config, parent, field)``)."""
    MoE = modules["torchtitan.models.common.moe"].MoE
    experts_cls = (
        modules["torchtitan.experiments.tpu.grouped_experts"].TpuGroupedExperts
        if tpu_experts
        else modules["torchtitan.models.common.moe"].GroupedExperts
    )
    nodes = []
    for _ in range(n_layers):
        experts = experts_cls.Config()
        router = SimpleNamespace(top_k=top_k, aux_loss="flavor aux loss setting")
        nodes += [MoE.Config(router=router, routed_experts=experts), experts]

    def traverse(cls):
        return [(f"layers.{i}", node, None, None) for i, node in enumerate(nodes) if isinstance(node, cls)]

    return SimpleNamespace(model=SimpleNamespace(traverse=traverse), nodes=nodes)


def test_only_qwen3_moe_gets_the_qwen3_moe_setup():
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_model_kernels as kernels_mod

    def hf(model_type):
        return SimpleNamespace(model_type=model_type)

    assert kernels_mod.is_qwen3_moe("qwen3", hf("qwen3_moe"))
    assert not kernels_mod.is_qwen3_moe("qwen3", hf("qwen3"))  # dense Qwen3: same torchtitan model, unchanged
    assert not kernels_mod.is_qwen3_moe("qwen3", hf("qwen2"))
    assert not kernels_mod.is_qwen3_moe("qwen3_5", hf("qwen3_5_moe"))
    assert not kernels_mod.is_qwen3_moe("qwen3_5", hf("qwen3_5_moe_text"))
    assert not kernels_mod.is_qwen3_moe("llama3", hf("qwen3_moe"))
    # The optional ``model_kernels`` do not cover it: torchtitan's qwen3 has none.
    assert kernels_mod.resolve_tpu_model_kernels("qwen3", "auto") == frozenset()


def test_qwen3_moe_model_registry_converters_dispatcher_first():
    """Same converters, in the same order, as torchtitan's Qwen3-30B-A3B TPU recipe."""
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_model_kernels as kernels_mod

    modules = _fake_torchtitan_moe_modules()
    with mock.patch.dict(sys.modules, modules):
        kwargs = kernels_mod.qwen3_moe_model_registry_kwargs()
    dispatcher = modules["torchtitan.experiments.tpu.token_dispatcher"].TpuTokenDispatcherConverter
    grouped_experts = modules["torchtitan.experiments.tpu.grouped_experts"].TpuGroupedExpertsConverter
    assert list(kwargs) == ["converters"]
    assert [type(c) for c in kwargs["converters"]] == [dispatcher.Config, grouped_experts.Config]


def test_model_setup_table_selects_qwen3_moe_only():
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_model_kernels as kernels_mod

    def hf(model_type):
        return SimpleNamespace(model_type=model_type)

    setup = kernels_mod.model_setup("qwen3", hf("qwen3_moe"))
    assert setup is not None and setup.name == "qwen3_moe"
    for name, model_type in [
        ("qwen3", "qwen3"),
        ("qwen3", "qwen2_moe"),
        ("qwen3_5", "qwen3_5_moe"),
        ("llama3", "llama"),
    ]:
        assert kernels_mod.model_setup(name, hf(model_type)) is None
    # configure forwards the engine settings to configure_qwen3_moe.
    calls = []
    with mock.patch.object(kernels_mod, "configure_qwen3_moe", lambda spec, **kw: calls.append((spec, kw))):
        setup.configure("spec", kernels_mod.ModelSetupContext(expert_parallel_size=1, seq_bucket_size=1024))
        setup.configure(
            "spec",
            kernels_mod.ModelSetupContext(
                expert_parallel_size=1,
                seq_bucket_size=1024,
                moe_paired_grouped_mm=True,
                moe_native_weight_layout=True,
            ),
        )
    base = {"expert_parallel_size": 1, "seq_bucket_size": 1024}
    assert calls == [
        ("spec", {**base, "paired_grouped_mm": False, "native_weight_layout": False}),
        ("spec", {**base, "paired_grouped_mm": True, "native_weight_layout": True}),
    ]
    # Qwen3 MoE requires the fused LM-head log-prob.
    assert setup.requires_fused_logprob is True


def test_configure_qwen3_moe_routes_like_hf_with_tpu_grouped_experts():
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_model_kernels as kernels_mod

    modules = _fake_torchtitan_moe_modules()
    spec = _fake_qwen3_moe_model_spec(modules)
    with mock.patch.dict(sys.modules, modules):
        kernels_mod.configure_qwen3_moe(spec, expert_parallel_size=1, seq_bucket_size=1024)

    moes, experts = spec.nodes[0::2], spec.nodes[1::2]
    # Expert bias off; aux loss untouched.
    assert all(m.load_balance_coeff is None for m in moes)
    assert all(m.router.aux_loss == "flavor aux loss setting" for m in moes)
    for e in experts:
        assert e.use_pallas_grouped_mm and not e.use_pallas_paired_grouped_mm
        assert not e.use_kernel_native_weight_layout  # canonical w1/w2/w3 layout, which the weight export assumes
        assert e.pallas_grouped_mm_tile_m == 256
        assert e.pallas_grouped_mm_tgmm_tiling == (256, 0, 0)  # full K/N dWeight tiles


def test_configure_qwen3_moe_paired_and_native_layout_options():
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_model_kernels as kernels_mod

    modules = _fake_torchtitan_moe_modules()
    spec = _fake_qwen3_moe_model_spec(modules)
    with mock.patch.dict(sys.modules, modules):
        kernels_mod.configure_qwen3_moe(
            spec, expert_parallel_size=1, seq_bucket_size=1024, paired_grouped_mm=True, native_weight_layout=True
        )
    for e in spec.nodes[1::2]:
        assert e.use_pallas_grouped_mm and e.use_pallas_paired_grouped_mm and e.use_kernel_native_weight_layout
        # The paired kernel needs a full-N dWeight tile.
        assert e.pallas_grouped_mm_tgmm_tiling == (256, 0, 0)


def test_tpu_perf_option_resolvers():
    from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import (
        resolve_tpu_mixed_precision_reduce,
        resolve_tpu_splash_max_block_size,
    )

    def cfg(**tpu):
        return SimpleNamespace(engine_kwargs={"tpu": tpu})

    assert resolve_tpu_splash_max_block_size(cfg()) == 512
    assert resolve_tpu_splash_max_block_size(cfg(splash_max_block_size=1024)) == 1024
    for bad in (768, 64):
        with pytest.raises(ValueError, match="power of two"):
            resolve_tpu_splash_max_block_size(cfg(splash_max_block_size=bad))
    assert resolve_tpu_mixed_precision_reduce(cfg()) is None
    assert resolve_tpu_mixed_precision_reduce(cfg(mixed_precision_reduce="BFloat16")) == "bfloat16"
    with pytest.raises(ValueError, match="mixed_precision_reduce"):
        resolve_tpu_mixed_precision_reduce(cfg(mixed_precision_reduce="float16"))
    with pytest.raises(ValueError, match="Unknown TPU engine option"):
        resolve_tpu_mixed_precision_reduce(cfg(static_microbatch_len=1))


def test_set_splash_max_block_size_rebinds_torchtitan_block_picker():
    from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import set_splash_max_block_size

    def splash_block_size_for(seq_len, max_block_size=512, min_block_size=128):
        block = max_block_size
        while block >= min_block_size:
            if seq_len % block == 0:
                return block
            block //= 2
        return 0

    splash_module = types.ModuleType("torchtitan.experiments.tpu.kernels.splash_attention")
    splash_module.splash_block_size_for = splash_block_size_for
    kernels_module = types.ModuleType("torchtitan.experiments.tpu.kernels")
    kernels_module.splash_attention = splash_module
    with mock.patch.dict(
        sys.modules,
        {
            "torchtitan": types.ModuleType("torchtitan"),
            "torchtitan.experiments": types.ModuleType("torchtitan.experiments"),
            "torchtitan.experiments.tpu": types.ModuleType("torchtitan.experiments.tpu"),
            "torchtitan.experiments.tpu.kernels": kernels_module,
            "torchtitan.experiments.tpu.kernels.splash_attention": splash_module,
        },
    ):
        assert splash_module.splash_block_size_for(24576) == 512
        set_splash_max_block_size(1024)
        assert splash_module.splash_block_size_for(24576) == 1024
        assert splash_module.splash_block_size_for(1536) == 512  # falls back to a block that divides the length
        set_splash_max_block_size(1024)  # idempotent: wraps the original, not the previous override
        assert splash_module.splash_block_size_for(24576) == 1024
        set_splash_max_block_size(512)
        assert splash_module.splash_block_size_for is splash_block_size_for


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"expert_parallel_size": 2, "seq_bucket_size": 256}, "expert_parallel_size=2 is not supported"),
        ({"expert_parallel_size": 1, "seq_bucket_size": 16}, "multiple of 256"),  # 16 * 8 = 128 routed rows
        ({"expert_parallel_size": 1, "seq_bucket_size": 0}, "multiple of 256"),  # no bucketing: any token count
    ],
)
def test_configure_qwen3_moe_rejects_ep_and_untiled_buckets(kwargs, match):
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_model_kernels as kernels_mod

    modules = _fake_torchtitan_moe_modules()
    spec = _fake_qwen3_moe_model_spec(modules)
    with mock.patch.dict(sys.modules, modules), pytest.raises(ValueError, match=match):
        kernels_mod.configure_qwen3_moe(spec, **kwargs)
    # 32 * 8 = 256 routed rows is tile-aligned.
    with mock.patch.dict(sys.modules, modules):
        kernels_mod.configure_qwen3_moe(spec, expert_parallel_size=1, seq_bucket_size=32)


def test_configure_qwen3_moe_needs_the_tpu_converters():
    """A model built without ``qwen3_moe_model_registry_kwargs`` would silently keep the native grouped mm."""
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_model_kernels as kernels_mod

    modules = _fake_torchtitan_moe_modules()
    with mock.patch.dict(sys.modules, modules), pytest.raises(ValueError, match="0 of 2 MoE layers"):
        kernels_mod.configure_qwen3_moe(
            _fake_qwen3_moe_model_spec(modules, tpu_experts=False), expert_parallel_size=1, seq_bucket_size=256
        )


def test_packed_document_budget_is_bucketed_for_dynamic_bsz():
    """use_dynamic_bsz varies the sequences per micro-batch; the KDA budget only changes at powers of two (>= 16)."""
    from verl_hardware_plugin.accelerators.tpu.engines.tpu_model_kernels import packed_document_budget

    assert [packed_document_budget(n) for n in (1, 5, 7, 15)] == [16, 16, 16, 16]
    assert [packed_document_budget(n) for n in (16, 20, 31, 32)] == [32, 32, 32, 64]
    for n in range(1, 200):
        budget = packed_document_budget(n)
        assert budget >= n + 1 and budget & (budget - 1) == 0


def test_packed_document_budget_keeps_every_rl_sequence_apart():
    """Two sequences packed into a 768-token row restart the KDA recurrence each (plus one padding segment)."""
    from verl_hardware_plugin.accelerators.tpu.engines.tpu_model_kernels import set_packed_document_budget
    from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import _document_ids

    class TokamaxGatedDeltaKernel(torch.nn.Module):  # stands in for torchtitan's kernel module (same name)
        def __init__(self):
            super().__init__()
            self.max_num_segments = None

    class ParallelizedTokamaxGatedDeltaKernel(TokamaxGatedDeltaKernel):  # parallelization may subclass modules
        pass

    model = torch.nn.Sequential(TokamaxGatedDeltaKernel(), torch.nn.Linear(2, 2), ParallelizedTokamaxGatedDeltaKernel())
    assert set_packed_document_budget([model], 3) == 2
    assert all(m.max_num_segments == 3 for m in model if isinstance(m, TokamaxGatedDeltaKernel))
    assert set_packed_document_budget([model], 3) == 0  # unchanged: no recompile

    # A packed RL row: 2 sequences (300 + 308 tokens) bucket-padded to 768; every pad token has position 0.
    positions = torch.cat([torch.arange(300), torch.arange(308), torch.zeros(160, dtype=torch.int64)]).unsqueeze(0)
    with mock.patch.dict(sys.modules, _fake_torchtitan_modules()):
        segment_ids = _document_ids(positions, None)

    def tokamax_ids(budget):  # torchtitan's tokamax_segment_ids (a9093690)
        return (segment_ids - segment_ids[:, :1] + 1).clamp(max=budget)

    # torchtitan's default budget for T=768 is max(1, 768 // 512) = 1: both sequences share one recurrence.
    assert tokamax_ids(1)[0, 300].item() == tokamax_ids(1)[0, 299].item()
    ids = tokamax_ids(3)[0]
    assert ids[:300].eq(1).all() and ids[300:608].eq(2).all() and ids[608:].eq(3).all()


def test_strided_pad_tokens_and_moe_tiles():
    """Padding strides across vocab, and the MoE grouped-matmul tiles / paired-gmm settings per model width."""
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_model_kernels
    from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import pad_packed_inputs_for_tpu

    ids = torch.nested.nested_tensor_from_jagged(torch.tensor([11, 22, 33, 44, 55]), torch.tensor([0, 3, 5]))
    pos = torch.nested.nested_tensor_from_jagged(torch.tensor([0, 1, 2, 0, 1]), torch.tensor([0, 3, 5]))
    mb = TensorDict({}, batch_size=[2])
    tu.assign_non_tensor_data(mb, "tpu_padded_seq_len", 12)
    padded_ids, padded_pos, padded_labels, orig_len = pad_packed_inputs_for_tpu(
        ids, pos, mb, device="cpu", bucket_size=8, vocab_size=1000
    )
    assert orig_len == 5 and padded_ids.shape == (12,)
    assert padded_ids[:5].tolist() == [11, 22, 33, 44, 55]
    assert padded_ids[5:].tolist() == [(i * 9973) % 1000 for i in range(7)]
    assert len(set(padded_ids[5:].tolist())) == 7
    assert padded_pos.tolist() == [0, 1, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    assert padded_labels.tolist() == [22, 33, 44, 55, 11, 0, 0, 0, 0, 0, 0, 0]

    # Fallback when vocab_size is omitted: cycle real token IDs so tiny synthetic vocabs never go out of bounds.
    fallback_ids, _, _, _ = pad_packed_inputs_for_tpu(ids, pos, mb, device="cpu", bucket_size=8)
    assert fallback_ids.tolist() == [11, 22, 33, 44, 55, 11, 22, 33, 44, 55, 11, 22]

    # Wide-MoE (dim > 2048) dWeight TGMM tiling vs narrow-MoE (dim <= 2048), and EP > 1 paired-gmm disable.
    class _FakeExpertsCfg:
        def __init__(self, dim):
            self.dim = dim
            self.use_pallas_paired_grouped_mm = True
            self.pallas_grouped_mm_tile_m = None
            self.pallas_grouped_mm_tgmm_tiling = None
            self.pallas_grouped_mm_w2_tgmm_tiling = None

    class _FakeTpuGroupedExperts:
        Config = _FakeExpertsCfg

    narrow_exp = _FakeExpertsCfg(dim=2048)
    wide_exp = _FakeExpertsCfg(dim=4096)
    fake_spec = SimpleNamespace(
        model=SimpleNamespace(traverse=lambda cls: [(None, narrow_exp, None, None), (None, wide_exp, None, None)])
    )
    fake_ge = types.ModuleType("torchtitan.experiments.tpu.grouped_experts")
    fake_ge.TpuGroupedExperts = _FakeTpuGroupedExperts  # type: ignore[attr-defined]
    fake_reg = SimpleNamespace(_use_tpu_moe_kernels=lambda _: None)
    fake_ep = SimpleNamespace(use_expert_parallel=lambda *args, **kwargs: None)
    with (
        mock.patch.dict(
            sys.modules,
            {
                "torchtitan.experiments.tpu.grouped_experts": fake_ge,
                "torchtitan.experiments.tpu.components.expert_parallel": fake_ep,
            },
        ),
        mock.patch.object(tpu_model_kernels, "_qwen3_5_config_registry", return_value=fake_reg),
    ):
        tpu_model_kernels.configure_model_spec(fake_spec, frozenset({"moe"}))
        assert narrow_exp.use_pallas_paired_grouped_mm is True
        assert wide_exp.use_pallas_paired_grouped_mm is True
        tpu_model_kernels.configure_model_spec(fake_spec, frozenset({"moe"}), expert_parallel_degree=4)
    assert narrow_exp.use_pallas_paired_grouped_mm is False
    assert wide_exp.use_pallas_paired_grouped_mm is False
    assert narrow_exp.pallas_grouped_mm_tile_m == 512
    assert narrow_exp.pallas_grouped_mm_tgmm_tiling == (512, 0, 0)
    assert narrow_exp.pallas_grouped_mm_w2_tgmm_tiling is None
    assert wide_exp.pallas_grouped_mm_tile_m is None
    assert wide_exp.pallas_grouped_mm_tgmm_tiling == (256, 1024, 0)
    assert wide_exp.pallas_grouped_mm_w2_tgmm_tiling == (256, 1024, 1024)


def test_configure_model_spec_forwards_ep_options_to_torchtitan():
    """Under EP, the ep_* options go to torchtitan's ``use_expert_parallel`` on the model config."""
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_model_kernels

    class _FakeExpertsCfg:
        dim = 4096
        use_pallas_paired_grouped_mm = True
        pallas_grouped_mm_tgmm_tiling = None
        pallas_grouped_mm_w2_tgmm_tiling = None

    class _FakeTpuGroupedExperts:
        Config = _FakeExpertsCfg

    exp = _FakeExpertsCfg()
    fake_spec = SimpleNamespace(model=SimpleNamespace(traverse=lambda cls: [(None, exp, None, None)]))
    fake_ge = types.ModuleType("torchtitan.experiments.tpu.grouped_experts")
    fake_ge.TpuGroupedExperts = _FakeTpuGroupedExperts  # type: ignore[attr-defined]
    calls: list[dict] = []

    def use_expert_parallel(model_config, **kwargs):
        assert model_config is fake_spec.model
        calls.append(kwargs)

    fake_ep = SimpleNamespace(use_expert_parallel=use_expert_parallel)
    fake_reg = SimpleNamespace(_use_tpu_moe_kernels=lambda _: None)
    with (
        mock.patch.dict(
            sys.modules,
            {
                "torchtitan.experiments.tpu.grouped_experts": fake_ge,
                "torchtitan.experiments.tpu.components.expert_parallel": fake_ep,
            },
        ),
        mock.patch.object(tpu_model_kernels, "_qwen3_5_config_registry", return_value=fake_reg),
    ):
        tpu_model_kernels.configure_model_spec(
            fake_spec,
            frozenset({"moe"}),
            expert_parallel_degree=8,
            ep_transport="ragged_all_to_all",
            ep_capacity_factor=2.0,
            ep_token_chunks=4,
            ep_paired_grouped_mm=True,
        )
        assert exp.use_pallas_paired_grouped_mm is True  # kept under EP
        tpu_model_kernels.configure_model_spec(fake_spec, frozenset({"moe"}), expert_parallel_degree=8)
        assert exp.use_pallas_paired_grouped_mm is False  # default: unpaired under EP
        exp.use_pallas_paired_grouped_mm = True
        tpu_model_kernels.configure_model_spec(fake_spec, frozenset({"moe"}), expert_parallel_degree=1)
        assert exp.use_pallas_paired_grouped_mm is True  # no EP: untouched, use_expert_parallel not called
    assert calls == [
        dict(
            ep_degree=8,
            ep_transport="ragged_all_to_all",
            ep_capacity_factor=2.0,
            num_token_chunks=4,
            paired_grouped_mm=True,
        ),
        dict(ep_degree=8, ep_transport=None, ep_capacity_factor=None, num_token_chunks=None, paired_grouped_mm=False),
    ]


def test_torchtitan_head_compatibility_for_kda_multi_mesh_and_ep_simple_fsdp(monkeypatch):
    """Compat with torchtitan HEAD before #73-#80/#6 land: tokamax kda probe, multi-mesh chunks, and EP SimpleFSDP."""
    from verl_hardware_plugin.accelerators.tpu.engines import torchtitan_tpu, tpu_model_kernels, tpu_utils

    # 1. PyPI tokamax==0.0.14 has ``tokamax`` without ``tokamax._src.ops.kda``: "auto" must not enable ``kda``.
    #    Without TPU ``grouped_experts`` (non-TPU torchtitan build), "auto" must also omit ``moe`` so it stays runnable.
    fake_reg = SimpleNamespace(_use_tpu_moe_kernels=lambda _: None, TOKAMAX_GATED_DELTA_OVERRIDE="kda_override")
    monkeypatch.setattr(tpu_model_kernels, "_qwen3_5_config_registry", lambda: fake_reg)
    monkeypatch.setattr(
        tpu_model_kernels.importlib.util,
        "find_spec",
        lambda name: object() if name == "tokamax" else None,
    )
    monkeypatch.delitem(sys.modules, "torchtitan.experiments.tpu.components.grouped_experts", raising=False)
    monkeypatch.delitem(sys.modules, "torchtitan.experiments.tpu.grouped_experts", raising=False)
    assert tpu_model_kernels.resolve_tpu_model_kernels("qwen3_5", "auto") == frozenset({"lce"})

    monkeypatch.setitem(
        sys.modules,
        "torchtitan.experiments.tpu.components.grouped_experts",
        SimpleNamespace(TpuGroupedExperts=object),
    )
    assert tpu_model_kernels.resolve_tpu_model_kernels("qwen3_5", "auto") == frozenset({"moe", "lce"})
    monkeypatch.setattr(
        tpu_model_kernels.importlib.util,
        "find_spec",
        lambda name: object() if name in ("tokamax", "tokamax._src.ops.kda") else None,
    )
    assert tpu_model_kernels.resolve_tpu_model_kernels("qwen3_5", "auto") == frozenset({"moe", "kda", "lce"})

    # 2. Multi-mesh optimizer param group (torchtitan HEAD without _split_optimizer_groups_by_mesh):
    #    _partition_params_into_chunks separates (fsdp,) and (efsdp, ep) params deterministically by first-seen mesh.
    mesh_fsdp, mesh_ep = object(), object()
    p_dense0 = torch.nn.Parameter(torch.ones(2))
    p_exp0 = torch.nn.Parameter(torch.ones(2))
    p_dense1 = torch.nn.Parameter(torch.ones(2))
    p_exp1 = torch.nn.Parameter(torch.ones(2))
    p_dense0._spec = SimpleNamespace(mesh=mesh_fsdp)  # type: ignore[attr-defined]
    p_dense1._spec = SimpleNamespace(mesh=mesh_fsdp)  # type: ignore[attr-defined]
    p_exp0._spec = SimpleNamespace(mesh=mesh_ep)  # type: ignore[attr-defined]
    p_exp1._spec = SimpleNamespace(mesh=mesh_ep)  # type: ignore[attr-defined]
    params = [p_dense0, p_exp0, p_dense1, p_exp1]
    names = [
        "layers.0.attention.wq.weight",
        "layers.0.moe.experts.w1",
        "layers.1.attention.wq.weight",
        "layers.1.moe.experts.w1",
    ]
    chunks = torchtitan_tpu._partition_params_into_chunks(params, names, layers_per_chunk=4)
    assert chunks == [[p_dense0, p_dense1], [p_exp0, p_exp1]]
    assert torchtitan_tpu._partition_params_into_chunks(params, None) == [[p_dense0, p_dense1], [p_exp0, p_exp1]]

    # 3. Under EP, every compiled MoE block (any token dispatcher) is relaxed to fullgraph=False; dense blocks are not.
    compile_calls: list[tuple[str, str, bool]] = []

    class AllToAllTokenDispatcher:
        pass

    class TpuAllToAllTokenDispatcher:
        def __init__(self, ep_transport: str):
            self.ep_transport = ep_transport

    class _Block(torch.nn.Module):
        def __init__(self, name: str, dispatcher: object):
            super().__init__()
            self._name = name
            self._compiled_call_impl = object()
            self.routed = torch.nn.Module()
            if dispatcher is not None:
                self.routed.token_dispatcher = dispatcher

        def compile(self, *, backend: str = "tpu", fullgraph: bool = True, **kwargs: object):
            compile_calls.append((self._name, backend, fullgraph))

    fake_model = torch.nn.Module()
    fake_model.layers = torch.nn.ModuleDict(
        {
            "0": _Block("head_moe", AllToAllTokenDispatcher()),
            "1": _Block("static_ep_moe", TpuAllToAllTokenDispatcher("ring_of_experts")),
            "2": _Block("host_sync_ep_moe", TpuAllToAllTokenDispatcher("all_to_all")),
            "3": _Block("dense", None),
        }
    )
    tpu_utils._relax_non_static_ep_moe_compile(
        fake_model,
        parallel_dims=SimpleNamespace(ep_enabled=True),
        compile_config=SimpleNamespace(enable=True, backend="tpu"),
    )
    assert compile_calls == [
        ("head_moe", "tpu", False),
        ("static_ep_moe", "tpu", False),
        ("host_sync_ep_moe", "tpu", False),
    ]


def _fp32_master_ckpt_worker(rank: int, world: int, init_file: str, ckpt_root: str, host_offload: bool) -> None:
    import torch.distributed as dist
    from torch.distributed.tensor import Replicate, Shard, distribute_tensor, init_device_mesh

    from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import TorchTitanTPUEngine
    from verl_hardware_plugin.accelerators.tpu.options import TPUEngineOptions

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        mesh = init_device_mesh("cpu", (world,))

        def _make_engine(seed: int, offload: bool = host_offload):
            gen = torch.Generator().manual_seed(seed)
            mod = torch.nn.Module()
            w_even = distribute_tensor(torch.randn(8, 4, generator=gen).to(torch.bfloat16), mesh, [Shard(0)])
            w_uneven = distribute_tensor(torch.randn(5, 4, generator=gen).to(torch.bfloat16), mesh, [Shard(0)])
            w_rep = distribute_tensor(torch.randn(4, generator=gen).to(torch.bfloat16), mesh, [Replicate()])
            w_plain = torch.randn(3, 3, generator=gen).to(torch.bfloat16)
            w_frozen = distribute_tensor(torch.randn(4, 2, generator=gen).to(torch.bfloat16), mesh, [Shard(0)])
            mod.register_parameter("layers_0_wq", torch.nn.Parameter(w_even, requires_grad=True))
            mod.register_parameter("layers_0_wo_uneven", torch.nn.Parameter(w_uneven, requires_grad=True))
            mod.register_parameter("norm", torch.nn.Parameter(w_rep, requires_grad=True))
            mod.register_parameter("plain", torch.nn.Parameter(w_plain, requires_grad=True))
            mod.register_parameter("frozen", torch.nn.Parameter(w_frozen, requires_grad=False))
            mod.register_buffer(
                "expert_bias",
                distribute_tensor(torch.zeros(4, dtype=torch.float32), mesh, [Shard(0)]),
            )
            dt_names = ["layers.0.wq.weight", "layers.0.wo.weight", "norm.weight"]
            dt_params = [mod.layers_0_wq, mod.layers_0_wo_uneven, mod.norm]
            stepped_params = [*dt_params, mod.plain]
            opt = torch.optim.AdamW(
                [
                    {"params": dt_params, "param_names": dt_names, "lr": 1e-6, "foreach": True},
                    {"params": [mod.plain], "param_names": ["plain.weight"], "lr": 1e-6, "foreach": True},
                ]
            )
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: max(0.1, (s + 1) / 5.0))
            eng = SimpleNamespace(
                _is_offload_param=False,
                _is_offload_optimizer=False,
                _tpu_eager_mode=None,
                _tpu_options=TPUEngineOptions(param_dtype="bfloat16", fp32_master=True, optimizer_host_offload=offload),
                module=[mod],
                optimizer=SimpleNamespace(optimizers=[opt], zero_grad=opt.zero_grad),
                lr_scheduler=sched,
                parallel_dims=SimpleNamespace(ep_enabled=False, get_optional_mesh=lambda _: None),
                config=SimpleNamespace(training=SimpleNamespace(max_norm=0.0625)),
            )
            for helper in (
                "_optimizer_param_chunks",
                "_chunked_grad_norm",
                "_chunked_clip_and_step",
                "_checkpoint_save_contents",
                "_save_dcp_checkpoint",
                "_save_fp32_master_checkpoint",
                "_load_fp32_master_checkpoint",
                "save_checkpoint",
                "load_checkpoint",
            ):
                setattr(eng, helper, getattr(TorchTitanTPUEngine, helper).__get__(eng))
            return eng, mod, stepped_params

        def _apply_step_grads(mod, stepped_params, step_idx: int) -> None:
            g_gen = torch.Generator().manual_seed(100 + step_idx)
            full_grads = [
                distribute_tensor(torch.randn(8, 4, generator=g_gen).to(torch.bfloat16), mesh, [Shard(0)]),
                distribute_tensor(torch.randn(5, 4, generator=g_gen).to(torch.bfloat16), mesh, [Shard(0)]),
                distribute_tensor(torch.randn(4, generator=g_gen).to(torch.bfloat16), mesh, [Replicate()]),
                torch.randn(3, 3, generator=g_gen).to(torch.bfloat16),
            ]
            for p, g in zip(stepped_params, full_grads, strict=True):
                p.grad = g
            mod.expert_bias._local_tensor.add_(float(step_idx + 1 + rank))

        eng_cont, mod_cont, params_cont = _make_engine(seed=7)
        for s in range(1, 4):
            _apply_step_grads(mod_cont, params_cont, s)
            TorchTitanTPUEngine.optimizer_step(eng_cont)
            eng_cont.lr_scheduler.step()
            eng_cont.save_checkpoint(
                local_path=os.path.join(ckpt_root, f"global_step_{s}", "actor"),
                global_step=s,
                max_ckpt_to_keep=2,
            )

        assert not os.path.exists(os.path.join(ckpt_root, "global_step_1"))
        assert os.path.isdir(os.path.join(ckpt_root, "global_step_2", "actor"))
        assert os.path.isdir(os.path.join(ckpt_root, "global_step_3", "actor"))

        # Fresh engines (both same offload mode and opposite offload mode) resume from global_step_3/actor:
        eng_res, mod_res, params_res = _make_engine(seed=999, offload=host_offload)
        eng_cross, mod_cross, params_cross = _make_engine(seed=555, offload=not host_offload)
        eng_res.load_checkpoint(local_path=os.path.join(ckpt_root, "global_step_3", "actor"))
        eng_cross.load_checkpoint(local_path=os.path.join(ckpt_root, "global_step_3", "actor"))

        for s in range(4, 6):
            for eng, mod, ps in (
                (eng_cont, mod_cont, params_cont),
                (eng_res, mod_res, params_res),
                (eng_cross, mod_cross, params_cross),
            ):
                _apply_step_grads(mod, ps, s)
                TorchTitanTPUEngine.optimizer_step(eng)
                eng.lr_scheduler.step()

        # Same-mode resume is 0-ULP bitwise identical; cross-mode resume (CPU fused AVX-512 FMA vs foreach) matches
        # bf16 weights & step counters bit-for-bit and FP32 masters/moments within 1 FP32 FMA ULP.
        for is_same_mode, (other_eng, other_mod) in (
            (True, (eng_res, mod_res)),
            (False, (eng_cross, mod_cross)),
        ):
            for (_, p_c), (_, p_r) in zip(mod_cont.named_parameters(), other_mod.named_parameters(), strict=True):
                loc_c = p_c._local_tensor if hasattr(p_c, "_local_tensor") else p_c.data
                loc_r = p_r._local_tensor if hasattr(p_r, "_local_tensor") else p_r.data
                assert torch.equal(loc_c, loc_r)
                in_c = id(p_c) in eng_cont._fp32_master_store._entries
                in_r = id(p_r) in other_eng._fp32_master_store._entries
                assert in_c == in_r
                if in_c:
                    m_c, st_c = eng_cont._fp32_master_store._entries[id(p_c)]
                    m_r, st_r = other_eng._fp32_master_store._entries[id(p_r)]
                    ml_c = m_c._local_tensor if hasattr(m_c, "_local_tensor") else m_c
                    ml_r = m_r._local_tensor if hasattr(m_r, "_local_tensor") else m_r
                    if is_same_mode:
                        assert torch.equal(ml_c, ml_r)
                    else:
                        torch.testing.assert_close(ml_c, ml_r, rtol=1e-6, atol=1e-7)
                    assert set(st_c) == set(st_r)
                    for k in st_c:
                        vc = st_c[k]._local_tensor if hasattr(st_c[k], "_local_tensor") else st_c[k]
                        vr = st_r[k]._local_tensor if hasattr(st_r[k], "_local_tensor") else st_r[k]
                        if is_same_mode or k == "step":
                            assert torch.equal(vc, vr), k
                        else:
                            torch.testing.assert_close(vc, vr, rtol=1e-6, atol=1e-7)

            assert torch.equal(mod_cont.expert_bias._local_tensor, other_mod.expert_bias._local_tensor)
            assert eng_cont.lr_scheduler.state_dict() == other_eng.lr_scheduler.state_dict()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("host_offload", [False, True])
def test_fp32_master_checkpoint_save_load_lossless_dtensor_and_pruning(tmp_path, host_offload):
    """Saving & resuming ``fp32_master=True`` across distributed DTensor shards is 0-ULP bitwise lossless."""
    ckpt_root = tmp_path / f"ckpts_{host_offload}"
    ckpt_root.mkdir()
    torch.multiprocessing.start_processes(
        _fp32_master_ckpt_worker,
        args=(2, str(tmp_path / f"pg_{host_offload}"), str(ckpt_root), host_offload),
        nprocs=2,
        join=True,
        start_method="fork",
    )


def test_gcs_ckpt_blob_target_resolution(monkeypatch):
    from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import _gcs_ckpt_blob_target

    monkeypatch.delenv("VERL_GCS_CKPT_BUCKET", raising=False)
    monkeypatch.delenv("VERL_GCS_CKPT_MOUNT", raising=False)
    monkeypatch.delenv("VERL_GCS_CKPT_PREFIX", raising=False)

    assert _gcs_ckpt_blob_target("/gcs_ckpt/exp/global_step_5/actor") is None
    assert _gcs_ckpt_blob_target("gs://my-bucket/ckpts/global_step_5/actor/rank0.pt") == (
        "my-bucket",
        "ckpts/global_step_5/actor/rank0.pt",
    )

    monkeypatch.setenv("VERL_GCS_CKPT_BUCKET", "my-ckpt-bucket")
    monkeypatch.setenv("VERL_GCS_CKPT_PREFIX", "verl/checkpoints")
    assert _gcs_ckpt_blob_target("/gcs_ckpt/exp1/global_step_5/actor/shard.pt") == (
        "my-ckpt-bucket",
        "verl/checkpoints/exp1/global_step_5/actor/shard.pt",
    )
    assert _gcs_ckpt_blob_target("/tmp/local_ckpt/global_step_5/actor/shard.pt") is None


def test_relax_non_static_ep_moe_compile():
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_utils

    # A compiled MoE block whose EP dispatcher syncs token counts to the host is relaxed to fullgraph=False.
    compile_calls: list[tuple[str, str, bool]] = []

    class AllToAllTokenDispatcher:
        def dispatch(self, *args: object):
            return args

        def combine(self, *args: object):
            return args[0]

    class _MoeBlock(torch.nn.Module):
        def __init__(self, dispatcher: object):
            super().__init__()
            self._compiled_call_impl = object()
            self.routed = torch.nn.Module()
            self.routed.token_dispatcher = dispatcher

        def compile(self, *, backend: str = "tpu", fullgraph: bool = True, **kwargs: object):
            compile_calls.append(("moe_block", backend, fullgraph))

    root = torch.nn.Module()
    root.layers = torch.nn.ModuleDict({"0": _MoeBlock(AllToAllTokenDispatcher())})
    tpu_utils._relax_non_static_ep_moe_compile(
        root,
        parallel_dims=SimpleNamespace(ep_enabled=True),
        compile_config=SimpleNamespace(enable=True, backend="tpu"),
    )
    assert compile_calls == [("moe_block", "tpu", False)]


def test_patch_torchtitan_tpu_dynamo_caches_fixes_lru_cache_listdir_fullgraph(monkeypatch):
    """Regression test for torchtitan#142 ``@lru_cache`` helpers under ``checkpoint_wrapper`` + ``fullgraph=True``."""
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

    from verl_hardware_plugin.accelerators.tpu.engines import tpu_model_kernels

    fake_kda = types.ModuleType("torchtitan.experiments.tpu.qwen3_5.tokamax_gated_delta")

    def _fake_kda_op(x: torch.Tensor) -> torch.Tensor:
        return x + 1.0

    @functools.lru_cache(maxsize=1)
    def _tpu_generation():
        # Mirrors torch.tpu.get_device_properties() -> pathlib.Path('/sys/class/accel').iterdir() -> posix.listdir
        _ = os.listdir(".")
        return 7

    @functools.lru_cache(maxsize=1)
    def _import_kda():
        return (_fake_kda_op, None)

    def _require_tokamax_kda():
        kimi_delta_attention, error = fake_kda._import_kda()
        if kimi_delta_attention is None:
            raise ImportError("missing tokamax kda") from error
        return kimi_delta_attention

    fake_kda._tpu_generation = _tpu_generation  # type: ignore[attr-defined]
    fake_kda._import_kda = _import_kda  # type: ignore[attr-defined]
    fake_kda._require_tokamax_kda = _require_tokamax_kda  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torchtitan.experiments.tpu.qwen3_5.tokamax_gated_delta", fake_kda)

    class _Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            gen = fake_kda._tpu_generation()
            fn = fake_kda._require_tokamax_kda()
            out = fn(x * self.w)
            return out * float(gen) if gen is not None and gen >= 6 else out

    def _policy_fn(ctx, op, *args, **kwargs):
        return CheckpointPolicy.MUST_SAVE if op == torch.ops.aten.topk.default else CheckpointPolicy.PREFER_RECOMPUTE

    torch._dynamo.reset()
    with pytest.raises(torch._dynamo.exc.Unsupported):
        torch.compile(_Block(), backend="eager", fullgraph=True)(torch.ones(4))

    patched = tpu_model_kernels.patch_torchtitan_tpu_dynamo_caches()
    assert patched >= 2
    assert tpu_model_kernels.patch_torchtitan_tpu_dynamo_caches() == 0  # idempotent

    torch._dynamo.reset()
    wrapped = checkpoint_wrapper(
        _Block(),
        context_fn=functools.partial(create_selective_checkpoint_contexts, _policy_fn),
        preserve_rng_state=False,
    )
    wrapped.compile(backend="aot_eager", fullgraph=True)
    x = torch.ones(4, requires_grad=True)
    out = wrapped(x)
    out.sum().backward()
    assert torch.equal(out.detach(), torch.full((4,), 14.0))
    assert x.grad is not None and torch.equal(x.grad, torch.full((4,), 7.0))


def test_64mib_vmem_397b_moe_tiles_lce_blocks_and_splash_1024(monkeypatch):
    """TorchTitan#142 397B pretraining settings activate under 65472 KiB scoped VMEM and preserve 32 MiB defaults."""
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_model_kernels, tpu_utils

    assert not tpu_model_kernels.has_64mib_scoped_vmem({})
    assert not tpu_model_kernels.has_64mib_scoped_vmem({"LIBTPU_INIT_ARGS": "--xla_tpu_scoped_vmem_limit_kib=32768"})
    assert tpu_model_kernels.has_64mib_scoped_vmem(
        {"VERL_TPU_TRAINER_LIBTPU_INIT_ARGS": "--xla_tpu_scoped_vmem_limit_kib=65472"}
    )

    # LCE custom (1024, 2048, 640) applies only to H=2048 (35B), while H=4096 (397B) keeps Tokamax defaults.
    assert tpu_model_kernels.lce_block_sizes(frozenset({"lce"}), 2048, 248320) == {
        "b_block_size": 1024,
        "h_block_size": 2048,
        "v_block_size": 640,
    }
    assert tpu_model_kernels.lce_block_sizes(frozenset({"lce"}), 4096, 248320) == {}

    class _FakeExpertsCfg:
        def __init__(self):
            self.dim = 4096
            self.use_pallas_paired_grouped_mm = True
            self.pallas_grouped_mm_tile_m = 256
            self.pallas_grouped_mm_tgmm_tiling = (128, 128, 128)
            self.pallas_grouped_mm_w2_tgmm_tiling = (256, 1024, 1024)
            self.pallas_grouped_mm_w2_transposed_tgmm_tiling = None

    class _FakeTpuGroupedExperts:
        Config = _FakeExpertsCfg

    exp = _FakeExpertsCfg()
    fake_spec = SimpleNamespace(model=SimpleNamespace(traverse=lambda cls: [(None, exp, None, None)]))
    fake_ge = types.ModuleType("torchtitan.experiments.tpu.grouped_experts")
    fake_ge.TpuGroupedExperts = _FakeTpuGroupedExperts  # type: ignore[attr-defined]
    fake_reg = SimpleNamespace(_use_tpu_moe_kernels=lambda _: None)
    monkeypatch.setenv("VERL_TPU_TRAINER_LIBTPU_INIT_ARGS", "--xla_tpu_scoped_vmem_limit_kib=65472")
    with (
        mock.patch.dict(sys.modules, {"torchtitan.experiments.tpu.grouped_experts": fake_ge}),
        mock.patch.object(tpu_model_kernels, "_qwen3_5_config_registry", return_value=fake_reg),
    ):
        tpu_model_kernels.configure_model_spec(fake_spec, frozenset({"moe"}))
    assert exp.pallas_grouped_mm_tile_m == 512
    assert exp.pallas_grouped_mm_tgmm_tiling == (512, 1024, 0)
    assert exp.pallas_grouped_mm_w2_tgmm_tiling is None
    assert exp.pallas_grouped_mm_w2_transposed_tgmm_tiling == (512, 0, 2048)

    # SplashAttention 1024 tiles under 64 MiB scoped VMEM:
    class _FakeSplash(torch.nn.Module):
        def __init__(
            self,
            is_causal=True,
            local_window_size=None,
            original_module=None,
            auto_block_size=False,
            **sa_kwargs,
        ):
            super().__init__()
            self.is_causal = is_causal
            self.local_window_size = local_window_size
            self.original_module = original_module
            self.auto_block_size = auto_block_size
            self.sa_kwargs = sa_kwargs

        def forward(self, q, k, v, **kwargs):
            return q + k + v

    with mock.patch.object(tpu_utils, "_splash_attention_cls", return_value=_FakeSplash):
        attn = tpu_utils._tpu_attention(torch.nn.Identity(), use_splash=True, local_window_size=None)
    assert isinstance(attn, _FakeSplash)
    assert attn.auto_block_size is True
    assert attn._splash_1024.auto_block_size is False
    assert attn._splash_1024.sa_kwargs["block_q"] == 1024
    assert attn._splash_1024.sa_kwargs["block_kv_compute"] == 512
    assert attn._splash_1024.sa_kwargs["block_kv_dkv_compute"] == 512
    q_cpu = torch.ones(1, 2048, 2, 4, requires_grad=True)
    out_cpu = attn(q_cpu, q_cpu, q_cpu)
    assert torch.equal(out_cpu.detach(), torch.full_like(q_cpu, 3.0))

    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

    def _splash_policy(ctx, op, *args, **kwargs):
        return CheckpointPolicy.MUST_SAVE if op == torch.ops.aten.topk.default else CheckpointPolicy.PREFER_RECOMPUTE

    torch._dynamo.reset()
    wrapped_attn = checkpoint_wrapper(
        attn,
        context_fn=functools.partial(create_selective_checkpoint_contexts, _splash_policy),
        preserve_rng_state=False,
    )
    wrapped_attn.compile(backend="aot_eager", fullgraph=True)
    q_cmp = torch.ones(1, 2048, 2, 4, requires_grad=True)
    out_cmp = wrapped_attn(q_cmp, q_cmp, q_cmp)
    out_cmp.sum().backward()
    assert torch.equal(out_cmp.detach(), torch.full_like(q_cmp, 3.0))
    assert q_cmp.grad is not None and torch.equal(q_cmp.grad, torch.full_like(q_cmp, 3.0))


def test_splash_and_routing_selective_ac_and_trainer_xla_flags(monkeypatch):
    """``_SplashAndRoutingSaveOps`` saves only ``aten.topk`` + ``splash_attn_fwd``, and trainer XLA_FLAGS merge."""
    from verl_hardware_plugin.accelerators.tpu import platform_tpu
    from verl_hardware_plugin.accelerators.tpu.engines import torchtitan_tpu

    save_ops = torchtitan_tpu._SplashAndRoutingSaveOps({torch.ops.aten.topk.default})
    assert torch.ops.aten.topk.default in save_ops
    assert SimpleNamespace(name=lambda: "pallas::splash_attn_fwd_deadbeef") in save_ops
    assert torch.ops.aten.mm.default not in save_ops
    assert torch.ops.aten.linear.default not in save_ops

    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--base_flag=1")
    monkeypatch.setenv("VERL_TPU_TRAINER_LIBTPU_INIT_ARGS", "--xla_tpu_scoped_vmem_limit_kib=65472")
    monkeypatch.setenv("XLA_FLAGS", "--base_xla=1")
    monkeypatch.setenv("VERL_TPU_TRAINER_XLA_FLAGS", "--xla_enable_hlo_sharding_v3=false")
    plat = platform_tpu.PlatformTPU()
    with mock.patch.object(plat, "get_tpu_env_vars", return_value={"LOCAL_RANK": "0"}):
        env_vars = plat.get_worker_env_vars(
            SimpleNamespace(get_placement_groups=lambda device_name: []),
            rank=0,
            world_size=8,
            local_rank=0,
            local_world_size=8,
            name_prefix="actor",
            device_name="tpu",
        )
    assert env_vars["LIBTPU_INIT_ARGS"] == "--base_flag=1 --xla_tpu_scoped_vmem_limit_kib=65472"
    assert env_vars["XLA_FLAGS"] == "--base_xla=1 --xla_enable_hlo_sharding_v3=false"


def test_align_micro_batch_shapes_static_len_and_response_len():
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_utils

    def mb(n, resp):
        return TensorDict(
            {
                "input_ids": torch.nested.as_nested_tensor([torch.zeros(n, dtype=torch.int64)], layout=torch.jagged),
                "responses": torch.nested.as_nested_tensor([torch.zeros(resp, dtype=torch.int64)], layout=torch.jagged),
            },
            batch_size=[1],
        )

    def padded(mbs, key):
        return [tu.get_non_tensor_data(m, key, None) for m in mbs]

    # Single process: only the static lengths are applied (rounded up to the bucket).
    mbs = [mb(300, 100), mb(5000, 3000)]
    tpu_utils.align_micro_batch_shapes_across_ranks(mbs, bucket_size=2048, static_len=16384, static_response_len=7680)
    assert padded(mbs, "tpu_padded_seq_len") == [16384, 16384]
    assert padded(mbs, "tpu_max_response_len") == [8192, 8192]
    mbs = [mb(300, 100)]
    tpu_utils.align_micro_batch_shapes_across_ranks(mbs, bucket_size=2048)
    assert padded(mbs, "tpu_padded_seq_len") == [None]

    # Several ranks: max over ranks, then at least the static lengths.
    def fake_all_reduce(tensor, op=None):
        tensor.copy_(torch.maximum(tensor, torch.tensor([18432, 2048, 2048, 2048])))

    with (
        mock.patch.object(torch.distributed, "is_initialized", return_value=True),
        mock.patch.object(torch.distributed, "get_world_size", return_value=2),
        mock.patch.object(torch.distributed, "all_reduce", side_effect=fake_all_reduce),
    ):
        mbs = [mb(300, 100), mb(5000, 3000)]
        tpu_utils.align_micro_batch_shapes_across_ranks(
            mbs, bucket_size=2048, static_len=16384, static_response_len=7680
        )
    assert padded(mbs, "tpu_padded_seq_len") == [18432, 16384]
    assert padded(mbs, "tpu_max_response_len") == [8192, 8192]


def _hf_export_tensors() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return {
        "model.embed_tokens.weight": torch.randn(4, 4, generator=generator).to(torch.bfloat16),  # 32 bytes
        "model.norm.weight": torch.randn(10, generator=generator),  # fp32, 40 bytes
        "model.layers.0.mlp.down_proj.weight": torch.randn(8, 8, generator=generator).to(torch.bfloat16).t(),  # 128 B
    }


def test_write_hf_safetensors_shards_index_and_skips(tmp_path):
    """Shards close before exceeding the cap, the index maps every tensor, skipped names and .tmp files are gone."""
    tensors = _hf_export_tensors()
    named = [*tensors.items(), ("lm_head.weight", tensors["model.embed_tokens.weight"])]
    out_dir = tmp_path / "huggingface"
    weight_map = write_hf_safetensors(
        iter(named), str(out_dir), is_writer=True, skip_names={"lm_head.weight"}, max_shard_bytes=64
    )

    files = [f"model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]
    assert weight_map == dict(zip(tensors, files, strict=True))
    assert sorted(p.name for p in out_dir.iterdir()) == sorted([*files, "model.safetensors.index.json"])
    with open(out_dir / "model.safetensors.index.json", encoding="utf-8") as f:
        index = json.load(f)
    assert index == {"metadata": {"total_size": 32 + 40 + 128}, "weight_map": weight_map}
    for name, tensor in tensors.items():
        loaded = load_safetensors_file(str(out_dir / weight_map[name]))
        assert list(loaded) == [name]
        assert torch.equal(loaded[name], tensor), name


def test_write_hf_safetensors_non_writer_drains_without_writing(tmp_path):
    """Ranks other than the writer still consume every tensor (the producer runs collectives) but write nothing."""
    consumed = []

    def produce():
        for name, tensor in _hf_export_tensors().items():
            consumed.append(name)
            yield name, tensor

    out_dir = tmp_path / "huggingface"
    assert write_hf_safetensors(produce(), str(out_dir), is_writer=False) is None
    assert consumed == list(_hf_export_tensors())
    assert not out_dir.exists()


class _FakeHFArtifact:
    """Stands in for an HF config / tokenizer: ``save_pretrained`` writes one marker file."""

    def __init__(self, file_name: str, **attrs):
        self.file_name = file_name
        self.__dict__.update(attrs)

    def save_pretrained(self, path: str) -> None:
        with open(os.path.join(path, self.file_name), "w", encoding="utf-8") as f:
            f.write("{}")


@pytest.mark.parametrize(
    "save_contents, async_save, expect_dcp, expect_hf",
    [
        (["model", "optimizer", "extra"], False, True, False),
        (["hf_model"], False, False, True),
        (["model", "optimizer", "extra", "hf_model"], True, True, True),
    ],
)
def test_save_checkpoint_honors_save_contents_and_async_save(
    tmp_path, save_contents, async_save, expect_dcp, expect_hf
):
    """Verify ``save_contents`` gating, ``hf_model`` export without tied head, and ``async_save`` tracker callback."""
    dcp_future: Future = Future()
    dcp_future.set_result(None)
    wrapper = SimpleNamespace(cached_state_dict={"dummy": torch.zeros(1)})

    engine = object.__new__(TorchTitanTPUEngine)
    engine._is_offload_param = False
    engine._tpu_options = None
    engine.checkpointer = mock.Mock(
        states={"model": wrapper},
        save_future=dcp_future if async_save else None,
    )
    engine.checkpoint_config = CheckpointConfig(save_contents=save_contents, async_save=async_save)
    engine.model_config = SimpleNamespace(
        hf_config=_FakeHFArtifact("config.json", tie_word_embeddings=True),
        generation_config=_FakeHFArtifact("generation_config.json"),
        processor=None,
        tokenizer=_FakeHFArtifact("tokenizer.json"),
    )
    tensors = _hf_export_tensors()
    exported = [*tensors.items(), ("lm_head.weight", tensors["model.embed_tokens.weight"])]
    engine.get_per_tensor_param = mock.Mock(side_effect=lambda **kwargs: (iter(exported), None))

    step_dir = tmp_path / "ckpts" / "global_step_7" / "actor"
    with (
        mock.patch("torch.distributed.barrier") as barrier,
        mock.patch("torch.distributed.is_initialized", return_value=False),
        mock.patch("torch.distributed.get_rank", return_value=0),
    ):
        engine.save_checkpoint(local_path=str(step_dir), global_step=7, max_ckpt_to_keep=2)

    barrier.assert_called_once()
    if expect_dcp:
        engine.checkpointer.save.assert_called_once_with(curr_step=7)
        assert wrapper.cached_state_dict == {}
    else:
        engine.checkpointer.save.assert_not_called()

    hf_dir = step_dir / "huggingface"
    assert hf_dir.exists() == expect_hf
    if expect_hf:
        engine.get_per_tensor_param.assert_called_once()
        assert {p.name for p in hf_dir.iterdir()} == {
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "model-00001-of-00001.safetensors",
            "model.safetensors.index.json",
        }
        with open(hf_dir / "model.safetensors.index.json", encoding="utf-8") as f:
            assert set(json.load(f)["weight_map"]) == set(tensors)
    else:
        engine.get_per_tensor_param.assert_not_called()

    if async_save:
        tracker_file = tmp_path / "ckpts" / "latest_checkpointed_iteration.txt"
        assert tracker_file.read_text(encoding="utf-8") == "7"


def test_resolve_checkpoint_async_mode():
    from verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu import _resolve_checkpoint_async_mode
    from verl_hardware_plugin.accelerators.tpu.options import TPUEngineOptions, get_tpu_engine_options

    actor_cfg = SimpleNamespace(forward_only=False)
    ref_cfg = SimpleNamespace(forward_only=True)
    ckpt_off = CheckpointConfig(async_save=False)
    ckpt_on = CheckpointConfig(async_save=True)

    assert _resolve_checkpoint_async_mode(actor_cfg, ckpt_off, TPUEngineOptions(), environ={}) == "disabled"
    assert _resolve_checkpoint_async_mode(actor_cfg, ckpt_on, TPUEngineOptions(), environ={}) == "async"
    assert (
        _resolve_checkpoint_async_mode(
            actor_cfg, ckpt_off, TPUEngineOptions(), environ={"VERL_TORCHTITAN_ASYNC_CHECKPOINT": "1"}
        )
        == "async"
    )
    assert (
        _resolve_checkpoint_async_mode(
            actor_cfg,
            ckpt_off,
            TPUEngineOptions(),
            environ={"VERL_TORCHTITAN_ASYNC_CHECKPOINT": "async_with_pinned_mem"},
        )
        == "async_with_pinned_mem"
    )
    assert (
        _resolve_checkpoint_async_mode(
            actor_cfg,
            ckpt_on,
            TPUEngineOptions(checkpoint_async_mode="async_with_pinned_mem"),
            environ={"VERL_TORCHTITAN_ASYNC_CHECKPOINT": "async"},
        )
        == "async_with_pinned_mem"
    )
    # Forward-only reference worker always disables async checkpointing.
    assert (
        _resolve_checkpoint_async_mode(
            ref_cfg,
            ckpt_on,
            TPUEngineOptions(checkpoint_async_mode="async_with_pinned_mem"),
            environ={"VERL_TORCHTITAN_ASYNC_CHECKPOINT": "async_with_pinned_mem"},
        )
        == "disabled"
    )
    # get_tpu_engine_options validates choices.
    parsed = get_tpu_engine_options(
        SimpleNamespace(engine_kwargs={"tpu": {"checkpoint_async_mode": "ASYNC_WITH_PINNED_MEM"}})
    )
    assert parsed.checkpoint_async_mode == "async_with_pinned_mem"
    with pytest.raises(ValueError, match="checkpoint_async_mode"):
        get_tpu_engine_options(SimpleNamespace(engine_kwargs={"tpu": {"checkpoint_async_mode": "bogus"}}))


def test_zero_overhead_checkpoint_sets_autoload_and_waits_for_staging(tmp_path, monkeypatch):
    """Zero-overhead mode suppresses torch_tpu autoload for DCP's child process and waits before mutate/offload."""
    monkeypatch.delenv("TORCH_DEVICE_BACKEND_AUTOLOAD", raising=False)
    events: list[str] = []

    dcp_future: Future = Future()
    dcp_future.set_result(None)
    staging_future: Future = Future()
    staging_future.set_result(None)

    def _fake_save(curr_step):
        assert os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0"
        events.append(f"save:{curr_step}")

    def _fake_wait_staging():
        events.append("wait_staging")

    engine = object.__new__(TorchTitanTPUEngine)
    engine._is_offload_param = False
    engine._tpu_options = None
    engine._checkpoint_async_mode = "async_with_pinned_mem"
    engine.checkpointer = mock.Mock(
        states={"model": SimpleNamespace(cached_state_dict={"k": 1})},
        save_future=dcp_future,
        staging_future=staging_future,
        save=mock.Mock(side_effect=_fake_save),
        maybe_wait_for_staging=mock.Mock(side_effect=_fake_wait_staging),
        maybe_wait_for_saving=mock.Mock(side_effect=lambda: events.append("wait_saving")),
    )
    engine.checkpoint_config = CheckpointConfig(async_save=True)

    step_dir = tmp_path / "ckpts" / "global_step_2" / "actor"
    with (
        mock.patch("torch.distributed.barrier"),
        mock.patch("torch.distributed.is_initialized", return_value=False),
        mock.patch("torch.distributed.get_rank", return_value=0),
    ):
        engine.save_checkpoint(local_path=str(step_dir), global_step=2)

    assert events == ["save:2"]
    assert os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0"
    assert (tmp_path / "ckpts" / "latest_checkpointed_iteration.txt").read_text(encoding="utf-8") == "2"

    # optimizer_step must wait for staging before stepping the optimizer.
    engine._tpu_eager_mode = None
    engine._graph_trainer_mode = False
    engine._frozen_params = ()
    engine.optimizer = mock.Mock()
    engine._optimizer_param_chunks = mock.Mock(return_value=[])
    engine._chunked_grad_norm = mock.Mock(return_value=torch.tensor(1.0))
    engine._chunked_clip_and_step = mock.Mock(side_effect=lambda *a, **kw: events.append("opt_step"))
    with mock.patch("verl_hardware_plugin.accelerators.tpu.engines.torchtitan_tpu.tpu_synchronize"):
        engine.optimizer_step()
    assert events == ["save:2", "wait_staging", "opt_step"]


def test_row_slot_permutation():
    from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import row_slot_permutation

    slot_src, contig_src = row_slot_permutation(torch.tensor([0, 5, 12, 13]), padded_len=32, slot_len=8)
    slots = torch.arange(32)[slot_src]
    assert torch.equal(slots[contig_src], torch.arange(32))
    # Sequence i starts at token i * slot_len; padding tokens (>= 13) fill the rest.
    assert torch.equal(slots[0:5], torch.arange(0, 5))
    assert torch.equal(slots[8:15], torch.arange(5, 12))
    assert torch.equal(slots[16:17], torch.arange(12, 13))
    for cu_seqlens, padded_len in (([0, 9], 32), ([0, 1, 2, 3, 4, 5], 32), ([0, 5], 30)):
        with pytest.raises(ValueError, match="gdn_row_slot_len"):
            row_slot_permutation(torch.tensor(cu_seqlens), padded_len, slot_len=8)


def test_align_micro_batch_shapes_gdn_row_slot_len_multi_seq():
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_utils

    seq_lens = [22000, 18000, 25000, 19000]  # 84000 real tokens across 4 sequences (> static_len=32768)
    ids = torch.nested.as_nested_tensor([torch.arange(n, dtype=torch.int64) for n in seq_lens], layout=torch.jagged)
    pos = torch.nested.as_nested_tensor([torch.arange(n, dtype=torch.int64) for n in seq_lens], layout=torch.jagged)
    mb4 = TensorDict({"input_ids": ids, "position_ids": pos}, batch_size=[4])

    tpu_utils.align_micro_batch_shapes_across_ranks([mb4], bucket_size=2048, static_len=32768, gdn_row_slot_len=32768)
    assert tu.get_non_tensor_data(mb4, "tpu_padded_seq_len", None) == 4 * 32768
    ids_pad, pos_pad, _, orig_len = pad_packed_inputs_for_tpu(
        ids, pos, mb4, torch.device("cpu"), bucket_size=2048, vocab_size=248320
    )
    assert orig_len == sum(seq_lens)
    assert ids_pad.shape == (4 * 32768,)
    slot_src, contig_src = tpu_utils.row_slot_permutation(ids.offsets(), ids_pad.shape[-1], 32768)
    slotted = ids_pad[slot_src]
    restored = slotted[contig_src]
    assert torch.equal(restored[:orig_len], ids.values())


def test_pr170_cp_layer_transforms_and_torchtitan_dual_layout(monkeypatch):
    """Verify cp_layer_transforms guards and dual torchtitan HEAD (components/distributed) vs private-branch imports."""
    from verl_hardware_plugin.accelerators.tpu.engines import (
        cp_layer_transforms,
        graph_trainer_mode,
        torchtitan_tpu,
        tpu_utils,
    )
    from verl_hardware_plugin.accelerators.tpu.options import TPUEngineOptions

    # 1. Real loaded module (__spec__ is not None) missing the expected class raises RuntimeError, not silent skip.
    broken_real_mod = SimpleNamespace(__spec__=object())
    monkeypatch.setitem(sys.modules, _GDN_LAYER_MODULE, broken_real_mod)
    with pytest.raises(RuntimeError, match=r"has no 'GatedDeltaNet\.Config'"):
        cp_layer_transforms.context_parallel_layer_transforms(torch.nn.Module(), "cp_mesh", TPUEngineOptions())

    # 2. Setting context_parallel_gdn_* on a model with 0 matching GDN layers raises ValueError.
    layer_mod = _fake_gdn_layer_module()
    layer_mod.__spec__ = object()
    monkeypatch.setitem(sys.modules, _GDN_LAYER_MODULE, layer_mod)
    with pytest.raises(ValueError, match=r"has 0 Qwen3\.5 GatedDeltaNet layers"):
        cp_layer_transforms.context_parallel_layer_transforms(
            _model_with_layers(layer_mod.GatedDeltaNet.Config, 0),
            "cp_mesh",
            TPUEngineOptions(context_parallel_gdn_strategy="all_to_all"),
        )

    # 3. Dual torchtitan module layout: HEAD (components.* / distributed.*) vs private branch (top-level).
    class _KVAllGather:
        pass

    for cp_mod_name, other_cp_mod in (
        ("torchtitan.experiments.tpu.distributed.cp_attention", "torchtitan.experiments.tpu.cp_attention"),
        ("torchtitan.experiments.tpu.cp_attention", "torchtitan.experiments.tpu.distributed.cp_attention"),
    ):
        monkeypatch.delitem(sys.modules, other_cp_mod, raising=False)
        fake_cp_mod = SimpleNamespace(
            KVAllGatherCPInnerAttention=_KVAllGather,
            install_tpu_cp_patches="patches",
            tpu_cp_inner_attention="inner",
            tpu_cp_load_balancer="lb",
            validate_tpu_context_parallel="validate",
        )
        monkeypatch.setitem(sys.modules, cp_mod_name, fake_cp_mod)
        assert torchtitan_tpu._import_tpu_cp_attention() is fake_cp_mod
        assert tpu_utils._is_kv_all_gather_cp(_KVAllGather()) is True

    set_unflatten_fn = mock.Mock(return_value=nullcontext())
    monkeypatch.delitem(sys.modules, "torchtitan.experiments.tpu.unflatten_shim", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "torchtitan.experiments.tpu.components.unflatten_shim",
        SimpleNamespace(set_unflatten_seq_len=set_unflatten_fn),
    )
    assert torchtitan_tpu._import_set_unflatten_seq_len() is set_unflatten_fn
    with graph_trainer_mode._packed_stream_as_one_row():
        pass
    set_unflatten_fn.assert_called_once_with(None)


def test_save_and_restore_model_to_cpu_round_trips_the_policy_in_place():
    """DetachActorWorker's CPU snapshot hooks (verl#8978) restore the stashed weights into the same parameters."""
    engine = object.__new__(TorchTitanTPUEngine)
    engine._tpu_eager_mode = None
    parts = [torch.nn.Linear(4, 3).to(torch.bfloat16), torch.nn.Linear(3, 2)]
    engine.module = parts
    params_before = [dict(part.named_parameters()) for part in parts]
    original = [{name: p.detach().clone() for name, p in part.named_parameters()} for part in parts]

    snapshot = engine.save_model_to_cpu()
    assert [set(s) for s in snapshot] == [{"weight", "bias"}, {"weight", "bias"}]
    assert all(t.device.type == "cpu" and spec is None for s in snapshot for t, spec in s.values())

    with torch.no_grad():
        for part in parts:
            for p in part.parameters():
                p.add_(1.0)
    engine.restore_model_from_cpu(snapshot)

    for part, before, expected in zip(parts, params_before, original, strict=True):
        for name, p in part.named_parameters():
            assert p is before[name]
            assert p.dtype == expected[name].dtype
            torch.testing.assert_close(p.detach(), expected[name], rtol=0, atol=0)

    with pytest.raises(ValueError, match="parameter names"):
        engine.restore_model_from_cpu([{"weight": snapshot[0]["weight"]}, snapshot[1]])
    bad = [dict(snapshot[0]), snapshot[1]]
    bad[0]["weight"] = (snapshot[0]["weight"][0].float(), None)
    with pytest.raises(ValueError, match="shape or dtype"):
        engine.restore_model_from_cpu(bad)


def test_configure_qwen3_5_expert_parallel_forwards_new_ep_options():
    """New typed EP options reach torchtitan's use_expert_parallel and raise on older builds."""
    from verl_hardware_plugin.accelerators.tpu.engines import tpu_model_kernels

    calls: list[dict[str, object]] = []

    def new_use_ep(
        model_cfg,
        *,
        ep_degree,
        ep_transport=None,
        ep_capacity_factor=None,
        ep_overflow_mode=None,
        num_token_chunks=None,
        max_inflight_chunks=None,
        accumulate_chunk_weight_grads_fp32=None,
        paired_grouped_mm=None,
        roe_3d_tokens=None,
        roe_reduce_block_size=None,
    ):
        calls.append(
            {
                "ep_overflow_mode": ep_overflow_mode,
                "max_inflight_chunks": max_inflight_chunks,
                "accumulate_chunk_weight_grads_fp32": accumulate_chunk_weight_grads_fp32,
                "roe_3d_tokens": roe_3d_tokens,
                "roe_reduce_block_size": roe_reduce_block_size,
            }
        )

    def old_use_ep(
        model_cfg,
        *,
        ep_degree,
        ep_transport=None,
        ep_capacity_factor=None,
        num_token_chunks=None,
        paired_grouped_mm=None,
    ):
        calls.append({"old": True})

    spec = SimpleNamespace(model=object())
    ep_mod = types.ModuleType("torchtitan.experiments.tpu.components.expert_parallel")
    ep_mod.use_expert_parallel = new_use_ep  # type: ignore[attr-defined]
    with mock.patch.dict(sys.modules, {"torchtitan.experiments.tpu.components.expert_parallel": ep_mod}):
        tpu_model_kernels.configure_qwen3_5_expert_parallel(
            spec,
            expert_parallel_degree=8,
            ep_overflow_mode="chunked",
            max_inflight_chunks=2,
            accumulate_chunk_weight_grads_fp32=False,
            roe_3d_tokens=True,
            roe_reduce_block_size=1792,
        )
    assert calls == [
        {
            "ep_overflow_mode": "chunked",
            "max_inflight_chunks": 2,
            "accumulate_chunk_weight_grads_fp32": False,
            "roe_3d_tokens": True,
            "roe_reduce_block_size": 1792,
        }
    ]

    ep_mod.use_expert_parallel = old_use_ep  # type: ignore[attr-defined]
    with mock.patch.dict(sys.modules, {"torchtitan.experiments.tpu.components.expert_parallel": ep_mod}):
        # Unset options work on older torchtitan builds.
        tpu_model_kernels.configure_qwen3_5_expert_parallel(spec, expert_parallel_degree=8)
        with pytest.raises(RuntimeError, match="ep_overflow_mode"):
            tpu_model_kernels.configure_qwen3_5_expert_parallel(
                spec, expert_parallel_degree=8, ep_overflow_mode="chunked"
            )


# ---------------------------------------------------------------------------------------------------------------------
# Loss-row bucketing end to end in forward_backward_batch (CPU, toy model): against loss_row_bucketing=false, verl's
# partition, the losses, the gradients and the engine's own PPO metrics stay the same.
# ---------------------------------------------------------------------------------------------------------------------


class _ToyPolicy:
    """Log-prob of the label at packed position t: -softplus(theta[label_t] + w * position_t / 64), in float64.

    It depends only on the token and its position in its sequence, so the padding never changes a real token's value.
    """

    def __init__(self):
        gen = torch.Generator().manual_seed(7)
        self.theta = (0.3 * torch.randn(64, generator=gen, dtype=torch.float64)).requires_grad_(True)
        self.w = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)

    def padded_log_probs(self, micro_batch):
        """The bucket-padded log-probs (the device leaf) and their trimmed host view, as prepare_model_outputs."""
        from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import TPU_PADDED_VALUES_ATTR

        ids, positions, labels, orig = pad_packed_inputs_for_tpu(
            micro_batch["input_ids"], micro_batch["position_ids"], micro_batch, "cpu", 32
        )
        padded = -torch.nn.functional.softplus(self.theta[labels] + self.w * positions.to(torch.float64) / 64)
        offsets = micro_batch["input_ids"].offsets()
        log_probs = torch.nested.nested_tensor_from_jagged(padded.detach()[:orig].clone(), offsets)
        setattr(log_probs, TPU_PADDED_VALUES_ATTR, padded)
        return log_probs, int(ids.shape[0])

    def forward_step(self, micro_batch, loss_function, calls):
        """The engine's per-micro-batch path on CPU: pad, "model", trimmed view with the padded leaf, loss inputs."""
        from verl_hardware_plugin.accelerators.tpu.losses.loss_inputs import prepare_tpu_loss_inputs

        log_probs, padded_len = self.padded_log_probs(micro_batch)
        loss_output, loss_data = prepare_tpu_loss_inputs({"log_probs": log_probs}, micro_batch)
        calls.append(
            SimpleNamespace(
                seqs=int(micro_batch.batch_size[0]),
                rows=tuple(loss_data["advantages"].shape),
                padded_len=padded_len,
                num_seqs_key=tu.get_non_tensor_data(micro_batch, "tpu_padded_num_seqs", None),
            )
        )
        loss, metrics = loss_function(model_output=loss_output, data=loss_data)
        model_output = {"log_probs": torch.nested.nested_tensor_from_jagged(log_probs.values(), log_probs.offsets())}
        return loss, {"model_output": model_output, "loss": float(loss.detach()), "metrics": metrics}


def _toy_ppo_mini_batch(n, seed, max_prompt=20, max_response=40):
    """A packed PPO mini-batch of ``n`` sequences for verl's dynamic micro-batching (256-token budget)."""
    import random

    from verl.utils.dataset.dataset_utils import DatasetPadMode

    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    lengths = [(rng.randint(2, max_prompt), rng.randint(1, max_response)) for _ in range(n)]

    def nested(rows):
        return torch.nested.as_nested_tensor(rows, layout=torch.jagged)

    data = TensorDict(
        {
            "input_ids": nested([torch.randint(1, 50, (p + r,), generator=gen) for p, r in lengths]),
            "position_ids": nested([torch.arange(p + r) for p, r in lengths]),
            "prompts": nested([torch.randint(1, 50, (p,), generator=gen) for p, _ in lengths]),
            "responses": nested([torch.randint(1, 50, (r,), generator=gen) for _, r in lengths]),
            "response_mask": nested([torch.ones(r, dtype=torch.int64) for _, r in lengths]),
            "loss_mask": nested(
                [torch.cat([torch.zeros(p, dtype=torch.int64), torch.ones(r, dtype=torch.int64)]) for p, r in lengths]
            ),
            "old_log_probs": nested([(-0.5 - torch.rand(r, generator=gen)).double() for _, r in lengths]),
            "advantages": nested([torch.randn(r, generator=gen).double() for _, r in lengths]),
        },
        batch_size=[n],
    )
    tu.assign_non_tensor(
        data,
        use_dynamic_bsz=True,
        use_remove_padding=True,
        pad_mode=DatasetPadMode.NO_PADDING,
        max_token_len_per_gpu=256,
        global_batch_size=n,
        temperature=1.0,
    )
    return data


def _toy_ppo_loss_function():
    from verl.workers.config import ActorConfig
    from verl.workers.utils.losses import ppo_loss

    config = ActorConfig(strategy="fsdp", rollout_n=8, ppo_micro_batch_size_per_gpu=4, loss_agg_mode="token-mean")
    return functools.partial(ppo_loss, config=config)


@pytest.fixture
def toy_policy_engine(monkeypatch):
    """A TorchTitanTPUEngineWithLMHead without a model: the toy policy's forward step, one process, SimpleFSDP."""
    from verl_hardware_plugin.accelerators.tpu.engines import torchtitan_tpu

    monkeypatch.setattr(torchtitan_tpu, "tpu_synchronize", lambda *args, **kwargs: None)

    def make(tpu_kwargs):
        toy, calls = _ToyPolicy(), []
        engine = object.__new__(torchtitan_tpu.TorchTitanTPUEngineWithLMHead)
        engine.engine_config = SimpleNamespace(
            engine_kwargs={"tpu": {"seq_bucket_size": 32, **tpu_kwargs}},
            tensor_parallel_size=1,
            context_parallel_size=1,
        )
        engine.parallel_dims = SimpleNamespace(cp_enabled=False)
        engine._use_simple_fsdp, engine._tpu_eager_mode, engine._simple_fsdp_loss_scale = True, None, None
        engine._tpu_kernels = frozenset()
        engine.trainer = SimpleNamespace(train_context=nullcontext)
        engine.get_data_parallel_group = lambda: None
        engine.get_data_parallel_size = lambda: 1
        engine.forward_step = lambda micro_batch, loss_function, forward_only, loss_scalars=None: toy.forward_step(
            micro_batch, loss_function, calls
        )
        return engine, toy, calls

    return make


# One packed length and one response width for every micro-batch, as in the 8K static configuration.
_TOY_STATIC_SHAPES = {"static_micro_batch_len": 256, "static_max_response_len": 64}


@pytest.mark.parametrize("bucketing", [{}, {"static_micro_batch_num_seqs": 16}], ids=["bucketed", "static-16"])
def test_row_bucketing_keeps_verls_partition_losses_and_gradients(toy_policy_engine, bucketing):
    """Bucketed loss rows against loss_row_bucketing=false, through forward_backward_batch with verl's ppo_loss.

    verl's partition, every micro-batch's loss and the gradients are the same; with bucketing every micro-batch of the
    mini-batch gets one row count (and the static width).
    """
    from verl.workers.utils.losses import ppo_loss

    results = {}
    for name, rows in (("exact", {"loss_row_bucketing": False}), ("bucketed", bucketing)):
        engine, toy, calls = toy_policy_engine({**_TOY_STATIC_SHAPES, **rows})
        output = engine.forward_backward_batch(_toy_ppo_mini_batch(48, seed=3), _toy_ppo_loss_function())
        results[name] = (output, toy.theta.grad.clone(), toy.w.grad.clone(), calls)
    (out_x, theta_x, w_x, calls_x), (out_b, theta_b, w_b, calls_b) = results["exact"], results["bucketed"]

    assert [c.seqs for c in calls_b] == [c.seqs for c in calls_x]  # verl's partition, unchanged
    assert len(calls_b) > 2 and len({c.seqs for c in calls_b}) > 1  # several micro-batches of varying sizes
    assert {c.padded_len for c in calls_b} == {256}
    (row_target,) = {c.num_seqs_key for c in calls_b}
    assert row_target >= max(c.seqs for c in calls_b) and row_target >= bucketing.get("static_micro_batch_num_seqs", 0)
    assert {c.rows for c in calls_b} == {(row_target, 64)}  # one loss-row count and width
    assert {c.num_seqs_key for c in calls_x} == {None}
    assert {c.rows for c in calls_x} == {(c.seqs, 64) for c in calls_x}
    assert len(out_b["loss"]) == len(out_x["loss"])
    for a, b in zip(out_b["loss"], out_x["loss"], strict=True):
        assert a == pytest.approx(b, rel=1e-12, abs=1e-12)
    torch.testing.assert_close(theta_b, theta_x, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(w_b, w_x, rtol=1e-12, atol=1e-14)

    # A loss that only wraps verl's ppo_loss keeps the exact rows: the engine pads the rows of verl's ppo_loss only.
    def other_loss(config, model_output, data, dp_group=None):
        return ppo_loss(config, model_output, data, dp_group)

    engine, _, calls = toy_policy_engine({**_TOY_STATIC_SHAPES, **bucketing})
    engine.forward_backward_batch(
        _toy_ppo_mini_batch(48, seed=3),
        functools.partial(other_loss, config=_toy_ppo_loss_function().keywords["config"]),
    )
    assert {c.num_seqs_key for c in calls} == {None} and {c.rows for c in calls} == {(c.seqs, 64) for c in calls}


def test_row_bucketing_keeps_the_engines_own_ppo_metrics(toy_policy_engine, monkeypatch):
    """forward_step's own token-mean PPO metrics are the same with bucketed loss rows (the toy policy as the model)."""
    from verl_hardware_plugin.accelerators.tpu.engines import torchtitan_tpu

    monkeypatch.setattr(torchtitan_tpu, "get_device_name", lambda: "cpu")
    names = ("actor/ppo_kl_token_mean", "actor/ppo_k3_token_mean", "actor/logprob_gap_abs_token_mean")
    results = {}
    for name, rows in (("exact", {"loss_row_bucketing": False}), ("bucketed", {"static_micro_batch_num_seqs": 16})):
        engine, toy, _ = toy_policy_engine({**_TOY_STATIC_SHAPES, **rows})
        del engine.forward_step  # the engine's own forward_step, around the toy policy
        engine.prepare_model_inputs = lambda micro_batch: (None, {}, {}, {})
        engine.model_forward_step = lambda **kwargs: None
        engine.prepare_model_outputs = lambda logits, output_args, micro_batch, toy=toy: {
            "log_probs": toy.padded_log_probs(micro_batch)[0]
        }
        output = engine.forward_backward_batch(_toy_ppo_mini_batch(48, seed=3), _toy_ppo_loss_function())
        values = {key: getattr(output["metrics"][key], "values", output["metrics"][key]) for key in names}
        results[name] = (values, toy.theta.grad.clone())

    (metrics_x, theta_x), (metrics_b, theta_b) = results["exact"], results["bucketed"]
    assert len(metrics_x[names[0]]) > 2 and any(value > 0 for value in metrics_x[names[2]])
    for key in names:
        assert metrics_b[key] == pytest.approx(metrics_x[key], rel=1e-6, abs=1e-9), key
    torch.testing.assert_close(theta_b, theta_x, rtol=1e-12, atol=1e-14)
