# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""CPU tests for the tpu-sync checkpoint engine and its vLLM worker extension.

tpu-sync, torch_tpu and vLLM are not installed on CI. A fake ``tpu_sync`` stands in for the transfer
library: its controller "transfers" by copying the trainer's bound tensors into the rollout workers'
receive buffers, resharded as the variable metadata registered by both sides describes, so the
end-to-end tests check that this metadata is consistent. Ray actor handles are in-process stand-ins
around the real ``TpuSyncRendezvousState``.
"""

import asyncio
import importlib
import itertools
import json
import logging
import sys
import threading
from collections import namedtuple
from types import ModuleType, SimpleNamespace

import pytest
import ray
import torch
import torch.nn as nn

for _mod_name in ("uvicorn", "fastapi"):
    if _mod_name not in sys.modules:
        try:
            __import__(_mod_name)
        except ImportError:
            _stub = ModuleType(_mod_name)
            _stub.FastAPI = object  # type: ignore[attr-defined]
            _stub.Server = object  # type: ignore[attr-defined]
            _stub.Config = object  # type: ignore[attr-defined]
            sys.modules[_mod_name] = _stub

# Imported up front, so that no test imports (and registers) them a second time. Importing
# tpu_sync_checkpoint_engine also installs the CheckpointEngineManager hook that routes backend=tpu-sync.
import verl.checkpoint_engine.base as ckpt_base  # noqa: E402
from verl_hardware_plugin.accelerators.tpu import device_api  # noqa: E402
from verl_hardware_plugin.accelerators.tpu.engines.weight_export import TrainerWeights  # noqa: E402
from verl_hardware_plugin.accelerators.tpu.rollout.keep_kv_errors import (  # noqa: E402
    KeepKVUnsupportedError,
    SubmissionGateTimeoutError,
)
from verl_hardware_plugin.accelerators.tpu.weight_sync import (  # noqa: E402
    tpu_sync_checkpoint_engine as tpu_sync_engine,
)
from verl_hardware_plugin.accelerators.tpu.weight_sync import tpu_sync_parity as parity  # noqa: E402
from verl_hardware_plugin.accelerators.tpu.weight_sync import tpu_sync_rendezvous, vllm_layout  # noqa: E402
from verl_hardware_plugin.accelerators.tpu.weight_sync.tpu_sync_rendezvous import TpuSyncRendezvousState  # noqa: E402

TPU_SYNC_WORKER_EXTENSION = "verl_hardware_plugin.accelerators.tpu.rollout.tpu_sync_worker_extension"
TpuSyncId = namedtuple("TpuSyncId", ["job_name", "job_replica_id", "data_name"])
TIMING_KEYS = {
    f"timing_s/tpu-sync/{phase}"
    for phase in (
        "quiesce",
        "trainer_init",
        "sampler_init",
        "barrier",
        "p2p_transfer",
        "sampler_h2d",
        "sampler_resume",
        "rollout_paused",
        "trainer_release",
        "total_sync",
        "sampler_h2d_pure",
    )
}

# A one-layer Qwen3-like model in HF naming: hidden size, vocab, MLP intermediate size, q rows, k/v rows, and
# KV heads (so head_dim = KV_ROWS // KV_HEADS; TP > KV_HEADS replicates KV heads like GQA in vLLM).
HIDDEN, VOCAB, INTERMEDIATE, Q_ROWS, KV_ROWS, KV_HEADS = 8, 16, 16, 8, 4, 2
LAYER = "model.layers.0."
TRAINER_SHAPES = {
    "lm_head.weight": (VOCAB, HIDDEN),
    "model.embed_tokens.weight": (VOCAB, HIDDEN),
    LAYER + "input_layernorm.weight": (HIDDEN,),
    LAYER + "mlp.down_proj.weight": (HIDDEN, INTERMEDIATE),
    LAYER + "mlp.gate_proj.weight": (INTERMEDIATE, HIDDEN),
    LAYER + "mlp.up_proj.weight": (INTERMEDIATE, HIDDEN),
    LAYER + "post_attention_layernorm.weight": (HIDDEN,),
    LAYER + "self_attn.k_proj.weight": (KV_ROWS, HIDDEN),
    LAYER + "self_attn.o_proj.weight": (HIDDEN, Q_ROWS),
    LAYER + "self_attn.q_proj.weight": (Q_ROWS, HIDDEN),
    LAYER + "self_attn.v_proj.weight": (KV_ROWS, HIDDEN),
    "model.norm.weight": (HIDDEN,),
}
QKV = [LAYER + f"self_attn.{p}_proj.weight" for p in "qkv"]


def _trainer_weights(seed: int = 0) -> dict[str, torch.Tensor]:
    """Random bf16 weights (every copy is exact, so the tests compare with ``torch.equal``)."""
    generator = torch.Generator().manual_seed(seed)
    return {name: torch.randn(shape, generator=generator).to(torch.bfloat16) for name, shape in TRAINER_SHAPES.items()}


# ---------------------------------------------------------------------------
# Fakes: Ray handles, tpu_sync, the trainer worker group, the rollout server and vLLM model
# ---------------------------------------------------------------------------


class _Ref:
    """Stands in for a Ray ObjectRef: awaitable, and resolved by the patched ``ray.get``.

    ``fn`` defers the work to resolution time, like a remote task that ``ray.get`` waits for.
    """

    def __init__(self, value=None, fn=None):
        self._value, self._fn = value, fn

    def result(self):
        if self._fn is not None:
            self._value, self._fn = self._fn(), None
        return self._value

    def __await__(self):
        yield from ()
        return self.result()


def _fake_ray_get(refs, timeout=None):
    if isinstance(refs, list):
        return [_fake_ray_get(ref) for ref in refs]
    return refs.result() if isinstance(refs, _Ref) else refs


class _FakeActorHandle:
    """In-process stand-in for a Ray actor handle: ``handle.method.remote(...)`` runs the method right away."""

    def __init__(self, obj):
        self._obj = obj

    def __getattr__(self, name):
        if name == "__ray_call__":
            return SimpleNamespace(remote=lambda fn, *args, **kwargs: _Ref(fn(self._obj, *args, **kwargs)))
        method = getattr(self._obj, name)
        return SimpleNamespace(remote=lambda *args, **kwargs: _Ref(method(*args, **kwargs)))


class _FakeTpuSync:
    """Fake ``tpu_sync`` and ``torch_tpu``: records synchronizers, registrations and transfers."""

    def __init__(self):
        self.synchronizers = []
        self.registrations = {}
        self.controller = None
        self.servers_started = 0
        self.transfers = []
        self.tpu_syncs = 0
        self.fail_tpu_sync = False
        self.ports = itertools.count(20000)
        self.registry_state = TpuSyncRendezvousState()
        self.registry = _FakeActorHandle(self.registry_state)
        self.rendezvous_creations = 0
        self.rendezvous_lookups = []
        # enable_d2h_future(): WeightSynchronizer.d2h() returns a future and stages the bound tensors in host memory.
        self.d2h_future = False
        # When set, every transfer waits for it before it copies anything.
        self.transfer_gate: threading.Event | None = None
        # IPs of the host's data NICs that WeightSynchronizer.get_local_endpoints() reports; none by default.
        self.data_nic_ips: list[str] = []

    def enable_d2h_future(self, monkeypatch):
        """Makes the fake ``tpu-sync-torch`` a build whose ``WeightSynchronizer.d2h()`` returns a future."""
        self.d2h_future = True
        module = sys.modules["tpu_sync.api.torch.weight_synchronizer"]
        monkeypatch.setattr(module, "RaidenFuture", SimpleNamespace, raising=False)

    def create_rendezvous(self):
        """Stands in for ``create_tpu_sync_rendezvous``: this job's rendezvous actor and its name."""
        self.rendezvous_creations += 1
        return self.registry, "TpuSyncRendezvous-test"

    def get_rendezvous(self, name=None):
        """Stands in for ``get_tpu_sync_rendezvous``; records the name the caller looked up."""
        self.rendezvous_lookups.append(name)
        return self.registry

    def synchronizer_at(self, address):
        port = int(address.rsplit(":", 1)[1])
        return next(ws for ws in reversed(self.synchronizers) if ws.local_port == port)

    def transfer(self, src_units, dst_units, skip_d2h=False):
        """Copies the trainer units' tensors into the rollout units' buffers, resharded per their metadata.

        With ``skip_d2h`` the trainer tensors come from the host copies of the last ``d2h()``, else from the bound
        device tensors.
        """
        full = {}
        blocks: dict[str, tuple[int, int, dict[int, torch.Tensor]]] = {}
        for unit in src_units:
            registration = self.registrations[unit]
            ws = self.synchronizer_at(registration.data_addresses[0])
            if skip_d2h:
                assert ws.host is not None, "skip_d2h transfer without a D2H"
                sources = ws.host
            else:
                assert ws.bound, "transfer from an unbound WeightSynchronizer"
                sources = ws.tensors
            for var, tensor in zip(registration.variables, sources, strict=True):
                indices = getattr(var, "global_shard_indices", None)
                if indices:
                    # A local FSDP shard: block `index` of `num_shards` equal blocks of the full tensor along the
                    # one "fsdp" dim (dim 0, or dim 1 for a tensor sent transposed).
                    (dim,) = [d for d, axis in enumerate(var.sharding_spec) if axis == "fsdp"]
                    num_shards = var.mesh_shape[dim]
                    assert [m for d, m in enumerate(var.mesh_shape) if d != dim] == [1] * (len(var.shape) - 1)
                    assert var.sharding_spec.count("") == len(var.shape) - 1, var.name
                    assert registration.mesh_shape[0] >= num_shards, var.name
                    expected = list(var.shape)
                    expected[dim] //= num_shards
                    assert list(tensor.shape) == expected, var.name
                    (index,) = indices
                    shards = blocks.setdefault(var.name, (dim, num_shards, {}))[2]
                    assert index not in shards, f"two units registered block {index} of {var.name}"
                    shards[index] = tensor
                else:
                    # A full, unsharded tensor (the same on every trainer rank).
                    assert var.mesh_shape == [1] * len(var.shape), var.name
                    assert var.sharding_spec == [""] * len(var.shape), var.name
                    assert list(tensor.shape) == list(var.shape), var.name
                    full[var.name] = tensor
        for name, (dim, num_shards, shards) in blocks.items():
            assert sorted(shards) == list(range(num_shards)), f"missing blocks of {name}"
            full[name] = torch.cat([shards[i] for i in range(num_shards)], dim=dim)
        for unit in dst_units:
            registration = self.registrations[unit]
            ws = self.synchronizer_at(registration.data_addresses[0])
            tp_rank = int(unit.job_replica_id)
            # Received into the rollout synchronizer's host buffers; its h2d() writes the bound device tensors.
            ws.received = []
            for var, buffer in zip(registration.variables, ws.tensors, strict=True):
                src = full[var.name]
                assert list(src.shape) == list(var.shape), var.name
                for dim, axis in enumerate(var.sharding_spec):
                    if axis == "tp":
                        size = src.shape[dim] // var.mesh_shape[dim]
                        # An explicit global_shard_indices names the slice; else it is the unit's rank in the mesh.
                        indices = getattr(var, "global_shard_indices", None)
                        index = indices[0] if indices else tp_rank
                        src = src.narrow(dim, index * size, size)
                assert list(src.shape) == list(buffer.shape), var.name
                ws.received.append(src.clone())

    def modules(self) -> dict[str, ModuleType]:
        world = self

        class WeightSynchronizer:
            def __init__(self, device_tensors, local_port=0, parallelism=8, listener_port=0, bind_ip="", **kwargs):
                self.tensors = [tensors[0] for tensors in device_tensors]
                self.local_port = local_port or next(world.ports)
                self.listener_port = listener_port or next(world.ports)
                self.parallelism = parallelism
                self.bind_ip = bind_ip
                self.kwargs = kwargs
                self.d2h_calls = 0
                self.h2d_calls = 0
                self.bind_calls = 0
                self.unbind_calls = 0
                self.bound = True
                self.skip_tiling = None
                self.host = None  # trainer side: the host copies of the last d2h()
                self.received = None  # rollout side: what the last transfer delivered, written by h2d()
                world.synchronizers.append(self)

            def get_local_endpoints(self):
                # One endpoint per data NIC of the host, all on this synchronizer's port (see set_data_nics()).
                return [{"endpoint": f"{ip}:{self.local_port}", "shards": [0]} for ip in world.data_nic_ips]

            def test_only_set_skip_tiling(self, plan):
                self.skip_tiling = list(plan)

            def bind_weights(self, device_tensors):
                assert len(device_tensors) == len(self.tensors), "bind_weights must keep the registered tensor count"
                self.tensors = [tensors[0] for tensors in device_tensors]
                self.bind_calls += 1
                self.bound = True

            def unbind_weights(self):
                self.unbind_calls += 1
                self.bound = False

            def d2h(self):
                assert self.bound, "D2H on an unbound WeightSynchronizer"
                self.d2h_calls += 1
                if world.d2h_future:
                    self.host = [t.clone() for t in self.tensors]
                    return SimpleNamespace(wait=lambda: None, ok=lambda: True, error_message=lambda: "")

            def h2d(self):
                self.h2d_calls += 1
                if self.received is None:
                    return
                for buffer, received in zip(self.tensors, self.received, strict=True):
                    buffer.copy_(received)
                self.received = None

        class FakeController:
            def __init__(self, port=0):
                self._lock = threading.Lock()
                self._registered_shards = {}

            def start_transfer(self, **kwargs):
                world.transfers.append(kwargs)

                async def wait():
                    if world.transfer_gate is not None:
                        await asyncio.to_thread(world.transfer_gate.wait)
                    world.transfer(kwargs["src_units"], kwargs["dst_units"], skip_d2h=kwargs.get("skip_d2h", False))

                return SimpleNamespace(wait=wait)

        class FakeControllerServer:
            def __init__(self, controller):
                self.controller = controller

            def start(self):
                world.controller = self.controller
                world.servers_started += 1
                return 7777

        class FakeControllerClient:
            def __init__(self, address):
                self.address = address

            def register_work_unit(self, unit_id, data_addresses, listener_address, mesh_shape, variables, mesh_axes):
                registration = SimpleNamespace(
                    address=self.address,
                    data_addresses=data_addresses,
                    listener_address=listener_address,
                    mesh_shape=mesh_shape,
                    variables=list(variables),
                    mesh_axes=mesh_axes,
                )
                world.registrations[unit_id] = registration
                if world.controller is not None:
                    with world.controller._lock:
                        world.controller._registered_shards[unit_id] = registration

        names = (
            "tpu_sync",
            "tpu_sync.api",
            "tpu_sync.api.common",
            "tpu_sync.api.torch",
            "tpu_sync.api.torch.weight_synchronizer",
            "tpu_sync.rpc",
            "tpu_sync.rpc.raiden_controller",  # the tpu-sync library's own module names
            "tpu_sync.rpc.raiden_service_pb2",
            "torch_tpu",
        )
        mods = {name: ModuleType(name) for name in names}
        attrs: dict[str, dict[str, object]] = {
            "tpu_sync.api.common": {"RaidenId": TpuSyncId},
            "tpu_sync.api.torch.weight_synchronizer": {"WeightSynchronizer": WeightSynchronizer},
            "tpu_sync.rpc.raiden_controller": {
                "RaidenController": FakeController,
                "RaidenControllerServer": FakeControllerServer,
                "RaidenControllerClientFacade": FakeControllerClient,
                "RaidenId": TpuSyncId,
                "RaidenMemoryType": SimpleNamespace(DRAM="DRAM"),
            },
            "tpu_sync.rpc.raiden_service_pb2": {"VariableMetadataProto": lambda **fields: SimpleNamespace(**fields)},
        }
        for name, module in mods.items():
            vars(module).update(attrs.get(name, {}))
            parent, _, child = name.rpartition(".")
            if parent:
                setattr(mods[parent], child, module)
        return mods

    def accelerator(self):
        world = self

        def synchronize(device=None):
            if world.fail_tpu_sync:
                raise RuntimeError("TPU runtime unavailable")
            world.tpu_syncs += 1

        return SimpleNamespace(
            current_accelerator=lambda: SimpleNamespace(type="tpu"),
            is_available=lambda: True,
            device_count=lambda: 1,
            current_device_index=lambda: 0,
            synchronize=synchronize,
        )


class _FakeActorWorkerGroup:
    """The trainer worker group: rank ``r`` runs ``engines[r].send_weights(weights_for_rank(r))``."""

    def __init__(self, engines, weights_for_rank, events, backend="tpu-sync"):
        self.engines, self.weights_for_rank, self.events = engines, weights_for_rank, events
        self.world_size = len(engines)
        self.backend = backend

    def update_weights(self, global_steps=None, mode=None):
        assert mode == self.backend
        self.events.append("update_weights")

        def send(engine, rank):
            return asyncio.run(engine.send_weights(self.weights_for_rank(rank), global_steps=global_steps))

        return [_Ref(fn=lambda e=engine, r=rank: send(e, r)) for rank, engine in enumerate(self.engines)]

    def execute_checkpoint_engine(self, methods, *args):
        """Like verl's DP_COMPUTE dispatch: rank ``r`` runs ``methods[r](*(arg[r] for arg in args))``."""
        (method,) = set(methods)
        self.events.append(method)
        if not args:
            return [_Ref(fn=getattr(engine, method)) for engine in self.engines]
        return [
            _Ref(fn=lambda e=engine, r=rank: getattr(e, method)(*(arg[r] for arg in args)))
            for rank, engine in enumerate(self.engines)
        ]


class _FakeServer:
    """The rollout server actor: ``collective_rpc`` runs ``method`` on every vLLM worker and returns the results."""

    def __init__(self, workers, events):
        self.workers, self.events = workers, events
        self.global_steps = None

    def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
        self.events.append(method)
        return [getattr(worker, method)(*args, **(kwargs or {})) for worker in self.workers]

    def set_global_steps(self, global_steps):
        self.events.append("set_global_steps")
        self.global_steps = global_steps


def _make_manager(
    engines, weights_for_rank, samplers, events, backend="tpu-sync", replica_samplers=None, **engine_kwargs_
):
    """A ``CheckpointEngineManager`` stand-in: one rollout server over ``samplers``, or, with ``replica_samplers``
    (a list of sampler lists), one rollout server per replica over its own samplers (``replica_rank`` = position).

    ``engine_kwargs_`` go to ``engine_kwargs[backend]``, where verl reads the engine kwargs of the backend. Returns
    the manager and the first server.
    """
    servers = [_FakeServer(group, events) for group in (replica_samplers or [samplers])]
    server = servers[0]

    async def abort_replicas():
        events.append("abort")

    async def resume_generation_replicas():
        events.append("resume")

    manager = SimpleNamespace(
        backend=backend,
        config=SimpleNamespace(backend=backend, engine_kwargs={backend: engine_kwargs_}),
        actor_wg=_FakeActorWorkerGroup(engines, weights_for_rank, events, backend=backend),
        replicas=[
            SimpleNamespace(server_handle=_FakeActorHandle(server), world_size=len(server.workers), replica_rank=rank)
            for rank, server in enumerate(servers)
        ],
        abort_replicas=abort_replicas,
        resume_generation_replicas=resume_generation_replicas,
    )
    return manager, server


def _trainer_engine(rank, **engine_kwargs):
    engine = tpu_sync_engine.TPUSyncCheckpointEngine(is_master=rank == 0, **engine_kwargs)
    engine.rank = rank
    return engine


class _LocalShardWeights(TrainerWeights):
    """Stands in for ``TrainerWeights`` on trainer rank ``rank`` of ``world`` FSDP ranks.

    ``local_shards()`` yields this rank's dim-0 block of every tensor not in ``full`` and the whole tensor of those in
    ``full`` (replicated, or a layout the exporter gathered).
    """

    def __init__(self, weights, rank, world, full=("model.norm.weight",)):
        self.weights, self.rank, self.world, self.full = weights, rank, world, set(full)

    def local_shards(self):
        for name, tensor in self.weights.items():
            if name in self.full:
                yield name, tensor, None
            else:
                yield name, tensor.chunk(self.world, dim=0)[self.rank].clone(), (self.world, self.rank)

    def __iter__(self):
        raise AssertionError("the tpu-sync engine must export through local_shards(), not gather")


class _Linear(nn.Module):
    """Holds one bf16 ``weight``; ``flipped`` marks vllm-torchtpu's transposed ``(in, out)`` layout.

    ``output_sizes`` / ``kv_replicas`` mimic vLLM's fused linears (``MergedColumnParallelLinear.output_sizes``,
    ``QKVParallelLinear.num_kv_head_replicas``): the sources' global output sizes and the KV-head replication.
    """

    def __init__(self, *shape, flipped=False, output_sizes=None, kv_replicas=None):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16), requires_grad=False)
        self._tpu_weight_flipped = flipped
        if output_sizes is not None:
            self.output_sizes = list(output_sizes)
        if kv_replicas is not None:
            self.num_kv_head_replicas = kv_replicas


class _FakeVllmModel(nn.Module):
    """One TP rank of the vLLM model: fused qkv/gate_up, column and vocab parallel on dim 0, row parallel on dim 1.

    With ``tp > KV_HEADS`` every rank holds one whole KV head (replicated on ``tp // KV_HEADS`` ranks). Like every
    vLLM model class, it declares ``packed_modules_mapping``: which HF modules each fused module concatenates.
    """

    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"]}

    def __init__(self, tp, flip_o_proj=False, flip_linears=False):
        super().__init__()
        # flip_linears: every dense linear weight is stored transposed, (in, out), as vllm-torchtpu does.
        flip_o_proj = flip_o_proj or flip_linears
        attn = nn.Module()
        qkv_out = Q_ROWS // tp + 2 * KV_ROWS // min(tp, KV_HEADS)
        qkv_meta = dict(output_sizes=(Q_ROWS, KV_ROWS, KV_ROWS), kv_replicas=max(1, tp // KV_HEADS))
        attn.qkv_proj = (
            _Linear(HIDDEN, qkv_out, flipped=True, **qkv_meta) if flip_linears else _Linear(qkv_out, HIDDEN, **qkv_meta)
        )
        attn.o_proj = _Linear(Q_ROWS // tp, HIDDEN, flipped=True) if flip_o_proj else _Linear(HIDDEN, Q_ROWS // tp)
        mlp = nn.Module()
        gate_up_out = 2 * INTERMEDIATE // tp
        gu_meta = dict(output_sizes=(INTERMEDIATE, INTERMEDIATE))
        mlp.gate_up_proj = (
            _Linear(HIDDEN, gate_up_out, flipped=True, **gu_meta)
            if flip_linears
            else _Linear(gate_up_out, HIDDEN, **gu_meta)
        )
        mlp.down_proj = (
            _Linear(INTERMEDIATE // tp, HIDDEN, flipped=True) if flip_linears else _Linear(HIDDEN, INTERMEDIATE // tp)
        )
        layer = nn.Module()
        layer.self_attn = attn
        layer.mlp = mlp
        layer.input_layernorm = _Linear(HIDDEN)
        layer.post_attention_layernorm = _Linear(HIDDEN)
        self.model = nn.Module()
        self.model.embed_tokens = _Linear(VOCAB // tp, HIDDEN)
        self.model.layers = nn.ModuleList([layer])
        self.model.norm = _Linear(HIDDEN)
        self.lm_head = _Linear(VOCAB // tp, HIDDEN)


def _expected_vllm_state(weights, rank, tp, lm_head_from_embed=False, flip_o_proj=False, flip_linears=False):
    """The state dict that rank ``rank`` of a TP=``tp`` vLLM model must hold after a sync of ``weights``."""
    flip_o_proj = flip_o_proj or flip_linears

    def flip(t):
        return t.T if flip_linears else t

    def rows(name):
        return weights[name].chunk(tp, dim=0)[rank]

    def kv_rows(name):
        # One whole KV head per rank once KV heads are replicated (tp > KV_HEADS); else a plain dim-0 split.
        if tp <= KV_HEADS:
            return rows(name)
        return weights[name].chunk(KV_HEADS, dim=0)[rank // (tp // KV_HEADS)]

    def cols(name):
        return weights[name].chunk(tp, dim=1)[rank]

    q_name, k_name, v_name = QKV
    o_proj = cols(LAYER + "self_attn.o_proj.weight")
    down_proj = cols(LAYER + "mlp.down_proj.weight")
    return {
        "model.embed_tokens.weight": rows("model.embed_tokens.weight"),
        "model.norm.weight": weights["model.norm.weight"],
        LAYER + "input_layernorm.weight": weights[LAYER + "input_layernorm.weight"],
        LAYER + "post_attention_layernorm.weight": weights[LAYER + "post_attention_layernorm.weight"],
        LAYER + "self_attn.qkv_proj.weight": flip(torch.cat([rows(q_name), kv_rows(k_name), kv_rows(v_name)])),
        LAYER + "self_attn.o_proj.weight": o_proj.T if flip_o_proj else o_proj,
        LAYER + "mlp.gate_up_proj.weight": flip(
            torch.cat([rows(LAYER + "mlp.gate_proj.weight"), rows(LAYER + "mlp.up_proj.weight")])
        ),
        LAYER + "mlp.down_proj.weight": flip(down_proj),
        "lm_head.weight": rows("model.embed_tokens.weight" if lm_head_from_embed else "lm_head.weight"),
    }


def _assert_state(model, expected):
    state = model.state_dict()
    assert sorted(state) == sorted(expected)
    for name, tensor in expected.items():
        assert torch.equal(state[name], tensor), name


class _WorkerExtensionBase:
    """Stands in for upstream ``vLLMColocateWorkerExtension``, whose module needs vLLM."""


def _make_sampler(module, rank, tp, model):
    """A vLLM worker with the tpu-sync extension: rank ``rank`` of a TP=``tp`` engine serving ``model``."""
    sampler = module.vLLMTPUSyncWorkerExtension()
    sampler.rank = rank
    sampler.model_runner = SimpleNamespace(model=model)
    sampler.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        model_config=SimpleNamespace(get_total_num_kv_heads=lambda: KV_HEADS),
    )
    return sampler


@pytest.fixture
def fake_tpu_sync(monkeypatch):
    """Installs the fake tpu_sync / torch_tpu, runs tpu-sync on CPU and fakes the RayWeightRegistry actor."""
    world = _FakeTpuSync()
    for name, module in world.modules().items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(device_api, "_accelerator_is_tpu_cache", None)
    monkeypatch.setattr(device_api, "_tpu_runtime_up_pid", None)
    monkeypatch.setattr(torch, "tpu", SimpleNamespace(is_initialized=lambda: True), raising=False)
    monkeypatch.setattr(torch, "accelerator", world.accelerator())
    monkeypatch.setattr(tpu_sync_engine, "TPU_SYNC_DEVICE", "cpu")
    monkeypatch.setattr(tpu_sync_engine, "get_tpu_sync_rendezvous", world.get_rendezvous)
    monkeypatch.setattr(tpu_sync_engine, "create_tpu_sync_rendezvous", world.create_rendezvous)
    monkeypatch.setattr(parity, "get_tpu_sync_rendezvous", world.get_rendezvous)
    monkeypatch.setattr("ray.util.get_node_ip_address", lambda: "10.0.0.1")
    monkeypatch.setattr(ray, "get", _fake_ray_get)
    monkeypatch.delenv("RANK", raising=False)
    # The parity results are logged by tpu_sync_parity; let INFO through to caplog like the engine's own logger.
    parity_level = parity.logger.level
    parity.logger.setLevel(logging.INFO)
    yield world
    parity.logger.setLevel(parity_level)


@pytest.fixture
def worker_ext(fake_tpu_sync, monkeypatch):
    """Imports ``tpu_sync_worker_extension`` against a stubbed upstream worker extension."""
    utils = ModuleType("verl.workers.rollout.vllm.utils.vllm_utils")
    utils.vLLMColocateWorkerExtension = _WorkerExtensionBase  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "verl.workers.rollout.vllm.utils.vllm_utils", utils)
    # vLLM's mp workers are not Ray processes: the extension takes its bind address from vLLM.
    network_utils = ModuleType("vllm.utils.network_utils")
    network_utils.get_ip = lambda: "10.0.0.1"  # type: ignore[attr-defined]
    for name, mod in {
        "vllm": ModuleType("vllm"),
        "vllm.utils": ModuleType("vllm.utils"),
        "vllm.utils.network_utils": network_utils,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    sys.modules.pop(TPU_SYNC_WORKER_EXTENSION, None)
    module = importlib.import_module(TPU_SYNC_WORKER_EXTENSION)
    yield module
    sys.modules.pop(TPU_SYNC_WORKER_EXTENSION, None)


# ---------------------------------------------------------------------------
# Registration, engine options and RayWeightRegistry
# ---------------------------------------------------------------------------


def test_tpu_sync_engine_registered():
    assert ckpt_base.CheckpointEngineRegistry.get("tpu-sync") is tpu_sync_engine.TPUSyncCheckpointEngine


@pytest.mark.parametrize(
    ("backend", "engine_kwargs", "expected"),
    [
        ("tpu-sync", {"tpu-sync": {"parallelism": 4}}, {"parallelism": 4}),
        # Like verl's trainer-side engine, only the entry of the configured backend counts.
        ("tpu-sync", {"ray-plasma-store": {"parallelism": 2}}, {}),
        ("tpu-sync", {}, {}),
    ],
)
def test_tpu_sync_engine_kwargs_follow_configured_backend(backend, engine_kwargs, expected):
    config = SimpleNamespace(backend=backend, engine_kwargs=engine_kwargs)
    assert tpu_sync_engine._tpu_sync_engine_kwargs(config, backend) == expected
    assert tpu_sync_engine._tpu_sync_engine_kwargs(config) == expected


def test_engine_kwargs(monkeypatch):
    monkeypatch.setenv("RANK", "3")
    engine = tpu_sync_engine.TPUSyncCheckpointEngine(bucket_size=16, is_master=True)
    assert (engine.bucket_size, engine.is_master, engine.rank) == (16, True, 3)
    assert (engine.parallelism, engine.verify_parity, engine.tie_word_embeddings) == (8, False, None)

    # Command-line overrides may arrive as strings.
    engine = tpu_sync_engine.TPUSyncCheckpointEngine(parallelism="4", verify_parity="true", tie_word_embeddings="1")
    assert (engine.parallelism, engine.verify_parity, engine.tie_word_embeddings) == (4, True, True)
    # Trainer ranks only post norm stats; the exact check runs on the rollout workers.
    assert tpu_sync_engine.TPUSyncCheckpointEngine(verify_parity="exact").verify_parity is False
    assert tpu_sync_engine.TPUSyncCheckpointEngine(verify_parity="all").verify_parity is True

    with pytest.raises(NotImplementedError):
        engine.receive_weights()


def test_rendezvous_state():
    state = TpuSyncRendezvousState()
    assert (state.get_controller_address(), state.get_global_shapes(), state.get_stats(1)) == (None, {}, None)
    state.set_controller_address("10.0.0.1:7777")
    state.set_global_shapes({"w": [2, 3]})
    state.set_stats(1, {"l1_norm": 1.0})
    state.set_rank_stats(2, 0, {"l1_norm": 1.0})
    state.set_rank_stats(2, 1, {"l1_norm": 2.0})
    assert state.get_controller_address() == "10.0.0.1:7777" and state.get_global_shapes() == {"w": [2, 3]}
    assert state.get_stats(1) == {"master": {"l1_norm": 1.0}}
    assert state.get_stats(2) == {"ranks": {0: {"l1_norm": 1.0}, 1: {"l1_norm": 2.0}}}
    for step in range(3, 3 + state.MAX_STATS_STEPS):
        state.set_rank_stats(step, 0, {})
    assert state.get_stats(1) is None and state.get_stats(2) is None  # only the latest steps are kept


def test_rendezvous_is_named_after_the_job_and_not_detached(monkeypatch):
    """Each job gets its own actor, owned by the driver: jobs sharing a cluster never touch each other's."""
    actors: dict = {}
    options_calls = []

    def get_actor(name, namespace=None):
        assert namespace == "verl"
        if name not in actors:
            raise ValueError(f"Failed to look up actor {name}")
        return actors[name]

    def options(**kwargs):
        options_calls.append(kwargs)

        def remote():
            actors[kwargs["name"]] = handle = object()
            return handle

        return SimpleNamespace(remote=remote)

    job = {"id": "01000000"}
    monkeypatch.setattr(ray, "get_actor", get_actor)
    monkeypatch.setattr(ray, "get_runtime_context", lambda: SimpleNamespace(get_job_id=lambda: job["id"]))
    monkeypatch.setattr(tpu_sync_rendezvous, "TpuSyncRendezvous", SimpleNamespace(options=options))

    handle, name = tpu_sync_rendezvous.create_tpu_sync_rendezvous()
    assert name == "TpuSyncRendezvous-01000000"
    assert options_calls == [{"name": name, "namespace": "verl", "scheduling_strategy": "DEFAULT"}]  # no lifetime
    assert tpu_sync_rendezvous.create_tpu_sync_rendezvous() == (handle, name)  # reused within the job
    assert tpu_sync_rendezvous.get_tpu_sync_rendezvous() is handle
    assert tpu_sync_rendezvous.get_tpu_sync_rendezvous(name) is handle  # e.g. from vLLM's workers

    job["id"] = "02000000"  # another job on the same cluster gets its own actor
    other, other_name = tpu_sync_rendezvous.create_tpu_sync_rendezvous()
    assert other_name == "TpuSyncRendezvous-02000000" and other is not handle
    assert len(options_calls) == 2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_filter_tied_embeddings():
    items = [("model.embed_tokens.weight", 0), ("lm_head.weight", 1), ("model.norm.weight", 2)]
    assert tpu_sync_engine.filter_tied_embeddings(items, tie_word_embeddings=True) == [items[0], items[2]]
    assert tpu_sync_engine.filter_tied_embeddings(items, tie_word_embeddings=False) == items
    torchtitan_names = [("model.lm_head.weight", 1), ("model.tok_embeddings.weight", 0)]
    assert tpu_sync_engine.filter_tied_embeddings(torchtitan_names) == [("model.tok_embeddings.weight", 0)]
    # Without the input embedding there is nothing to copy lm_head from: keep it.
    assert tpu_sync_engine.filter_tied_embeddings([("lm_head.weight", 1)], tie_word_embeddings=True) == [
        ("lm_head.weight", 1)
    ]


def test_validate_and_sanitize_tensors():
    weight = torch.arange(6.0).reshape(2, 3)
    named = [
        ("none", None),
        ("not_a_tensor", 3.0),
        ("empty", torch.empty(0)),
        ("meta", torch.empty(2, 2, device="meta")),
        ("param", nn.Parameter(weight)),
        ("transposed", weight.t()),
    ]
    sanitized = tpu_sync_engine.validate_and_sanitize_tensors(named, device=torch.device("cpu"))
    assert [name for name, _ in sanitized] == ["param", "transposed"]
    assert all(type(t) is torch.Tensor and t.is_contiguous() and t.device.type == "cpu" for _, t in sanitized)
    assert torch.equal(sanitized[0][1], weight)
    assert torch.equal(sanitized[1][1], weight.t())


def test_compute_tensor_stats():
    weights = _trainer_weights()
    names = ("model.embed_tokens.weight", "model.norm.weight")
    stats = parity.compute_tensor_stats([(name, weights[name]) for name in names])
    assert (stats["total_numel"], stats["num_tensors"]) == (VOCAB * HIDDEN + HIDDEN, 2)
    l1 = sum(float(weights[name].float().abs().sum()) for name in names)
    l2_sq = sum(float(weights[name].float().pow(2).sum()) for name in names)
    assert stats["l1_norm"] == pytest.approx(l1, rel=1e-6)
    assert stats["l2_norm"] == pytest.approx(l2_sq**0.5, rel=1e-6)
    embed = stats["per_tensor"]["model.embed_tokens.weight"]
    assert (embed["numel"], embed["shape"], embed["dtype"]) == (VOCAB * HIDDEN, [VOCAB, HIDDEN], "torch.bfloat16")
    assert embed["l2"] == pytest.approx(embed["l2_sq"] ** 0.5)

    unnamed = parity.compute_tensor_stats([torch.ones(2, 2)])
    assert (unnamed["total_numel"], unnamed["l1_norm"], unnamed["per_tensor"]) == (4, 4.0, {})


def test_tpu_synchronize_strict_and_lenient(fake_tpu_sync, caplog):
    tpu_sync_engine.tpu_synchronize(strict=True)
    assert fake_tpu_sync.tpu_syncs == 1

    fake_tpu_sync.fail_tpu_sync = True
    with pytest.raises(RuntimeError, match="TPU synchronization failed"):
        tpu_sync_engine.tpu_synchronize(strict=True)
    with caplog.at_level(logging.WARNING, logger=device_api.__name__):
        tpu_sync_engine.tpu_synchronize()
    assert "Could not synchronize TPU device" in caplog.text


def test_setup_tpu_sync_controller_publishes_address(fake_tpu_sync):
    state = fake_tpu_sync.registry_state
    state.set_controller_address("10.9.9.9:1")  # left behind in the detached actor by a previous job

    controller, server, address, rendezvous, rendezvous_name = tpu_sync_engine.setup_tpu_sync_controller()
    assert address == "10.0.0.1:7777"
    assert server.controller is controller is fake_tpu_sync.controller
    assert state.get_controller_address() == address
    assert rendezvous_name == "TpuSyncRendezvous-test" and fake_tpu_sync.rendezvous_creations == 1
    assert rendezvous is fake_tpu_sync.registry


def test_setup_tpu_sync_controller_wraps_registry_errors(fake_tpu_sync, monkeypatch):
    def fail(address):
        raise ValueError("registry unavailable")

    broken = _FakeActorHandle(SimpleNamespace(set_controller_address=fail))
    monkeypatch.setattr(tpu_sync_engine, "create_tpu_sync_rendezvous", lambda: (broken, "TpuSyncRendezvous-test"))
    with pytest.raises(
        RuntimeError, match=r"Failed to store the tpu-sync controller address \(10\.0\.0\.1:7777\)"
    ) as err:
        tpu_sync_engine.setup_tpu_sync_controller()
    assert isinstance(err.value.__cause__, ValueError)


# ---------------------------------------------------------------------------
# Trainer side: TPUSyncCheckpointEngine.send_weights
# ---------------------------------------------------------------------------


def _endpoints_ws(endpoints, local_port=5555):
    return SimpleNamespace(local_port=local_port, get_local_endpoints=lambda: endpoints)


@pytest.mark.parametrize(
    ("ws", "index", "expected"),
    [
        # No data NIC reported (or an older tpu-sync without get_local_endpoints): the node IP.
        (_endpoints_ws([]), 3, "10.0.0.1:5555"),
        (SimpleNamespace(local_port=5555), 0, "10.0.0.1:5555"),
        # One data NIC: every process uses it.
        (_endpoints_ws([{"endpoint": "10.30.0.1:5555", "shards": [0]}]), 3, "10.30.0.1:5555"),
        # Two data NICs: the processes of a host take them in turn.
        (_endpoints_ws([{"endpoint": "10.30.0.1:5555"}, {"endpoint": "10.105.0.1:5555"}]), 0, "10.30.0.1:5555"),
        (_endpoints_ws([{"endpoint": "10.30.0.1:5555"}, {"endpoint": "10.105.0.1:5555"}]), 5, "10.105.0.1:5555"),
        # Wildcard and loopback addresses are not reachable from other hosts.
        (_endpoints_ws([{"endpoint": "0.0.0.0:5555"}, {"endpoint": "127.0.0.1:5555"}]), 1, "10.0.0.1:5555"),
        (_endpoints_ws([{"endpoint": "[::]:5555"}, {"endpoint": "[fd00::1]:5555"}]), 0, "[fd00::1]:5555"),
    ],
)
def test_data_plane_address(ws, index, expected):
    assert tpu_sync_engine.data_plane_address(ws, "10.0.0.1", index) == expected


def test_data_plane_address_falls_back_when_endpoints_fail():
    def fail():
        raise RuntimeError("not supported")

    ws = SimpleNamespace(local_port=5555, get_local_endpoints=fail)
    assert tpu_sync_engine.data_plane_address(ws, "10.0.0.1", 0) == "10.0.0.1:5555"


def test_send_weights_registers_a_data_nic_per_rank(fake_tpu_sync):
    fake_tpu_sync.data_nic_ips = ["10.30.0.1", "10.105.0.1"]
    tpu_sync_engine.setup_tpu_sync_controller()
    for rank in range(4):
        asyncio.run(_trainer_engine(rank=rank).send_weights(iter(_trainer_weights().items()), global_steps=1))

    for rank, ws in enumerate(fake_tpu_sync.synchronizers):
        registration = fake_tpu_sync.registrations[TpuSyncId("trainer", str(rank), "weights")]
        nic = fake_tpu_sync.data_nic_ips[rank % 2]
        assert registration.data_addresses == [f"{nic}:{ws.local_port}"]
        # The control RPCs still go to the node IP.
        assert registration.listener_address == f"10.0.0.1:{ws.listener_port}"


def test_send_weights_registers_full_tensors_and_recreates_synchronizer(fake_tpu_sync):
    tpu_sync_engine.setup_tpu_sync_controller()
    weights = _trainer_weights()
    names = sorted(weights)  # lm_head is sent unless the model is known to tie it
    engine = _trainer_engine(rank=0)
    asyncio.run(engine.send_weights(iter(weights.items()), global_steps=1))

    (ws,) = fake_tpu_sync.synchronizers
    assert [t.data_ptr() for t in ws.tensors] == [weights[n].data_ptr() for n in names]  # bound in place
    assert (ws.parallelism, ws.bind_ip) == (8, None)  # tpu-sync picks the data NICs itself
    assert ws.kwargs == {"unsafe_skip_buffer_lock": True, "auto_h2d": False}
    assert ws.d2h_calls == 0  # the controller-driven push does the D2H; send_weights only binds
    registration = fake_tpu_sync.registrations[TpuSyncId("trainer", "0", "weights")]
    assert registration.address == "10.0.0.1:7777"
    assert (registration.mesh_shape, registration.mesh_axes) == ([1, 1], ["fsdp", "tp"])
    assert registration.data_addresses == [f"10.0.0.1:{ws.local_port}"]
    assert registration.listener_address == f"10.0.0.1:{ws.listener_port}"
    for idx, (var, name) in enumerate(zip(registration.variables, names, strict=True)):
        shape = list(TRAINER_SHAPES[name])
        assert (var.name, var.shape, var.mesh_shape, var.sharding_spec, var.layer_idx, var.item_size) == (
            name,
            shape,
            [1] * len(shape),
            [""] * len(shape),
            idx,
            2,
        )
    assert fake_tpu_sync.registry_state.get_global_shapes() == {n: list(s) for n, s in TRAINER_SHAPES.items()}

    # After the transfer, release_sync_buffers unbinds the send tensors but keeps the synchronizer and its
    # controller registration; the next sync rebinds the new tensors without re-registering.
    engine.release_sync_buffers()
    assert engine._trainer_tpu_sync_ws is ws
    assert (ws.unbind_calls, ws.bound, engine._bound_tensors) == (1, False, None)
    new_weights = _trainer_weights(seed=1)
    asyncio.run(engine.send_weights(iter(new_weights.items()), global_steps=2))
    assert fake_tpu_sync.synchronizers == [ws]
    assert (ws.bind_calls, ws.bound, ws.d2h_calls) == (1, True, 0)
    assert [t.data_ptr() for t in ws.tensors] == [new_weights[n].data_ptr() for n in names]
    assert fake_tpu_sync.registrations[TpuSyncId("trainer", "0", "weights")] is registration

    # Without a release in between (a sync that failed after send_weights), the synchronizer is rebound too.
    asyncio.run(engine.send_weights(iter(new_weights.items()), global_steps=3))
    assert fake_tpu_sync.synchronizers == [ws] and ws.bind_calls == 2

    # A changed tensor signature (here: a dropped tensor) re-creates and re-registers the synchronizer.
    engine.release_sync_buffers()
    fewer = {n: t for n, t in new_weights.items() if n != "lm_head.weight"}
    asyncio.run(engine.send_weights(iter(fewer.items()), global_steps=4))
    assert len(fake_tpu_sync.synchronizers) == 2
    new_ws = fake_tpu_sync.synchronizers[1]
    assert engine._trainer_tpu_sync_ws is new_ws and new_ws.d2h_calls == 0
    registration = fake_tpu_sync.registrations[TpuSyncId("trainer", "0", "weights")]
    assert registration.data_addresses == [f"10.0.0.1:{new_ws.local_port}"]
    assert [var.name for var in registration.variables] == sorted(fewer)

    engine.finalize()
    assert (engine._trainer_tpu_sync_ws, engine._registered_signature, engine._bound_tensors) == (None, None, None)


def test_release_sync_buffers_is_noop_when_disabled_or_before_first_sync(fake_tpu_sync):
    tpu_sync_engine.setup_tpu_sync_controller()
    engine = _trainer_engine(rank=0, release_buffers_after_sync=False)
    assert engine.release_sync_buffers() == {}  # nothing bound yet

    weights = _trainer_weights()
    asyncio.run(engine.send_weights(iter(weights.items()), global_steps=1))
    (ws,) = fake_tpu_sync.synchronizers
    assert engine.release_sync_buffers() == {}
    assert (ws.unbind_calls, ws.bound) == (0, True)
    assert engine._bound_tensors is not None  # the send tensors stay resident between syncs


def test_release_sync_buffers_falls_back_to_destroying_synchronizer_without_unbind(fake_tpu_sync, caplog):
    tpu_sync_engine.setup_tpu_sync_controller()
    engine = _trainer_engine(rank=0)
    weights = _trainer_weights()
    asyncio.run(engine.send_weights(iter(weights.items()), global_steps=1))
    (ws,) = fake_tpu_sync.synchronizers
    del type(ws).unbind_weights  # an older tpu_sync build

    with caplog.at_level(logging.WARNING, logger=tpu_sync_engine.__name__):
        engine.release_sync_buffers()
        engine.release_sync_buffers()  # idempotent
    assert engine._trainer_tpu_sync_ws is None and engine._registered_signature is None
    assert caplog.text.count("has no unbind_weights()") == 1  # warned once

    # The next sync creates and registers a new synchronizer.
    asyncio.run(engine.send_weights(iter(weights.items()), global_steps=2))
    assert len(fake_tpu_sync.synchronizers) == 2 and engine._trainer_tpu_sync_ws is fake_tpu_sync.synchronizers[1]


@pytest.mark.parametrize(
    ("kwargs", "env", "expected"),
    [
        ({}, None, True),
        ({"release_buffers_after_sync": False}, None, False),
        ({"release_buffers_after_sync": "0"}, None, False),
        ({"release_buffers_after_sync": False}, "1", True),  # the deprecated environment variable still wins
        ({}, "false", False),
        ({}, "", True),  # unset / empty is ignored
    ],
)
def test_release_buffers_flag_from_kwargs_and_env(monkeypatch, kwargs, env, expected):
    if env is None:
        monkeypatch.delenv("VERL_TPU_SYNC_RELEASE_BUFFERS", raising=False)
    else:
        monkeypatch.setenv("VERL_TPU_SYNC_RELEASE_BUFFERS", env)
    assert tpu_sync_engine.TPUSyncCheckpointEngine(**kwargs).release_buffers_after_sync is expected


def test_send_weights_drops_tied_lm_head(fake_tpu_sync):
    tpu_sync_engine.setup_tpu_sync_controller()
    engine = _trainer_engine(rank=0, tie_word_embeddings=True)
    asyncio.run(engine.send_weights(_trainer_weights(), global_steps=1))  # a dict works too

    registration = fake_tpu_sync.registrations[TpuSyncId("trainer", "0", "weights")]
    assert [var.name for var in registration.variables] == sorted(set(TRAINER_SHAPES) - {"lm_head.weight"})
    assert "lm_head.weight" not in fake_tpu_sync.registry_state.get_global_shapes()


def test_send_weights_registers_local_shards(fake_tpu_sync):
    tpu_sync_engine.setup_tpu_sync_controller()
    rank, world = 1, 2
    weights = _trainer_weights()
    names = sorted(weights)
    engine = _trainer_engine(rank=rank, verify_parity=True)
    asyncio.run(engine.send_weights(_LocalShardWeights(weights, rank, world), global_steps=1))

    (ws,) = fake_tpu_sync.synchronizers
    registration = fake_tpu_sync.registrations[TpuSyncId("trainer", str(rank), "weights")]
    assert registration.mesh_shape == [world, 1]
    for var, tensor, name in zip(registration.variables, ws.tensors, names, strict=True):
        shape = list(TRAINER_SHAPES[name])
        rest = [1] * (len(shape) - 1)
        assert (var.name, var.shape) == (name, shape)  # every variable carries its full shape
        if name == "model.norm.weight":
            assert (var.mesh_shape, var.sharding_spec) == ([1], [""])
            assert not hasattr(var, "global_shard_indices")
            assert torch.equal(tensor, weights[name])
        else:
            assert (var.mesh_shape, var.global_shard_indices) == ([world] + rest, [rank])
            assert var.sharding_spec == ["fsdp"] + [""] * len(rest)
            assert torch.equal(tensor, weights[name].chunk(world, dim=0)[rank])  # only this rank's block is bound
    # The rollout sizes its receive buffers from the full shapes.
    assert fake_tpu_sync.registry_state.get_global_shapes() == {n: list(s) for n, s in TRAINER_SHAPES.items()}
    # Parity: this rank posts the stats of its own blocks; the full tensors are counted by rank 0 only.
    (posted,) = fake_tpu_sync.registry_state.get_stats(1)["ranks"].values()
    assert sorted(posted["per_tensor"]) == sorted(set(names) - {"model.norm.weight"})
    assert posted["total_numel"] == sum(weights[n].numel() // world for n in names if n != "model.norm.weight")

    # Same layout next step: rebind, no new registration.
    engine.release_sync_buffers()
    asyncio.run(engine.send_weights(_LocalShardWeights(_trainer_weights(seed=1), rank, world), global_steps=2))
    assert fake_tpu_sync.synchronizers == [ws] and ws.bind_calls == 1
    assert fake_tpu_sync.registrations[TpuSyncId("trainer", str(rank), "weights")] is registration

    # A different shard layout with identical local shapes (block 0 instead of 1) re-registers.
    engine.release_sync_buffers()
    asyncio.run(engine.send_weights(_LocalShardWeights(weights, 0, world), global_steps=3))
    assert len(fake_tpu_sync.synchronizers) == 2
    registration = fake_tpu_sync.registrations[TpuSyncId("trainer", str(rank), "weights")]
    assert {tuple(getattr(var, "global_shard_indices", ())) for var in registration.variables} == {(), (0,)}


def test_merge_rank_stats_matches_full_tensor_stats():
    weights = _trainer_weights()
    world = 4
    rank_stats = {}
    for rank in range(world):
        shards = _LocalShardWeights(weights, rank, world).local_shards()
        items = [(n, t) for n, t, shard in shards if shard is not None or rank == 0]
        rank_stats[rank] = parity.compute_tensor_stats(items)
    merged = parity.merge_rank_stats(rank_stats)
    reference = parity.compute_tensor_stats(list(weights.items()))
    assert (merged["total_numel"], merged["num_tensors"]) == (reference["total_numel"], reference["num_tensors"])
    for key in ("l1_norm", "l2_norm", "l2_sq"):
        assert merged[key] == pytest.approx(reference[key], rel=1e-6)
    for name, ref in reference["per_tensor"].items():
        got = merged["per_tensor"][name]
        assert got["numel"] == ref["numel"]
        assert (got["l1"], got["l2"]) == (pytest.approx(ref["l1"], rel=1e-6), pytest.approx(ref["l2"], rel=1e-6))


# ---------------------------------------------------------------------------
# Driver side: update_tpu_sync_weights, end to end through the fake transfer
# ---------------------------------------------------------------------------


def test_update_tpu_sync_weights_over_data_nics_with_group_size(fake_tpu_sync, worker_ext):
    """Both sides register data-NIC endpoints and the configured group_size reaches the controller."""
    fake_tpu_sync.data_nic_ips = ["10.30.0.1", "10.105.0.1"]
    tp = trainer_ranks = 2
    weights = _trainer_weights(seed=0)
    engines = [_trainer_engine(rank, receive_into_vllm=False) for rank in range(trainer_ranks)]
    models = [_FakeVllmModel(tp) for _ in range(tp)]
    samplers = [_make_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]
    manager, _ = _make_manager(
        engines, lambda rank: iter(weights.items()), samplers, [], group_size=128, receive_into_vllm=False
    )

    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))

    (transfer,) = fake_tpu_sync.transfers
    assert transfer["group_size"] == 128
    for rank, model in enumerate(models):
        _assert_state(model, _expected_vllm_state(weights, rank, tp))
    addresses = [registration.data_addresses[0] for registration in fake_tpu_sync.registrations.values()]
    assert {address.rsplit(":", 1)[0] for address in addresses} == set(fake_tpu_sync.data_nic_ips)


@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_update_tpu_sync_weights_end_to_end(fake_tpu_sync, worker_ext, caplog, tie_word_embeddings):
    tp = trainer_ranks = 2
    weights = {"current": _trainer_weights(seed=0)}
    engines = [
        _trainer_engine(rank, verify_parity=True, tie_word_embeddings=tie_word_embeddings, receive_into_vllm=False)
        for rank in range(trainer_ranks)
    ]
    models = [_FakeVllmModel(tp) for _ in range(tp)]
    samplers = [_make_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]
    events: list = []
    manager, server = _make_manager(
        engines,
        lambda rank: iter(weights["current"].items()),
        samplers,
        events,
        verify_parity=True,
        parallelism=4,
        receive_into_vllm=False,
    )

    # Initial sync (step 0): nothing to abort and no parity check.
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        metrics = asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    assert events == [
        "describe_vllm_params",
        "update_weights",
        "init_tpu_sync_on_worker",
        "release_sync_buffers",
        "install_tpu_sync_weights",
        "set_global_steps",
        "resume",
    ]
    for rank, model in enumerate(models):
        _assert_state(model, _expected_vllm_state(weights["current"], rank, tp, lm_head_from_embed=tie_word_embeddings))
    assert server.global_steps == 0
    # The manager holds the rendezvous handle: the actor is not detached, so Ray would destroy it otherwise.
    assert manager._tpu_sync_rendezvous is fake_tpu_sync.registry
    # The rollout workers get the controller address and the shapes from the driver, not from the rendezvous.
    assert set(fake_tpu_sync.rendezvous_lookups) <= {None}
    assert set(metrics) == TIMING_KEYS and min(metrics.values()) >= 0
    (transfer,) = fake_tpu_sync.transfers
    assert transfer["src_units"] == [TpuSyncId("trainer", str(r), "weights") for r in range(trainer_ranks)]
    assert transfer["dst_units"] == [TpuSyncId("sampler0", str(r), "weights") for r in range(tp)]
    assert (transfer["parallelism"], transfer["req_id"], transfer["dst_mem_type"]) == (4, "verl_step_0", "DRAM")
    assert transfer["group_size"] == 16  # the default
    # The listener port is OS-assigned (0 at creation) and the bound port is what the controller learns.
    listener_ports = [sampler._tpu_sync_ws.listener_port for sampler in samplers]
    assert len(set(listener_ports)) == tp and all(port > 0 for port in listener_ports)
    for rank, sampler in enumerate(samplers):
        registration = fake_tpu_sync.registrations[TpuSyncId("sampler0", str(rank), "weights")]
        assert registration.listener_address == f"10.0.0.1:{sampler._tpu_sync_ws.listener_port}"
    assert [sampler._tpu_sync_ws.parallelism for sampler in samplers] == [4, 4]
    assert ("lm_head.weight" in fake_tpu_sync.registry_state.get_global_shapes()) is not tie_word_embeddings
    # Released after the transfer: the send tensors are unbound, the synchronizers are kept for the next sync.
    assert all(not engine._trainer_tpu_sync_ws.bound and engine._bound_tensors is None for engine in engines)

    # Next step: new weights. The controller, the rollout registrations and the trainer synchronizers are
    # reused; every trainer rank rebinds and stages its new tensors.
    weights["current"] = _trainer_weights(seed=1)
    events.clear()
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        metrics = asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    # The rollout keeps generating through the trainer send, the rollout init and the transfer, and is paused only
    # for the install (whose H2D may write vLLM's parameters). return_after_d2h is on by default, so from step 1 on
    # the driver enables set_stage_d2h (no-op here because the fake d2h() returns None unless enable_d2h_future is set).
    assert events == [
        "set_stage_d2h",
        "update_weights",
        "init_tpu_sync_on_worker",
        "release_sync_buffers",
        "abort",
        "install_tpu_sync_weights",
        "set_global_steps",
        "get_model_weights_stats",
        "resume",
    ]
    for rank, model in enumerate(models):
        _assert_state(model, _expected_vllm_state(weights["current"], rank, tp, lm_head_from_embed=tie_word_embeddings))
    assert server.global_steps == 1
    assert set(metrics) == TIMING_KEYS
    assert fake_tpu_sync.servers_started == 1
    assert [sampler._tpu_sync_ws.h2d_calls for sampler in samplers] == [2, 2]
    sampler_synchronizers = [sampler._tpu_sync_ws for sampler in samplers]
    trainer_synchronizers = [ws for ws in fake_tpu_sync.synchronizers if ws not in sampler_synchronizers]
    assert len(trainer_synchronizers) == trainer_ranks  # one synchronizer per rank
    assert [ws.d2h_calls for ws in trainer_synchronizers] == [0] * trainer_ranks  # D2H belongs to the push
    bind_state = [(ws.bind_calls, ws.unbind_calls, ws.bound) for ws in trainer_synchronizers]
    assert bind_state == [(1, 2, False)] * trainer_ranks  # rebound once, unbound after each transfer
    assert "TPU-SYNC PARITY VERIFIED | Step 1" in caplog.text
    assert "MISMATCH" not in caplog.text


@pytest.mark.parametrize("backend", ["tpu-sync"])
def test_update_tpu_sync_weights_installs_tp_shards_into_transposed_weights(fake_tpu_sync, worker_ext, backend):
    """Every trainer rank registers the full tensors; vLLM ranks get TP shards, also of transposed parameters."""
    tp, trainer_ranks = 2, 4
    weights = _trainer_weights()
    models = [_FakeVllmModel(tp, flip_o_proj=True) for _ in range(tp)]
    samplers = [_make_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]
    manager, _ = _make_manager(
        [_trainer_engine(rank, receive_into_vllm=False) for rank in range(trainer_ranks)],
        lambda rank: iter(weights.items()),
        samplers,
        [],
        backend=backend,
        parallelism=3,
        receive_into_vllm=False,
    )
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))

    assert [sampler._tpu_sync_ws.parallelism for sampler in samplers] == [3] * tp
    for rank, model in enumerate(models):
        _assert_state(model, _expected_vllm_state(weights, rank, tp, flip_o_proj=True))
    for rank in range(trainer_ranks):
        registration = fake_tpu_sync.registrations[TpuSyncId("trainer", str(rank), "weights")]
        assert registration.mesh_shape == [1, 1]
        assert [(var.name, var.shape) for var in registration.variables] == [
            (name, list(TRAINER_SHAPES[name])) for name in sorted(TRAINER_SHAPES)
        ]


@pytest.mark.parametrize(("trainer_ranks", "tp"), [(2, 2), (4, 2), (2, 4)])
@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_update_tpu_sync_weights_from_local_shards(
    fake_tpu_sync, worker_ext, caplog, trainer_ranks, tp, tie_word_embeddings
):
    """Every trainer rank registers only its FSDP blocks; the controller reassembles and reshards them for vLLM TP.

    Includes TP > KV heads (tp=4), where vLLM replicates each KV head, and FSDP degree != TP.
    """
    weights = {"current": _trainer_weights(seed=0)}
    engines = [
        _trainer_engine(rank, verify_parity=True, tie_word_embeddings=tie_word_embeddings, receive_into_vllm=False)
        for rank in range(trainer_ranks)
    ]
    models = [_FakeVllmModel(tp) for _ in range(tp)]
    samplers = [_make_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]
    manager, _ = _make_manager(
        engines,
        lambda rank: _LocalShardWeights(weights["current"], rank, trainer_ranks),
        samplers,
        [],
        verify_parity=True,
        receive_into_vllm=False,
    )

    for step in (1, 2):
        weights["current"] = _trainer_weights(seed=step)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
            asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=step))
        for rank, model in enumerate(models):
            expected = _expected_vllm_state(weights["current"], rank, tp, lm_head_from_embed=tie_word_embeddings)
            _assert_state(model, expected)
        assert f"TPU-SYNC PARITY VERIFIED | Step {step}" in caplog.text
        assert "MISMATCH" not in caplog.text

    for rank in range(trainer_ranks):
        registration = fake_tpu_sync.registrations[TpuSyncId("trainer", str(rank), "weights")]
        assert registration.mesh_shape == [trainer_ranks, 1]
    sampler_synchronizers = [sampler._tpu_sync_ws for sampler in samplers]
    trainer_synchronizers = [ws for ws in fake_tpu_sync.synchronizers if ws not in sampler_synchronizers]
    assert [ws.bind_calls for ws in trainer_synchronizers] == [1] * trainer_ranks  # registered once, then rebound


VLLM_PARAMS = (
    "model.embed_tokens.weight",
    "model.norm.weight",
    LAYER + "input_layernorm.weight",
    LAYER + "post_attention_layernorm.weight",
    LAYER + "self_attn.qkv_proj.weight",
    LAYER + "self_attn.o_proj.weight",
    LAYER + "mlp.gate_up_proj.weight",
    LAYER + "mlp.down_proj.weight",
    "lm_head.weight",
)


def _receive_into_vllm_setup(worker_ext, weights_for_rank, trainer_ranks, tp, events=None, **engine_kwargs):
    """Flipped vLLM models (as vllm-torchtpu stores dense weights) and a manager with ``receive_into_vllm``."""
    engine_kwargs.setdefault("receive_into_vllm", True)
    models = [_FakeVllmModel(tp, flip_linears=True) for _ in range(tp)]
    samplers = [_make_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]
    engines = [_trainer_engine(rank, **engine_kwargs) for rank in range(trainer_ranks)]
    manager, _ = _make_manager(
        engines, weights_for_rank, samplers, events if events is not None else [], **engine_kwargs
    )
    return manager, models, samplers


# get_tpu_sync_options refuses receive_into_vllm=on (True) together with tie_word_embeddings (a regex).
REFUSED_WITH_TIE = r"receive_into_vllm=on \(True\) cannot be combined with tie_word_embeddings=True"


@pytest.mark.parametrize(
    ("trainer_ranks", "tp", "local_shards"),
    [(2, 2, False), (2, 2, True), (4, 4, False)],  # tp=4 > KV_HEADS: replicated KV heads, full tensors only
)
@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_receive_into_vllm_binds_every_vllm_parameter(
    fake_tpu_sync, worker_ext, caplog, trainer_ranks, tp, local_shards, tie_word_embeddings
):
    """The trainer exports in vLLM's layout (fused qkv / gate_up, transposed linears, one virtual tensor per vLLM
    parameter); every rollout rank binds its vLLM parameters as the receive buffers, with no staging and no install.
    With tie_word_embeddings the options are refused: nothing would fill vLLM's lm_head from the embedding."""
    weights = {"current": _trainer_weights(seed=0)}
    if local_shards:
        weights_for_rank = lambda rank: _LocalShardWeights(weights["current"], rank, trainer_ranks)  # noqa: E731
    else:
        weights_for_rank = lambda rank: iter(weights["current"].items())  # noqa: E731
    if tie_word_embeddings:
        with pytest.raises(ValueError, match=REFUSED_WITH_TIE):
            _receive_into_vllm_setup(
                worker_ext, weights_for_rank, trainer_ranks, tp, verify_parity=True, tie_word_embeddings=True
            )
        return
    manager, models, samplers = _receive_into_vllm_setup(
        worker_ext, weights_for_rank, trainer_ranks, tp, verify_parity=True, tie_word_embeddings=tie_word_embeddings
    )

    for step in (1, 2):
        weights["current"] = _trainer_weights(seed=step)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
            asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=step))
        for rank, model in enumerate(models):
            expected = _expected_vllm_state(weights["current"], rank, tp, flip_linears=True)
            _assert_state(model, expected)
        assert f"TPU-SYNC PARITY VERIFIED | Step {step}" in caplog.text
        assert "MISMATCH" not in caplog.text

    sent = set(VLLM_PARAMS)
    for sampler, model in zip(samplers, models, strict=True):
        assert sampler._tpu_sync_bound_names == sent
        bound = {t.data_ptr() for t in sampler._tpu_sync_ws.tensors}
        assert {p.data_ptr() for n, p in model.state_dict().items() if n in sent} == bound
    # The trainer registered vLLM's names: the fused qkv as one virtual tensor, transposed, TP-split on dim 1.
    trainer_vars = {v.name: v for v in fake_tpu_sync.registrations[TpuSyncId("trainer", "0", "weights")].variables}
    assert set(trainer_vars) == sent
    qkv = trainer_vars[LAYER + "self_attn.qkv_proj.weight"]
    assert qkv.shape == [HIDDEN, tp * (Q_ROWS // tp + 2 * KV_ROWS // min(tp, KV_HEADS))]
    assert qkv.sharding_spec == (["", "fsdp"] if local_shards else ["", ""])
    assert trainer_vars["model.embed_tokens.weight"].sharding_spec == (["fsdp", ""] if local_shards else ["", ""])


def test_receive_into_vllm_with_tie_word_embeddings_is_refused(fake_tpu_sync):
    """receive_into_vllm=on (True) together with tie_word_embeddings is refused where the options are parsed: by the
    trainer ranks' engine, and by the driver before it starts a sync (nothing would fill vLLM's lm_head from the
    embedding). With tie_word_embeddings, auto (the default) and off (False) resolve to off; without it, on stays on."""
    with pytest.raises(ValueError, match=REFUSED_WITH_TIE):
        tpu_sync_engine.TPUSyncCheckpointEngine(receive_into_vllm=True, tie_word_embeddings=True)
    for value in ("on", "true"):  # command-line overrides may arrive as strings
        with pytest.raises(ValueError, match=REFUSED_WITH_TIE):
            tpu_sync_engine.TPUSyncCheckpointEngine(receive_into_vllm=value, tie_word_embeddings="1")
    events: list = []
    manager, _ = _make_manager([], None, [], events, receive_into_vllm=True, tie_word_embeddings=True)
    with pytest.raises(ValueError, match=REFUSED_WITH_TIE):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    assert events == []
    assert not hasattr(manager, "_tpu_sync_controller")

    engine = tpu_sync_engine.TPUSyncCheckpointEngine(receive_into_vllm=True, tie_word_embeddings=False)
    assert (engine.receive_into_vllm, engine.tie_word_embeddings) == ("on", False)
    engine = tpu_sync_engine.TPUSyncCheckpointEngine(receive_into_vllm=True)
    assert (engine.receive_into_vllm, engine.tie_word_embeddings) == ("on", None)
    for kwargs in ({}, {"receive_into_vllm": "auto"}, {"receive_into_vllm": False}, {"receive_into_vllm": "off"}):
        engine = tpu_sync_engine.TPUSyncCheckpointEngine(tie_word_embeddings=True, **kwargs)
        assert (engine.receive_into_vllm, engine.tie_word_embeddings) == ("off", True)
        assert engine._effective_receive_into_vllm is False


@pytest.mark.parametrize("receive_into_vllm", [None, "auto", False, "off"], ids=["default", "auto", "False", "off"])
def test_tie_word_embeddings_syncs_through_the_staging_buffers(fake_tpu_sync, worker_ext, caplog, receive_into_vllm):
    """On a dense FSDP == TP setup, where receive_into_vllm=auto binds vLLM's parameters (the control),
    tie_word_embeddings resolves auto to off, and off (False) stays off: the driver publishes the rollout's parameter
    description without the parameter list, every rank stages and installs, lm_head is copied from the embedding and
    the check passes."""
    tp = 2
    weights = {"current": _trainer_weights(seed=0)}

    def setup(**kwargs):
        models = [_FakeVllmModel(tp) for _ in range(tp)]
        samplers = [_make_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]
        engines = [_trainer_engine(rank, **kwargs) for rank in range(tp)]
        weights_for_rank = lambda rank: _LocalShardWeights(weights["current"], rank, tp)  # noqa: E731
        manager, _ = _make_manager(engines, weights_for_rank, samplers, [], **kwargs)
        return manager, models, samplers, engines

    # The control: the same setup without tie_word_embeddings receives straight into vLLM's parameters.
    manager, _, samplers, _ = setup()
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    assert all(sampler._tpu_sync_bound_names == set(VLLM_PARAMS) for sampler in samplers)

    fake_tpu_sync.registry_state = TpuSyncRendezvousState()
    fake_tpu_sync.registry = _FakeActorHandle(fake_tpu_sync.registry_state)
    kwargs = {"tie_word_embeddings": True}
    if receive_into_vllm is not None:
        kwargs["receive_into_vllm"] = receive_into_vllm
    manager, models, samplers, engines = setup(**kwargs)
    assert all((e.receive_into_vllm, e._effective_receive_into_vllm) == ("off", False) for e in engines)
    for step in (0, 1):
        weights["current"] = _trainer_weights(seed=step)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
            asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=step))
        for rank, model in enumerate(models):
            _assert_state(model, _expected_vllm_state(weights["current"], rank, tp, lm_head_from_embed=True))
        lines = _tied_lines(caplog.text, step)
        assert len(lines) == tp
        assert all("lm_head copied" in line and "(bitwise equal)" in line for line in lines)
    # With off the driver still asks once (for MoE quantization) and publishes the description without parameters.
    published = fake_tpu_sync.registry_state.get_vllm_params()
    assert published is not None and published.get("dense_receive_disabled") is True and "params" not in published
    assert all(not getattr(sampler, "_tpu_sync_bound_names", None) for sampler in samplers)
    assert "lm_head.weight" not in fake_tpu_sync.registry_state.get_global_shapes()


def test_receive_into_vllm_needs_fsdp_equal_to_tp_for_fused_parameters(fake_tpu_sync, worker_ext):
    """F != TP, or replicated KV heads with local shards, would need an exchange among trainer ranks for the fused
    qkv / gate_up (not implemented): when receive_into_vllm is forced on, the export fails clearly."""
    weights = _trainer_weights()
    manager, _, _ = _receive_into_vllm_setup(worker_ext, lambda rank: _LocalShardWeights(weights, rank, 4), 4, 2)
    with pytest.raises(Exception, match="FSDP degree 4 != rollout TP 2"):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    manager, _, _ = _receive_into_vllm_setup(worker_ext, lambda rank: _LocalShardWeights(weights, rank, 4), 4, 4)
    with pytest.raises(Exception, match="replicated KV heads"):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))


def test_receive_into_vllm_auto_enables_by_default_and_falls_back_when_unsupported(fake_tpu_sync, worker_ext, caplog):
    """Default ``receive_into_vllm="auto"`` binds vLLM parameters directly when supported (dense, FSDP == TP) and
    falls back cleanly to rollout staging buffers otherwise (FSDP != TP, replicated KV heads, MoE/hybrid models, or
    non-vLLM rollout workers such as SGLang)."""
    weights = _trainer_weights()

    # 1. Default ("auto") on supported dense FSDP=2 == TP=2 (including 0-D vLLM state_dict buffers like _k_scale):
    #    binds vLLM parameters directly with no staging copy.
    models = [_FakeVllmModel(2, flip_linears=True) for _ in range(2)]
    for m in models:
        m.model.layers[0].self_attn.register_buffer("_k_scale", torch.tensor(1.0, dtype=torch.float32))
    samplers = [_make_sampler(worker_ext, rank, 2, model) for rank, model in enumerate(models)]
    engines = [_trainer_engine(rank, verify_parity=True) for rank in range(2)]
    manager, _ = _make_manager(
        engines, lambda rank: _LocalShardWeights(weights, rank, 2), samplers, [], verify_parity=True
    )
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    for rank, model in enumerate(models):
        expected = {
            **_expected_vllm_state(weights, rank, 2, flip_linears=True),
            LAYER + "self_attn._k_scale": torch.tensor(1.0),
        }
        _assert_state(model, expected)
    for sampler, model in zip(samplers, models, strict=True):
        assert sampler._tpu_sync_bound_names == set(VLLM_PARAMS)
        assert {t.data_ptr() for t in sampler._tpu_sync_ws.tensors} == {
            p.data_ptr() for n, p in model.state_dict().items() if n in VLLM_PARAMS
        }

    # 2. Default ("auto") when FSDP=4 != TP=2: logs fallback and completes via staging buffers.
    fake_tpu_sync.registry_state = TpuSyncRendezvousState()
    fake_tpu_sync.registry = _FakeActorHandle(fake_tpu_sync.registry_state)
    models = [_FakeVllmModel(2, flip_o_proj=True) for _ in range(2)]
    samplers = [_make_sampler(worker_ext, rank, 2, model) for rank, model in enumerate(models)]
    engines = [_trainer_engine(rank, verify_parity=True) for rank in range(4)]
    manager, _ = _make_manager(
        engines, lambda rank: _LocalShardWeights(weights, rank, 4), samplers, [], verify_parity=True
    )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    assert "receive_into_vllm=auto falling back to rollout staging buffers" in caplog.text
    for rank, model in enumerate(models):
        _assert_state(model, _expected_vllm_state(weights, rank, 2, flip_o_proj=True))
    assert all(not getattr(s, "_tpu_sync_bound_names", None) for s in samplers)

    # 3. Default ("auto") on a model declaring MoE expert_params_mapping: falls back to staging buffers.
    fake_tpu_sync.registry_state = TpuSyncRendezvousState()
    fake_tpu_sync.registry = _FakeActorHandle(fake_tpu_sync.registry_state)
    models = [_FakeVllmModel(2) for _ in range(2)]
    for m in models:
        m.expert_params_mapping = [("w13_weight", "gate_proj.weight", 0, "w1")]
    samplers = [_make_sampler(worker_ext, rank, 2, model) for rank, model in enumerate(models)]
    engines = [_trainer_engine(rank, verify_parity=True) for rank in range(2)]
    manager, _ = _make_manager(
        engines, lambda rank: _LocalShardWeights(weights, rank, 2), samplers, [], verify_parity=True
    )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    assert "expert_params_mapping" in caplog.text
    for rank, model in enumerate(models):
        _assert_state(model, _expected_vllm_state(weights, rank, 2))
    assert all(not getattr(s, "_tpu_sync_bound_names", None) for s in samplers)

    # 4. Default ("auto") on a non-vLLM rollout worker (no vllm_config, e.g. SGLang): falls back to staging buffers.
    fake_tpu_sync.registry_state = TpuSyncRendezvousState()
    fake_tpu_sync.registry = _FakeActorHandle(fake_tpu_sync.registry_state)
    models = [_FakeVllmModel(2) for _ in range(2)]
    samplers = [_make_sampler(worker_ext, rank, 2, model) for rank, model in enumerate(models)]
    for s in samplers:
        del s.vllm_config
        s._get_tp_size = lambda: 2
        s._get_model_config = lambda: SimpleNamespace(get_total_num_kv_heads=lambda: KV_HEADS)
    engines = [_trainer_engine(rank, verify_parity=True) for rank in range(2)]
    manager, _ = _make_manager(
        engines, lambda rank: _LocalShardWeights(weights, rank, 2), samplers, [], verify_parity=True
    )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    assert "no vLLM parameter description" in caplog.text
    for rank, model in enumerate(models):
        _assert_state(model, _expected_vllm_state(weights, rank, 2))


def test_receive_into_vllm_exact_parity_compares_with_what_vllm_loaded(fake_tpu_sync, worker_ext):
    """The H2D overwrites vLLM's parameters itself, so the step-0 exact check compares them with a copy taken before
    it; a mismatch is reported like any other and generation is not resumed."""
    tp = 2
    weights = _trainer_weights()
    events: list = []
    manager, models, _ = _receive_into_vllm_setup(
        worker_ext, lambda rank: _LocalShardWeights(weights, rank, 2), 2, tp, events, verify_parity="exact"
    )
    for rank, model in enumerate(models):
        model.load_state_dict(_expected_vllm_state(weights, rank, tp, flip_linears=True))
    with torch.no_grad():
        models[1].model.layers[0].self_attn.qkv_proj.weight.add_(1)
    with pytest.raises(parity.TPUSyncParityError) as excinfo:
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    message = str(excinfo.value)
    assert "2 rollout ranks, [9] tensors checked per rank, 1 mismatched" in message
    assert "rank 1: model.layers.0.self_attn.qkv_proj.weight: max|diff|=1" in message
    for rank, model in enumerate(models):
        _assert_state(model, _expected_vllm_state(weights, rank, tp, flip_linears=True))
    assert "resume" not in events


def test_build_vllm_layout_export_full_fused_orders_rank_slices():
    """A full fused tensor on every trainer rank is re-ordered rank by rank: slice r is [q_r; k_r; v_r]."""
    weights = _trainer_weights()
    tp = 2
    params = {
        LAYER + "self_attn.qkv_proj.weight": vllm_layout.VllmParam(
            (HIDDEN, (Q_ROWS + 2 * KV_ROWS) // tp), "torch.bfloat16", True, tuple(QKV), (Q_ROWS, KV_ROWS, KV_ROWS)
        ),
        LAYER + "self_attn.o_proj.weight": vllm_layout.VllmParam((Q_ROWS // tp, HIDDEN), "torch.bfloat16", True),
        "model.norm.weight": vllm_layout.VllmParam((HIDDEN,), "torch.bfloat16", False),
    }
    export = vllm_layout.build_vllm_layout_export(list(weights.items()), {}, params, tp)
    out = dict(export.weights)
    assert set(out) == set(params) and not export.shards
    q, k, v = (weights[n] for n in QKV)
    expected = torch.cat([torch.cat([t.chunk(tp)[r] for t in (q, k, v)]) for r in range(tp)]).T
    assert torch.equal(out[LAYER + "self_attn.qkv_proj.weight"], expected)
    assert torch.equal(out[LAYER + "self_attn.o_proj.weight"], weights[LAYER + "self_attn.o_proj.weight"].T)
    assert torch.equal(out["model.norm.weight"], weights["model.norm.weight"])
    assert export.sources[LAYER + "self_attn.qkv_proj.weight"] == tuple(QKV)


def test_build_vllm_layout_export_follows_vllm_fusion_not_a_table():
    """The fusion comes from vLLM's description, not from a built-in name table: a fused module under any name
    (``mlp.w13`` <- gate, up) is exported as vLLM holds it, and ``qkv_proj`` with replicated KV heads (TP > KV
    heads) follows the reported ``kv_replicas``."""
    weights = _trainer_weights()
    gate, up = weights[LAYER + "mlp.gate_proj.weight"], weights[LAYER + "mlp.up_proj.weight"]
    tp = 2
    params = {
        LAYER + "mlp.w13.weight": vllm_layout.VllmParam(
            (2 * INTERMEDIATE // tp, HIDDEN),
            "torch.bfloat16",
            False,
            (LAYER + "mlp.gate_proj.weight", LAYER + "mlp.up_proj.weight"),
            (INTERMEDIATE, INTERMEDIATE),
        ),
    }
    out = dict(vllm_layout.build_vllm_layout_export(list(weights.items()), {}, params, tp).weights)
    expected = torch.cat([torch.cat([gate.chunk(tp)[r], up.chunk(tp)[r]]) for r in range(tp)])
    assert torch.equal(out[LAYER + "mlp.w13.weight"], expected)

    tp = 4  # > KV_HEADS: each KV head is replicated on 2 ranks
    q, k, v = (weights[n] for n in QKV)
    local_rows = Q_ROWS // tp + 2 * KV_ROWS // KV_HEADS
    params = {
        LAYER + "self_attn.qkv_proj.weight": vllm_layout.VllmParam(
            (local_rows, HIDDEN), "torch.bfloat16", False, tuple(QKV), (Q_ROWS, KV_ROWS, KV_ROWS), kv_replicas=2
        ),
    }
    out = dict(vllm_layout.build_vllm_layout_export(list(weights.items()), {}, params, tp).weights)
    expected = torch.cat(
        [torch.cat([q.chunk(tp)[r], k.chunk(KV_HEADS)[r // 2], v.chunk(KV_HEADS)[r // 2]]) for r in range(tp)]
    )
    assert torch.equal(out[LAYER + "self_attn.qkv_proj.weight"], expected)
    # A wrong replication factor does not add up to vLLM's rows.
    params[LAYER + "self_attn.qkv_proj.weight"] = vllm_layout.VllmParam(
        (local_rows, HIDDEN), "torch.bfloat16", False, tuple(QKV), (Q_ROWS, KV_ROWS, KV_ROWS), kv_replicas=1
    )
    with pytest.raises(vllm_layout.VllmLayoutError, match="rows per rank"):
        vllm_layout.build_vllm_layout_export(list(weights.items()), {}, params, tp)

    # A source the trainer does not have is an error, not a silent drop.
    bad = {
        LAYER + "mlp.gate_up_proj.weight": vllm_layout.VllmParam(
            (2 * INTERMEDIATE // 2, HIDDEN),
            "torch.bfloat16",
            False,
            (LAYER + "mlp.gate_proj.weight", LAYER + "mlp.nope.weight"),
        )
    }
    with pytest.raises(vllm_layout.VllmLayoutError, match="no tensor for its vLLM sources"):
        vllm_layout.build_vllm_layout_export(list(weights.items()), {}, bad, 2)
    # Source rows that do not add up to vLLM's output sizes are an error too.
    bad = {
        LAYER + "mlp.gate_up_proj.weight": vllm_layout.VllmParam(
            (2 * INTERMEDIATE // 2, HIDDEN),
            "torch.bfloat16",
            False,
            (LAYER + "mlp.gate_proj.weight", LAYER + "mlp.up_proj.weight"),
            (INTERMEDIATE, INTERMEDIATE + 1),
        )
    }
    with pytest.raises(vllm_layout.VllmLayoutError, match="output sizes"):
        vllm_layout.build_vllm_layout_export(list(weights.items()), {}, bad, 2)


def test_build_vllm_layout_export_sharded_fused_with_gather():
    """Sharded fused parameters use ``gather`` when F != TP or KV heads are replicated, re-shard back to 1/F when
    divisible (else emit full), and skip ``gather`` on the F == TP fast path."""
    weights = _trainer_weights()
    gate, up = weights[LAYER + "mlp.gate_proj.weight"], weights[LAYER + "mlp.up_proj.weight"]
    q, k, v = (weights[n] for n in QKV)

    def make_gather(full_by_local: dict[int, torch.Tensor]):
        calls: list[tuple[int, int]] = []

        def gather(local: torch.Tensor, num_shards: int, shard_index: int) -> torch.Tensor:
            calls.append((num_shards, shard_index))
            return full_by_local[local.data_ptr()]

        return gather, calls

    # 1. F == TP (2 == 2), kv_replicas == 1: fast local path must not call gather.
    params_eq = {
        LAYER + "mlp.gate_up_proj.weight": vllm_layout.VllmParam(
            (HIDDEN, 2 * INTERMEDIATE // 2),
            "torch.bfloat16",
            True,
            (LAYER + "mlp.gate_proj.weight", LAYER + "mlp.up_proj.weight"),
            (INTERMEDIATE, INTERMEDIATE),
        ),
    }
    local_g, local_u = gate.chunk(2)[0], up.chunk(2)[0]
    gather_eq, calls_eq = make_gather({local_g.data_ptr(): gate, local_u.data_ptr(): up})
    export_eq = vllm_layout.build_vllm_layout_export(
        [(LAYER + "mlp.gate_proj.weight", local_g), (LAYER + "mlp.up_proj.weight", local_u)],
        {LAYER + "mlp.gate_proj.weight": (2, 0), LAYER + "mlp.up_proj.weight": (2, 0)},
        params_eq,
        tp_size=2,
        gather=gather_eq,
    )
    assert calls_eq == []
    assert export_eq.shards[LAYER + "mlp.gate_up_proj.weight"] == (2, 0, 1)

    # 2. F=4 != TP=2, flipped gate_up_proj: gathers per source, re-shards back to 4 blocks on dim 1.
    rank_blocks = []
    for f_rank in range(4):
        lg, lu = gate.chunk(4)[f_rank], up.chunk(4)[f_rank]
        g_fn, calls = make_gather({lg.data_ptr(): gate, lu.data_ptr(): up})
        exp = vllm_layout.build_vllm_layout_export(
            [(LAYER + "mlp.gate_proj.weight", lg), (LAYER + "mlp.up_proj.weight", lu)],
            {LAYER + "mlp.gate_proj.weight": (4, f_rank), LAYER + "mlp.up_proj.weight": (4, f_rank)},
            params_eq,
            tp_size=2,
            gather=g_fn,
        )
        assert len(calls) == 2
        assert exp.shards[LAYER + "mlp.gate_up_proj.weight"] == (4, f_rank, 1)
        rank_blocks.append(dict(exp.weights)[LAYER + "mlp.gate_up_proj.weight"])
    expected_global = torch.cat([torch.cat([gate.chunk(2)[r], up.chunk(2)[r]]) for r in range(2)]).T
    assert torch.equal(torch.cat(rank_blocks, dim=1), expected_global)

    # 3. F=2 != TP=4 with kv_replicas=2 (TP > KV_HEADS): gathers q/k/v and re-shards back to 2 blocks on dim 1.
    tp = 4
    local_rows = Q_ROWS // tp + 2 * KV_ROWS // KV_HEADS
    params_qkv = {
        LAYER + "self_attn.qkv_proj.weight": vllm_layout.VllmParam(
            (HIDDEN, local_rows), "torch.bfloat16", True, tuple(QKV), (Q_ROWS, KV_ROWS, KV_ROWS), kv_replicas=2
        ),
    }
    qkv_blocks = []
    for f_rank in range(2):
        lq, lk, lv = q.chunk(2)[f_rank], k.chunk(2)[f_rank], v.chunk(2)[f_rank]
        g_fn, calls = make_gather({lq.data_ptr(): q, lk.data_ptr(): k, lv.data_ptr(): v})
        exp = vllm_layout.build_vllm_layout_export(
            list(zip(QKV, (lq, lk, lv), strict=True)),
            {n: (2, f_rank) for n in QKV},
            params_qkv,
            tp_size=tp,
            gather=g_fn,
        )
        assert len(calls) == 3
        assert exp.shards[LAYER + "self_attn.qkv_proj.weight"] == (2, f_rank, 1)
        qkv_blocks.append(dict(exp.weights)[LAYER + "self_attn.qkv_proj.weight"])
    expected_qkv = torch.cat(
        [torch.cat([q.chunk(tp)[r], k.chunk(KV_HEADS)[r // 2], v.chunk(KV_HEADS)[r // 2]]) for r in range(tp)]
    ).T
    assert torch.equal(torch.cat(qkv_blocks, dim=1), expected_qkv)


@pytest.mark.parametrize("fsdp,tp", [(4, 2), (2, 4)])
def test_receive_into_vllm_fsdp_ne_tp_end_to_end(fake_tpu_sync, worker_ext, monkeypatch, fsdp, tp):
    """With a distributed gather hook, ``receive_into_vllm=auto`` binds vLLM's parameters directly (no staging) even
    when FSDP != TP or TP > KV_HEADS (replicated GQA KV heads)."""
    weights = _trainer_weights()
    models = [_FakeVllmModel(tp, flip_linears=True) for _ in range(tp)]
    samplers = [_make_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]
    engines = [_trainer_engine(rank, verify_parity=True) for rank in range(fsdp)]

    def fake_gather(local_tensor: torch.Tensor, num_shards: int, shard_index: int) -> torch.Tensor:
        assert num_shards == fsdp
        for full in weights.values():
            if full.ndim == local_tensor.ndim and full.shape[0] == local_tensor.shape[0] * fsdp:
                if torch.equal(full.chunk(fsdp, dim=0)[shard_index], local_tensor):
                    return full
        raise AssertionError(f"Could not match local shard {tuple(local_tensor.shape)} on rank {shard_index}")

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(tpu_sync_engine.TPUSyncCheckpointEngine, "_gather_fsdp_shard", staticmethod(fake_gather))

    manager, _ = _make_manager(
        engines, lambda rank: _LocalShardWeights(weights, rank, fsdp), samplers, [], verify_parity=True
    )
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))

    for rank, model in enumerate(models):
        _assert_state(model, _expected_vllm_state(weights, rank, tp, flip_linears=True))
    for sampler, model in zip(samplers, models, strict=True):
        assert sampler._tpu_sync_bound_names == set(VLLM_PARAMS)
        assert {t.data_ptr() for t in sampler._tpu_sync_ws.tensors} == {
            p.data_ptr() for n, p in model.state_dict().items() if n in VLLM_PARAMS
        }


def test_describe_vllm_params_reports_vllm_fusion_sources(fake_tpu_sync, worker_ext):
    """The rollout reports each fused parameter's HF sources, output sizes and KV replication from the vLLM model
    (``packed_modules_mapping`` + the fused module), so the trainer needs no model knowledge."""
    tp = 4
    sampler = _make_sampler(worker_ext, 0, tp, _FakeVllmModel(tp, flip_linears=True))
    desc = sampler.describe_vllm_params()
    assert desc["tp_size"] == tp
    qkv = vllm_layout.VllmParam.from_dict(desc["params"][LAYER + "self_attn.qkv_proj.weight"])
    assert qkv.sources == tuple(QKV)
    assert qkv.output_sizes == (Q_ROWS, KV_ROWS, KV_ROWS)
    assert qkv.kv_replicas == tp // KV_HEADS and qkv.flipped
    gate_up = vllm_layout.VllmParam.from_dict(desc["params"][LAYER + "mlp.gate_up_proj.weight"])
    assert gate_up.sources == (LAYER + "mlp.gate_proj.weight", LAYER + "mlp.up_proj.weight")
    assert gate_up.output_sizes == (INTERMEDIATE, INTERMEDIATE) and gate_up.kv_replicas == 1
    o_proj = vllm_layout.VllmParam.from_dict(desc["params"][LAYER + "self_attn.o_proj.weight"])
    assert o_proj.sources == () and o_proj.output_sizes == ()


def test_parity_check_with_local_shards_waits_for_every_rank_and_reports_mismatch(
    fake_tpu_sync, worker_ext, caplog, monkeypatch
):
    tp, trainer_ranks = 2, 2
    weights = _trainer_weights()
    samplers = [_make_sampler(worker_ext, rank, tp, _FakeVllmModel(tp)) for rank in range(tp)]
    manager, _ = _make_manager(
        [_trainer_engine(rank, verify_parity=True) for rank in range(trainer_ranks)],
        lambda rank: _LocalShardWeights(weights, rank, trainer_ranks),
        samplers,
        [],
        verify_parity=True,
    )
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    state = fake_tpu_sync.registry_state
    assert sorted(state.get_stats(1)["ranks"]) == list(range(trainer_ranks))

    # A rank whose stats never arrive: the check gives up waiting and fails on the incomplete stats.
    ranks = state.stats[1]["ranks"]
    missing = ranks.pop(1)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(tpu_sync_engine.asyncio, "sleep", lambda _: real_sleep(0))
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        with pytest.raises(parity.TPUSyncParityError, match=r"Step 1\] Incomplete trainer stats: 1 of 2 trainer"):
            asyncio.run(tpu_sync_engine._verify_parity(manager, global_steps=1))
    assert "PARITY VERIFIED" not in caplog.text
    ranks[1] = missing

    # A corrupted rollout tensor is reported against the merged trainer stats.
    samplers[1]._tpu_sync_staging["model.embed_tokens.weight"].zero_()
    with pytest.raises(parity.TPUSyncParityError, match=r"TPU-SYNC PARITY MISMATCH \| Step 1\]") as excinfo:
        asyncio.run(tpu_sync_engine._verify_parity(manager, global_steps=1))
    assert "model.embed_tokens.weight" in str(excinfo.value)


def test_parity_check_reports_mismatch(fake_tpu_sync, worker_ext):
    tp = 2
    weights = _trainer_weights()
    samplers = [_make_sampler(worker_ext, rank, tp, _FakeVllmModel(tp)) for rank in range(tp)]
    manager, _ = _make_manager(
        [_trainer_engine(rank, verify_parity=True) for rank in range(2)],
        lambda rank: iter(weights.items()),
        samplers,
        [],
        verify_parity=True,
    )
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))

    samplers[1]._tpu_sync_staging["model.embed_tokens.weight"].zero_()
    with pytest.raises(parity.TPUSyncParityError, match=r"TPU-SYNC PARITY MISMATCH \| Step 1\]") as excinfo:
        asyncio.run(tpu_sync_engine._verify_parity(manager, global_steps=1))
    assert "model.embed_tokens.weight" in str(excinfo.value)


def _norm_parity_setup(worker_ext, weights, trainer_verify_parity=True):
    """TP=2 rollout and 2 trainer ranks with ``verify_parity=norm`` on the driver (and, by default, the trainer)."""
    samplers = [_make_sampler(worker_ext, rank, 2, _FakeVllmModel(2)) for rank in range(2)]
    events: list = []
    manager, server = _make_manager(
        [_trainer_engine(rank, verify_parity=trainer_verify_parity) for rank in range(2)],
        lambda rank: iter(weights.items()),
        samplers,
        events,
        verify_parity="norm",
    )
    return manager, server, samplers, events


def _rpc_without_results(server, monkeypatch, methods):
    """Makes ``server`` run ``methods`` on its workers but return no results, like a server that drops them."""
    real_rpc = server.collective_rpc

    def collective_rpc(method, **kwargs):
        result = real_rpc(method, **kwargs)
        return None if method in methods else result

    monkeypatch.setattr(server, "collective_rpc", collective_rpc)


def test_norm_parity_mismatch_fails_the_sync_without_resuming(fake_tpu_sync, worker_ext):
    weights = _trainer_weights()
    manager, _, samplers, events = _norm_parity_setup(worker_ext, weights)
    # One rollout worker ends up with a wrong tensor after its install.
    real_install = samplers[1].install_tpu_sync_weights

    def install_and_corrupt(**kwargs):
        result = real_install(**kwargs)
        samplers[1]._tpu_sync_staging["model.embed_tokens.weight"].zero_()
        return result

    samplers[1].install_tpu_sync_weights = install_and_corrupt
    with pytest.raises(parity.TPUSyncParityError, match=r"TPU-SYNC PARITY MISMATCH \| Step 1\]") as excinfo:
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    assert "model.embed_tokens.weight" in str(excinfo.value)
    assert events[-2:] == ["set_global_steps", "get_model_weights_stats"]  # checked, then stopped: no "resume"


def test_norm_parity_fails_the_sync_without_trainer_stats(fake_tpu_sync, worker_ext, monkeypatch):
    # The trainer ranks post no norms (here: norm check off on the trainer side), so there is nothing to compare.
    manager, _, _, events = _norm_parity_setup(worker_ext, _trainer_weights(), trainer_verify_parity=False)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(parity.asyncio, "sleep", lambda _: real_sleep(0))
    with pytest.raises(parity.TPUSyncParityError, match=r"Step 1\] Incomplete trainer stats: 0 of 2 trainer ranks"):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    assert "install_tpu_sync_weights" in events and "resume" not in events


def test_norm_parity_fails_the_sync_without_rollout_stats(fake_tpu_sync, worker_ext, monkeypatch):
    manager, server, _, events = _norm_parity_setup(worker_ext, _trainer_weights())
    _rpc_without_results(server, monkeypatch, {"get_model_weights_stats"})
    with pytest.raises(parity.TPUSyncParityError, match=r"Step 1\] No sampler worker stats"):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    assert "resume" not in events


def test_exact_parity_fails_the_sync_without_rollout_results(fake_tpu_sync, worker_ext, monkeypatch):
    weights = _trainer_weights()
    manager, _, events = _exact_parity_setup(worker_ext, weights, 2, "exact")
    _rpc_without_results(manager.replicas[0].server_handle._obj, monkeypatch, {"install_tpu_sync_weights"})
    with pytest.raises(parity.TPUSyncParityError, match=r"Step 0\] no rollout worker returned a result"):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    assert "resume" not in events


def test_update_tpu_sync_weights_returns_phase_timings_and_slowest_worker_h2d(fake_tpu_sync, worker_ext, monkeypatch):
    """The ``timing_s/tpu-sync/*`` step metrics: ``sampler_h2d_pure`` is the slowest worker's H2D time over every
    replica, and is left out when the rollout servers do not pass the worker results back."""
    tp, num_replicas = 2, 2
    weights = _trainer_weights()
    samplers = [
        [_make_sampler(worker_ext, rank, tp, _FakeVllmModel(tp)) for rank in range(tp)] for _ in range(num_replicas)
    ]

    def with_h2d(install, h2d):
        """``install``, reporting ``h2d`` as its host-to-device time."""
        return lambda **kwargs: {**install(**kwargs), "h2d": h2d}

    h2d_times = [0.25, 0.5, 0.75, 0.125]  # The slowest worker is rank 0 of replica 1.
    for sampler, h2d in zip(itertools.chain.from_iterable(samplers), h2d_times, strict=True):
        sampler.install_tpu_sync_weights = with_h2d(sampler.install_tpu_sync_weights, h2d)
    manager, _ = _make_manager(
        [_trainer_engine(0)], lambda rank: iter(weights.items()), None, [], replica_samplers=samplers
    )
    assert len(manager.replicas) == num_replicas

    metrics = asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    assert set(metrics) == TIMING_KEYS and min(metrics.values()) >= 0
    assert metrics["timing_s/tpu-sync/sampler_h2d_pure"] == 0.75

    for replica in manager.replicas:
        _rpc_without_results(replica.server_handle._obj, monkeypatch, {"install_tpu_sync_weights"})
    metrics = asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=2))
    assert set(metrics) == TIMING_KEYS - {"timing_s/tpu-sync/sampler_h2d_pure"}


def test_update_tpu_sync_weights_pauses_after_the_transfer_and_resumes_before_the_release(
    fake_tpu_sync, worker_ext, monkeypatch
):
    """The rollout is paused after the transfer, right before the install, and generation resumes before the
    trainer frees its send buffers."""
    tp = 2
    weights = _trainer_weights()
    samplers = [_make_sampler(worker_ext, rank, tp, _FakeVllmModel(tp)) for rank in range(tp)]
    events: list = []
    manager, _ = _make_manager(
        [_trainer_engine(rank) for rank in range(2)], lambda rank: iter(weights.items()), samplers, events
    )
    # Record when the transfer finishes and when the trainer's buffer release completes (ray.get on its refs).
    real_transfer = fake_tpu_sync.transfer

    def transfer(*args, **kwargs):
        result = real_transfer(*args, **kwargs)
        events.append("transfer_done")
        return result

    monkeypatch.setattr(fake_tpu_sync, "transfer", transfer)
    real_get = tpu_sync_engine.ray.get

    def get(refs, timeout=None):
        fns = [getattr(ref, "_fn", None) for ref in refs] if isinstance(refs, list) else []
        names = {getattr(fn, "__name__", "") for fn in fns}
        result = real_get(refs, timeout=timeout)
        if "release_sync_buffers" in names:
            events.append("release_done")
        return result

    monkeypatch.setattr(tpu_sync_engine.ray, "get", get)
    metrics = asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    assert events.index("transfer_done") < events.index("abort") < events.index("install_tpu_sync_weights")
    assert events.index("resume") < events.index("release_done")
    assert metrics["timing_s/tpu-sync/rollout_paused"] > 0


def test_update_tpu_sync_weights_step_0_does_not_pause(fake_tpu_sync, worker_ext):
    tp = 2
    weights = _trainer_weights()
    samplers = [_make_sampler(worker_ext, rank, tp, _FakeVllmModel(tp)) for rank in range(tp)]
    events: list = []
    manager, _ = _make_manager(
        [_trainer_engine(rank) for rank in range(2)], lambda rank: iter(weights.items()), samplers, events
    )
    metrics = asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    assert "abort" not in events
    assert metrics["timing_s/tpu-sync/rollout_paused"] == 0.0


def _keep_kv_setup(worker_ext, pause=None):
    """One replica with ``keep_kv_across_sync`` on; ``pause`` (if set) is its ``pause_generation_keep_kv``."""
    tp = 2
    weights = _trainer_weights()
    samplers = [_make_sampler(worker_ext, rank, tp, _FakeVllmModel(tp)) for rank in range(tp)]
    events: list = []
    manager, _ = _make_manager(
        [_trainer_engine(rank) for rank in range(2)],
        lambda rank: iter(weights.items()),
        samplers,
        events,
        keep_kv_across_sync=True,
    )
    # Real replicas always carry their rollout config; keep_kv_across_sync refuses a replica without one.
    manager.replicas[0].config = _rollout_config(prefix_caching=False)
    if pause is not None:
        manager.replicas[0].pause_generation_keep_kv = lambda: pause(events)
    return manager, events


def test_keep_kv_across_sync_pauses_without_aborting(fake_tpu_sync, worker_ext):
    """With keep_kv_across_sync the rollout pauses in keep mode before the install instead of aborting."""

    async def pause(events):
        events.append("pause_keep_kv")
        return 3

    manager, events = _keep_kv_setup(worker_ext, pause)
    metrics = asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    assert "abort" not in events
    assert events.index("pause_keep_kv") < events.index("install_tpu_sync_weights") < events.index("resume")
    assert metrics["timing_s/tpu-sync/rollout_paused"] > 0

    # The step-0 sync does not pause the rollout at all.
    events.clear()
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    assert "pause_keep_kv" not in events and "abort" not in events


@pytest.mark.parametrize("has_method", [False, True])
def test_keep_kv_across_sync_falls_back_to_abort(fake_tpu_sync, worker_ext, has_method):
    """A replica that cannot pause in keep mode (no method, or an old vLLM) makes the sync abort instead; it is not
    dropped."""

    async def pause(events):
        raise RuntimeError("keep_kv_across_sync needs vLLM >= 0.32")

    manager, events = _keep_kv_setup(worker_ext, pause if has_method else None)
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    assert events.index("abort") < events.index("install_tpu_sync_weights") < events.index("resume")
    assert tpu_sync_engine._live_replicas(manager) == list(enumerate(manager.replicas))


def _rollout_config(prefix_caching=True, invalidation="reset", vllm_kwargs=None, prefix_cache_salt=None):
    return SimpleNamespace(
        enable_prefix_caching=prefix_caching,
        external_kv_cache_invalidation=invalidation,
        prefix_cache_salt=prefix_cache_salt,
        engine_kwargs={"vllm": vllm_kwargs or {}},
    )


@pytest.mark.parametrize(
    "prefix_caching,invalidation,vllm_kwargs,refused",
    [
        (True, "reset", None, True),
        (True, "salt", None, False),
        (False, "reset", None, False),
        # engine_kwargs.vllm is merged over enable_prefix_caching when the server builds vLLM's arguments.
        (True, "reset", {"no_enable_prefix_caching": True}, False),
        (True, "reset", {"no_enable_prefix_caching": None}, True),
        (False, "reset", {"enable_prefix_caching": True}, True),
        (False, "reset", {"enable-prefix-caching": "true"}, True),
    ],
)
@pytest.mark.parametrize("global_steps", [0, 1])
def test_keep_kv_across_sync_needs_salt_with_prefix_caching(
    fake_tpu_sync, worker_ext, prefix_caching, invalidation, vllm_kwargs, refused, global_steps
):
    """The keep pause keeps the prefix cache, so an unsalted one would serve old-weight prefix KV to requests started
    after the sync. The sync refuses that configuration before the trainer exports anything, from the step-0 sync."""

    async def pause(events):
        events.append("pause_keep_kv")
        return 0

    manager, events = _keep_kv_setup(worker_ext, pause)
    manager.replicas[0].config = _rollout_config(prefix_caching, invalidation, vllm_kwargs)
    if refused:
        with pytest.raises(ValueError, match="prefix_cache_salt\\.enable=true"):
            asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=global_steps))
        assert "update_weights" not in events and "install_tpu_sync_weights" not in events
    else:
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=global_steps))
        assert "install_tpu_sync_weights" in events


def _ensure_verl_salt_predicate(monkeypatch):
    """Use verl's real prefix_cache_salting_enabled when installed; otherwise stub it for pre-verl#9230 CI."""
    try:
        from verl.workers.rollout.replica import prefix_cache_salting_enabled as _real  # noqa: F401

        return
    except ImportError:
        pass

    def _stub(config):
        if getattr(config, "external_kv_cache_invalidation", "reset") == "salt":
            return True
        salt_cfg = getattr(config, "prefix_cache_salt", None)
        if salt_cfg is None:
            return False
        return bool(salt_cfg.get("enable", False) if hasattr(salt_cfg, "get") else getattr(salt_cfg, "enable", False))

    fake_replica = ModuleType("verl.workers.rollout.replica")
    fake_replica.prefix_cache_salting_enabled = _stub  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "verl.workers.rollout.replica", fake_replica)


@pytest.mark.parametrize(
    "prefix_cache_salt,refused",
    [
        (SimpleNamespace(enable=True, carried_max_age=3), False),
        ({"enable": True, "carried_max_age": 0}, False),
        (SimpleNamespace(enable=False, carried_max_age=0), True),
        ({"enable": False}, True),
    ],
)
def test_keep_kv_across_sync_accepts_decoupled_prefix_cache_salt_config(
    fake_tpu_sync, worker_ext, monkeypatch, prefix_cache_salt, refused
):
    """verl#9230 decouples local prefix-cache salting (prefix_cache_salt.enable=True) from
    external_kv_cache_invalidation='reset'; keep_kv_across_sync must accept it and enforce global_steps."""
    _ensure_verl_salt_predicate(monkeypatch)

    async def pause(events):
        events.append("pause_keep_kv")
        return 0

    manager, events = _keep_kv_setup(worker_ext, pause)
    manager.replicas[0].config = _rollout_config(
        prefix_caching=True, invalidation="reset", prefix_cache_salt=prefix_cache_salt
    )
    if refused:
        with pytest.raises(ValueError, match="prefix_cache_salt\\.enable=true"):
            asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
        assert "install_tpu_sync_weights" not in events
    else:
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
        assert "install_tpu_sync_weights" in events
        # Salted configs still require global_steps on every weight update.
        with pytest.raises(ValueError, match="requires global_steps"):
            asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=None))


def test_salted_delegates_to_verl_prefix_cache_salting_enabled_and_fails_closed_on_older_verl(monkeypatch):
    """_salted() delegates to verl.workers.rollout.replica.prefix_cache_salting_enabled when available, and fails
    closed to legacy external_kv_cache_invalidation=='salt' only on an older verl without the predicate."""
    cfg_local = _rollout_config(invalidation="reset", prefix_cache_salt=SimpleNamespace(enable=True, carried_max_age=3))
    cfg_legacy = _rollout_config(invalidation="salt")
    cfg_off = _rollout_config(invalidation="reset")

    called = []
    fake_replica = ModuleType("verl.workers.rollout.replica")

    def fake_enabled(config):
        called.append(config)
        return config is cfg_local

    fake_replica.prefix_cache_salting_enabled = fake_enabled  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "verl.workers.rollout.replica", fake_replica)
    assert tpu_sync_engine._salted(cfg_local) is True
    assert tpu_sync_engine._salted(cfg_off) is False
    assert called == [cfg_local, cfg_off]

    # Simulate an older verl whose replica module lacks prefix_cache_salting_enabled:
    # must fail closed for prefix_cache_salt.enable (older verl does not salt requests for it).
    monkeypatch.setitem(sys.modules, "verl.workers.rollout.replica", ModuleType("verl.workers.rollout.replica"))
    assert tpu_sync_engine._salted(cfg_local) is False
    assert tpu_sync_engine._salted(cfg_legacy) is True
    assert tpu_sync_engine._salted(cfg_off) is False


def test_salt_requires_global_steps(fake_tpu_sync, worker_ext):
    """Requests are salted by global_steps; a sync without one would leave every salt at the same value."""
    manager, events = _keep_kv_setup(worker_ext)
    manager.replicas[0].config = _rollout_config(invalidation="salt")
    with pytest.raises(ValueError, match="requires global_steps"):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=None))
    assert "update_weights" not in events


@pytest.mark.parametrize("invalidation", ["salt", "reset"])
def test_keep_kv_gate_timeout(fake_tpu_sync, worker_ext, invalidation):
    """A gate-barrier timeout is not "keep mode unsupported". Under "salt" the replica is dropped (with one replica,
    none is left and the sync stops); under "reset" (where the server only warns) the rollout aborts instead."""

    async def pause(events):
        events.append("pause_keep_kv")
        raise SubmissionGateTimeoutError("Submission gate barrier timed out with 1 admission(s) in flight")

    manager, events = _keep_kv_setup(worker_ext, pause)
    # Prefix caching off under "reset", so the keep-KV configuration guard lets the sync reach the pause.
    manager.replicas[0].config = _rollout_config(prefix_caching=invalidation == "salt", invalidation=invalidation)
    if invalidation == "salt":
        with pytest.raises(RuntimeError, match="every rollout replica failed pause_generation_keep_kv"):
            asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
        assert "abort" not in events and "install_tpu_sync_weights" not in events
    else:
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
        assert events.index("abort") < events.index("install_tpu_sync_weights") < events.index("resume")


@pytest.mark.parametrize(
    "error,falls_back",
    [(KeepKVUnsupportedError("keep_kv_across_sync needs vLLM >= 0.32"), True), (RuntimeError("boom"), False)],
)
def test_keep_kv_failure_under_salt(fake_tpu_sync, worker_ext, error, falls_back):
    """Under "salt" only an unsupported keep pause falls back to aborting; any other failure drops the replica (with
    one replica, none is left and the sync stops)."""

    async def pause(events):
        events.append("pause_keep_kv")
        raise error

    manager, events = _keep_kv_setup(worker_ext, pause)
    manager.replicas[0].config = _rollout_config(invalidation="salt")
    if falls_back:
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
        assert events.index("abort") < events.index("install_tpu_sync_weights") < events.index("resume")
    else:
        with pytest.raises(RuntimeError, match="every rollout replica failed"):
            asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
        assert "install_tpu_sync_weights" not in events


def test_abort_failure_under_salt_stops_the_sync(fake_tpu_sync, worker_ext):
    """Under "salt" the weights must not change while an old-salt request may still be admitted, so a failed abort
    stops the sync instead of being logged and skipped."""
    manager, events = _keep_kv_setup(worker_ext)
    manager.config.engine_kwargs["tpu-sync"]["keep_kv_across_sync"] = False
    manager.replicas[0].config = _rollout_config(invalidation="salt")

    async def abort_replicas():
        events.append("abort")
        raise RuntimeError("Submission gate barrier timed out with 1 admission(s) in flight")

    manager.abort_replicas = abort_replicas
    # The manager-wide abort fails, the per-replica retry finds no replica that answers, and the error surfaces.
    with pytest.raises(RuntimeError):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    assert "install_tpu_sync_weights" not in events


@pytest.mark.parametrize("configured", ["unset", None])
def test_effective_prefix_caching_defaults_to_vllm_default(configured):
    """An unset or None enable_prefix_caching leaves vLLM's own default, which is on in the v1 engine."""
    config = _rollout_config(prefix_caching=None)
    if configured == "unset":
        del config.enable_prefix_caching
    assert tpu_sync_engine._effective_prefix_caching(config)
    disabled = _rollout_config(vllm_kwargs={"no_enable_prefix_caching": True})
    assert not tpu_sync_engine._effective_prefix_caching(disabled)


def test_none_engine_kwargs_override_keeps_the_configured_prefix_caching():
    """vLLMHttpServer drops None engine_kwargs before merging, so enable_prefix_caching=False with
    engine_kwargs.vllm={"enable_prefix_caching": None} still serves with --no-enable-prefix-caching."""
    config = _rollout_config(prefix_caching=False, vllm_kwargs={"enable_prefix_caching": None})
    assert not tpu_sync_engine._effective_prefix_caching(config)


def test_keep_kv_guard_needs_the_replicas(fake_tpu_sync, worker_ext):
    """A manager with neither replicas nor a rollout pool would let the configuration guard pass vacuously; it is
    refused instead, and so is a replica without a rollout config."""
    keep = SimpleNamespace(keep_kv_across_sync=True)
    manager, events = _keep_kv_setup(worker_ext)
    manager.replicas = None
    with pytest.raises(ValueError, match="rollout replicas or rollout pool"):
        asyncio.run(tpu_sync_engine._check_salt_and_keep_kv(manager, keep, 1))
    manager, events = _keep_kv_setup(worker_ext)
    del manager.replicas[0].config
    with pytest.raises(ValueError, match="rollout config of every replica"):
        asyncio.run(tpu_sync_engine._check_salt_and_keep_kv(manager, keep, 1))


def test_salt_abort_drops_a_failing_replica_and_syncs_the_rest(monkeypatch):
    """With several replicas, one that fails the abort under "salt" is dropped from the sync and from request
    routing (it keeps its old weights and stops receiving requests); the others continue."""
    manager, replicas, balancer = _dead_replica_manager(monkeypatch, ["ok", "raise", "ok"])
    for replica in replicas:
        replica.config = _rollout_config(invalidation="salt")

    async def manager_abort():
        raise RuntimeError("Submission gate barrier timed out with 1 admission(s) in flight")

    asyncio.run(
        tpu_sync_engine._run_on_live_replicas(
            manager, "abort_all_requests", manager_abort, lambda r, _: r.resume_generation(), 1
        )
    )
    assert balancer.removed == [replicas[1].server_address]
    assert [index for index, _ in tpu_sync_engine._live_replicas(manager)] == [0, 2]


@pytest.mark.parametrize("invalidation,raises", [("salt", True), ("reset", False)])
def test_salt_drop_fails_if_routing_removal_fails(monkeypatch, invalidation, raises):
    """Under "salt" a dropped replica that stays in request routing would keep serving its old weights, so a failed
    load-balancer removal stops the sync; under "reset" it is logged as before."""
    manager, replicas, balancer = _dead_replica_manager(monkeypatch, ["ok", "raise"])
    for replica in replicas:
        replica.config = _rollout_config(invalidation=invalidation)

    def remove(server_ids):
        raise RuntimeError("load balancer unavailable")

    balancer.remove_servers = SimpleNamespace(remote=remove)
    call = tpu_sync_engine._call_live_replicas(manager, "abort_all_requests", lambda r, _: r.resume_generation(), 1)
    if raises:
        with pytest.raises(RuntimeError, match="could not remove dropped replicas"):
            asyncio.run(call)
    else:
        assert [index for index, _ in asyncio.run(call)] == [0]


def _return_after_d2h_setup(worker_ext, **engine_kwargs):
    tp = trainer_ranks = 2
    weights = {"current": _trainer_weights(seed=0)}
    engines = [_trainer_engine(rank) for rank in range(trainer_ranks)]
    models = [_FakeVllmModel(tp) for _ in range(tp)]
    samplers = [_make_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]
    events: list = []
    manager, server = _make_manager(
        engines, lambda rank: iter(weights["current"].items()), samplers, events, **engine_kwargs
    )
    return weights, engines, models, events, manager, server, tp


def test_return_after_d2h_finishes_the_sync_in_the_background(fake_tpu_sync, worker_ext, monkeypatch):
    fake_tpu_sync.enable_d2h_future(monkeypatch)
    # On by default: omit return_after_d2h here so the default is exercised.
    weights, engines, models, events, manager, server, tp = _return_after_d2h_setup(worker_ext)

    # Step 0: the first transfer to this rollout keeps the trainer weights bound (tpu-sync may re-stage them).
    metrics = asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    assert set(metrics) == TIMING_KEYS and "set_stage_d2h" not in events
    assert fake_tpu_sync.transfers[-1].get("skip_d2h") is None

    try:
        for step in (1, 2):
            sent = _trainer_weights(seed=step)
            weights["current"] = sent
            expected = {name: t.clone() for name, t in sent.items()}
            events.clear()
            fake_tpu_sync.transfer_gate = threading.Event()  # hold the background transfer until training "runs"
            metrics = asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=step))

            # Returned once every rank copied its weights to host memory and unbound them; nothing has reached the
            # rollout yet, and the rollout was not paused.
            assert metrics["tpu-sync/returned_after_d2h"] == 1.0
            assert metrics[tpu_sync_engine.TRAINER_D2H_METRIC] >= 0
            assert events[: 2 if step == 1 else 1] == (["set_stage_d2h"] if step == 1 else []) + ["update_weights"]
            assert "abort" not in events
            assert server.global_steps == step - 1
            for engine in engines:
                ws = engine._trainer_tpu_sync_ws
                assert (ws.d2h_calls, ws.bound, engine._bound_tensors) == (step, False, None)

            # Training goes on and overwrites the trainer's tensors; the transfer reads the host copies.
            for t in sent.values():
                t.zero_()
            fake_tpu_sync.transfer_gate.set()
            background_metrics = asyncio.run(tpu_sync_engine.wait_for_tpu_sync_update(manager))
            assert set(background_metrics) == TIMING_KEYS
            assert background_metrics["timing_s/tpu-sync/rollout_paused"] > 0
            assert fake_tpu_sync.transfers[-1]["skip_d2h"] is True
            assert "release_sync_buffers" not in events  # the ranks unbound their weights already
            assert events[-4:] == ["abort", "install_tpu_sync_weights", "set_global_steps", "resume"]
            assert server.global_steps == step
            for rank, model in enumerate(models):
                _assert_state(model, _expected_vllm_state(expected, rank, tp))
    finally:
        if fake_tpu_sync.transfer_gate is not None:
            fake_tpu_sync.transfer_gate.set()
    fake_tpu_sync.transfer_gate = None

    # Without an explicit wait, the next sync waits for the pending one and reports its background phases.
    assert asyncio.run(tpu_sync_engine.wait_for_tpu_sync_update(manager)) == {}  # nothing pending
    for step in (3, 4):
        weights["current"] = _trainer_weights(seed=step)
        metrics = asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=step))
    assert metrics["timing_s/tpu-sync/total_sync"] > 0  # step 3's background part
    assert metrics["timing_s/tpu-sync/wait_previous_sync"] >= 0
    asyncio.run(tpu_sync_engine.wait_for_tpu_sync_update(manager))
    assert server.global_steps == 4
    for rank, model in enumerate(models):
        _assert_state(model, _expected_vllm_state(weights["current"], rank, tp))


def test_return_after_d2h_needs_a_d2h_that_returns_a_future(fake_tpu_sync, worker_ext):
    weights, engines, models, events, manager, server, tp = _return_after_d2h_setup(worker_ext, return_after_d2h=True)
    for step in (0, 1):
        weights["current"] = _trainer_weights(seed=step)
        metrics = asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=step))
        # An older tpu-sync-torch: the ranks keep their weights bound and the sync runs to the end as before.
        assert set(metrics) == TIMING_KEYS
        assert server.global_steps == step
        for rank, model in enumerate(models):
            _assert_state(model, _expected_vllm_state(weights["current"], rank, tp))
    assert "set_stage_d2h" in events
    assert all(engine._trainer_tpu_sync_ws.d2h_calls == 0 for engine in engines)
    assert all("skip_d2h" not in transfer for transfer in fake_tpu_sync.transfers)


def test_return_after_d2h_raises_a_background_failure_on_the_next_sync(fake_tpu_sync, worker_ext, monkeypatch):
    fake_tpu_sync.enable_d2h_future(monkeypatch)
    weights, engines, models, events, manager, server, tp = _return_after_d2h_setup(worker_ext, return_after_d2h=True)
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))

    def broken_install(**kwargs):
        raise RuntimeError("install failed")

    for sampler in server.workers:
        monkeypatch.setattr(sampler, "install_tpu_sync_weights", broken_install)
    weights["current"] = _trainer_weights(seed=1)
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))  # returns after the D2H
    with pytest.raises(RuntimeError, match="install failed"):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=2))
    assert server.global_steps == 0  # neither step 1 nor step 2 reached the rollout


def test_wait_for_weight_update_hook_waits_for_the_background_sync(fake_tpu_sync, worker_ext, monkeypatch):
    """verl's CheckpointEngineManager.wait_for_weight_update (called before validation and at the end of training)
    waits for a tpu-sync update that finishes in the background."""
    fake_tpu_sync.enable_d2h_future(monkeypatch)
    weights, engines, models, events, manager, server, tp = _return_after_d2h_setup(worker_ext, return_after_d2h=True)
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    weights["current"] = _trainer_weights(seed=1)
    fake_tpu_sync.transfer_gate = threading.Event()
    try:
        metrics = asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
        assert metrics["tpu-sync/returned_after_d2h"] == 1.0 and server.global_steps == 0
        threading.Timer(0.05, fake_tpu_sync.transfer_gate.set).start()
        # The patched method is synchronous for trainers (auto_await) and returns once the rollout holds step 1.
        assert ckpt_base.CheckpointEngineManager.wait_for_weight_update(manager) is None
        assert server.global_steps == 1
    finally:
        fake_tpu_sync.transfer_gate.set()
        fake_tpu_sync.transfer_gate = None


def _exact_parity_setup(worker_ext, weights, tp, verify_parity, flip_o_proj=False, loaded=True):
    """Rollout models that already hold the checkpoint (``loaded``), as vLLM does before the step-0 sync."""
    models = [_FakeVllmModel(tp, flip_o_proj=flip_o_proj) for _ in range(tp)]
    if loaded:
        for rank, model in enumerate(models):
            model.load_state_dict(_expected_vllm_state(weights, rank, tp, flip_o_proj=flip_o_proj))
    samplers = [_make_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]
    events: list = []
    manager, _ = _make_manager(
        [_trainer_engine(rank, verify_parity=verify_parity) for rank in range(2)],
        lambda rank: _LocalShardWeights(weights, rank, 2),
        samplers,
        events,
        verify_parity=verify_parity,
    )
    return manager, models, events


@pytest.mark.parametrize("verify_parity", ["exact", "all"])
@pytest.mark.parametrize("tp", [2, 4])
def test_exact_parity_passes_on_step_0_when_rollout_holds_the_checkpoint(
    fake_tpu_sync, worker_ext, caplog, verify_parity, tp
):
    weights = _trainer_weights()
    manager, models, _ = _exact_parity_setup(worker_ext, weights, tp, verify_parity, flip_o_proj=True)
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    # Every tensor goes through copy_into: 2 fused (qkv, gate_up) + 7 others, lm_head received (not tied).
    assert f"TPU-SYNC PARITY EXACT | Step 0] {tp} rollout ranks, [9] tensors checked per rank, 0 mismatched" in (
        caplog.text
    )
    assert "bit for bit" in caplog.text
    for rank, model in enumerate(models):
        _assert_state(model, _expected_vllm_state(weights, rank, tp, flip_o_proj=True))
    # Trainer ranks post norm stats only for norm / all; exact alone needs nothing from them.
    assert (fake_tpu_sync.registry_state.get_stats(0) is not None) is (verify_parity == "all")


def test_exact_parity_mismatch_fails_the_sync_without_resuming(fake_tpu_sync, worker_ext):
    tp = 2
    weights = _trainer_weights()
    manager, models, events = _exact_parity_setup(worker_ext, weights, tp, "exact")
    # vLLM's copy of one tensor differs from the checkpoint the trainer sends (e.g. a mis-sliced shard).
    with torch.no_grad():
        models[1].model.layers[0].mlp.down_proj.weight.add_(1)
    with pytest.raises(parity.TPUSyncParityError) as excinfo:
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    message = str(excinfo.value)
    assert "TPU-SYNC PARITY EXACT | Step 0] 2 rollout ranks, [9] tensors checked per rank, 1 mismatched" in message
    assert "rank 1: model.layers.0.mlp.down_proj.weight: max|diff|=1" in message
    # The check runs after the install (the received weights are in place) and before generation resumes.
    for rank, model in enumerate(models):
        _assert_state(model, _expected_vllm_state(weights, rank, tp))
    assert "install_tpu_sync_weights" in events and "resume" not in events


def test_exact_parity_runs_only_on_the_step_0_sync(fake_tpu_sync, worker_ext, caplog):
    weights = _trainer_weights()
    manager, _, events = _exact_parity_setup(worker_ext, weights, 2, "all", loaded=False)
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    # Trained weights no longer match what vLLM loaded: no exact check, the norm check runs as usual.
    assert "PARITY EXACT" not in caplog.text
    assert "TPU-SYNC PARITY VERIFIED | Step 1" in caplog.text
    assert "get_model_weights_stats" in events


def test_report_exact_parity_names_replicas_and_flags_skipped_or_missing_results(caplog):
    ok = {"rank": 0, "checked": 3, "num_mismatched": 0, "mismatched": [], "unresolved": []}
    skipped = {"rank": 0, "skipped": "not supported with the vLLM-loader install"}
    install_results = [
        [{"h2d": 0.1, "exact_parity": ok}],
        [{"h2d": 0.1, "exact_parity": skipped}],
        [{"h2d": 0.1}],
        None,  # A rollout server that does not pass the worker results back.
    ]
    labels = [" | replica 0", " | replica 1", " | replica 2", " | replica 3"]
    with caplog.at_level(logging.INFO, logger=parity.__name__):
        # Every replica is checked before the check fails, and the error names each failing one.
        with pytest.raises(parity.TPUSyncParityError) as excinfo:
            parity.report_exact_parity(0, install_results, labels)
    assert "PARITY EXACT | Step 0 | replica 0] 1 rollout ranks, [3] tensors checked per rank, 0 mismatched" in (
        caplog.text
    )
    message = str(excinfo.value)
    assert "PARITY EXACT | Step 0 | replica 1] not run: not supported with the vLLM-loader install" in message
    assert "PARITY EXACT | Step 0 | replica 2] no rollout worker returned a result" in message
    assert "PARITY EXACT | Step 0 | replica 3] no rollout worker returned a result" in message
    assert "replica 0" not in message

    # A replica the check cannot run on (vLLM-loader install) fails the check too: exact was asked for and did not run.
    with pytest.raises(parity.TPUSyncParityError, match=r"replica 1\] not run: .*use verify_parity=norm"):
        parity.report_exact_parity(0, install_results[:2], labels[:2])
    parity.report_exact_parity(0, install_results[:1], labels[:1])  # all checked and matched: no error


def test_report_exact_parity_fails_on_unresolved_tensors():
    unresolved = {"rank": 1, "checked": 3, "num_mismatched": 0, "mismatched": [], "unresolved": ["extra.weight"]}
    with pytest.raises(parity.TPUSyncParityError, match="0 mismatched, 1 unresolved") as excinfo:
        parity.report_exact_parity(None, [[{"exact_parity": unresolved}]], [""])
    assert "rank 1: unresolved ['extra.weight']" in str(excinfo.value)


def test_exact_parity_check_flags_shape_and_value_differences():
    check = parity.ExactParityCheck()
    target = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    check.check("same", target, target.clone())
    check.check("shape", target, target.T)
    check.check("value", target, target + 2)
    result = check.result(rank=3, unresolved=["extra"])
    assert (result["rank"], result["checked"], result["num_mismatched"], result["unresolved"]) == (3, 2, 2, ["extra"])
    assert result["mismatched"][0].startswith("shape: shape target=(2, 3) received=(3, 2)")
    assert result["mismatched"][1].startswith("value: max|diff|=2")


def test_update_tpu_sync_weights_syncs_several_replicas_in_one_transfer(fake_tpu_sync, worker_ext, caplog):
    """Two TP=2 replicas: a job name and a port range per replica, one transfer, the parity check per replica."""
    tp, trainer_ranks, num_replicas = 2, 2, 2
    weights = _trainer_weights()
    models = [[_FakeVllmModel(tp) for _ in range(tp)] for _ in range(num_replicas)]
    samplers = [[_make_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(group)] for group in models]
    events: list = []
    manager, _ = _make_manager(
        [_trainer_engine(rank, verify_parity=True) for rank in range(trainer_ranks)],
        lambda rank: iter(weights.items()),
        None,
        events,
        replica_samplers=samplers,
        verify_parity=True,
    )
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))

    for group in models:
        for rank, model in enumerate(group):
            _assert_state(model, _expected_vllm_state(weights, rank, tp))
    assert events.count("init_tpu_sync_on_worker") == num_replicas
    (transfer,) = fake_tpu_sync.transfers
    assert transfer["src_units"] == [TpuSyncId("trainer", str(r), "weights") for r in range(trainer_ranks)]
    assert transfer["dst_units"] == [
        TpuSyncId(f"sampler{replica}", str(rank), "weights") for replica in range(num_replicas) for rank in range(tp)
    ]
    assert transfer["req_id"] == "verl_step_1"
    listener_ports = [sampler._tpu_sync_ws.listener_port for group in samplers for sampler in group]
    assert len(set(listener_ports)) == num_replicas * tp  # OS-assigned: distinct even when replicas share a host
    assert "[TPU-SYNC PARITY VERIFIED | Step 1 | replica 0]" in caplog.text
    assert "[TPU-SYNC PARITY VERIFIED | Step 1 | replica 1]" in caplog.text
    assert "MISMATCH" not in caplog.text

    # A replica with wrong weights fails the check by name; the other one still verifies.
    samplers[1][0]._tpu_sync_staging["model.embed_tokens.weight"].zero_()
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        with pytest.raises(parity.TPUSyncParityError) as excinfo:
            asyncio.run(tpu_sync_engine._verify_parity(manager, global_steps=1))
    assert "[TPU-SYNC PARITY MISMATCH | Step 1 | replica 1]" in str(excinfo.value)
    assert "replica 0" not in str(excinfo.value)
    assert "[TPU-SYNC PARITY VERIFIED | Step 1 | replica 0]" in caplog.text

    # Both replicas wrong: each one is checked and named in the error.
    samplers[0][1]._tpu_sync_staging["model.embed_tokens.weight"].zero_()
    with pytest.raises(parity.TPUSyncParityError) as excinfo:
        asyncio.run(tpu_sync_engine._verify_parity(manager, global_steps=1))
    assert "[TPU-SYNC PARITY MISMATCH | Step 1 | replica 0]" in str(excinfo.value)
    assert "[TPU-SYNC PARITY MISMATCH | Step 1 | replica 1]" in str(excinfo.value)


def test_sampler_job_names_follow_replica_rank():
    # Keyed on replica_rank, so a replica keeps its name when others are added or removed.
    assert tpu_sync_engine._sampler_job_name(SimpleNamespace(replica_rank=3), 0) == "sampler3"
    assert tpu_sync_engine._sampler_job_name(SimpleNamespace(), 2) == "sampler2"  # no replica_rank: list position


def test_wait_for_registration_times_out():
    controller = SimpleNamespace(_lock=threading.Lock(), _registered_shards={TpuSyncId("trainer", "0", "weights"): 0})
    src_units = [TpuSyncId("trainer", str(rank), "weights") for rank in range(2)]
    dst_units = [TpuSyncId("sampler", "0", "weights")]
    with pytest.raises(RuntimeError, match="Timeout") as excinfo:
        asyncio.run(tpu_sync_engine._wait_for_registration(controller, src_units, dst_units, timeout_s=0.01))
    message = str(excinfo.value)
    assert "Missing Trainer: [TpuSyncId(job_name='trainer', job_replica_id='1', data_name='weights')]" in message
    assert "Missing Sampler: [TpuSyncId(job_name='sampler', job_replica_id='0', data_name='weights')]" in message


@pytest.mark.parametrize("backend", ["tpu-sync"])
def test_manager_hook_routes_tpu_sync_backend(monkeypatch, backend):
    calls = []

    async def fake_update_tpu_sync_weights(manager, global_steps=None):
        calls.append((manager.backend, global_steps))
        return {"timing_s/tpu-sync/total_sync": 1.0}

    monkeypatch.setattr(tpu_sync_engine, "update_tpu_sync_weights", fake_update_tpu_sync_weights)
    assert getattr(ckpt_base, "_verl_tpu_ckpt_patched", False)
    result = ckpt_base.CheckpointEngineManager.update_weights(SimpleNamespace(backend=backend), global_steps=3)
    assert result == {"timing_s/tpu-sync/total_sync": 1.0}
    assert calls == [(backend, 3)]


# ---------------------------------------------------------------------------
# Tied LM head check (tie_word_embeddings: the rollout fills lm_head from the embedding)
# ---------------------------------------------------------------------------


def _tied_trainer_weights(seed: int = 0) -> dict[str, torch.Tensor]:
    """``_trainer_weights`` of a model whose LM head is tied to its input embedding (one weight, sent once)."""
    weights = _trainer_weights(seed)
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"].clone()
    return weights


class _NoCopyParameter(nn.Parameter):
    """An LM head whose ``copy_`` does nothing: a copy into it that silently does not land."""

    def copy_(self, src, non_blocking=False):
        return self


class _OneLevelDown(nn.Module):
    """A model whose LM head and embedding sit one module level below where the tied-embedding copy looks.

    The direct install still resolves every received tensor (``resolve_model_key`` adds the ``model.`` prefix).
    """

    def __init__(self, inner):
        super().__init__()
        self.model = inner


def _share_lm_head(model):
    """The rollout model of a tied checkpoint, as vLLM builds it: ``lm_head`` shares the embedding's tensor."""
    model.lm_head.weight = model.model.embed_tokens.weight
    return model


def _tied_setup(worker_ext, checkpoint, tie_word_embeddings, verify_parity="off", tp=2, wrap=None):
    """TP=``tp`` rollout models holding ``checkpoint`` (what vLLM loaded), and 2 trainer ranks sending local shards
    of ``current["weights"]`` (``checkpoint`` until a test changes it). ``tie_word_embeddings=None`` leaves the option
    unset and sets ``receive_into_vllm=off``: on this setup ``auto`` would receive straight into vLLM's parameters,
    which installs nothing, so there would be no check to report (with the option set, ``auto`` resolves to ``off``
    itself). ``wrap`` transforms each rollout model before the sampler gets it.
    """
    models = [_FakeVllmModel(tp) for _ in range(tp)]
    for rank, model in enumerate(models):
        model.load_state_dict(_expected_vllm_state(checkpoint, rank, tp))
    served = [wrap(model) for model in models] if wrap is not None else models
    samplers = [_make_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(served)]
    current = {"weights": checkpoint}
    events: list = []
    kwargs: dict = (
        {"receive_into_vllm": "off"} if tie_word_embeddings is None else {"tie_word_embeddings": tie_word_embeddings}
    )
    manager, _ = _make_manager(
        [_trainer_engine(rank, verify_parity=verify_parity, **kwargs) for rank in range(2)],
        lambda rank: _LocalShardWeights(current["weights"], rank, 2),
        samplers,
        events,
        verify_parity=verify_parity,
        **kwargs,
    )
    return manager, models, samplers, events, current


def _tied_lines(text: str, step: int) -> list[str]:
    return [line for line in text.splitlines() if f"[TPU-SYNC TIED LM_HEAD | Step {step} " in line]


@pytest.mark.parametrize(
    ("tie_word_embeddings", "mode"),
    [(True, "copied"), (True, "shared"), (None, "received")],
    ids=["tie_on", "tie_on_shared", "tie_unset"],
)
def test_tied_lm_head_check_reports_every_sync(fake_tpu_sync, worker_ext, caplog, tie_word_embeddings, mode):
    """Copied or shared (option set) or received (unset): the same lm_head bits, checked and logged every sync."""
    tp = 2
    weights = _tied_trainer_weights(seed=0)
    wrap = _share_lm_head if mode == "shared" else None
    manager, models, _, events, current = _tied_setup(
        worker_ext, weights, tie_word_embeddings, verify_parity="exact", wrap=wrap
    )
    for step in (0, 1):
        current["weights"] = weights = _tied_trainer_weights(seed=step)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
            asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=step))
        assert events[-1] == "resume"
        if step == 0:
            # Copied: 8 received tensors and the checkpoint's lm_head vs the embedding. Shared: nothing to copy, so
            # only the 8 received tensors. Received (option unset): 9 received tensors.
            checked = 8 if mode == "shared" else 9
            exact = f"PARITY EXACT | Step 0] 2 rollout ranks, [{checked}] tensors checked per rank, 0 mismatched"
            assert exact in caplog.text
        lines = _tied_lines(caplog.text, step)
        assert len(lines) == tp
        for rank, model in enumerate(models):
            # The trainer's tied weight, with or without the option: the same bits.
            expected = weights["model.embed_tokens.weight"].chunk(tp, dim=0)[rank]
            assert torch.equal(model.lm_head.weight, expected)
            assert torch.equal(model.model.embed_tokens.weight, expected)
            l1, l2sq = float(expected.float().abs().sum().item()), float(expected.float().pow(2).sum().item())
            (line,) = [line for line in lines if f"] rank {rank}: " in line]
            assert f"lm_head {mode}; max|lm_head - embed|=0 (bitwise equal)" in line
            assert f"lm_head l1={l1:.9g} l2sq={l2sq:.9g} | embed l1={l1:.9g} l2sq={l2sq:.9g}" in line
            assert f"numel {expected.numel()}" in line
    assert "TIED LM_HEAD CHECK FAILED" not in caplog.text


def test_tied_lm_head_check_fails_on_a_checkpoint_lm_head_that_is_not_the_embedding(fake_tpu_sync, worker_ext):
    """A rollout checkpoint whose lm_head is not its embedding cannot be tied: the step-0 exact check fails."""
    checkpoint = _trainer_weights(seed=0)  # untied: lm_head != embed_tokens
    manager, _, _, events, current = _tied_setup(worker_ext, checkpoint, True, verify_parity="exact")
    current["weights"] = dict(checkpoint, **{"lm_head.weight": checkpoint["model.embed_tokens.weight"].clone()})
    with pytest.raises(parity.TPUSyncParityError) as excinfo:
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    message = str(excinfo.value)
    assert "2 rollout ranks, [9] tensors checked per rank, 2 mismatched" in message
    assert "rank 0: lm_head.weight <- model.embed_tokens.weight (tied copy): max|diff|=" in message
    assert "install_tpu_sync_weights" in events and "resume" not in events


def test_tied_lm_head_check_fails_when_lm_head_is_out_of_the_copys_reach(fake_tpu_sync, worker_ext, monkeypatch):
    """Without the check, this rollout would keep the checkpoint's lm_head for the whole run."""
    # The failed install drops the only replica, so the sync stops; the test has no load balancer to scan for.
    monkeypatch.setattr(tpu_sync_engine, "_rollout_load_balancers", lambda: [])
    weights = _tied_trainer_weights(seed=0)
    manager, _, _, events, _ = _tied_setup(worker_ext, weights, True, wrap=_OneLevelDown)
    with pytest.raises(RuntimeError, match=r"TIED LM_HEAD CHECK FAILED \(fail-closed\).*neither received"):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    assert "install_tpu_sync_weights" in events and "resume" not in events


def test_tied_lm_head_check_fails_when_the_copy_does_not_land(fake_tpu_sync, worker_ext, monkeypatch):
    # The failed install drops the only replica, so the sync stops; the test has no load balancer to scan for.
    monkeypatch.setattr(tpu_sync_engine, "_rollout_load_balancers", lambda: [])
    weights = _tied_trainer_weights(seed=0)

    def no_copy(model):
        model.lm_head.weight = _NoCopyParameter(model.lm_head.weight.data, requires_grad=False)
        return model

    manager, models, _, events, current = _tied_setup(worker_ext, weights, True, wrap=no_copy)
    # Step 0: the checkpoint's lm_head already equals the embedding, so the values are right and the check passes.
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    current["weights"] = _tied_trainer_weights(seed=1)
    events.clear()
    with pytest.raises(RuntimeError, match=r"lm_head copied from embed_tokens but not bitwise equal to it"):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    assert "install_tpu_sync_weights" in events and "resume" not in events
    assert not torch.equal(models[0].lm_head.weight, models[0].model.embed_tokens.weight)


@pytest.mark.parametrize("tie_word_embeddings", [True, None], ids=["tie_on", "tie_unset"])
def test_tied_lm_head_check_without_worker_results(fake_tpu_sync, worker_ext, caplog, tie_word_embeddings):
    """A rollout worker that returns no check result fails the sync with the option set; unset, the sync goes on."""
    weights = _tied_trainer_weights()
    manager, _, samplers, events, _ = _tied_setup(worker_ext, weights, tie_word_embeddings)
    for sampler in samplers:
        real_install = sampler.install_tpu_sync_weights

        def install(real_install=real_install, **kwargs):
            result = real_install(**kwargs)
            result.pop("tied_lm_head")
            return result

        sampler.install_tpu_sync_weights = install
    if tie_word_embeddings:
        with pytest.raises(parity.TPUSyncParityError, match=r"Step 0 \| replica 0\] a worker returned no tied LM head"):
            asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
        assert "resume" not in events
    else:
        with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
            asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
        assert events[-1] == "resume" and not _tied_lines(caplog.text, 0)


def test_tied_lm_head_check_reports_the_replicas_left_after_a_drop(fake_tpu_sync, worker_ext, caplog):
    """A dropped replica gets no install, so the check covers, and names, the replicas that answered it."""
    tp, num_replicas = 2, 2
    weights = _tied_trainer_weights(seed=0)
    models = [[_FakeVllmModel(tp) for _ in range(tp)] for _ in range(num_replicas)]
    for group in models:
        for rank, model in enumerate(group):
            model.load_state_dict(_expected_vllm_state(weights, rank, tp))
    samplers = [[_make_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(group)] for group in models]
    current = {"weights": weights}
    events: list = []
    manager, _ = _make_manager(
        [_trainer_engine(rank, tie_word_embeddings=True) for rank in range(2)],
        lambda rank: _LocalShardWeights(current["weights"], rank, 2),
        None,
        events,
        replica_samplers=samplers,
        tie_word_embeddings=True,
    )

    async def answer():
        return None

    for replica in manager.replicas:  # once a replica is dropped, abort and resume go replica by replica
        replica.abort_all_requests = replica.resume_generation = answer
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))

    tpu_sync_engine._dead_replica_keys(manager).add(tpu_sync_engine._replica_key(manager.replicas[1], 1))
    current["weights"] = weights = _tied_trainer_weights(seed=1)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    lines = _tied_lines(caplog.text, 1)
    assert len(lines) == tp
    assert all("| Step 1 | replica 0] rank " in line and "(bitwise equal)" in line for line in lines)
    for rank, model in enumerate(models[0]):
        assert torch.equal(model.lm_head.weight, weights["model.embed_tokens.weight"].chunk(tp, dim=0)[rank])


def test_tied_lm_head_report_names_replicas_and_fails_only_with_the_option(caplog):
    def check(rank, mode, equal=True):
        return {"rank": rank, "mode": mode, "numel": 4, "equal": equal, "max_abs_diff": 0.0 if equal else 0.5}

    install_results = [
        [{"h2d": 0.1, "tied_lm_head": check(0, "copied")}, {"h2d": 0.1, "tied_lm_head": check(1, "shared")}],
        [{"h2d": 0.1, "tied_lm_head": check(0, "received")}],
        [{"h2d": 0.1, "tied_lm_head": check(0, "copied", equal=False)}],
        [{"h2d": 0.1}],
        None,  # A rollout server that does not pass the worker results back.
        [{"h2d": 0.1, "tied_lm_head": {"rank": 0, "mode": "received-unpaired", "equal": None}}],
    ]
    labels = [f" | replica {i}" for i in range(len(install_results))]
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        # Unset option: every result is logged, nothing fails.
        tpu_sync_engine._tied_lm_head_report(3, install_results, labels, tied=False)
    assert "[TPU-SYNC TIED LM_HEAD | Step 3 | replica 0] rank 1: lm_head shared; max|lm_head - embed|=0" in caplog.text
    different = "rank 0: lm_head copied; max|lm_head - embed|=0.5 (DIFFERENT)"
    assert f"[TPU-SYNC TIED LM_HEAD | Step 3 | replica 2] {different}" in caplog.text
    assert "[TPU-SYNC TIED LM_HEAD | Step 3 | replica 5] rank 0: lm_head received-unpaired; not paired" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        with pytest.raises(parity.TPUSyncParityError) as excinfo:
            tpu_sync_engine._tied_lm_head_report(3, install_results, labels, tied=True)
    message = str(excinfo.value)
    assert message.startswith("TIED LM_HEAD CHECK FAILED (fail-closed, generation not resumed):")
    assert "replica 0" not in message
    assert "[TPU-SYNC TIED LM_HEAD | Step 3 | replica 0] rank 1: lm_head shared" in caplog.text
    assert "| replica 1] rank 0: lm_head received;" in message  # option set: the trainer must not send lm_head
    assert f"| replica 2] {different}" in message
    assert "| replica 3] a worker returned no tied LM head check result" in message
    assert "| replica 4] no rollout worker returned install results" in message
    assert "| replica 5] rank 0: lm_head received-unpaired; not paired with an embedding" in message
    # One replica (no label): named replica 0 in the lines.
    with pytest.raises(parity.TPUSyncParityError, match=r"\[TPU-SYNC TIED LM_HEAD \| Step 0 \| replica 0\] rank 0"):
        tpu_sync_engine._tied_lm_head_report(None, install_results[2:3], [""], tied=True)


def test_tied_lm_head_pair_looks_where_the_copy_looks(worker_ext):
    # A separate LM head next to model.embed_tokens (e.g. vLLM's Qwen3_5ForCausalLM for an untied checkpoint): the
    # copy path.
    separate = _FakeVllmModel(1)
    head, emb = worker_ext._tied_lm_head_pair(separate)
    assert head is separate.lm_head.weight and emb is separate.model.embed_tokens.weight
    with torch.no_grad():
        separate.model.embed_tokens.weight.normal_()
        separate.lm_head.weight.copy_(separate.model.embed_tokens.weight)
    result = worker_ext._tied_lm_head_guard((head, emb), received_lm_head=False, rank=0)
    assert (result["mode"], result["equal"], result["lm_head_l1"]) == ("copied", True, result["embed_l1"])

    # An LM head sharing the embedding's tensor (as vLLM builds a tied checkpoint): the shared path.
    shared = _share_lm_head(_FakeVllmModel(1))
    head, emb = worker_ext._tied_lm_head_pair(shared)
    assert head is shared.lm_head.weight and emb is shared.model.embed_tokens.weight and head is emb
    result = worker_ext._tied_lm_head_guard((head, emb), received_lm_head=False, rank=3)
    assert (result["rank"], result["mode"], result["equal"]) == (3, "shared", True)

    # An LM head next to embed_tokens, and no pair where the copy looks.
    flat = nn.Module()
    flat.lm_head, flat.embed_tokens = _Linear(4, 2), _Linear(4, 2)
    head, emb = worker_ext._tied_lm_head_pair(flat)
    assert head is flat.lm_head.weight and emb is flat.embed_tokens.weight
    assert worker_ext._tied_lm_head_pair(_OneLevelDown(_FakeVllmModel(1))) is None
    assert worker_ext._tied_lm_head_guard(None, received_lm_head=True, rank=0)["mode"] == "received-unpaired"
    with pytest.raises(RuntimeError, match="neither received"):
        worker_ext._tied_lm_head_guard(None, received_lm_head=False, rank=0)


# ---------------------------------------------------------------------------
# Rollout side: vLLMTPUSyncWorkerExtension
# ---------------------------------------------------------------------------


def test_sampler_sharding(worker_ext):
    def shard(name, shape, tp, **kwargs):
        s = worker_ext._sampler_sharding(name, shape, tp, **kwargs)
        return s.sharding_spec, s.local_shape, s.mesh_shape, s.global_shard_indices, s.replicas

    assert shard(LAYER + "self_attn.o_proj.weight", [8, 16], 2) == (["", "tp"], [8, 8], [1, 2], [], 1)
    assert shard(LAYER + "mlp.down_proj.weight", [8, 16], 4) == (["", "tp"], [8, 4], [1, 4], [], 1)
    assert shard(LAYER + "self_attn.q_proj.weight", [16, 8], 2) == (["tp", ""], [8, 8], [2, 1], [], 1)
    # indivisible: replicated on every rank
    assert shard("model.embed_tokens.weight", [15, 8], 2) == (["", ""], [15, 8], [1, 1], [], 2)
    assert shard("model.norm.weight", [8], 2) == ([""], [8], [1], [], 2)


def test_sampler_sharding_gqa_kv_heads(worker_ext):
    """With tp_size > num_kv_heads, k/v are sliced per KV head and every rank names the head it holds."""

    def shard(name, shape, tp, rank, kv_heads):
        s = worker_ext._sampler_sharding(name, shape, tp, tp_rank=rank, num_kv_heads=kv_heads)
        return s.sharding_spec, s.local_shape, s.mesh_shape, s.global_shard_indices, s.replicas

    k, v, q = (LAYER + f"self_attn.{p}_proj.weight" for p in "kvq")
    # Qwen3-32B at TP=32: 8 KV heads of 128 rows, each on 4 ranks.
    assert shard(k, [1024, 5120], 32, 13, 8) == (["tp", ""], [128, 5120], [8, 1], [3], 4)
    assert shard(v, [1024, 5120], 32, 31, 8) == (["tp", ""], [128, 5120], [8, 1], [7], 4)
    # q is not replicated, and neither are k/v while tp_size <= num_kv_heads.
    assert shard(q, [8192, 5120], 32, 13, 8) == (["tp", ""], [256, 5120], [32, 1], [], 1)
    assert shard(k, [1024, 5120], 8, 3, 8) == (["tp", ""], [128, 5120], [8, 1], [], 1)
    # Without the KV head count (older callers) k/v fall back to the plain dim-0 split.
    assert shard(k, [1024, 5120], 32, 13, None) == (["tp", ""], [32, 5120], [32, 1], [], 1)


def test_sampler_sharding_load_weights_mode(worker_ext):
    """use_vllm_loaders=True shards >=2D tensors on dim 0 and keeps 1-D tensors replicated."""

    def shard(name, shape, tp):
        s = worker_ext._sampler_sharding(name, shape, tp, use_vllm_loaders=True)
        return s.sharding_spec, s.local_shape, s.mesh_shape, s.replicas

    assert shard(LAYER + "linear_attn.norm.weight", [128], 8) == ([""], [128], [1], 8)
    assert shard(LAYER + "mlp.experts.down_proj", [256, 2048, 512], 8) == (
        ["tp", "", ""],
        [32, 2048, 512],
        [8, 1, 1],
        1,
    )
    # Row-parallel names are still split on dim 0: the install all-gathers them before vLLM's loaders run.
    assert shard(LAYER + "self_attn.o_proj.weight", [16, 8], 2) == (["tp", ""], [8, 8], [2, 1], 1)


def test_uses_vllm_weight_loader(worker_ext):
    """Auto-selects vLLM's loaders for hybrid (linear attention) or MoE models, direct copy for dense ones."""
    dense = {LAYER + "self_attn.q_proj.weight": [16, 8], "model.norm.weight": [8]}
    moe = {**dense, LAYER + "mlp.experts.down_proj": [4, 8, 2]}
    model = object()
    assert not worker_ext._uses_vllm_weight_loader(model, dense)
    assert worker_ext._uses_vllm_weight_loader(model, moe)


@pytest.mark.parametrize("verify_parity", [False, True])
def test_update_tpu_sync_weights_gqa_replicated_kv_heads(fake_tpu_sync, worker_ext, caplog, verify_parity):
    """TP=4 with 2 KV heads: each rank receives one whole KV head, and the parity check counts each head once."""
    tp = 4
    assert tp > KV_HEADS
    weights = _trainer_weights()
    models = [_FakeVllmModel(tp) for _ in range(tp)]
    samplers = [_make_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]
    manager, _ = _make_manager(
        [_trainer_engine(rank, verify_parity=verify_parity, receive_into_vllm=False) for rank in range(2)],
        lambda rank: iter(weights.items()),
        samplers,
        [],
        verify_parity=verify_parity,
        receive_into_vllm=False,
    )
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))

    for rank, model in enumerate(models):
        _assert_state(model, _expected_vllm_state(weights, rank, tp))
    for rank in range(tp):
        variables = {
            v.name: v for v in fake_tpu_sync.registrations[TpuSyncId("sampler0", str(rank), "weights")].variables
        }
        for name in QKV[1:]:
            assert (variables[name].mesh_shape, variables[name].global_shard_indices) == ([KV_HEADS, 1], [rank // 2])
        assert (variables[QKV[0]].mesh_shape, variables[QKV[0]].global_shard_indices) == ([tp, 1], [])
    if verify_parity:
        assert "TPU-SYNC PARITY VERIFIED | Step 1" in caplog.text
        assert "MISMATCH" not in caplog.text


def test_sampler_init_allocates_tp_shards_and_registers(fake_tpu_sync, worker_ext):
    shapes = {
        "model.norm.weight": [128],
        LAYER + "self_attn.o_proj.weight": [128, 256],
        LAYER + "self_attn.k_proj.weight": [16, 64],
    }
    sampler = _make_sampler(worker_ext, rank=1, tp=2, model=_FakeVllmModel(2))
    assert sampler.init_tpu_sync_on_worker("10.0.0.2:7777", shapes, parallelism=4) is True

    (ws,) = fake_tpu_sync.synchronizers
    assert (ws.parallelism, ws.bind_ip) == (4, None)  # tpu-sync picks the data NICs itself
    assert ws.listener_port > 0  # OS-assigned (requested as 0), registered with the controller below
    assert [tuple(t.shape) for t in ws.tensors] == [(8, 64), (128, 128), (128,)]
    assert all(t.dtype == torch.bfloat16 for t in ws.tensors)
    assert ws.skip_tiling is None  # skip-tiling is left to the planner, which sees both sides of the transfer
    registration = fake_tpu_sync.registrations[TpuSyncId("sampler0", "1", "weights")]
    assert registration.address == "10.0.0.2:7777"
    assert (registration.mesh_shape, registration.mesh_axes) == ([1, 2], ["fsdp", "tp"])
    assert registration.data_addresses == [f"10.0.0.1:{ws.local_port}"]
    assert registration.listener_address == f"10.0.0.1:{ws.listener_port}"
    assert [
        (v.name, v.shape, v.mesh_shape, v.sharding_spec, v.global_shard_indices) for v in registration.variables
    ] == [
        (LAYER + "self_attn.k_proj.weight", [16, 64], [2, 1], ["tp", ""], []),
        (LAYER + "self_attn.o_proj.weight", [128, 256], [1, 2], ["", "tp"], []),
        ("model.norm.weight", [128], [1], [""], []),
    ]
    assert sampler._tpu_sync_replicas == {
        LAYER + "self_attn.k_proj.weight": 1,
        LAYER + "self_attn.o_proj.weight": 1,
        "model.norm.weight": 2,
    }

    # Later syncs reuse the receive buffers and the registration.
    assert sampler.init_tpu_sync_on_worker("10.0.0.2:7777", shapes, parallelism=4) is True
    assert len(fake_tpu_sync.synchronizers) == 1


def test_sampler_init_registers_under_its_replica_job_name(fake_tpu_sync, worker_ext):
    sampler = _make_sampler(worker_ext, rank=1, tp=2, model=_FakeVllmModel(2))
    assert (
        sampler.init_tpu_sync_on_worker(
            "10.0.0.2:7777", {"model.norm.weight": [128]}, parallelism=4, job_name="sampler1"
        )
        is True
    )

    (ws,) = fake_tpu_sync.synchronizers
    assert TpuSyncId("sampler0", "1", "weights") not in fake_tpu_sync.registrations
    registration = fake_tpu_sync.registrations[TpuSyncId("sampler1", "1", "weights")]
    assert registration.listener_address == f"10.0.0.1:{ws.listener_port}"


@pytest.mark.parametrize("direct_quantized", [True, False])
def test_sampler_init_passes_the_quantized_moe_opt_out_to_the_layout_plans(
    fake_tpu_sync, worker_ext, monkeypatch, direct_quantized
):
    """engine_kwargs.tpu-sync.direct_install_quantized_moe reaches every layout's plan (False: loader fallback)."""
    from verl_hardware_plugin.accelerators.tpu.rollout import direct_install

    seen = []

    def select_layout(*args, **kwargs):
        seen.append(kwargs.get("allow_quantized_moe"))
        return direct_install.LayoutSelection(None, None, [])

    monkeypatch.setattr(direct_install, "select_layout", select_layout)
    sampler = _make_sampler(worker_ext, rank=0, tp=2, model=_FakeVllmModel(2))
    kwargs = {} if direct_quantized else {"direct_install_quantized_moe": False}
    assert sampler.init_tpu_sync_on_worker("10.0.0.2:7777", {"model.norm.weight": [128]}, **kwargs) is True
    assert seen == [direct_quantized]


def test_sampler_init_registers_a_data_nic_per_rank(fake_tpu_sync, worker_ext):
    fake_tpu_sync.data_nic_ips = ["10.30.0.2", "10.105.0.2"]
    tp = 4
    for rank in range(tp):
        sampler = _make_sampler(worker_ext, rank=rank, tp=tp, model=_FakeVllmModel(tp))
        assert sampler.init_tpu_sync_on_worker("10.0.0.2:7777", {"model.norm.weight": [128]}, parallelism=4)

    for rank, ws in enumerate(fake_tpu_sync.synchronizers):
        registration = fake_tpu_sync.registrations[TpuSyncId("sampler0", str(rank), "weights")]
        assert registration.data_addresses == [f"{fake_tpu_sync.data_nic_ips[rank % 2]}:{ws.local_port}"]
        assert registration.listener_address == f"10.0.0.1:{ws.listener_port}"


@pytest.mark.parametrize("address, shapes", [(None, {"model.norm.weight": [128]}), ("10.0.0.2:7777", {})])
def test_sampler_init_requires_the_controller_address_and_shapes(fake_tpu_sync, worker_ext, address, shapes):
    sampler = _make_sampler(worker_ext, rank=0, tp=2, model=_FakeVllmModel(2))
    with pytest.raises(RuntimeError, match="the driver passed no tpu-sync controller address"):
        sampler.init_tpu_sync_on_worker(address, shapes)
    assert fake_tpu_sync.synchronizers == []


def test_sampler_methods_before_init(worker_ext):
    sampler = _make_sampler(worker_ext, rank=0, tp=2, model=_FakeVllmModel(2))
    assert sampler.install_tpu_sync_weights() == {}
    with pytest.raises(RuntimeError, match="only supported for tpu-sync after initialization"):
        sampler.get_model_weights_stats()


def test_unknown_engine_kwarg_is_an_error():
    # verl passes checkpoint_engine.engine_kwargs.tpu-sync to the constructor; a typo must not be ignored.
    with pytest.raises(ValueError, match="paralelism"):
        tpu_sync_engine.TPUSyncCheckpointEngine(paralelism=4)


def test_update_tpu_sync_weights_prints_timeline(fake_tpu_sync, worker_ext, monkeypatch, capsys):
    from verl_hardware_plugin.accelerators.tpu.profilers import timeline

    monkeypatch.setenv(timeline.ENV_VAR, "1")
    monkeypatch.delenv(timeline.RANKS_ENV_VAR, raising=False)
    monkeypatch.delenv("RANK", raising=False)
    weights = _trainer_weights(seed=0)
    engines = [_trainer_engine(0, verify_parity=False)]
    samplers = [_make_sampler(worker_ext, 0, 1, _FakeVllmModel(1))]
    manager, _ = _make_manager(engines, lambda _: iter(weights.items()), samplers, [], verify_parity=False)

    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))

    events = [
        json.loads(line[len(timeline.MARKER) :])
        for line in capsys.readouterr().out.splitlines()
        if line.startswith(timeline.MARKER)
    ]
    loop = [(e["name"], e["step"]) for e in events if e["group"] == "trainer" and not e["name"].startswith("sync.")]
    assert loop == [("initial_weight_sync", 0), ("update_weights", 1)]
    worker = {e["name"] for e in events if e["group"] == "trainer_workers" and e["lane"] == "rank0"}
    assert {"update_weights", "gather", "bind", "release_tpu_sync"} <= worker


# ---------------------------------------------------------------------------
# Qwen3 MoE: 3-D expert stacks installed straight into vLLM's w13 / w2 (EP or TP-sliced experts)
# ---------------------------------------------------------------------------

MOE_E, MOE_INTER, MOE_PAD = 4, 4, 128  # experts, expert intermediate size, vllm-torchtpu's padded half
MOE_CONFIG = SimpleNamespace(
    model_type="qwen3_moe", num_experts=MOE_E, moe_intermediate_size=MOE_INTER, hidden_size=HIDDEN
)
MOE_EXPERTS = LAYER + "mlp.experts"
MOE_PROJS = ("gate_proj", "up_proj", "down_proj")
MOE_TRAINER_SHAPES = {
    "lm_head.weight": (VOCAB, HIDDEN),
    "model.embed_tokens.weight": (VOCAB, HIDDEN),
    LAYER + "mlp.gate.weight": (MOE_E, HIDDEN),
    f"{MOE_EXPERTS}.gate_proj.weight": (MOE_E, MOE_INTER, HIDDEN),
    f"{MOE_EXPERTS}.up_proj.weight": (MOE_E, MOE_INTER, HIDDEN),
    f"{MOE_EXPERTS}.down_proj.weight": (MOE_E, HIDDEN, MOE_INTER),
    "model.norm.weight": (HIDDEN,),
}


class VllmUnquantizedFusedMoEMethod:  # vllm-torchtpu's unquantized MoE method, matched by class name
    pass


class _FakeFusedMoE(nn.Module):
    """vLLM's MoE layer on TP rank ``rank``: with EP it holds whole experts ``[rank * E / tp, (rank + 1) * E / tp)``
    in vllm-torchtpu's transposed, padded layout; without EP every expert's intermediate slice."""

    def __init__(self, tp, rank, use_ep=True, **attrs):
        super().__init__()
        local = MOE_E // tp if use_ep else MOE_E
        self.w13_weight = nn.Parameter(torch.zeros(local, HIDDEN, 2 * MOE_PAD, dtype=torch.bfloat16), False)
        self.w2_weight = nn.Parameter(torch.zeros(local, MOE_PAD, HIDDEN, dtype=torch.bfloat16), False)
        self.quant_method = VllmUnquantizedFusedMoEMethod()
        self.use_ep, self.ep_size, self.ep_rank = use_ep, (tp if use_ep else 1), (rank if use_ep else 0)
        self.global_num_experts, self.local_num_experts = MOE_E, local
        for k, v in attrs.items():
            setattr(self, k, v)


class _FakeQwen3MoeVllmModel(nn.Module):
    """One TP rank of vLLM's Qwen3 MoE: vocab-parallel embeddings, a replicated router and the fused experts."""

    def __init__(self, tp, rank, use_ep=True, **moe_attrs):
        super().__init__()
        mlp = nn.Module()
        mlp.gate = _Linear(MOE_E, HIDDEN)
        mlp.experts = _FakeFusedMoE(tp, rank, use_ep=use_ep, **moe_attrs)
        layer = nn.Module()
        layer.mlp = mlp
        self.model = nn.Module()
        self.model.embed_tokens = _Linear(VOCAB // tp, HIDDEN)
        self.model.layers = nn.ModuleList([layer])
        self.model.norm = _Linear(HIDDEN)
        self.lm_head = _Linear(VOCAB // tp, HIDDEN)


def _moe_trainer_weights(seed: int = 0) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {n: torch.randn(s, generator=generator).to(torch.bfloat16) for n, s in MOE_TRAINER_SHAPES.items()}


def _expected_moe_state(weights, rank, tp, use_ep=True):
    """Rank ``rank``'s vLLM state after a sync: its experts in w13 / w2 (whole with EP, every expert's intermediate
    slice without), the router whole."""

    def rows(name):
        return weights[name].chunk(tp, dim=0)[rank]

    gate, up, down = (weights[f"{MOE_EXPERTS}.{p}.weight"] for p in MOE_PROJS)
    if use_ep:
        gate, up, down = (t.chunk(tp, dim=0)[rank] for t in (gate, up, down))
    else:
        gate, up, down = gate.chunk(tp, dim=1)[rank], up.chunk(tp, dim=1)[rank], down.chunk(tp, dim=2)[rank]
    local, inter = gate.shape[0], gate.shape[1]
    w13 = torch.zeros(local, HIDDEN, 2 * MOE_PAD, dtype=torch.bfloat16)
    w13[..., :inter] = gate.transpose(1, 2)
    w13[..., MOE_PAD : MOE_PAD + inter] = up.transpose(1, 2)
    w2 = torch.zeros(local, MOE_PAD, HIDDEN, dtype=torch.bfloat16)
    w2[:, :inter] = down.transpose(1, 2)
    return {
        "model.embed_tokens.weight": rows("model.embed_tokens.weight"),
        LAYER + "mlp.gate.weight": weights[LAYER + "mlp.gate.weight"],
        f"{MOE_EXPERTS}.w13_weight": w13,
        f"{MOE_EXPERTS}.w2_weight": w2,
        "model.norm.weight": weights["model.norm.weight"],
        "lm_head.weight": rows("lm_head.weight"),
    }


def _make_moe_sampler(module, rank, tp, model):
    sampler = _make_sampler(module, rank, tp, model)
    sampler.vllm_config.model_config.hf_text_config = MOE_CONFIG
    return sampler


@pytest.mark.parametrize(("trainer_ranks", "tp"), [(2, 2), (4, 2), (2, 4)])
@pytest.mark.parametrize("use_ep", [True, False])
def test_update_tpu_sync_weights_installs_qwen3_moe_experts_directly(
    fake_tpu_sync, worker_ext, caplog, trainer_ranks, tp, use_ep
):
    """Trainer ranks send their whole-expert blocks of the 3-D stacks; every vLLM rank receives its own experts (EP)
    or its slice of every expert (no EP) and writes them into w13 / w2. The step-0 exact check covers those writes,
    and the norm check passes."""
    weights = {"current": _moe_trainer_weights(seed=0)}
    models = [_FakeQwen3MoeVllmModel(tp, rank, use_ep=use_ep) for rank in range(tp)]
    for rank, model in enumerate(models):  # vLLM holds the checkpoint before the step-0 sync
        model.load_state_dict(_expected_moe_state(weights["current"], rank, tp, use_ep))
    samplers = [_make_moe_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]
    manager, _ = _make_manager(
        [_trainer_engine(rank, verify_parity="all") for rank in range(trainer_ranks)],
        lambda rank: _LocalShardWeights(weights["current"], rank, trainer_ranks),
        samplers,
        [],
        verify_parity="all",
    )
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    # 4 tensors through copy_into (embed, router, norm, lm_head) + the 3 expert regions (w13 gate / up, w2).
    assert f"[TPU-SYNC PARITY EXACT | Step 0] {tp} rollout ranks, [7] tensors checked per rank, 0 mismatched" in (
        caplog.text
    )
    assert all(
        s._tpu_sync_layout.name == "qwen3_moe" and s._tpu_sync_plan is not None and not s._tpu_sync_use_vllm_loaders
        for s in samplers
    )
    for rank in range(tp):
        variables = {
            v.name: v for v in fake_tpu_sync.registrations[TpuSyncId("sampler0", str(rank), "weights")].variables
        }
        for proj in MOE_PROJS:  # one block per rank: whole experts (EP) or every expert's intermediate slice
            var = variables[f"{MOE_EXPERTS}.{proj}.weight"]
            dim = 0 if use_ep else 2 if proj == "down_proj" else 1
            spec, mesh = ["", "", ""], [1, 1, 1]
            spec[dim], mesh[dim] = "tp", tp
            assert (var.sharding_spec, var.mesh_shape) == (spec, mesh)
        router = variables[LAYER + "mlp.gate.weight"]
        assert (router.sharding_spec, router.mesh_shape) == (["", ""], [1, 1])  # vLLM keeps the router whole

    weights["current"] = _moe_trainer_weights(seed=1)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    for rank, model in enumerate(models):
        _assert_state(model, _expected_moe_state(weights["current"], rank, tp, use_ep))
    assert "TPU-SYNC PARITY VERIFIED | Step 1" in caplog.text
    assert "MISMATCH" not in caplog.text
    # The trainer registered its expert blocks as local shards: nothing was gathered.
    registration = fake_tpu_sync.registrations[TpuSyncId("trainer", "0", "weights")]
    var = next(v for v in registration.variables if v.name == f"{MOE_EXPERTS}.gate_proj.weight")
    assert (var.mesh_shape, var.global_shard_indices) == ([trainer_ranks, 1, 1], [0])


def test_exact_parity_reports_a_misplaced_expert(fake_tpu_sync, worker_ext, caplog):
    tp = 2
    weights = _moe_trainer_weights()
    models = [_FakeQwen3MoeVllmModel(tp, rank) for rank in range(tp)]
    for rank, model in enumerate(models):
        model.load_state_dict(_expected_moe_state(weights, rank, tp))
    with torch.no_grad():  # vLLM's copy of one expert's up projection differs from what the trainer sends
        models[1].model.layers[0].mlp.experts.w13_weight[0, :, MOE_PAD] += 1
    samplers = [_make_moe_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]
    manager, _ = _make_manager(
        [_trainer_engine(rank) for rank in range(2)],
        lambda rank: _LocalShardWeights(weights, rank, 2),
        samplers,
        [],
        verify_parity="exact",
    )
    with caplog.at_level(logging.INFO, logger=tpu_sync_engine.__name__):
        with pytest.raises(parity.TPUSyncParityError, match=r"\[7\] tensors checked per rank, 1 mismatched") as excinfo:
            asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    assert f"rank 1: {MOE_EXPERTS}.w13_weight[up]: max|diff|=1" in str(excinfo.value) + caplog.text


def test_qwen3_moe_with_unsupported_expert_placement_falls_back_to_vllm_loaders(fake_tpu_sync, worker_ext, monkeypatch):
    """An expert layout the direct install does not know (here vLLM's round-robin EP placement) goes through vLLM's
    loaders, which get HF's per-expert tensors back from the 3-D stacks."""
    tp = 2
    weights = _moe_trainer_weights()
    models = [_FakeQwen3MoeVllmModel(tp, rank, expert_placement_strategy="round_robin") for rank in range(tp)]
    samplers = [_make_moe_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]
    loaded: list[dict] = []
    for sampler in samplers:
        received: dict = {}
        loaded.append(received)
        sampler.model_runner.reload_weights = lambda weights_iterator, is_checkpoint_format, r=received: r.update(
            weights_iterator
        )

    def all_gather(t, dim=0):  # the TP group: every rank's slice of the same staging tensor
        # The ranks run their H2D concurrently before this collective; here they install one after the other.
        for sampler in samplers:
            if sampler._tpu_sync_ws.received is not None:
                sampler._tpu_sync_ws.h2d()
        for sampler in samplers:
            for name, staged in sampler._tpu_sync_staging.items():
                if staged is t:
                    return torch.cat([s._tpu_sync_staging[name] for s in samplers], dim=dim)
        raise AssertionError("not a staging tensor")

    vllm_mod, distributed = ModuleType("vllm"), ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: SimpleNamespace(all_gather=all_gather)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    manager, _ = _make_manager(
        [_trainer_engine(rank) for rank in range(2)], lambda rank: _LocalShardWeights(weights, rank, 2), samplers, []
    )
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))

    assert all(
        s._tpu_sync_layout is None and s._tpu_sync_plan is None and s._tpu_sync_use_vllm_loaders for s in samplers
    )
    for received in loaded:
        expected = {n: t for n, t in weights.items() if ".experts." not in n}
        for proj in MOE_PROJS:
            for e, block in enumerate(weights[f"{MOE_EXPERTS}.{proj}.weight"].unbind(0)):
                expected[f"{MOE_EXPERTS}.{e}.{proj}.weight"] = block
        assert sorted(received) == sorted(expected)
        for name, tensor in expected.items():
            assert torch.equal(received[name], tensor), name


def test_quantized_dense_weights_fall_back_to_loaders_and_copy_into_rejects_fp8(fake_tpu_sync, worker_ext, caplog):
    """Dense models with quantized linears use vLLM's loaders at init; copy_into also refuses unscaled bf16 -> fp8."""
    quant_model = _FakeVllmModel(2)
    quant_model.model.layers[0].self_attn.qkv_proj.quant_method = type("VllmFp8LinearMethodTPU", (), {})()
    sampler = _make_sampler(worker_ext, rank=0, tp=2, model=quant_model)
    with caplog.at_level(logging.WARNING, logger=worker_ext.__name__):
        assert sampler.init_tpu_sync_on_worker("10.0.0.2:7777", {"model.norm.weight": [HIDDEN]}) is True
    assert sampler._tpu_sync_use_vllm_loaders is True
    assert "VllmFp8LinearMethodTPU" in caplog.text

    # Defense-in-depth: even if a parameter becomes FP8 after init, copy_into raises instead of casting unscaled bf16.
    plain_model = _FakeVllmModel(1)
    direct_sampler = _make_sampler(worker_ext, rank=0, tp=1, model=plain_model)
    assert direct_sampler.init_tpu_sync_on_worker("10.0.0.2:7777", {"model.norm.weight": [HIDDEN]}) is True
    assert direct_sampler._tpu_sync_use_vllm_loaders is False
    direct_sampler._tpu_sync_ws.received = [torch.ones(HIDDEN, dtype=torch.bfloat16)]
    plain_model.model.norm.weight = nn.Parameter(torch.zeros(HIDDEN, dtype=torch.float8_e4m3fn), requires_grad=False)
    with pytest.raises(RuntimeError, match="cannot copy unscaled .* into quantized"):
        direct_sampler.install_tpu_sync_weights()


def test_update_tpu_sync_weights_auto_discovers_rollout_fp8_moe_zero_copy(fake_tpu_sync, worker_ext):
    """End-to-end FP8 zero-copy EP sync: ``describe_vllm_params`` reports the rollout's FP8 MoE format, trainer
    auto-quantizes the expert stacks, ``global_dtypes`` sizes the rollout's FP32 scale staging buffers, and the FP8
    weights land zero-copy in ``w13_weight`` / ``w2_weight`` while ``install`` writes ``w*_weight_scale_inv``."""
    from verl_hardware_plugin.accelerators.tpu.engines.weight_export import TrainerWeights
    from verl_hardware_plugin.accelerators.tpu.rollout import qwen3_moe_layout

    class VllmFp8MoEMethodTPU:
        _tpu_activation_str = "silu"

    tp = 2
    trainer_ranks = 2
    raw = _moe_trainer_weights(seed=3)

    def make_fp8_model(rank):
        m = _FakeQwen3MoeVllmModel(tp, rank, use_ep=True)
        exp = m.model.layers[0].mlp.experts
        local = MOE_E // tp
        exp.quant_method = VllmFp8MoEMethodTPU()
        exp.w13_weight = nn.Parameter(torch.zeros(local, HIDDEN, 2 * MOE_PAD, dtype=torch.float8_e4m3fn), False)
        exp.w2_weight = nn.Parameter(torch.zeros(local, MOE_PAD, HIDDEN, dtype=torch.float8_e4m3fn), False)
        exp.w13_weight_scale_inv = nn.Parameter(torch.zeros(local, 1, 1, 2 * MOE_PAD, dtype=torch.float32), False)
        exp.w2_weight_scale_inv = nn.Parameter(torch.zeros(local, 1, 1, HIDDEN, dtype=torch.float32), False)
        m.expert_params_mapping = [("w13_weight", "gate_proj", "w1")]  # triggers auto fallback of receive_into_vllm
        return m

    models = [make_fp8_model(rank) for rank in range(tp)]
    samplers = [_make_moe_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]

    def make_trainer_weights(rank):
        per_rank = MOE_E // trainer_ranks
        sl = slice(rank * per_rank, (rank + 1) * per_rank)
        dense = {k: v.clone() for k, v in raw.items() if ".experts." not in k}
        stacks = []
        for proj in MOE_PROJS:
            full_s = raw[f"{MOE_EXPERTS}.{proj}.weight"]
            from torch.distributed.tensor import DTensor, Shard
            from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

            class _M:
                ndim = 1
                device_type = "cpu"

                def size(self, d=0):
                    return trainer_ranks

                def get_coordinate(self):
                    return [rank]

            dt = DTensor(
                full_s[sl].clone(),
                DTensorSpec(_M(), (Shard(0),), tensor_meta=TensorMeta(full_s.shape, full_s.stride(), full_s.dtype)),  # type: ignore[arg-type]
                requires_grad=False,
            )
            slots = [(f"{MOE_EXPERTS}.{e}.{proj}.weight", tuple(full_s.shape[1:])) for e in range(MOE_E)]
            stacks.append((dt, slots))
        return TrainerWeights(
            dense,
            stacks,
            "cpu",
            expert_stack_wire=qwen3_moe_layout.expert_stack_wire_name,
            rollout_expert_parallel=True,  # rollout_fp8_moe left None -> auto-discovered from describe_vllm_params!
        )

    w13_ptrs = [m.model.layers[0].mlp.experts.w13_weight.data_ptr() for m in models]
    manager, _ = _make_manager(
        [_trainer_engine(rank) for rank in range(trainer_ranks)],
        make_trainer_weights,
        samplers,
        [],
    )
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))

    for rank, (sampler, model) in enumerate(zip(samplers, models, strict=True)):
        exp = model.model.layers[0].mlp.experts
        # Zero-copy: live FP8 buffer pointer unchanged, staging points straight to w13_weight, scale staging is FP32.
        assert exp.w13_weight.data_ptr() == w13_ptrs[rank]
        assert sampler._tpu_sync_staging[f"{MOE_EXPERTS}.w13_ep"].data_ptr() == w13_ptrs[rank]
        assert sampler._tpu_sync_staging[f"{MOE_EXPERTS}.w13_scale_ep"].dtype == torch.float32
        # Dequantized weights closely reconstruct this rank's bf16 experts.
        sl = slice(rank * (MOE_E // tp), (rank + 1) * (MOE_E // tp))
        gate = raw[f"{MOE_EXPERTS}.gate_proj.weight"][sl]
        inter = gate.shape[1]
        deq_gate = exp.w13_weight[..., :inter].float().transpose(1, 2) * exp.w13_weight_scale_inv[
            :, 0, :, :inter
        ].transpose(1, 2)
        torch.testing.assert_close(deq_gate, gate.float(), atol=0.2, rtol=0.1)


def test_fp8_moe_zero_copy_exact_parity_and_receive_into_vllm_off_caching(fake_tpu_sync, worker_ext, monkeypatch):
    """``verify_parity='exact'`` checks zero-copy FP8 ``w13_weight`` / ``w2_weight`` bit for bit (catching a 1-element
    corruption in ``w13_weight``), ``receive_into_vllm='off'`` still auto-discovers ``moe_quant``, and each trainer
    engine caches ``get_vllm_params`` across steps."""
    from torch.distributed.tensor import DTensor, Shard
    from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

    from verl_hardware_plugin.accelerators.tpu.engines.weight_export import TrainerWeights
    from verl_hardware_plugin.accelerators.tpu.rollout import moe_weights, qwen3_moe_layout

    class VllmFp8MoEMethodTPU:
        _tpu_activation_str = "silu"

    tp = trainer_ranks = 2
    raw = _moe_trainer_weights(seed=5)
    quant = moe_weights.ExpertWireQuant(torch.float8_e4m3fn, None, "silu")

    def make_fp8_checkpoint_model(rank):
        m = _FakeQwen3MoeVllmModel(tp, rank, use_ep=True)
        # Pre-populate dense weights with the exact checkpoint slices so step-0 exact parity succeeds.
        expected_dense = _expected_moe_state(raw, rank, tp, use_ep=True)
        sd = m.state_dict()
        for k, v in expected_dense.items():
            if ".experts." not in k:
                sd[k].copy_(v)
        exp = m.model.layers[0].mlp.experts
        sl = slice(rank * (MOE_E // tp), (rank + 1) * (MOE_E // tp))
        gate_up = torch.cat([raw[f"{MOE_EXPERTS}.gate_proj.weight"][sl], raw[f"{MOE_EXPERTS}.up_proj.weight"][sl]], 1)
        down = raw[f"{MOE_EXPERTS}.down_proj.weight"][sl]
        w13, s13 = moe_weights.format_ep_expert_weight(gate_up, "w13", quant)
        w2, s2 = moe_weights.format_ep_expert_weight(down, "w2", quant)
        assert s13 is not None and s2 is not None
        exp.quant_method = VllmFp8MoEMethodTPU()
        exp.w13_weight = nn.Parameter(w13.clone(), False)
        exp.w2_weight = nn.Parameter(w2.clone(), False)
        exp.w13_weight_scale_inv = nn.Parameter(s13.unsqueeze(2).clone(), False)
        exp.w2_weight_scale_inv = nn.Parameter(s2.unsqueeze(2).clone(), False)
        return m

    def make_trainer_weights(rank):
        per_rank = MOE_E // trainer_ranks
        sl = slice(rank * per_rank, (rank + 1) * per_rank)
        dense = {k: v.clone() for k, v in raw.items() if ".experts." not in k}
        stacks = []
        for proj in MOE_PROJS:
            full_s = raw[f"{MOE_EXPERTS}.{proj}.weight"]

            class _M:
                ndim = 1
                device_type = "cpu"

                def size(self, d=0):
                    return trainer_ranks

                def get_coordinate(self):
                    return [rank]

            dt = DTensor(
                full_s[sl].clone(),
                DTensorSpec(_M(), (Shard(0),), tensor_meta=TensorMeta(full_s.shape, full_s.stride(), full_s.dtype)),  # type: ignore[arg-type]
                requires_grad=False,
            )
            slots = [(f"{MOE_EXPERTS}.{e}.{proj}.weight", tuple(full_s.shape[1:])) for e in range(MOE_E)]
            stacks.append((dt, slots))
        return TrainerWeights(
            dense,
            stacks,
            "cpu",
            expert_stack_wire=qwen3_moe_layout.expert_stack_wire_name,
            rollout_expert_parallel=True,
        )

    get_vllm_calls = [0]
    orig_get = fake_tpu_sync.registry_state.get_vllm_params

    def counted_get_vllm_params():
        get_vllm_calls[0] += 1
        return orig_get()

    monkeypatch.setattr(fake_tpu_sync.registry_state, "get_vllm_params", counted_get_vllm_params)

    # 1. Exact parity passes on step 0 with receive_into_vllm="off" (auto-quantized zero-copy FP8 experts),
    #    and step 1 reuses the cached get_vllm_params on each trainer engine (1 RPC per rank total).
    models = [make_fp8_checkpoint_model(rank) for rank in range(tp)]
    samplers = [_make_moe_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]
    engines = [_trainer_engine(rank, verify_parity="exact", receive_into_vllm="off") for rank in range(trainer_ranks)]
    manager, _ = _make_manager(
        engines, make_trainer_weights, samplers, [], verify_parity="exact", receive_into_vllm="off"
    )
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    assert get_vllm_calls[0] == trainer_ranks  # once per rank on step 0
    published = orig_get()
    assert published is not None and published.get("dense_receive_disabled") is True and "params" not in published
    assert "moe_quant" in published
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    assert get_vllm_calls[0] == trainer_ranks  # cached on step 1: zero extra get_vllm_params RPCs!

    # 2. Corrupting 1 FP8 element in live w13_weight on rank 1 (while scales stay exact) raises TPUSyncParityError.
    fake_tpu_sync.registry_state = TpuSyncRendezvousState()
    fake_tpu_sync.registry = _FakeActorHandle(fake_tpu_sync.registry_state)
    bad_models = [make_fp8_checkpoint_model(rank) for rank in range(tp)]
    bad_w13 = bad_models[1].model.layers[0].mlp.experts.w13_weight.data
    bad_w13[0, 0, 0] = torch.tensor(-float(bad_w13[0, 0, 0].float().item()) - 4.0, dtype=torch.float8_e4m3fn)
    bad_samplers = [_make_moe_sampler(worker_ext, rank, tp, m) for rank, m in enumerate(bad_models)]
    bad_engines = [
        _trainer_engine(rank, verify_parity="exact", receive_into_vllm="off") for rank in range(trainer_ranks)
    ]
    bad_manager, _ = _make_manager(
        bad_engines, make_trainer_weights, bad_samplers, [], verify_parity="exact", receive_into_vllm="off"
    )
    with pytest.raises(parity.TPUSyncParityError, match=r"w13_ep"):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(bad_manager, global_steps=0))


def test_qwen3_moe_bf16_rollout_ep_falls_back_to_vllm_loaders_when_unaligned(fake_tpu_sync, worker_ext, monkeypatch):
    """Unaligned ``MOE_I % 128 != 0`` BF16 ``rollout_expert_parallel=True`` cleanly refuses direct install at plan time
    and falls back to vLLM's checkpoint loaders, splitting ``w13_ep`` / ``w2_ep`` into per-expert HF tensors."""
    from verl_hardware_plugin.accelerators.tpu.engines.weight_export import TrainerWeights
    from verl_hardware_plugin.accelerators.tpu.rollout import qwen3_moe_layout

    tp = 2
    weights = _moe_trainer_weights(seed=2)
    models = [_FakeQwen3MoeVllmModel(tp, rank, use_ep=True) for rank in range(tp)]
    samplers = [_make_moe_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(models)]
    loaded: list[dict] = []
    for sampler in samplers:
        received: dict = {}
        loaded.append(received)
        sampler.model_runner.reload_weights = lambda weights_iterator, is_checkpoint_format, r=received: r.update(
            weights_iterator
        )

    def all_gather(t, dim=0):
        for sampler in samplers:
            if sampler._tpu_sync_ws.received is not None:
                sampler._tpu_sync_ws.h2d()
        for sampler in samplers:
            for name, staged in sampler._tpu_sync_staging.items():
                if staged is t:
                    return torch.cat([s._tpu_sync_staging[name] for s in samplers], dim=dim)
        raise AssertionError("not a staging tensor")

    vllm_mod, distributed = ModuleType("vllm"), ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: SimpleNamespace(all_gather=all_gather)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)

    def make_bf16_ep_weights(_rank):
        dense = {k: v.clone() for k, v in weights.items() if ".experts." not in k}
        stacks = []
        for proj in MOE_PROJS:
            s = weights[f"{MOE_EXPERTS}.{proj}.weight"].clone()
            slots = [(f"{MOE_EXPERTS}.{e}.{proj}.weight", tuple(s.shape[1:])) for e in range(MOE_E)]
            stacks.append((s, slots))
        return TrainerWeights(
            dense,
            stacks,
            "cpu",
            expert_stack_wire=qwen3_moe_layout.expert_stack_wire_name,
            rollout_expert_parallel=True,
            rollout_fp8_moe=False,
        )

    manager, _ = _make_manager([_trainer_engine(rank) for rank in range(2)], make_bf16_ep_weights, samplers, [])
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))

    assert all(s._tpu_sync_layout is None and s._tpu_sync_use_vllm_loaders for s in samplers)
    expected = {n: t for n, t in weights.items() if ".experts." not in n}
    for proj in MOE_PROJS:
        for e, block in enumerate(weights[f"{MOE_EXPERTS}.{proj}.weight"].unbind(0)):
            expected[f"{MOE_EXPERTS}.{e}.{proj}.weight"] = block
    for received in loaded:
        assert sorted(received) == sorted(expected)
        for name, tensor in expected.items():
            assert torch.equal(received[name], tensor), name


def test_fp8_moe_ineligible_rollout_direct_install_opt_out_and_worker_guards(fake_tpu_sync, worker_ext, monkeypatch):
    """Covers ``direct_install_quantized_moe=False``, ineligible rollout FP8 MoE, fast-fail ``loader_error`` before
    staging allocation, zero-copy / scale wire dtype checks in ``init_tpu_sync_on_worker``, and non-swallowed
    rendezvous errors."""
    from verl_hardware_plugin.accelerators.tpu.engines.weight_export import TrainerWeights
    from verl_hardware_plugin.accelerators.tpu.rollout import qwen3_moe_layout

    class VllmFp8MoEMethodTPU:
        _tpu_activation_str = "silu"

    def make_fp8_model(tp, rank, use_ep=True):
        m = _FakeQwen3MoeVllmModel(tp, rank, use_ep=use_ep)
        exp = m.model.layers[0].mlp.experts
        local = MOE_E // tp if use_ep else MOE_E
        exp.quant_method = VllmFp8MoEMethodTPU()
        exp.w13_weight = nn.Parameter(torch.zeros(local, HIDDEN, 2 * MOE_PAD, dtype=torch.float8_e4m3fn), False)
        exp.w2_weight = nn.Parameter(torch.zeros(local, MOE_PAD, HIDDEN, dtype=torch.float8_e4m3fn), False)
        exp.w13_weight_scale_inv = nn.Parameter(torch.zeros(local, 1, 1, 2 * MOE_PAD, dtype=torch.float32), False)
        exp.w2_weight_scale_inv = nn.Parameter(torch.zeros(local, 1, 1, HIDDEN, dtype=torch.float32), False)
        m.expert_params_mapping = [("w13_weight", "gate_proj", "w1")]
        return m

    raw = _moe_trainer_weights(seed=8)

    def make_forced_fp8_weights(_rank):
        dense = {k: v.clone() for k, v in raw.items() if ".experts." not in k}
        stacks = [
            (
                raw[f"{MOE_EXPERTS}.{p}.weight"].clone(),
                [
                    (f"{MOE_EXPERTS}.{e}.{p}.weight", tuple(raw[f"{MOE_EXPERTS}.{p}.weight"].shape[1:]))
                    for e in range(MOE_E)
                ],
            )
            for p in MOE_PROJS
        ]
        return TrainerWeights(
            dense,
            stacks,
            "cpu",
            expert_stack_wire=qwen3_moe_layout.expert_stack_wire_name,
            rollout_expert_parallel=True,
            rollout_fp8_moe=True,
        )

    # 1. direct_install_quantized_moe=False strips moe_quant and makes forced rollout_fp8_moe=True fail clearly.
    samplers_opt_out = [_make_moe_sampler(worker_ext, r, 2, make_fp8_model(2, r, use_ep=True)) for r in range(2)]
    mgr_opt_out, _ = _make_manager(
        [_trainer_engine(r) for r in range(2)],
        make_forced_fp8_weights,
        samplers_opt_out,
        [],
        direct_install_quantized_moe=False,
    )
    with pytest.raises(RuntimeError, match="direct_install_quantized_moe=False"):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(mgr_opt_out, global_steps=0))

    # 2. Rollout FP8 MoE with use_ep=False sets moe_quant_ineligible_reason and rejects forced rollout_fp8_moe=True.
    fake_tpu_sync.registry_state = TpuSyncRendezvousState()
    fake_tpu_sync.registry = _FakeActorHandle(fake_tpu_sync.registry_state)
    samplers_no_ep = [_make_moe_sampler(worker_ext, r, 2, make_fp8_model(2, r, use_ep=False)) for r in range(2)]
    mgr_no_ep, _ = _make_manager([_trainer_engine(r) for r in range(2)], make_forced_fp8_weights, samplers_no_ep, [])
    with pytest.raises(RuntimeError, match="use_ep=False"):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(mgr_no_ep, global_steps=0))

    # 3. init_tpu_sync_on_worker fast-fails via loader_error BEFORE allocating staging buffers when quantized scales
    #    hit loader fallback, and rejects missing/mismatched global_dtypes on zero-copy FP8 targets.
    fp8_shapes = {
        f"{MOE_EXPERTS}.w13_ep": [MOE_E, HIDDEN, 2 * MOE_PAD],
        f"{MOE_EXPERTS}.w13_scale_ep": [MOE_E, 1, 2 * MOE_PAD],
        f"{MOE_EXPERTS}.w2_ep": [MOE_E, MOE_PAD, HIDDEN],
        f"{MOE_EXPERTS}.w2_scale_ep": [MOE_E, 1, HIDDEN],
        f"{LAYER}mlp.gate.weight": [MOE_E, HIDDEN],
    }
    no_ep_sampler = _make_moe_sampler(worker_ext, 0, 2, make_fp8_model(2, 0, use_ep=False))
    with pytest.raises(RuntimeError, match="cannot install trainer-quantized expert tensor"):
        no_ep_sampler.init_tpu_sync_on_worker("10.0.0.1:7777", fp8_shapes)
    assert not hasattr(no_ep_sampler, "_tpu_sync_staging")  # raised before staging buffer allocation!

    ep_sampler = _make_moe_sampler(worker_ext, 0, 2, make_fp8_model(2, 0, use_ep=True))
    # Missing global_dtypes -> zero-copy target is float8_e4m3fn while wire_dtype defaults to bfloat16 -> rejected!
    with pytest.raises(RuntimeError, match="wire dtype .* != rollout zero-copy weight dtype"):
        ep_sampler.init_tpu_sync_on_worker("10.0.0.1:7777", fp8_shapes)

    ep_sampler2 = _make_moe_sampler(worker_ext, 0, 2, make_fp8_model(2, 0, use_ep=True))
    # Partial global_dtypes missing w13_scale_ep -> scale staging would default to bfloat16 -> rejected!
    with pytest.raises(RuntimeError, match=r"expert scale .*expected torch\.float32"):
        ep_sampler2.init_tpu_sync_on_worker(
            "10.0.0.1:7777",
            fp8_shapes,
            global_dtypes={
                f"{MOE_EXPERTS}.w13_ep": "torch.float8_e4m3fn",
                f"{MOE_EXPERTS}.w2_ep": "torch.float8_e4m3fn",
            },
        )

    # 4. send_weights propagates set_global_dtypes and get_vllm_params failures instead of swallowing them.
    tpu_sync_engine.setup_tpu_sync_controller()
    eng = _trainer_engine(0)
    monkeypatch.setattr(
        fake_tpu_sync.registry_state,
        "set_global_dtypes",
        lambda _d: (_ for _ in ()).throw(RuntimeError("set_global_dtypes boom")),
    )
    with pytest.raises(RuntimeError, match="set_global_dtypes boom"):
        asyncio.run(eng.send_weights({"fp8_t": torch.zeros(4, 4, dtype=torch.float8_e4m3fn)}, global_steps=0))

    eng2 = _trainer_engine(0)
    monkeypatch.setattr(
        fake_tpu_sync.registry_state,
        "get_vllm_params",
        lambda: (_ for _ in ()).throw(RuntimeError("get_vllm_params boom")),
    )
    with pytest.raises(RuntimeError, match="get_vllm_params boom"):
        asyncio.run(eng2.send_weights(make_forced_fp8_weights(0), global_steps=0))


class _SyncReplica:
    """A rollout replica stand-in for the dead-replica tests: answers, hangs, or raises (an EngineDeadError)."""

    def __init__(self, rank, mode):
        self.replica_rank = rank
        self.server_address = f"10.0.0.{rank}:8000"
        self.mode = mode
        self.calls = 0

    async def resume_generation(self):
        self.calls += 1
        if self.mode == "hang":
            await asyncio.sleep(60)
        if self.mode == "raise":
            raise RuntimeError("EngineDeadError")
        return self.replica_rank


class _FakeLoadBalancer:
    def __init__(self):
        self.removed = []
        self.remove_servers = SimpleNamespace(remote=self._remove)

    async def _remove_async(self):
        return None

    def _remove(self, server_ids):
        self.removed.extend(server_ids)
        return self._remove_async()


def _dead_replica_manager(monkeypatch, modes):
    replicas = [_SyncReplica(rank, mode) for rank, mode in enumerate(modes)]
    balancer = _FakeLoadBalancer()
    monkeypatch.setattr(tpu_sync_engine, "TPU_SYNC_REPLICA_RPC_TIMEOUT_S", 0.2)
    monkeypatch.setattr(
        tpu_sync_engine, "_rollout_load_balancers", lambda: [([r.server_address for r in replicas], balancer)]
    )
    return SimpleNamespace(replicas=replicas), replicas, balancer


def test_weight_sync_drops_hung_and_dead_replicas_and_skips_them_afterwards(monkeypatch):
    manager, replicas, balancer = _dead_replica_manager(monkeypatch, ["ok", "hang", "raise", "ok"])

    answered = asyncio.run(
        tpu_sync_engine._call_live_replicas(manager, "resume_generation", lambda r, _: r.resume_generation(), 3)
    )

    assert answered == [(0, 0), (3, 3)]
    # Dropped from request routing too, so the least-in-flight balancer stops sending sessions to a dead engine.
    assert sorted(balancer.removed) == ["10.0.0.1:8000", "10.0.0.2:8000"]
    assert manager._tpu_sync_dead_replicas == {"10.0.0.1:8000", "10.0.0.2:8000"}

    answered = asyncio.run(
        tpu_sync_engine._call_live_replicas(manager, "resume_generation", lambda r, _: r.resume_generation(), 4)
    )
    assert [index for index, _ in answered] == [0, 3]
    assert [r.calls for r in replicas] == [2, 1, 1, 2]


def test_weight_sync_raises_with_the_first_error_when_every_replica_fails(monkeypatch):
    manager, _, _ = _dead_replica_manager(monkeypatch, ["raise", "raise"])

    with pytest.raises(RuntimeError, match="every rollout replica failed install.*EngineDeadError"):
        asyncio.run(tpu_sync_engine._call_live_replicas(manager, "install", lambda r, _: r.resume_generation(), 1))


def test_weight_sync_manager_calls_fall_back_to_replica_by_replica(monkeypatch):
    manager, replicas, balancer = _dead_replica_manager(monkeypatch, ["ok", "hang"])
    manager_calls = []

    async def resume_generation_replicas():
        manager_calls.append("resume")
        await asyncio.gather(*[r.resume_generation() for r in replicas])

    # Healthy rollout: the manager-wide call runs as before, and nothing is dropped.
    replicas[1].mode = "ok"
    asyncio.run(
        tpu_sync_engine._run_on_live_replicas(
            manager, "resume_generation", resume_generation_replicas, lambda r, _: r.resume_generation(), 1
        )
    )
    assert manager_calls == ["resume"] and not balancer.removed

    # A replica that stops answering times the manager-wide call out; the per-replica retry finds and drops it.
    replicas[1].mode = "hang"
    asyncio.run(
        tpu_sync_engine._run_on_live_replicas(
            manager, "resume_generation", resume_generation_replicas, lambda r, _: r.resume_generation(), 2
        )
    )
    assert manager_calls == ["resume", "resume"]
    assert balancer.removed == ["10.0.0.1:8000"]

    # Once a replica is dropped, the manager-wide call (which would wait on it) is skipped.
    asyncio.run(
        tpu_sync_engine._run_on_live_replicas(
            manager, "resume_generation", resume_generation_replicas, lambda r, _: r.resume_generation(), 3
        )
    )
    assert manager_calls == ["resume", "resume"]


def test_weight_sync_fails_the_step_when_a_cached_transfer_hangs(fake_tpu_sync, worker_ext, monkeypatch):
    """A transfer that never finishes (a rollout host gone entirely) fails the step instead of hanging the run, once
    the transfer plan is cached; the first transfer of a run, which also plans the reshard, is not bounded."""
    tp = 2
    weights = _trainer_weights()
    samplers = [_make_sampler(worker_ext, rank, tp, _FakeVllmModel(tp)) for rank in range(tp)]
    manager, _ = _make_manager(
        [_trainer_engine(rank) for rank in range(2)],
        lambda rank: iter(weights.items()),
        samplers,
        [],
        return_after_d2h=False,
    )
    monkeypatch.setattr(tpu_sync_engine, "TPU_SYNC_TRANSFER_TIMEOUT_S", 0.2)
    try:
        # First transfer: slower than the timeout, but not bounded.
        fake_tpu_sync.transfer_gate = threading.Event()
        threading.Timer(0.5, fake_tpu_sync.transfer_gate.set).start()
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))

        # Cached plan: a transfer that does not finish in time fails the step.
        fake_tpu_sync.transfer_gate = threading.Event()
        threading.Timer(1.0, fake_tpu_sync.transfer_gate.set).start()  # lets the blocked transfer thread exit
        with pytest.raises(RuntimeError, match="weight transfer to the rollout did not finish within"):
            asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    finally:
        if fake_tpu_sync.transfer_gate is not None:
            fake_tpu_sync.transfer_gate.set()
        fake_tpu_sync.transfer_gate = None


@pytest.mark.parametrize("static_dispatch", [False, True])
def test_qwen3_5_ep_fp8_fused_moe_decode_end_to_end(fake_tpu_sync, worker_ext, static_dispatch):
    """End-to-end ``update_tpu_sync_weights`` for Qwen3.5 ``TP=2 (EP=2)`` FP8 + ``FUSED_MOE_DECODE_KERNEL=1`` (both
    ``main`` ``_fmd_*`` buffers and PR #3648 static dispatch): auto-discovers ``moe_quant``, skips consumed FP8
    ``shared_expert`` in Step 1 ``fused_targets``, passes ``verify_parity='all'`` on step 0, updates live params and
    ``_fmd_*`` buffers on step 1, and catches ``_fmd_*`` / FP8 corruption via ``TPUSyncParityError``."""
    from verl_hardware_plugin.accelerators.tpu.engines.weight_export import TrainerWeights
    from verl_hardware_plugin.accelerators.tpu.rollout import moe_weights, qwen3_5_layout

    VllmFp8MoEMethodTPU = type("VllmFp8MoEMethodTPU", (), {"_tpu_activation_str": "silu"})
    VllmFp8LinearMethodTPU = type("VllmFp8LinearMethodTPU", (), {})
    UnquantizedLinearMethod = type("UnquantizedLinearMethod", (), {})

    tp = trainer_ranks = 2
    nk, nv, hk, hv, conv_k = 2, 4, 4, 4, 4
    k_dim, v_dim, hid = nk * hk, nv * hv, 8
    num_experts, moe_inter, shared_inter = 4, 4, 4
    local_e, local_sh = num_experts // tp, shared_inter // tp
    cfg = SimpleNamespace(
        model_type="qwen3_5_moe_text",
        linear_num_key_heads=nk,
        linear_num_value_heads=nv,
        linear_key_head_dim=hk,
        linear_value_head_dim=hv,
        moe_intermediate_size=moe_inter,
        num_experts=num_experts,
        hidden_size=hid,
    )
    prefix = "model.layers.0"

    def make_raw(seed):
        g = torch.Generator().manual_seed(seed)

        def rand(*shape):
            return torch.randn(*shape, generator=g, dtype=torch.bfloat16)

        return {
            f"{prefix}.linear_attn.in_proj_qkv.weight": rand(2 * k_dim + v_dim, hid),
            f"{prefix}.linear_attn.in_proj_z.weight": rand(v_dim, hid),
            f"{prefix}.linear_attn.in_proj_b.weight": rand(nv, hid),
            f"{prefix}.linear_attn.in_proj_a.weight": rand(nv, hid),
            f"{prefix}.linear_attn.conv1d.weight": rand(2 * k_dim + v_dim, 1, conv_k),
            f"{prefix}.linear_attn.A_log": rand(nv),
            f"{prefix}.linear_attn.dt_bias": rand(nv),
            f"{prefix}.linear_attn.out_proj.weight": rand(hid, v_dim),
            f"{prefix}.mlp.gate.weight": rand(num_experts, hid),
            f"{prefix}.mlp.experts.gate_up_proj": rand(num_experts, 2 * moe_inter, hid),
            f"{prefix}.mlp.experts.down_proj": rand(num_experts, hid, moe_inter),
            f"{prefix}.mlp.shared_expert.gate_proj.weight": rand(shared_inter, hid),
            f"{prefix}.mlp.shared_expert.up_proj.weight": rand(shared_inter, hid),
            f"{prefix}.mlp.shared_expert.down_proj.weight": rand(hid, shared_inter),
            f"{prefix}.mlp.shared_expert_gate.weight": rand(1, hid),
        }

    def make_vllm_model(raw, rank):
        def rank_rows(t, start, length):
            per = length // tp
            return t[start + rank * per : start + (rank + 1) * per]

        root = nn.Module()
        root.model = nn.Module()
        layer0 = nn.Module()

        gdn = nn.Module()
        gdn.tp_size = tp
        gdn.tp_rank = rank
        qkv, conv = raw[f"{prefix}.linear_attn.in_proj_qkv.weight"], raw[f"{prefix}.linear_attn.conv1d.weight"]
        qkvz = torch.cat(
            [
                rank_rows(qkv, 0, k_dim),
                rank_rows(qkv, k_dim, k_dim),
                rank_rows(qkv, 2 * k_dim, v_dim),
                rank_rows(raw[f"{prefix}.linear_attn.in_proj_z.weight"], 0, v_dim),
            ],
            dim=0,
        )
        gdn.in_proj_qkvz = nn.Module()
        gdn.in_proj_qkvz._tpu_weight_flipped = True
        gdn.in_proj_qkvz.weight = nn.Parameter(qkvz.T.contiguous(), requires_grad=False)
        ba = torch.cat(
            [
                rank_rows(raw[f"{prefix}.linear_attn.in_proj_b.weight"], 0, nv),
                rank_rows(raw[f"{prefix}.linear_attn.in_proj_a.weight"], 0, nv),
            ],
            dim=0,
        )
        gdn.in_proj_ba = nn.Module()
        gdn.in_proj_ba._tpu_weight_flipped = True
        gdn.in_proj_ba.weight = nn.Parameter(ba.T.contiguous(), requires_grad=False)
        gdn.conv1d = nn.Module()
        gdn.conv1d.weight = nn.Parameter(
            torch.cat(
                [rank_rows(conv, 0, k_dim), rank_rows(conv, k_dim, k_dim), rank_rows(conv, 2 * k_dim, v_dim)], dim=0
            ),
            requires_grad=False,
        )
        gdn.A_log = nn.Parameter(rank_rows(raw[f"{prefix}.linear_attn.A_log"], 0, nv).clone(), requires_grad=False)
        gdn.dt_bias = nn.Parameter(rank_rows(raw[f"{prefix}.linear_attn.dt_bias"], 0, nv).clone(), requires_grad=False)
        v_per = v_dim // tp
        gdn.out_proj = nn.Module()
        gdn.out_proj._tpu_weight_flipped = True
        gdn.out_proj.weight = nn.Parameter(
            raw[f"{prefix}.linear_attn.out_proj.weight"][:, rank * v_per : (rank + 1) * v_per].T.contiguous(),
            requires_grad=False,
        )
        layer0.linear_attn = gdn

        mlp = nn.Module()
        mlp.gate = nn.Module()
        mlp.gate._tpu_weight_flipped = True
        mlp.gate.weight = nn.Parameter(raw[f"{prefix}.mlp.gate.weight"].T.contiguous(), requires_grad=False)

        e_sl = slice(rank * local_e, (rank + 1) * local_e)
        quant = moe_weights.ExpertWireQuant(moe_weights.FP8_MOE_DTYPE, None)
        q_w13, s_w13 = moe_weights.format_ep_expert_weight(
            raw[f"{prefix}.mlp.experts.gate_up_proj"][e_sl], "w13", quant
        )
        q_w2, s_w2 = moe_weights.format_ep_expert_weight(raw[f"{prefix}.mlp.experts.down_proj"][e_sl], "w2", quant)
        qm = VllmFp8MoEMethodTPU()
        qm._fused_moe_decode_op = object()
        if static_dispatch:
            qm._fused_moe_decode_qm_static_dispatch = True
        routed = nn.Module()
        routed.quant_method = qm
        routed.use_ep = True
        routed.ep_size = tp
        routed.ep_rank = rank
        routed.global_num_experts = num_experts
        routed.local_num_experts = local_e
        routed.w13_weight = nn.Parameter(q_w13.clone(), requires_grad=False)
        routed.w13_weight_scale_inv = nn.Parameter(s_w13.unsqueeze(2).clone(), requires_grad=False)
        routed.w2_weight = nn.Parameter(q_w2.clone(), requires_grad=False)
        routed.w2_weight_scale_inv = nn.Parameter(s_w2.unsqueeze(2).clone(), requires_grad=False)
        runner = nn.Module()
        runner.routed_experts = routed
        mlp.experts = runner

        s_sl = slice(rank * local_sh, (rank + 1) * local_sh)
        gu_q, gu_s = moe_weights.quantize_fp8_linear_kmajor(
            torch.cat(
                [
                    raw[f"{prefix}.mlp.shared_expert.gate_proj.weight"][s_sl],
                    raw[f"{prefix}.mlp.shared_expert.up_proj.weight"][s_sl],
                ],
                dim=0,
            )
        )
        dn_q, dn_s = moe_weights.quantize_fp8_linear_kmajor(
            raw[f"{prefix}.mlp.shared_expert.down_proj.weight"][:, s_sl]
        )
        shared = nn.Module()
        shared.gate_up_proj = nn.Module()
        shared.gate_up_proj.quant_method = VllmFp8LinearMethodTPU()
        shared.gate_up_proj._tpu_weight_flipped = True
        shared.gate_up_proj.weight = nn.Parameter(gu_q, requires_grad=False)
        shared.gate_up_proj.weight_scale = nn.Parameter(gu_s, requires_grad=False)
        shared.down_proj = nn.Module()
        shared.down_proj.quant_method = VllmFp8LinearMethodTPU()
        shared.down_proj._tpu_weight_flipped = True
        shared.down_proj.weight = nn.Parameter(dn_q, requires_grad=False)
        shared.down_proj.weight_scale = nn.Parameter(dn_s, requires_grad=False)
        mlp.shared_expert = shared

        sg = nn.Module()
        sg.quant_method = UnquantizedLinearMethod()
        sg.weight = nn.Parameter(raw[f"{prefix}.mlp.shared_expert_gate.weight"].clone(), requires_grad=False)
        mlp.shared_expert_gate = sg

        if not static_dispatch:
            # Distinct buffer clones simulate torch_tpu storage rebinding (must update both params and buffers).
            routed.register_buffer("_fmd_w1s", shared.gate_up_proj.weight.data.clone(), persistent=False)
            routed.register_buffer("_fmd_s1s", shared.gate_up_proj.weight_scale.data.clone(), persistent=False)
            routed.register_buffer("_fmd_w2s", shared.down_proj.weight.data.clone(), persistent=False)
            routed.register_buffer("_fmd_s2s", shared.down_proj.weight_scale.data.clone(), persistent=False)
            routed.register_buffer("_fmd_wg", sg.weight.data.clone(), persistent=False)

        layer0.mlp = mlp
        root.model.layers = nn.ModuleList([layer0])
        # The worker's tied LM head check fails closed on a model whose lm_head is neither received nor reachable by
        # the tied-embedding copy. The trainer sends neither weight here, so the head shares the embedding.
        root.model.embed_tokens = nn.Module()
        root.model.embed_tokens.weight = nn.Parameter(torch.zeros(8, hid, dtype=torch.bfloat16), requires_grad=False)
        root.lm_head = nn.Module()
        root.lm_head.weight = root.model.embed_tokens.weight
        return root

    def make_sampler(rank, model):
        sampler = _make_sampler(worker_ext, rank, tp, model)
        sampler.vllm_config.model_config.hf_text_config = cfg
        return sampler

    def make_trainer_weights(raw):
        def _factory(_rank):
            return TrainerWeights(
                {k: v.clone() for k, v in raw.items()},
                [],
                "cpu",
                local_transform=qwen3_5_layout.make_tpu_sync_local_layout(cfg),
                rollout_expert_parallel=True,
            )

        return _factory

    raw0 = make_raw(seed=11)
    models = [make_vllm_model(raw0, r) for r in range(tp)]
    samplers = [make_sampler(r, m) for r, m in enumerate(models)]
    engines = [_trainer_engine(r, verify_parity="all", receive_into_vllm="off") for r in range(trainer_ranks)]
    current_raw = {"v": raw0}
    manager, _ = _make_manager(
        engines,
        lambda rank: make_trainer_weights(current_raw["v"])(rank),
        samplers,
        [],
        verify_parity="all",
        receive_into_vllm="off",
    )

    # Step 0: auto-discovery enables EP FP8 + fused_moe_decode direct install; exact + norm parity pass!
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=0))
    assert all(s._tpu_sync_layout is qwen3_5_layout.LAYOUT and not s._tpu_sync_use_vllm_loaders for s in samplers)
    assert all(s._tpu_sync_plan.moe_layout == moe_weights.MOE_LAYOUT_TPU_EP_QUANT for s in samplers)
    assert all(list(s._tpu_sync_plan.shared_experts) == [prefix] for s in samplers)

    # Step 1: updated weights flow cleanly to live FP8 shared_expert params, routed experts, and all 5 _fmd_* buffers.
    raw1 = make_raw(seed=29)
    current_raw["v"] = raw1
    asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=1))
    for r, m in enumerate(models):
        s_sl = slice(r * local_sh, (r + 1) * local_sh)
        ref_gu_q, ref_gu_s = moe_weights.quantize_fp8_linear_kmajor(
            torch.cat(
                [
                    raw1[f"{prefix}.mlp.shared_expert.gate_proj.weight"][s_sl],
                    raw1[f"{prefix}.mlp.shared_expert.up_proj.weight"][s_sl],
                ],
                dim=0,
            )
        )
        ref_dn_q, ref_dn_s = moe_weights.quantize_fp8_linear_kmajor(
            raw1[f"{prefix}.mlp.shared_expert.down_proj.weight"][:, s_sl]
        )
        sh = m.model.layers[0].mlp.shared_expert
        sg = m.model.layers[0].mlp.shared_expert_gate
        routed = m.model.layers[0].mlp.experts.routed_experts
        assert torch.equal(sh.gate_up_proj.weight.view(torch.uint8), ref_gu_q.view(torch.uint8))
        assert torch.equal(sh.gate_up_proj.weight_scale.view(torch.int32), ref_gu_s.view(torch.int32))
        assert torch.equal(sh.down_proj.weight.view(torch.uint8), ref_dn_q.view(torch.uint8))
        assert torch.equal(sh.down_proj.weight_scale.view(torch.int32), ref_dn_s.view(torch.int32))
        assert torch.equal(sg.weight, raw1[f"{prefix}.mlp.shared_expert_gate.weight"])
        if not static_dispatch:
            assert torch.equal(routed._fmd_w1s.view(torch.uint8), ref_gu_q.view(torch.uint8))
            assert torch.equal(routed._fmd_s1s.view(torch.int32), ref_gu_s.view(torch.int32))
            assert torch.equal(routed._fmd_w2s.view(torch.uint8), ref_dn_q.view(torch.uint8))
            assert torch.equal(routed._fmd_s2s.view(torch.int32), ref_dn_s.view(torch.int32))
            assert torch.equal(routed._fmd_wg, raw1[f"{prefix}.mlp.shared_expert_gate.weight"])

    # Corrupting _fmd_s1s (main) or shared_expert.down_proj.weight (static dispatch) fails step-0 exact parity.
    fake_tpu_sync.registry_state = TpuSyncRendezvousState()
    fake_tpu_sync.registry = _FakeActorHandle(fake_tpu_sync.registry_state)
    bad_models = [make_vllm_model(raw0, r) for r in range(tp)]
    if not static_dispatch:
        bad_models[1].model.layers[0].mlp.experts.routed_experts._fmd_s1s[0] += 1.0
        err_pat = r"_fmd_s1s"
    else:
        bad_w = bad_models[1].model.layers[0].mlp.shared_expert.down_proj.weight.data
        bad_w[0, 0] = torch.tensor(-float(bad_w[0, 0].float().item()) - 4.0, dtype=moe_weights.FP8_MOE_DTYPE)
        err_pat = r"shared_expert\.down_proj\.weight"
    bad_samplers = [make_sampler(r, m) for r, m in enumerate(bad_models)]
    bad_engines = [_trainer_engine(r, verify_parity="exact", receive_into_vllm="off") for r in range(trainer_ranks)]
    bad_manager, _ = _make_manager(
        bad_engines,
        make_trainer_weights(raw0),
        bad_samplers,
        [],
        verify_parity="exact",
        receive_into_vllm="off",
    )
    with pytest.raises(parity.TPUSyncParityError, match=err_pat):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(bad_manager, global_steps=0))


class _FakeRolloutPool:
    """verl's ``RolloutPoolHandle`` (verl#8855): the replicas live in the ``LLMServerManager`` actor (``_manager``),
    and the trainer only sees their actors through ``weight_transfer_targets``."""

    def __init__(self, servers, workers_per_replica, addresses=None, rollout_config=None, name="rollout_pool"):
        self.servers, self.workers_per_replica = servers, workers_per_replica
        self.name = name
        self.removed: list = []
        registry = dict(zip(addresses or [], servers, strict=False))
        pool = self
        config = rollout_config if rollout_config is not None else _rollout_config(prefix_caching=False)

        class _Owner:
            def get_server_registry(self):
                return registry

            def remove_servers(self, server_ids):
                pool.removed.extend(server_ids)

            def _pool(self, pool_name):
                assert pool_name == pool.name
                return SimpleNamespace(rollout_config=config)

        self._manager = _FakeActorHandle(_Owner())

    async def weight_transfer_targets(self):
        return SimpleNamespace(
            worker_handles=[w for workers in self.workers_per_replica for w in workers],
            server_handles=list(self.servers),
            replica_world_sizes=[len(workers) for workers in self.workers_per_replica],
            wake_server_handles=[],
            requires_global_steps=False,
        )


def test_rollout_replicas_from_a_rollout_pool():
    """With a rollout pool the replicas are built from its weight-transfer targets, workers split by world size, and
    their load-balancer address looked up in the pool owner's server registry."""
    from verl_hardware_plugin.accelerators.tpu.weight_sync import rollout_replicas as rr

    servers = [_FakeActorHandle(SimpleNamespace()) for _ in range(2)]
    pool = _FakeRolloutPool(servers, [["w0", "w1"], ["w2", "w3"]], addresses=["10.0.0.1:8000", "10.0.0.2:8000"])
    # _FakeActorHandle has no _actor_id: the registry is keyed by object identity in this fake.
    manager = SimpleNamespace(replicas=None, _rollout=pool)

    replicas = asyncio.run(rr.refresh_rollout_replicas(manager))

    assert [(r.replica_rank, r.world_size, r.workers, r.server_address) for r in replicas] == [
        (0, 2, ["w0", "w1"], "10.0.0.1:8000"),
        (1, 2, ["w2", "w3"], "10.0.0.2:8000"),
    ]
    assert [r.server_handle for r in replicas] == servers
    assert rr.rollout_replicas(manager) is replicas
    assert asyncio.run(rr.remove_from_load_balancer(manager, ["10.0.0.2:8000"])) is True
    assert pool.removed == ["10.0.0.2:8000"]
    # A manager that keeps its own replicas is used as it is.
    own = SimpleNamespace(replicas=["a"], _rollout=None)
    assert asyncio.run(rr.refresh_rollout_replicas(own)) == ["a"] and rr.rollout_pool(own) is None


def test_update_tpu_sync_weights_with_a_rollout_pool(fake_tpu_sync, worker_ext):
    """verl >= #8855 builds the CheckpointEngineManager with a rollout pool (``manager.replicas`` is None): every
    replica of the pool registers under its own job name, receives in the one transfer and gets its install."""
    tp, num_replicas = 2, 2
    weights = _trainer_weights()
    models = [[_FakeVllmModel(tp) for _ in range(tp)] for _ in range(num_replicas)]
    samplers = [[_make_sampler(worker_ext, rank, tp, model) for rank, model in enumerate(group)] for group in models]
    events: list = []
    manager, _ = _make_manager(
        [_trainer_engine(0)], lambda rank: iter(weights.items()), None, events, replica_samplers=samplers
    )
    servers = [replica.server_handle for replica in manager.replicas]
    manager.replicas = None
    manager._rollout = _FakeRolloutPool(servers, [[f"worker{r}.{k}" for k in range(tp)] for r in range(num_replicas)])

    for step in (0, 1):
        asyncio.run(tpu_sync_engine.update_tpu_sync_weights(manager, global_steps=step))
    assert events.count("install_tpu_sync_weights") == 2 * num_replicas
    assert [server._obj.global_steps for server in servers] == [1, 1]
    for group in models:
        for rank, model in enumerate(group):
            _assert_state(model, _expected_vllm_state(weights, rank, tp))
    assert fake_tpu_sync.transfers[-1]["dst_units"] == [
        TpuSyncId(f"sampler{replica}", str(rank), "weights") for replica in range(num_replicas) for rank in range(tp)
    ]


class _KeepReplica(_SyncReplica):
    """A replica stand-in for the keep-pause classification: pauses, hangs, raises, or cannot keep."""

    def __init__(self, rank, mode, invalidation="salt"):
        super().__init__(rank, mode)
        self.config = _rollout_config(invalidation=invalidation)

    async def pause_generation_keep_kv(self):
        self.calls += 1
        if self.mode == "hang":
            await asyncio.sleep(60)
        if self.mode == "raise":
            raise RuntimeError("EngineDeadError")
        if self.mode == "unsupported":
            raise KeepKVUnsupportedError("keep_kv_across_sync needs vLLM >= 0.32")
        return 2


def _keep_manager(monkeypatch, modes, invalidation="salt", routed=True):
    replicas = [_KeepReplica(rank, mode, invalidation) for rank, mode in enumerate(modes)]
    balancer = _FakeLoadBalancer()
    monkeypatch.setattr(tpu_sync_engine, "TPU_SYNC_REPLICA_RPC_TIMEOUT_S", 0.2)
    addresses = [r.server_address for r in replicas] if routed else []
    monkeypatch.setattr(tpu_sync_engine, "_rollout_load_balancers", lambda: [(addresses, balancer)] if routed else [])
    return SimpleNamespace(replicas=replicas), replicas, balancer


@pytest.mark.parametrize("failure", ["raise", "hang"])
def test_salt_keep_pause_drops_a_failing_replica_and_keeps_the_rest(monkeypatch, failure):
    """Under "salt" a replica whose keep pause fails or times out is dropped (from the sync and from routing), as
    the abort path does; the other replicas stay paused in keep mode instead of the whole sync stopping."""
    manager, replicas, balancer = _keep_manager(monkeypatch, ["ok", failure, "ok"])
    assert asyncio.run(tpu_sync_engine._pause_keeping_kv(manager, 1)) is True
    assert balancer.removed == [replicas[1].server_address]
    assert [index for index, _ in tpu_sync_engine._live_replicas(manager)] == [0, 2]


def test_keep_pause_unsupported_on_one_replica_aborts_everywhere(monkeypatch):
    """One replica that cannot keep makes the whole rollout abort; nobody is dropped."""
    manager, replicas, balancer = _keep_manager(monkeypatch, ["ok", "unsupported"])
    assert asyncio.run(tpu_sync_engine._pause_keeping_kv(manager, 1)) is False
    assert balancer.removed == [] and len(tpu_sync_engine._live_replicas(manager)) == 2


def test_reset_keep_pause_failure_aborts_as_before(monkeypatch):
    """Under "reset" any keep-pause failure falls back to aborting, as before."""
    manager, replicas, balancer = _keep_manager(monkeypatch, ["ok", "raise"], invalidation="reset")
    assert asyncio.run(tpu_sync_engine._pause_keeping_kv(manager, 1)) is False
    assert balancer.removed == [] and len(tpu_sync_engine._live_replicas(manager)) == 2


def test_salt_drop_fails_closed_when_no_balancer_routes_the_replica(monkeypatch):
    """With the balancer outside this process (e.g. an LLMServerManager Ray actor), nothing confirms a dropped
    replica left routing, so under "salt" the drop fails closed."""
    manager, replicas, balancer = _keep_manager(monkeypatch, ["ok", "raise"], routed=False)
    with pytest.raises(RuntimeError, match="not found in any rollout load balancer"):
        asyncio.run(tpu_sync_engine._pause_keeping_kv(manager, 1))
    # The replica that did pause is resumed before the error propagates (pause + resume), not left frozen.
    assert replicas[0].calls == 2


def _pool_manager(rollout_config=None, owner_has_pool=True, addresses=("10.0.0.1:8000", "10.0.0.2:8000")):
    servers = [_FakeActorHandle(SimpleNamespace()) for _ in addresses]
    pool = _FakeRolloutPool(servers, [["w0"], ["w1"]], addresses=list(addresses), rollout_config=rollout_config)
    if not owner_has_pool:
        pool._manager = _FakeActorHandle(SimpleNamespace(get_server_registry=lambda: {}))
    return SimpleNamespace(replicas=None, _rollout=pool), pool


@pytest.mark.parametrize("invalidation,refused", [("reset", True), ("salt", False)])
def test_keep_kv_with_a_rollout_pool_checks_the_pool_config(invalidation, refused):
    """With verl's rollout pool (verl#8855) the replicas carry no config: the keep guard reads the pool's rollout
    config from the pool owner instead of skipping the check."""
    manager, _ = _pool_manager(_rollout_config(prefix_caching=True, invalidation=invalidation))
    check = tpu_sync_engine._check_salt_and_keep_kv(manager, SimpleNamespace(keep_kv_across_sync=True), 1)
    if refused:
        with pytest.raises(ValueError, match="external_kv_cache_invalidation=salt"):
            asyncio.run(check)
    else:
        asyncio.run(check)
        assert tpu_sync_engine._salt_mode(manager) is True


def test_keep_kv_with_a_rollout_pool_fails_closed_without_the_pool_config():
    """If the pool owner cannot report the rollout config, the guard refuses rather than passing vacuously."""
    manager, _ = _pool_manager(owner_has_pool=False)
    with pytest.raises(ValueError, match="could not read the rollout config"):
        asyncio.run(tpu_sync_engine._check_salt_and_keep_kv(manager, SimpleNamespace(keep_kv_across_sync=True), 1))


def test_salt_drop_takes_pool_replicas_out_of_routing_through_the_pool_owner(monkeypatch):
    """Under "salt" a dropped pool replica leaves routing through the pool owner (LLMServerManager.remove_servers), so
    the drop no longer has to fail closed when no balancer lives in this process."""
    from verl_hardware_plugin.accelerators.tpu.weight_sync import rollout_replicas as rr

    monkeypatch.setattr(tpu_sync_engine, "_rollout_load_balancers", lambda: [])
    manager, pool = _pool_manager(_rollout_config(prefix_caching=True, invalidation="salt"))
    asyncio.run(tpu_sync_engine._check_salt_and_keep_kv(manager, SimpleNamespace(keep_kv_across_sync=True), 1))
    replicas = asyncio.run(rr.refresh_rollout_replicas(manager))
    asyncio.run(tpu_sync_engine._drop_replicas(manager, [(1, replicas[1], RuntimeError("EngineDeadError"))], "x", 1))
    assert pool.removed == ["10.0.0.2:8000"]
    assert [index for index, _ in tpu_sync_engine._live_replicas(manager)] == [0]
