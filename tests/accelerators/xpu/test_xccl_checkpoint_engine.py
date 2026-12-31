# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Rank layout of the XPU XCCL checkpoint engine.

Pure Python: no accelerator and no process group. The module only imports on a
torch build that ships ``ProcessGroupXCCL``, so everything is skipped elsewhere.
Moving real weights over XCCL needs XPU hardware and a vLLM/SGLang rollout; that
is covered by the end-to-end run described in docs/accelerators/xpu/xccl_checkpoint_engine.md.
"""

import time

import pytest

engine = pytest.importorskip(
    "verl_hardware_plugin.accelerators.xpu.engines.xccl_checkpoint_engine",
    reason="needs a torch build with XPU and ProcessGroupXCCL",
    exc_type=ImportError,  # with pyzmq installed, the import fails on ProcessGroupXCCL, not on a missing module
)

MASTER = engine.MasterMetadata(zmq_ip="10.0.0.1", zmq_port=5555, store_port=6666, group_id="g", multi_sender=False)


def _meta(*node_ids, multi_sender=False):
    master = engine.MasterMetadata(
        zmq_ip=MASTER.zmq_ip,
        zmq_port=MASTER.zmq_port,
        store_port=MASTER.store_port,
        group_id=MASTER.group_id,
        multi_sender=multi_sender,
    )
    return [engine.WorkerMetadata(node_id=n, master=master if i == 0 else None) for i, n in enumerate(node_ids)]


def test_registered_under_xccl():
    from verl.checkpoint_engine import CheckpointEngineRegistry

    assert CheckpointEngineRegistry.get("xccl") is engine.XCCLCheckpointEngine


def test_also_registered_as_nccl_so_the_stock_configs_work_unchanged():
    from verl.checkpoint_engine import CheckpointEngineRegistry

    # The trainer configs default to "nccl"; on XPU that name must reach this engine, as it reaches HCCL on Ascend.
    assert CheckpointEngineRegistry.get("nccl") is engine.XCCLCheckpointEngine
    assert CheckpointEngineRegistry.get("xccl") is engine.XCCLCheckpointEngine


def test_multi_sender_is_on_by_default_like_the_nccl_engine():
    import inspect

    default = inspect.signature(engine.XCCLCheckpointEngine.__init__).parameters["multi_sender"].default
    assert default is True


def test_single_sender_only_actor_rank0_joins():
    actor_kwargs, rollout_kwargs = engine.XCCLCheckpointEngine.build_topology(
        actor_wg_world_size=2, rollout_world_size=2, metadata=_meta("a", "a")
    )
    assert actor_kwargs["rank"] == [0, -1]
    assert rollout_kwargs["rank"] == [1, 2]
    assert actor_kwargs["world_size"] == [3, 3]
    assert rollout_kwargs["num_senders"] == [1, 1]


def test_multi_sender_admits_same_node_actors_only():
    actor_kwargs, rollout_kwargs = engine.XCCLCheckpointEngine.build_topology(
        actor_wg_world_size=3, rollout_world_size=2, metadata=_meta("a", "a", "b", multi_sender=True)
    )
    # actor 1 shares rank 0's node and relays; actor 2 is on another node and sits out
    assert actor_kwargs["rank"] == [0, 1, -1]
    assert rollout_kwargs["rank"] == [2, 3]
    assert actor_kwargs["num_senders"] == [2, 2, 2]


def test_multi_sender_degrades_to_single_when_no_local_peers():
    actor_kwargs, rollout_kwargs = engine.XCCLCheckpointEngine.build_topology(
        actor_wg_world_size=2, rollout_world_size=1, metadata=_meta("a", "b", multi_sender=True)
    )
    assert actor_kwargs["rank"] == [0, -1]
    assert rollout_kwargs["rank"] == [1]


# --- bucket layout: offsets must stay aligned for mixed dtypes --------------------------------------------------


def test_place_aligns_chunk_starts_and_flushes_when_full():
    place, align = engine._place, engine._ALIGN
    assert place(0, 6, 64) == (0, False)
    # 6 bytes in, the next chunk starts at the next aligned offset
    assert place(6, 4, 64) == (align, False)
    assert place(align, 4, 64) == (align, False)
    # no room left after alignment: flush and start a new bucket at 0
    assert place(60, 8, 64) == (0, True)
    assert place(50, 16, 64) == (0, True)
    # a chunk that exactly fills an empty bucket fits
    assert place(0, 64, 64) == (0, False)


def test_unaligned_slice_cannot_be_viewed_as_a_wider_dtype():
    # The premise of the alignment rule: this is what verl's merge_weight_chunks does to every received chunk.
    import torch

    buf = torch.zeros(16, dtype=torch.uint8)
    with pytest.raises(RuntimeError):
        buf[2:6].view(torch.float32)
    assert buf[4:8].view(torch.float32).shape == (1,)


def test_mixed_dtype_bucket_round_trips_through_merge_weight_chunks():
    import asyncio

    import torch

    from verl.checkpoint_engine.base import TensorMeta, merge_weight_chunks

    # A 3-element bf16 weight (6 bytes) followed by fp32 weights: without padding the first fp32 would start at
    # byte 6, which cannot be viewed as float32.
    weights = {
        "a": torch.arange(3, dtype=torch.bfloat16),
        "b": torch.tensor([1.5, 2.5], dtype=torch.float32),
        "c": torch.arange(5, dtype=torch.bfloat16),
        "d": torch.tensor([7.0], dtype=torch.float32),
    }
    bucket_size = 256
    bucket = torch.zeros(bucket_size, dtype=torch.uint8)
    metas, offset = [], 0
    for name, weight in weights.items():
        raw = weight.view(-1).view(torch.uint8)
        start, flush = engine._place(offset, raw.numel(), bucket_size)
        assert not flush
        offset = start
        bucket[offset : offset + raw.numel()] = raw
        metas.append(
            TensorMeta(
                name=name, shape=weight.shape, dtype=weight.dtype, chunk_offset=0, chunk_size=raw.numel(), offset=offset
            )
        )
        offset += raw.numel()
        assert start % weight.element_size() == 0

    async def chunks():
        for meta in metas:
            yield meta, bucket[meta.offset : meta.offset + meta.chunk_size]

    async def collect():
        return {name: weight async for name, weight in merge_weight_chunks(chunks(), bucket_size)}

    rebuilt = asyncio.run(collect())
    assert set(rebuilt) == set(weights)
    for name, weight in weights.items():
        assert torch.equal(rebuilt[name], weight), name


# --- ZeroMQ: the publisher must know every consumer has subscribed before it publishes --------------------------


def _xpub_and_subs(n_subs):
    import zmq

    ctx = zmq.Context()
    pub = ctx.socket(zmq.XPUB)
    pub.setsockopt(zmq.XPUB_VERBOSE, 1)
    port = pub.bind_to_random_port("tcp://127.0.0.1")
    subs = []
    for _ in range(n_subs):
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.RCVTIMEO, 5000)
        sub.connect(f"tcp://127.0.0.1:{port}")
        sub.setsockopt_string(zmq.SUBSCRIBE, "bucket_metadata")
        subs.append(sub)
    return ctx, pub, subs


def test_wait_for_subscribers_counts_every_consumer_and_nothing_is_dropped():
    import zmq

    ctx, pub, subs = _xpub_and_subs(3)
    try:
        assert engine._wait_for_subscribers(pub, 0, 3, timeout_s=10) == 3
        # published right after the wait returns: every consumer must get it
        pub.send_string("bucket_metadata", flags=zmq.SNDMORE)
        pub.send_pyobj({"length": 7})
        for sub in subs:
            assert sub.recv_string() == "bucket_metadata"
            assert sub.recv_pyobj() == {"length": 7}
    finally:
        for sock in [pub, *subs]:
            sock.close(linger=0)
        ctx.term()


def test_wait_for_subscribers_times_out_instead_of_publishing_into_the_void():
    ctx, pub, subs = _xpub_and_subs(1)
    try:
        with pytest.raises(TimeoutError, match="1 of 2"):
            engine._wait_for_subscribers(pub, 0, 2, timeout_s=0.5)
    finally:
        for sock in [pub, *subs]:
            sock.close(linger=0)
        ctx.term()


def test_wait_for_subscribers_applies_an_unsubscribe_before_deciding():
    import zmq

    ctx, pub, subs = _xpub_and_subs(1)
    try:
        assert engine._wait_for_subscribers(pub, 0, 1, timeout_s=10) == 1
        subs[0].setsockopt_string(zmq.UNSUBSCRIBE, "bucket_metadata")
        time.sleep(0.5)  # let the unsubscribe frame reach the publisher
        # the only consumer unsubscribed: the count drops to 0, so expecting 1 again must time out
        with pytest.raises(TimeoutError):
            engine._wait_for_subscribers(pub, 1, 1, timeout_s=1.0)
    finally:
        for sock in [pub, *subs]:
            sock.close(linger=0)
        ctx.term()


def test_consumer_keeps_its_subscription_while_the_endpoint_is_unchanged():
    consumer = object.__new__(engine.XCCLCheckpointEngine)
    consumer.is_master = False
    consumer.topic = "bucket_metadata"
    consumer._zmq_endpoint = None
    meta = engine.MasterMetadata(zmq_ip="127.0.0.1", zmq_port=59999, store_port=0, group_id="g", multi_sender=False)

    consumer._connect_zmq_client(meta)
    first = consumer.socket
    consumer._connect_zmq_client(meta)
    assert consumer.socket is first, "a new SUB socket per sync leaks one and loses the established subscription"

    moved = engine.MasterMetadata(zmq_ip="127.0.0.1", zmq_port=59998, store_port=0, group_id="g", multi_sender=False)
    consumer._connect_zmq_client(moved)
    assert consumer.socket is not first
    assert first.closed
    consumer.socket.close(linger=0)


# --- transfer buffers: only ranks that take part in the broadcast allocate them ---------------------------------


class _Zeros:
    """Records the torch.zeros calls the engine makes instead of touching an XPU."""

    def __init__(self):
        self.calls = []

    def __call__(self, *shape, **kwargs):
        self.calls.append((shape, kwargs.get("device")))
        return object()


def _engine_with(monkeypatch, rank, num_senders, bucket_size=1024):
    zeros = _Zeros()
    monkeypatch.setattr(engine.torch, "zeros", zeros)
    eng = object.__new__(engine.XCCLCheckpointEngine)
    eng.bucket_size, eng.rank, eng.num_senders = bucket_size, rank, num_senders
    eng.send_buf = eng.recv_buf = None
    return eng, zeros


def test_sender_and_consumers_get_two_buffers(monkeypatch):
    # rank 0 is the sender (one sender); rank 2 is a consumer when there are two senders (ranks 0 and 1)
    for rank, num_senders in ((0, 1), (2, 2)):
        eng, zeros = _engine_with(monkeypatch, rank=rank, num_senders=num_senders)
        eng._allocate_buffers()
        assert len(zeros.calls) == 2, rank
        assert eng.send_buf is not None and eng.recv_buf is not None


def test_a_relay_only_needs_one_buffer(monkeypatch):
    eng, zeros = _engine_with(monkeypatch, rank=1, num_senders=2)
    eng._allocate_buffers()
    assert len(zeros.calls) == 1
    assert eng.recv_buf is not None and eng.send_buf is None


def test_a_rank_left_out_of_the_group_allocates_nothing(monkeypatch):
    eng, zeros = _engine_with(monkeypatch, rank=-1, num_senders=1)
    eng.init_process_group(rank=-1, world_size=3, master_metadata=MASTER, num_senders=1)
    assert zeros.calls == []
    assert eng.send_buf is None and eng.recv_buf is None


# --- waits: only ever on a stream, never on the whole device ---------------------------------------------------
# A device-wide wait (torch.xpu.synchronize / empty_cache) also waits on oneCCL's own queues, where a collective only
# completes once every peer has joined it: a rank waiting for the whole device can block itself and its peers, and the
# weight sync hung after a few rounds that way. These run the real send/receive code on CPU tensors with a fake
# process group that copies the bucket from the sender to the receiver, and a torch.xpu that records every wait.


class _FakeStream:
    def __init__(self, log):
        self.log = log

    def synchronize(self):
        self.log.append("stream")


class _FakeXPU:
    def __init__(self):
        self.log = []

    def current_stream(self, device=None):
        return _FakeStream(self.log)

    def synchronize(self, device=None):
        raise AssertionError("device-wide torch.xpu.synchronize() in the weight sync path")

    def empty_cache(self):
        raise AssertionError("torch.xpu.empty_cache() synchronizes the device")


class _Work:
    def wait(self):
        return True


class _WirePG:
    """Broadcast over a list: the sender appends a copy of each bucket, a receiver pops them in order."""

    def __init__(self, wire, rank):
        self.wire, self.rank = wire, rank

    def broadcast(self, tensors, opts):
        (tensor,) = tensors
        if self.rank == 0:
            self.wire.append(tensor.clone())
        else:
            src = self.wire.pop(0)
            tensor.copy_(src)
        return _Work()


class _WireSocket:
    """PUB/SUB over a list of (topic, metadata)."""

    def __init__(self, wire):
        self.wire = wire
        self._topic = None

    def send_string(self, topic, flags=0):
        self._topic = topic

    def send_pyobj(self, obj):
        self.wire.append((self._topic, obj))

    def recv_string(self):
        return self.wire[0][0]

    def recv_pyobj(self):
        return self.wire.pop(0)[1]


def _wire_engine(rank, pg, socket, bucket_size, num_senders=1):
    import torch

    eng = object.__new__(engine.XCCLCheckpointEngine)
    eng.bucket_size, eng.rank, eng.num_senders = bucket_size, rank, num_senders
    eng.pg, eng.socket, eng.topic = pg, socket, "bucket_metadata"
    eng.rebuild_group = False
    eng.recv_buf = torch.zeros(bucket_size, dtype=torch.uint8)
    eng.send_buf = torch.zeros(bucket_size, dtype=torch.uint8)
    return eng


def _weights():
    import torch

    g = torch.Generator().manual_seed(0)
    return {
        "a": torch.randn(40, generator=g),
        "b": torch.randn(3, 5, generator=g).to(torch.bfloat16),
        "c": torch.randn(70, generator=g),  # larger than a bucket: split into chunks
        "d": torch.arange(9, dtype=torch.int32),
    }


def test_send_and_receive_round_trip_without_a_device_wide_wait(monkeypatch):
    import asyncio

    import torch

    fake = _FakeXPU()
    monkeypatch.setattr(engine.torch, "xpu", fake)
    bucket_size = 128
    data, meta = [], []
    sender = _wire_engine(0, _WirePG(data, 0), _WireSocket(meta), bucket_size)
    receiver = _wire_engine(1, _WirePG(data, 1), _WireSocket(meta), bucket_size)
    weights = _weights()

    async def run():
        await sender.send_weights(iter(weights.items()))
        assert len(data) > 2, "the test must cover several buckets"
        return {name: w.clone() async for name, w in receiver.receive_weights()}

    received = asyncio.run(run())
    assert set(received) == set(weights)
    for name, w in weights.items():
        assert torch.equal(received[name], w), name
    assert fake.log, "the engine must still wait for its copies and broadcasts, on a stream"


def test_relay_waits_on_a_stream_only(monkeypatch):
    import asyncio

    fake = _FakeXPU()
    monkeypatch.setattr(engine.torch, "xpu", fake)
    wire = []
    relay = _wire_engine(1, _WirePG(wire, 0), _WireSocket([]), bucket_size=128, num_senders=2)
    asyncio.run(relay._relay_weights(iter(_weights().items())))
    assert wire and fake.log == ["stream"]


def test_finalize_releases_the_buckets_before_emptying_the_cache(monkeypatch):
    """verl restores vLLM's KV cache right after finalize(), so the buckets must not stay in this process's cache."""
    eng = _wire_engine(0, None, None, bucket_size=16)
    fake, held = _FakeXPU(), []
    fake.empty_cache = lambda: held.append((eng.send_buf, eng.recv_buf))
    monkeypatch.setattr(engine.torch, "xpu", fake)
    eng.finalize()
    assert held == [(None, None)]


class _DeferredXPU(_FakeXPU):
    """Queued work runs only when the stream it was queued on is synchronized."""

    def __init__(self):
        super().__init__()
        self.queued = []

    def current_stream(self, device=None):
        stream = _FakeStream(self.log)
        stream.synchronize = lambda: [self.queued.pop(0)() for _ in range(len(self.queued))]
        return stream


def test_wait_for_complete_returns_after_the_broadcast_has_run(monkeypatch):
    import asyncio

    import torch

    fake = _DeferredXPU()
    monkeypatch.setattr(engine.torch, "xpu", fake)
    sent = torch.arange(16, dtype=torch.uint8)

    class DeferredPG:
        def broadcast(self, tensors, opts):
            fake.queued.append(lambda: tensors[0].copy_(sent))
            return _Work()

    async def receive():
        bucket = torch.zeros(16, dtype=torch.uint8)
        socket = _WireSocket([("t", {"bucket_meta": {}, "length": 16, "is_last": True})])
        await engine.BroadcastOperation(1, DeferredPG(), bucket, None, socket, "t").wait_for_complete()
        return bucket

    assert torch.equal(asyncio.run(receive()), sent)


def test_engine_source_has_no_device_wide_wait():
    import inspect

    src = inspect.getsource(engine)
    code = "\n".join(line.split("#")[0] for line in src.splitlines())
    # mentions in docstrings are fine; calls are not
    assert "torch.xpu.synchronize()" not in code.replace("``torch.xpu.synchronize()``", "")
    # the only cache release is in finalize(), after every rank has finished its transfer
    assert code.replace("``torch.xpu.empty_cache()``", "").count("torch.xpu.empty_cache()") == 1
