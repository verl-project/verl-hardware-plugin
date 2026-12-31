# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Pipeline parallelism for the TorchTitan >= 0.4 engine. Device neutral.

TorchTitan splits the model into one stage per pipeline rank (``model.pipeline``), shards and loads each stage, and
owns the optimizer over the local stage. Its pipeline schedules are not used: they size their send/receive buffers
once, for TorchTitan's fixed-length micro-batches, while verl's packed micro-batches change length every time. This
engine runs its own schedule with blocking point-to-point sends that carry the shape first
(``VERL_TORCHTITAN_PP_SCHEDULE``):

- ``1f1b`` (default): stage ``s`` of ``P`` runs ``P - s - 1`` warm-up forwards, then alternates one forward and one
  backward, so at most ``P - s`` micro-batches hold activations instead of all of them. The textbook order (send the
  new activation, then receive the oldest gradient) deadlocks when send/recv block: the next stage is sending
  that gradient before it receives the activation. Here each stage receives the oldest gradient first, then sends
  the new activation; every link then sees its sends and receives in the same order, so nothing waits on a cycle.
- ``gpipe``: every micro-batch forward, then every backward. Same gradients, more activation memory.

Tied embeddings (Qwen3 0.6B-4B): TorchTitan rejects weight tying under PP. The model is built untied, the last stage
loads its LM head from the checkpoint's token embedding, and before every optimizer step the two copies' gradients
are summed (as Megatron does), so both copies stay identical; ``check_tied`` warns if they ever differ.

Rollout export: every rank's rollout needs the whole model, so each stage's tensors are broadcast over the pipeline
group, one tensor at a time, in stage order.
"""

import logging
import os
from typing import Any, Iterator, Optional

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_DTYPES = [torch.float32, torch.bfloat16, torch.float16, torch.int64, torch.int32, torch.bool, torch.float64]
_MAX_DIMS = 6


_SCHEDULES = ("1f1b", "gpipe")


def schedule() -> str:
    name = os.getenv("VERL_TORCHTITAN_PP_SCHEDULE", "1f1b").lower()
    if name not in _SCHEDULES:
        raise ValueError(f"VERL_TORCHTITAN_PP_SCHEDULE={name!r}: expected one of {_SCHEDULES}")
    return name


def run_schedule(pp: "PipelineComm", n: int, forward, backward, forward_only: bool = False) -> None:
    """Run ``n`` micro-batches through this stage; all pipeline communication happens here.

    ``forward(idx, h_in)`` runs micro-batch ``idx`` on this stage (``h_in`` is the previous stage's activation, None
    on the first stage) and returns the stage output (the loss on the last stage). ``backward(idx, h_in, out, grad)``
    runs its backward (``grad`` is the next stage's input gradient, None on the last stage) and returns the gradient
    of ``h_in`` (None on the first stage).
    """

    def fwd(idx):
        h_in = None if pp.is_first else pp.recv(forward=True)
        return idx, h_in, forward(idx, h_in)

    def send_activation(out):
        if not pp.is_last:
            pp.send(out.detach(), forward=True)

    def recv_grad():
        return None if pp.is_last else pp.recv(forward=False)

    def bwd(idx, h_in, out, grad):
        h_grad = backward(idx, h_in, out, grad)
        if not pp.is_first:
            pp.send(h_grad, forward=False)

    if forward_only or schedule() == "gpipe":
        saved = []
        for idx in range(n):
            item = fwd(idx)
            send_activation(item[2])
            saved.append(item)
        if not forward_only:
            for idx, h_in, out in saved:
                bwd(idx, h_in, out, recv_grad())
        return
    # 1F1B (see the module docstring for the order)
    warmup = min(pp.size - pp.rank - 1, n)
    pending: list[tuple[int, Any, Any]] = []
    for idx in range(warmup):
        item = fwd(idx)
        send_activation(item[2])
        pending.append(item)
    for idx in range(warmup, n):
        item = fwd(idx)
        pending.append(item)
        oldest = pending.pop(0)
        grad = recv_grad()  # the oldest gradient first, then the new activation
        send_activation(item[2])
        bwd(*oldest, grad)
    for item in pending:
        bwd(*item, recv_grad())


def allow_schedule_without_metadata_cleanup() -> bool:
    """Let TorchTitan main build its pipeline schedule on a torch without ``register_post_metadata_inference_cleanup``.

    TorchTitan main registers an FSDP iteration-state reset through that method, which torch 2.15 does not have; the
    reset runs after the schedule's own metadata inference. This engine builds TorchTitan's schedule but never runs
    it (``run_schedule`` drives the stages and ``PipelineComm`` sends the shapes), so the method has nothing to do
    here. A no-op is added only where torch lacks it. Returns whether it was added.
    """
    from torch.distributed.pipelining import schedules

    base = schedules._PipelineSchedule
    if hasattr(base, "register_post_metadata_inference_cleanup"):
        return False
    base.register_post_metadata_inference_cleanup = lambda self, fn: None
    return True


class PipelineComm:
    """This rank's place in its pipeline group and blocking shape-carrying send/recv to the neighbours.

    A device whose collectives need something else (a kept buffer, another way to add two tensors) subclasses this and
    overrides ``_send_payload``, ``_recv_payload``, ``_broadcast_payload`` or ``sum_tied``.
    """

    def __init__(self, pp_mesh, device: torch.device):
        self.group = pp_mesh.get_group()
        self.size = pp_mesh.size()
        self.rank = pp_mesh.get_local_rank()
        self.ranks = dist.get_process_group_ranks(self.group)
        self.device = device
        self.is_first = self.rank == 0
        self.is_last = self.rank == self.size - 1
        self._headers: dict[Any, Any] = {}  # (send, forward) -> int64 header buffer

    def _peer(self, forward: bool) -> int:
        return self.ranks[self.rank + (1 if forward else -1)]

    def _header(self, send: bool, forward: bool) -> torch.Tensor:
        key = (send, forward)
        if key not in self._headers:
            self._headers[key] = torch.zeros(2 + _MAX_DIMS, dtype=torch.int64, device=self.device)
        return self._headers[key]

    def send(self, tensor: torch.Tensor, forward: bool) -> None:
        if isinstance(tensor, DTensor):
            raise NotImplementedError("DTensor activations (tensor parallelism) cannot cross a pipeline stage yet")
        tensor = tensor.contiguous()
        if tensor.dim() > _MAX_DIMS:
            raise ValueError(f"a {tensor.dim()}-d activation cannot cross a pipeline stage")
        values = [tensor.dim(), _DTYPES.index(tensor.dtype)] + list(tensor.shape) + [0] * (_MAX_DIMS - tensor.dim())
        header = self._header(send=True, forward=forward)
        header.copy_(torch.tensor(values, dtype=torch.int64))
        peer = self._peer(forward)
        dist.send(header, dst=peer, group=self.group)
        self._send_payload(tensor, peer, forward)

    def recv(self, forward: bool) -> torch.Tensor:
        """Receive from the previous stage (``forward``) or the next one (a gradient), as a tensor of its own."""
        peer = self._peer(not forward)
        header = self._header(send=False, forward=forward)
        dist.recv(header, src=peer, group=self.group)
        h = header.tolist()
        tensor = torch.empty(h[2 : 2 + h[0]], dtype=_DTYPES[h[1]], device=self.device)
        self._recv_payload(tensor, peer, forward)
        return tensor

    def _send_payload(self, tensor: torch.Tensor, peer: int, forward: bool) -> None:
        dist.send(tensor, dst=peer, group=self.group)

    def _recv_payload(self, tensor: torch.Tensor, peer: int, forward: bool) -> None:
        dist.recv(tensor, src=peer, group=self.group)

    def _broadcast_payload(self, tensor: torch.Tensor, src: int) -> None:
        dist.broadcast(tensor, src=src, group=self.group)

    def sum_tied(self, tensor: torch.Tensor, group) -> None:
        """In place: sum the contiguous ``tensor`` over the first and the last stage (``group`` holds those two)."""
        dist.all_reduce(tensor, group=group)

    def same_on_peer_stage(self, tensor: torch.Tensor) -> tuple[bool, list, list]:
        """Whether ``tensor`` matches the other end's copy (first <-> last stage), by three norms of each.

        Identical tensors on the same kind of device give identical norms; a corrupted chunk changes them.
        """
        peer = self.ranks[-1] if self.is_first else self.ranks[0]
        flat = tensor.detach().reshape(-1)
        mine = torch.stack([flat.sum(), torch.linalg.vector_norm(flat, 1), torch.linalg.vector_norm(flat, 2)]).float()
        theirs = torch.empty_like(mine)
        if self.is_first:
            dist.send(mine, dst=peer, group=self.group)
            dist.recv(theirs, src=peer, group=self.group)
        else:
            dist.recv(theirs, src=peer, group=self.group)
            dist.send(mine, dst=peer, group=self.group)
        return torch.equal(mine, theirs), mine.tolist(), theirs.tolist()

    def stream(self, local: Iterator[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
        """Every stage's (name, tensor) pairs on every rank of the group, in stage order, one tensor at a time."""
        for stage in range(self.size):
            src = self.ranks[stage]
            mine = stage == self.rank
            while True:
                item: Any = None
                meta: list[Any] = [None]
                if mine:
                    item = next(local, None)
                    if item is not None:
                        meta = [(item[0], tuple(item[1].shape), _DTYPES.index(item[1].dtype))]
                dist.broadcast_object_list(meta, src=src, group=self.group, device=self.device)
                if meta[0] is None:
                    break
                name, shape, dtype = meta[0]
                tensor = torch.empty(shape, dtype=_DTYPES[dtype], device=self.device)
                if mine:
                    tensor.copy_(item[1])
                self._broadcast_payload(tensor, src)
                yield name, tensor


class TiedLastStageAdapter:
    """State-dict adapter for the last stage of an untied-for-PP tied model: its LM head IS the token embedding."""

    _HF_HEAD = "lm_head.weight"
    _HF_EMBED = "model.embed_tokens.weight"

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def to_hf(self, state_dict, *args, **kwargs):
        out = self._inner.to_hf(state_dict, *args, **kwargs)
        if self._HF_HEAD in out:
            out[self._HF_EMBED] = out.pop(self._HF_HEAD)
        return out

    def from_hf(self, hf_state_dict, *args, **kwargs):
        if self._HF_EMBED in hf_state_dict:
            hf_state_dict = dict(hf_state_dict)
            hf_state_dict[self._HF_HEAD] = hf_state_dict.pop(self._HF_EMBED)
        return self._inner.from_hf(hf_state_dict, *args, **kwargs)


def tied_embedding_group(pp: PipelineComm) -> Optional[dist.ProcessGroup]:
    """The {first stage, last stage} group of this rank's pipeline (collective: every rank creates every pair)."""
    mine = list(pp.ranks)
    groups: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(groups, mine)
    pairs = sorted({(g[0], g[-1]) for g in groups})
    me = dist.get_rank()
    out = None
    for pair in pairs:
        group = dist.new_group(list(pair))
        if me in pair:
            out = group
    return out if (pp.is_first or pp.is_last) else None


def tied_weight(part, pp: PipelineComm):
    return part.tok_embeddings.weight if pp.is_first else part.lm_head.weight


def check_tied_shards(part, pp: PipelineComm, group) -> None:
    w = tied_weight(part, pp)
    local = w.to_local() if isinstance(w, DTensor) else w
    shapes = [None, None]
    dist.all_gather_object(shapes, (tuple(local.shape), str(getattr(w, "placements", None))), group=group)
    if shapes[0] != shapes[1]:
        raise RuntimeError(f"tied embedding and LM head are sharded differently across stages: {shapes}")


@torch.no_grad()
def sum_tied_grads(part, pp: PipelineComm, group) -> None:
    """Add the tied embedding's gradient of the first and the last stage, on both, so the two copies stay equal."""
    grad = tied_weight(part, pp).grad
    if grad is None:
        return
    local = grad.to_local() if isinstance(grad, DTensor) else grad
    if local.device.type != "cpu":
        # the gradient can still be in flight on another stream when the backward returns: without this, on
        # TorchTitan main, the swap read a gradient that was not final and GRPO stopped learning after one step
        getattr(torch, local.device.type).synchronize()
    if local.is_contiguous():
        pp.sum_tied(local, group)
    else:
        flat = local.contiguous()
        pp.sum_tied(flat, group)
        local.copy_(flat)
    check_tied(part, pp, "gradient")


def check_tied(part, pp: PipelineComm, what: str) -> bool:
    """Warn when the first and last stage's copies of the tied weight (or its gradient) differ.

    Cheap (three norms and a 12-byte message each way), so on by default; ``VERL_TORCHTITAN_PP_TIED_CHECK=0``
    turns it off. Both stages must call it together.
    """
    if os.getenv("VERL_TORCHTITAN_PP_TIED_CHECK", "1") == "0":
        return True
    weight = tied_weight(part, pp)
    tensor = weight.grad if what == "gradient" else weight
    if tensor is None:
        return True
    tensor = tensor.to_local() if isinstance(tensor, DTensor) else tensor
    same, mine, theirs = pp.same_on_peer_stage(tensor)
    if not same:
        logger.warning("tied %s differs between the first and last stage: here %s, there %s", what, mine, theirs)
    return same
