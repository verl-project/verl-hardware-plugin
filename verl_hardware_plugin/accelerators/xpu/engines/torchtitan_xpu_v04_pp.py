"""Pipeline parallelism for the TorchTitan >= 0.4 XPU engine.

TorchTitan splits the model into one stage per pipeline rank (``model.pipeline``), shards and loads each stage, and
owns the optimizer over the local stage. Its pipeline schedules are not used: they size their send/receive buffers
once, for TorchTitan's fixed-length micro-batches, while verl's packed micro-batches change length every time. This
engine runs a GPipe order instead (every micro-batch forward, then every backward) with blocking point-to-point
sends that carry the shape first. The order has no cycle, so blocking XCCL send/recv cannot deadlock.

Tied embeddings (Qwen3 0.6B-4B): TorchTitan rejects weight tying under PP. The model is built untied, the last stage
loads its LM head from the checkpoint's token embedding, and after every backward the two copies' gradients are
summed over a first-stage/last-stage group (as Megatron does), so both copies stay identical.

Rollout export: every rank's rollout needs the whole model, so each stage's tensors are broadcast over the pipeline
group, one tensor at a time, in stage order.
"""

import logging
import os
from typing import Iterator, Optional

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_DTYPES = [torch.float32, torch.bfloat16, torch.float16, torch.int64, torch.int32, torch.bool, torch.float64]
_MAX_DIMS = 6


def disable_per_edge_p2p() -> None:
    """XCCL cannot split per-edge pipeline groups (TorchTitan #5750 gates this on main)."""
    try:
        from torch.distributed.distributed_c10d import _config as dist_config
    except ImportError:
        return
    if getattr(dist_config, "pipeline_per_edge_p2p", False):
        dist_config.pipeline_per_edge_p2p = False


class PipelineComm:
    """This rank's place in its pipeline group and blocking shape-carrying send/recv to the neighbours."""

    def __init__(self, pp_mesh, device: torch.device):
        self.group = pp_mesh.get_group()
        self.size = pp_mesh.size()
        self.rank = pp_mesh.get_local_rank()
        self.ranks = dist.get_process_group_ranks(self.group)
        self.device = device
        self.is_first = self.rank == 0
        self.is_last = self.rank == self.size - 1

    def _peer(self, forward: bool) -> int:
        return self.ranks[self.rank + (1 if forward else -1)]

    def send(self, tensor: torch.Tensor, forward: bool) -> None:
        if isinstance(tensor, DTensor):
            raise NotImplementedError("DTensor activations (tensor parallelism) cannot cross a pipeline stage yet")
        tensor = tensor.contiguous()
        if tensor.dim() > _MAX_DIMS:
            raise ValueError(f"a {tensor.dim()}-d activation cannot cross a pipeline stage")
        header = [tensor.dim(), _DTYPES.index(tensor.dtype)] + list(tensor.shape) + [0] * (_MAX_DIMS - tensor.dim())
        peer = self._peer(forward)
        dist.send(torch.tensor(header, dtype=torch.int64, device=self.device), dst=peer, group=self.group)
        dist.send(tensor, dst=peer, group=self.group)

    def recv(self, forward: bool) -> torch.Tensor:
        """Receive from the previous stage (``forward``) or the next one (a gradient)."""
        peer = self._peer(not forward)
        header = torch.empty(2 + _MAX_DIMS, dtype=torch.int64, device=self.device)
        dist.recv(header, src=peer, group=self.group)
        h = header.tolist()
        tensor = torch.empty(h[2 : 2 + h[0]], dtype=_DTYPES[h[1]], device=self.device)
        dist.recv(tensor, src=peer, group=self.group)
        return tensor

    def stream(self, local: Iterator[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
        """Every stage's (name, tensor) pairs on every rank of the group, in stage order, one tensor at a time."""
        for stage in range(self.size):
            src = self.ranks[stage]
            mine = stage == self.rank
            while True:
                item, meta = None, [None]
                if mine:
                    item = next(local, None)
                    if item is not None:
                        meta = [(item[0], tuple(item[1].shape), _DTYPES.index(item[1].dtype))]
                dist.broadcast_object_list(meta, src=src, group=self.group, device=self.device)
                if meta[0] is None:
                    break
                name, shape, dtype = meta[0]
                tensor = item[1].contiguous() if mine else torch.empty(shape, dtype=_DTYPES[dtype], device=self.device)
                dist.broadcast(tensor, src=src, group=self.group)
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
    groups = [None] * dist.get_world_size()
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
    grad = tied_weight(part, pp).grad
    if grad is None:
        return
    local = grad.to_local() if isinstance(grad, DTensor) else grad
    dist.all_reduce(local, group=group)
