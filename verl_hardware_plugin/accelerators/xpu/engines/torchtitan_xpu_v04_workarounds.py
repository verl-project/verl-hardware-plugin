# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Workarounds the TorchTitan >= 0.4 XPU engine applies for bugs in other projects.

Everything here exists only because of a problem outside this plugin; each function says when it can be deleted.
The shared engine is in ``torchtitan_v04`` and does not import this file; ``torchtitan_xpu_v04`` calls it.

- ``force_sum_reduction_on_all_fsdp_modules``: oneCCL aborts on ``ReduceOp.AVG``. Delete when oneCCL supports AVG.
- ``single_divide_on_singleton_groups``: FSDP2 divides a one-rank group's gradient twice when SUM is forced. Delete
  when torch has pytorch#203693.
- ``register_qkv_dtype_hooks``: casts q/k to v's dtype for flex attention. Needed by the 0.3 engine (autocast leaves
  Qwen3 q/k in fp32); with TorchTitan main q/k/v already arrive in bf16, so here it is only a safeguard.
- ``maybe_disable_flex_autotune``: max-autotune makes the first step take many minutes. Cause not investigated.
- ``disable_per_edge_p2p``: XCCL cannot split per-edge pipeline groups. Delete when it can.
- ``XPUPipelineComm`` staging buffers: fresh tensors make oneCCL's IPC imports grow device memory every step. Delete
  when that is fixed.
- ``XPUPipelineComm.sum_tied``: a oneCCL all-reduce sometimes left one stage with a wrong sum. Delete when fixed.
"""

import logging
import os
from typing import Any, Iterator

import torch
import torch.distributed as dist

from .torchtitan_v04.pipeline import PipelineComm

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def force_sum_reduction_on_all_fsdp_modules(model_parts) -> int:
    """oneCCL aborts on ReduceOp.AVG: force sum-based gradient reduction on every FSDP2 module.

    REMOVE WHEN: oneCCL supports AVG (and then `single_divide_on_singleton_groups` goes too).
    """
    count = 0
    for part in model_parts:
        for module in part.modules():
            if hasattr(module, "set_force_sum_reduction_for_comms"):
                module.set_force_sum_reduction_for_comms(True)
                count += 1
    return count


def _align_qkv_dtype_pre_hook(module, args, kwargs):
    """Cast q and k to v's dtype before a flex-attention forward (positional q, k, v)."""
    if len(args) >= 3:
        q, k, v = args[:3]
        if q.dtype != v.dtype or k.dtype != v.dtype:
            args = (q.to(v.dtype), k.to(v.dtype), v) + tuple(args[3:])
    return args, kwargs


def register_qkv_dtype_hooks(model_parts) -> int:
    count = 0
    for part in model_parts:
        for module in part.modules():
            if type(module).__name__ == "FlexInnerAttention":
                module.register_forward_pre_hook(_align_qkv_dtype_pre_hook, with_kwargs=True)
                count += 1
    return count


def maybe_disable_flex_autotune() -> None:
    """Recompile the flex kernel without max_autotune / coordinate descent when asked to."""
    if os.getenv("VERL_XPU_TORCHTITAN_FLEX_AUTOTUNE", "1") != "0":
        return
    from torch.nn.attention.flex_attention import flex_attention
    from torchtitan.models.common.attention import attention as attn_mod

    opts = dict(attn_mod.FlexInnerAttention.inductor_configs)
    opts["max_autotune"] = False
    opts["coordinate_descent_tuning"] = False
    try:  # main: TorchTitan's always-compiled helper (awaits async collective inputs, raised recompile limit)
        from torchtitan.distributed.local_compile import compile as tt_compile
    except ImportError:  # the 0.4.0 tag
        compiled = torch.compile(flex_attention, fullgraph=True, options=opts)
    else:
        compiled = tt_compile(flex_attention, fullgraph=True, options=opts, recompile_limit=16)
    attn_mod.FlexInnerAttention._compiled_flex_attn = compiled
    logger.info("TorchTitan flex attention compiled without max_autotune/coordinate_descent_tuning")


def single_divide_on_singleton_groups(module) -> int:
    """Turn off force_sum_reduction on param groups whose reduce-scatter group is one rank.

    REMOVE WHEN: the torch in use includes pytorch#203693 (the loop below then finds nothing to change).

    Before pytorch#203693 (not in torch 2.15), FSDP2 divides such a group's gradient by the divide factor twice when
    force_sum_reduction is on: once in its single-rank copy and again as the post-divide. That is what the routed
    experts hit under EP when ``dp_shard * cp == ep`` (their ``edp_shard`` axis has size 1). No reduce-scatter
    collective runs for such a group, and its all-reduce (HSDP) stays SUM, so oneCCL never sees AVG.
    """
    state = module._get_fsdp_state()
    groups = getattr(state, "_fsdp_param_groups", None)
    if groups is None:
        groups = [g] if (g := getattr(state, "_fsdp_param_group", None)) is not None else []
    count = 0
    for group in groups:
        if group.gradient_divide_factor is None or not group.force_sum_reduction_for_comms:
            continue
        try:
            size = group._reduce_scatter_process_group.size()
        except AssertionError:  # DDP-style mesh: no reduce-scatter group
            continue
        if size == 1:
            group.force_sum_reduction_for_comms = False
            count += 1
    return count


def single_divide_on_all_fsdp_modules(model_parts) -> int:
    from torch.distributed._composable.fsdp import FSDPModule

    modules = (module for part in model_parts for module in part.modules() if isinstance(module, FSDPModule))
    return sum(single_divide_on_singleton_groups(module) for module in modules)


def disable_per_edge_p2p() -> None:
    """XCCL cannot split per-edge pipeline groups (TorchTitan #5750 gates this on main)."""
    try:
        from torch.distributed.distributed_c10d import _config as dist_config
    except ImportError:
        return
    if getattr(dist_config, "pipeline_per_edge_p2p", False):
        dist_config.pipeline_per_edge_p2p = False


class XPUPipelineComm(PipelineComm):
    """Pipeline communication through staging buffers that are kept, so oneCCL only ever sees a few addresses.

    oneCCL imports a peer's buffer through a Level-Zero IPC handle and caches the import; with a fresh activation
    tensor on every call, those imports keep memory PyTorch has already freed mapped on the device, outside PyTorch's
    allocator, until a later allocation (vLLM waking up) fails. ``VERL_XPU_TORCHTITAN_PP_STAGING=0`` turns this off.
    """

    _GROW = 32 << 20  # staging buffers grow in 32 MiB steps, so a slightly longer micro-batch does not reallocate

    def __init__(self, pp_mesh, device: torch.device):
        super().__init__(pp_mesh, device)
        self._staging: dict[Any, Any] = {}  # (send, forward), "stream" or "tied_*" -> uint8 payload buffer
        self._use_staging = os.getenv("VERL_XPU_TORCHTITAN_PP_STAGING", "1") != "0"

    def _buffer(self, key, nbytes: int) -> torch.Tensor:
        buf = self._staging.get(key)
        if buf is None or buf.numel() < nbytes:
            size = max(self._GROW, -(-nbytes // self._GROW) * self._GROW)
            buf = self._staging[key] = torch.empty(size, dtype=torch.uint8, device=self.device)
        return buf[:nbytes]

    def _send_payload(self, tensor: torch.Tensor, peer: int, forward: bool) -> None:
        if not self._use_staging:
            return super()._send_payload(tensor, peer, forward)
        payload = self._buffer((True, forward), tensor.numel() * tensor.element_size())
        payload.copy_(tensor.reshape(-1).view(torch.uint8))
        dist.send(payload, dst=peer, group=self.group)

    def _recv_payload(self, tensor: torch.Tensor, peer: int, forward: bool) -> None:
        if not self._use_staging:
            return super()._recv_payload(tensor, peer, forward)
        payload = self._buffer((False, forward), tensor.numel() * tensor.element_size())
        dist.recv(payload, src=peer, group=self.group)
        tensor.reshape(-1).view(torch.uint8).copy_(payload)

    def _broadcast_payload(self, tensor: torch.Tensor, src: int) -> None:
        payload = self._buffer("stream", tensor.numel() * tensor.element_size())
        if self.ranks[self.rank] == src:
            payload.copy_(tensor.reshape(-1).view(torch.uint8))
        dist.broadcast(payload, src=src, group=self.group)
        tensor.reshape(-1).view(torch.uint8).copy_(payload)

    def stream(self, local: Iterator[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
        yield from super().stream(local)
        # weight-sized: give it back to the caching allocator, which usually returns the same block next time
        self._staging.pop("stream", None)

    def sum_tied(self, tensor: torch.Tensor, group) -> None:
        """Swap the two gradients point to point instead of all-reducing them.

        A oneCCL all-reduce over the two ranks sometimes left one of them with a wrong sum (seen on the first sum in a
        fresh pod, the other rank correct), and the copies then drift apart for the rest of training.
        ``VERL_XPU_TORCHTITAN_PP_TIED_SUM=allreduce`` brings the all-reduce back for comparison.
        """
        if os.getenv("VERL_XPU_TORCHTITAN_PP_TIED_SUM", "p2p") == "allreduce":
            dist.barrier(group=group)
            return super().sum_tied(tensor, group)
        self.sum_with_peer_stage(tensor)

    _CHUNK = 32 << 20  # the tied-gradient swap moves this many bytes per message

    def sum_with_peer_stage(self, tensor: torch.Tensor) -> None:
        """In place: add the same-shaped ``tensor`` of the other end of this pipeline (first <-> last stage).

        The swap goes in chunks through two staging buffers that are kept, like ``send``/``recv`` (gradients are
        reallocated every step). Each end adds the other's chunk to its own; float addition is commutative, so both
        ends hold bit-identical sums.
        """
        if self.size < 2 or not (self.is_first or self.is_last):
            raise ValueError("only the first and the last stage of a pipeline of two or more hold the tied weight")
        peer = self.ranks[-1] if self.is_first else self.ranks[0]
        flat = tensor.view(-1)
        step = max(1, self._CHUNK // flat.element_size())
        nbytes = min(step, flat.numel()) * flat.element_size()
        out_buf = self._buffer("tied_send", nbytes).view(flat.dtype)
        in_buf = self._buffer("tied_recv", nbytes).view(flat.dtype)
        for start in range(0, flat.numel(), step):
            piece = flat[start : start + step]
            out, inbound = out_buf[: piece.numel()], in_buf[: piece.numel()]
            # Blocking point to point: the first stage sends first, the last stage receives first. A send can finish
            # before the peer has read the buffer, so a stage refills its send buffer only once the peer's next chunk
            # has arrived (the peer sends it after it received the previous one). The first stage gets that from the
            # receive that ends each round; the last stage must receive BEFORE refilling.
            if self.is_first:
                out.copy_(piece)
                dist.send(out, dst=peer, group=self.group)
                dist.recv(inbound, src=peer, group=self.group)
            else:
                dist.recv(inbound, src=peer, group=self.group)
                out.copy_(piece)
                dist.send(out, dst=peer, group=self.group)
            piece.add_(inbound)
