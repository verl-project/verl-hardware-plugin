# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Exporting the trainer's weights for the weight sync, with or without gathering the FSDP shards.

``TorchTitanTPUEngine.get_per_tensor_param`` returns a ``TrainerWeights``. Iterating it yields full tensors (every
sharded DTensor all-gathered), which is what verl and the ``ray-plasma-store`` engine expect. The ``tpu-sync`` engine
calls ``TrainerWeights.local_shards()`` instead, which keeps each parameter that tpu-sync can place from its local
block (``fsdp_dim0_shard``) on this rank and returns every other parameter full. See ``fsdp_dim0_shard`` for which
layouts are exported locally and which are gathered.
"""

from __future__ import annotations

import logging
import os
from collections import Counter
from typing import Any, Callable, Iterable, Iterator, Optional

import torch
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.placement_types import _StridedShard

from verl.utils.distributed.device import get_device_name
from verl.utils.profiler.performance import log_gpu_memory_usage
from verl_hardware_plugin.accelerators.tpu.rollout.moe_weights import (
    EP_EXPERT_TENSORS,
    FP8_MOE_DTYPE,
    ExpertWireQuant,
    format_ep_expert_weight,
)

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def fsdp_dim0_shard(param: Any) -> Optional[tuple[int, int]]:
    """``(num_shards, shard_index)`` if this rank holds one of ``num_shards`` equal-size dim-0 blocks of ``param``.

    A receiver that knows the full shape places the local block from these two numbers alone (block
    ``shard_index`` of ``num_shards``), which is all tpu-sync needs to reshard it for the rollout. Layouts:

    * **FSDP** (``Shard(0)`` on a 1-D mesh) with dim 0 divisible by the mesh size: a block, exported locally.
    * **FSDP + CP**: torchtitan shards parameters over the flattened ``dp_shard`` x ``cp`` mesh dimension (CP splits
      activations, not parameters), so the parameters are again ``Shard(0)`` on a 1-D mesh: exported locally.
    * **EP** (``Shard(0)`` on the ``ep`` mesh dimension, with any size-1 dimensions such as ``efsdp=1`` ignored):
      whole-expert blocks sharded across ``ep``, exported locally.
    * **SimpleFSDP + EP with efsdp > 1** (``(_StridedShard(0, split_factor=ep), Shard(0))`` on ``(efsdp, ep)``):
      each rank still holds contiguous whole experts, block ``i_ep * efsdp + i_efsdp`` of ``efsdp * ep``, exported
      locally (``_efsdp_ep_dim0_shard``).
    * **Replicated** (``Replicate()`` placements, or a plain tensor): ``None``. Every rank already holds the full
      tensor, so it is exported full without further communication here. It may have been gathered upstream,
      though: torchtitan's ``FusedQKVLinear`` (``fuse_qkv=True``) keeps ``wqkv`` FSDP sharded (``Shard(0)``) in
      training, but its ``state_dict()`` hook (``_split_qkv_on_save``) redistributes it to ``Replicate()`` (an FSDP
      all-gather) before splitting it into q/k/v_proj. TODO: split ``wqkv`` locally so q/k/v export as local shards.
    * **Uneven dim-0 cuts**: ``None``, gathered. torch gives the remainder rows to the leading ranks, which is not
      the equal-block layout tpu-sync assumes.
    * **FSDP x TP, HSDP** (2-D meshes) and other ``_StridedShard`` layouts: ``None``, gathered. TODO: register these
      as n-D blocks (``mesh_shape`` / ``global_shard_indices`` per dimension) once tpu-sync is confirmed to describe
      them.
    * **Expert stacks** (torchtitan's fused ``[E, ...]`` MoE weights): with an ``expert_stack_wire`` hook (Qwen3 MoE,
      ``rollout.qwen3_moe_layout``), ``local_shards()`` sends each stack as one 3-D tensor. An FSDP/EP ``Shard(0)``
      of whole experts, as this function recognizes it, is a dim-0 block of it and is exported locally. Any other
      layout of the stack (e.g. torchtitan's dim-1 expert sharding when the FSDP degree exceeds the expert count, or
      an uneven expert split) is gathered first. Without the hook, stacks are gathered and split into one HF tensor
      per expert.
    * **1-D tensors** (norm weights, biases, Qwen3.5's ``A_log`` / ``dt_bias``): ``None``, gathered. They are tiny,
      and tpu-sync mis-delivers some of their small blocks (e.g. a 128-element norm weight split 8 ways arrived with
      only its first block), so they are always sent whole.

    Every tensor that ends up gathered is logged by ``TrainerWeights.local_shards()``.
    """
    if not isinstance(param, DTensor) or param.ndim < 2:
        return None
    mesh = param.device_mesh
    # Mesh dimensions of size 1 do not split anything (e.g. the ``efsdp`` dimension of routed experts when EP spans
    # every rank), so only the active dimensions have to form a 1-D layout.
    active = [d for d in range(mesh.ndim) if mesh.size(d) > 1]
    if len(param.placements) != mesh.ndim:
        return None
    if len(active) == 2:
        return _efsdp_ep_dim0_shard(param, mesh, active)
    if len(active) != 1:
        return None
    dim = active[0]
    placement = param.placements[dim]
    # type() rather than isinstance(): _StridedShard subclasses Shard but permutes which block a rank holds.
    if type(placement) is not Shard or placement.dim != 0:
        return None
    # Size-1 mesh dimensions leave the local block unchanged regardless of placement (torchtitan puts _StridedShard
    # on the routed experts' size-1 ``efsdp`` dimension under EP).
    num_shards = mesh.size(dim)
    full_rows = int(param.shape[0])
    if full_rows % num_shards:
        return None
    if int(param.to_local().shape[0]) != full_rows // num_shards:
        return None
    coordinate = mesh.get_coordinate()
    if coordinate is None:
        return None
    return num_shards, int(coordinate[dim])


def _efsdp_ep_dim0_shard(param: DTensor, mesh: Any, active: list[int]) -> Optional[tuple[int, int]]:
    """``(efsdp * ep, i_ep * efsdp + i_efsdp)`` for torchtitan's SimpleFSDP + EP routed-expert layout.

    With ``1 < EP < world`` (``efsdp > 1``), SimpleFSDP distributes the EP ``Shard(0)`` expert stack over
    ``(efsdp, ep)`` as ``(_StridedShard(0, split_factor=ep), Shard(0))``: ``ep`` rank ``i_ep`` owns experts
    ``[i_ep * E/ep, (i_ep + 1) * E/ep)``, and ``efsdp`` rank ``i_efsdp`` holds contiguous sub-block ``i_efsdp`` of
    those. Each rank therefore holds whole contiguous experts at global dim-0 block ``i_ep * efsdp + i_efsdp`` of
    ``efsdp * ep`` equal blocks, which tpu-sync places without any gather.
    """
    d_outer, d_inner = active
    outer, inner = param.placements[d_outer], param.placements[d_inner]
    inner_size = mesh.size(d_inner)
    outer_size = mesh.size(d_outer)
    if type(inner) is not Shard or inner.dim != 0:
        return None
    if not isinstance(outer, _StridedShard) or outer.dim != 0 or outer.split_factor != inner_size:
        return None
    # Any size-1 mesh dimension must not shard anything else.
    for d, placement in enumerate(param.placements):
        if d not in active and mesh.size(d) != 1:
            return None
    num_shards = outer_size * inner_size
    full_rows = int(param.shape[0])
    if full_rows % num_shards:
        return None
    if int(param.to_local().shape[0]) != full_rows // num_shards:
        return None
    coordinate = mesh.get_coordinate()
    if coordinate is None:
        return None
    return num_shards, int(coordinate[d_inner]) * outer_size + int(coordinate[d_outer])


def _is_replicated(param: Any) -> bool:
    """True if every rank already holds the whole of ``param``, so exporting it full needs no further communication."""
    return not isinstance(param, DTensor) or all(p.is_replicate() for p in param.placements)


def _standalone(tensor: torch.Tensor) -> torch.Tensor:
    """A copy of ``tensor`` in a buffer allocated in ``tensor``'s own shape.

    tpu-sync binds whole device buffers, so an exported tensor must not alias a parameter or be a view into a
    larger buffer. Under TorchTitan's scan over layers each layer's weight is a row of its layer stack; this gives
    it its own buffer (validated on TPU for the stack rows of Qwen3.5-35B with bf16 parameters). It is not enough
    for the gathered layers of flattened stacks, whose device buffer has another shape; see ``_reuploaded``.
    """
    out = torch.empty(tuple(tensor.shape), dtype=tensor.dtype, device=tensor.device)
    out.copy_(tensor)
    return out


def _bf16_on(tensor: torch.Tensor, device: Any) -> torch.Tensor:
    """A bf16 copy of ``tensor`` on ``device`` that never aliases the trainer's parameter storage."""
    out = tensor.to(device, dtype=torch.bfloat16, non_blocking=True)
    if out is tensor or out._base is not None:
        # Already bf16 on the device (or a view): .to() returned the parameter/view itself. The receiver reads the
        # exported tensor as a standalone buffer after the export returns, so it must own its storage and not change
        # under a later optimizer step. Under scan this is every layer's block (a row of its layer stack).
        out = _standalone(out)
    return out


def _owned(tensor: torch.Tensor, aliases_param: bool) -> torch.Tensor:
    """``tensor``, or a copy of it if it may alias the parameter or is a view into a larger buffer.

    The exported tensors are bound to tpu-sync as whole buffers, read after the export returns. With bf16 parameters
    (``engine_kwargs.tpu.param_dtype``), the bf16 cast is a no-op: a replicated parameter's ``full_tensor()`` is then
    the parameter itself, or a view of it (e.g. Qwen3.5's q / k / v rows of the fused ``in_proj_qkv``), which
    tpu-sync rejects and a later optimizer step would mutate.
    """
    return _standalone(tensor) if aliases_param or tensor._base is not None else tensor


def _reuploaded(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` copied to host memory and back: a new device buffer laid out in ``tensor``'s logical shape.

    For the gathered layers of flattened scan stacks (``_is_split_mesh_layer``). Their ``full_tensor()`` comes out of
    a gather over the split ``(A, ranks // A)`` mesh whose device buffer has another shape, and on TPU neither
    ``clone()`` nor ``torch.empty(...).copy_()`` gives it a buffer of its own shape: Qwen3.5-35B's
    ``shared_expert_gate`` (``[1, 2048]``) still failed ``WeightSynchronizer::Create`` with ``base storage buffer
    shape [2048, 1]`` after either. A host round trip uploads a fresh buffer of the logical shape. These stacks are
    the ones with fewer rows than the FSDP degree, so the tensors are small (e.g. ``[64, 4096]`` for Qwen3.5-397B).
    """
    if tensor.device.type == "cpu":
        return _standalone(tensor)
    return tensor.to("cpu").to(tensor.device)


def _is_split_mesh_layer(param: DTensor) -> bool:
    """Whether ``param`` is one layer of a flattened TorchTitan scan stack (``LayerStackHolder.as_layer_shape``).

    Such a layer is viewed in its original ``[A, B, ...]`` shape on a mesh whose FSDP axis is split into
    ``(A, ranks // A)``, with ``Shard(0), Shard(1)`` on the split axes. Its gathered tensor is a reshape of the
    stack's flattened row and needs its own buffer (``_standalone``).
    """
    return sum(isinstance(p, Shard) for p in param.placements) > 1


class TrainerWeights:
    """HF-named weights returned by ``TorchTitanTPUEngine.get_per_tensor_param``, exported lazily and only once.

    Iterating yields ``(hf_name, full_tensor)`` pairs: every sharded DTensor is all-gathered, as verl expects from
    ``get_per_tensor_param``. ``local_shards()`` yields ``(hf_name, tensor, shard)`` instead, where ``tensor`` is this
    rank's local block and ``shard`` its ``(num_shards, shard_index)`` for parameters that ``fsdp_dim0_shard``
    recognizes, and the full tensor with ``shard=None`` for every other parameter. Both paths run the same
    collectives in the same order on every rank. A second export raises: the parameters are released as they go.

    ``dense`` is a dict of HF-named parameters, or an iterable of such dicts that is consumed lazily during the export
    (``TorchTitanTPUEngine`` converts one transformer layer at a time, so that the tensors its state-dict adapter
    fuses, e.g. Qwen3.5's MoE ``gate_up_proj``, exist for one layer at a time). A parameter reachable under several
    names (tied embeddings) must appear in one dict.

    ``local_transform``, if given, rewrites each dense dict before ``local_shards()`` exports it: the layout that the
    ``tpu-sync`` receiver installs from (e.g. Qwen3.5's fused ``in_proj_qkv`` / ``conv1d`` / expert ``gate_up_proj``
    split into the pieces that vLLM TP-shards separately, see ``rollout.qwen3_5_layout``). Plain iteration keeps
    verl's HF layout.

    ``expert_stacks`` holds ``(stack, slots)`` pairs: a fused ``[E, ...]`` expert weight and the HF name and shape of
    each expert's slice. ``expert_stack_wire(slots, stack_shape)``, if given, names the tensor that ``local_shards()``
    sends a whole stack as (``None`` keeps the per-expert tensors), e.g.
    ``rollout.qwen3_moe_layout.expert_stack_wire_name``. Plain iteration always yields one tensor per expert.
    """

    def __init__(
        self,
        dense: dict[str, Any] | Iterable[dict[str, Any]],
        expert_stacks: list[tuple[Any, list[tuple[str, tuple]]]],
        device: Any,
        local_transform: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None,
        expert_stack_wire: Optional[Callable[[list[tuple[str, tuple]], tuple[int, ...]], Optional[str]]] = None,
        *,
        rollout_expert_parallel: bool = False,
        rollout_fp8_moe: Optional[bool] = None,
    ) -> None:
        if rollout_fp8_moe is True and rollout_expert_parallel is False:
            rollout_expert_parallel = True
        self._dense_chunks = iter([dense]) if isinstance(dense, dict) else iter(dense)
        self._local_transform = local_transform
        self._expert_stacks = expert_stacks
        self._expert_stack_wire = expert_stack_wire
        self._device = device
        self._rollout_ep = bool(rollout_expert_parallel)
        self._rollout_fp8_moe = rollout_fp8_moe
        self._moe_wire_quant: Optional[ExpertWireQuant] = (
            ExpertWireQuant(FP8_MOE_DTYPE, None) if rollout_fp8_moe is True else None
        )
        self._iter: Optional[Iterator[tuple[str, torch.Tensor]]] = None
        self._exported = False

    @property
    def needs_moe_quant_probe(self) -> bool:
        """Whether ``send_weights`` should consult the rollout's ``describe_vllm_params`` for MoE quantization."""
        return bool(getattr(self, "_rollout_ep", False)) and getattr(self, "_rollout_fp8_moe", None) is not False

    def configure_moe_wire(self, description: Optional[dict[str, Any]]) -> None:
        """Resolves the trainer-side MoE wire quantization format from the rollout's ``describe_vllm_params``."""
        if not self._rollout_ep or self._rollout_fp8_moe is False:
            self._moe_wire_quant = None
            return
        reported = ExpertWireQuant.from_description(description)
        if self._rollout_fp8_moe is True:
            has_rollout_desc = bool(
                description
                and (
                    "params" in description or "tp_size" in description or "moe_quant_ineligible_reason" in description
                )
            )
            if has_rollout_desc and reported is None:
                ineligible = (description or {}).get("moe_quant_ineligible_reason")
                if ineligible:
                    raise RuntimeError(
                        "tpu-sync: rollout_fp8_moe=True on the trainer, but the rollout cannot zero-copy quantized "
                        f"MoE experts: {ineligible}"
                    )
                raise RuntimeError(
                    "tpu-sync: rollout_fp8_moe=True on the trainer, but the rollout's vLLM MoE layers are not "
                    "quantized (set QUANTIZE_ON_LOAD_PREFIXES=experts on the rollout)"
                )
            self._moe_wire_quant = reported or ExpertWireQuant(FP8_MOE_DTYPE, None)
        else:
            self._moe_wire_quant = reported

    def __iter__(self) -> TrainerWeights:
        return self

    def __next__(self) -> tuple[str, torch.Tensor]:
        if self._iter is None:
            self._iter = ((name, tensor) for name, tensor, _ in self._export(local=False))
        return next(self._iter)

    def local_shards(self) -> Iterator[tuple[str, torch.Tensor, Optional[tuple[int, int]]]]:
        """Yields ``(hf_name, tensor, shard)``; see the class docstring."""
        return self._export(local=True)

    def _materialize_for_ep(
        self, name: str, param: Any, counts: dict[str, int]
    ) -> tuple[torch.Tensor, Optional[tuple[int, int]]]:
        """Resolves ``param`` to a plain tensor (rank-local when dim-0 sharded, else gathered in bf16) + shard."""
        if not isinstance(param, DTensor):
            counts["replicated"] += 1
            return param.to(self._device, non_blocking=True), None
        shard = fsdp_dim0_shard(param)
        if shard is not None:
            counts["local"] += 1
            return param.to_local().to(self._device, non_blocking=True), shard
        kind = "replicated" if _is_replicated(param) else "gathered"
        counts[kind] += 1
        if kind == "gathered":
            logger.info(
                f"{name}: all-gathered before EP export (mesh ndim={param.device_mesh.ndim}, "
                f"placements={param.placements}, shape={tuple(param.shape)}, local={tuple(param.to_local().shape)})"
            )
        return param.to(self._device, dtype=torch.bfloat16, non_blocking=True).full_tensor(), None

    def _export_ep_tensor(
        self, prefix: str, ep: Any, raw: torch.Tensor, shard: Optional[tuple[int, int]]
    ) -> Iterator[tuple[str, torch.Tensor, Optional[tuple[int, int]]]]:
        quant = self._moe_wire_quant
        # Always round to bf16 before FP8 quantization so rollout matches the trainer's bf16 forward pass.
        # Under FP32 master weights, bf16-initialized values sitting on or near FP8 rounding midpoints can be
        # flipped coherently in the gradient direction by sub-bf16 Adam steps (~5e-7) if quantized from raw FP32.
        base = raw.to(torch.bfloat16)
        formatted, scale = format_ep_expert_weight(base, ep.kind, quant)
        del base
        yield prefix + ep.ep, formatted, shard
        if scale is not None:
            yield prefix + ep.scale, scale, shard

    def _dense_items(self, local: bool = False) -> Iterator[tuple[str, Any, int]]:
        """Pops ``(hf_name, param, number of names of param in its dict)`` from the dense dicts, one dict at a time."""
        for chunk in self._dense_chunks:
            if local and self._rollout_ep:
                for ep in EP_EXPERT_TENSORS:
                    for name in [n for n in chunk if n.endswith(ep.hf)]:
                        chunk[f"__ep__:{name}"] = (ep, chunk.pop(name))
            if local and self._local_transform is not None:
                ep_stashed = {k: chunk.pop(k) for k in [k for k in chunk if k.startswith("__ep__:")]}
                chunk = self._local_transform(chunk)
                chunk.update(ep_stashed)
            names_per_param = Counter(id(p) for p in chunk.values())
            for name in list(chunk.keys()):
                param = chunk.pop(name)
                yield name, param, names_per_param[id(param)]

    def _export(self, local: bool) -> Iterator[tuple[str, torch.Tensor, Optional[tuple[int, int]]]]:
        if self._exported:
            raise RuntimeError("TrainerWeights can only be exported once; call get_per_tensor_param() again")
        self._exported = True
        device = self._device
        # A parameter reachable under several names (tied input embedding and LM head) is exported once.
        # The entries keep their parameter referenced, so its id is not reused while it is a key.
        exported: dict[int, tuple[torch.Tensor, Optional[tuple[int, int]], Any]] = {}
        counts = {"local": 0, "replicated": 0, "gathered": 0}
        for name, param, num_names in self._dense_items(local):
            if local and name.startswith("__ep__:"):
                orig_name = name.removeprefix("__ep__:")
                ep, raw_param = param
                prefix = orig_name[: -len(ep.hf)]
                plain, shard = self._materialize_for_ep(orig_name, raw_param, counts)
                del raw_param, param
                yield from self._export_ep_tensor(prefix, ep, plain, shard)
                del plain
                continue
            pid = id(param)
            if pid in exported:
                tensor, shard, _ = exported[pid]
            else:
                tensor, shard, kind = self._export_tensor(name, param, local)
                if local:
                    counts[kind] += 1
                if num_names > 1 and isinstance(param, DTensor):
                    exported[pid] = (tensor, shard, param)
            yield name, tensor, shard
            del tensor, param
        exported.clear()
        # Fused expert stacks: sent whole (one tensor each, exported like any dense weight: a whole-expert FSDP
        # Shard(0) stays local) when the receiver installs that layout, else gathered and split into one HF tensor per
        # expert. Note that torchtitan's TPU SimpleFSDP shards expert weights on dim 1 once the FSDP degree exceeds the
        # expert count (torchtitan 73ebc5f2, for Qwen3-235B); such a block holds a slice of every expert, not whole
        # experts, so fsdp_dim0_shard does not recognize it and it is gathered.
        ep_stack_groups: dict[str, dict[str, tuple[torch.Tensor, Optional[tuple[int, int]]]]] = {}
        while self._expert_stacks:
            stack, slots = self._expert_stacks.pop(0)
            wire = None
            if local and self._expert_stack_wire is not None:
                wire = self._expert_stack_wire(slots, tuple(int(d) for d in stack.shape))
            if (
                wire is not None
                and self._rollout_ep
                and wire.endswith((".gate_proj.weight", ".up_proj.weight", ".down_proj.weight"))
            ):
                layer_prefix, _, tail = wire.partition(".mlp.experts.")
                proj = tail.removesuffix(".weight")
                plain, shard = self._materialize_for_ep(wire, stack, counts)
                del stack
                grp = ep_stack_groups.setdefault(layer_prefix, {})
                grp[proj] = (plain, shard)
                del plain
                if {"gate_proj", "up_proj", "down_proj"} <= set(grp):
                    del ep_stack_groups[layer_prefix]
                    (gate, gs) = grp.pop("gate_proj")
                    (up, us) = grp.pop("up_proj")
                    (down, ds) = grp.pop("down_proj")
                    del grp
                    if gs != us:
                        raise RuntimeError(f"tpu-sync: {layer_prefix} gate_proj shard {gs} != up_proj shard {us}")
                    gate_up = torch.cat([gate, up], dim=1)
                    del gate, up
                    yield from self._export_ep_tensor(layer_prefix, EP_EXPERT_TENSORS[0], gate_up, gs)
                    del gate_up
                    yield from self._export_ep_tensor(layer_prefix, EP_EXPERT_TENSORS[1], down, ds)
                    del down
                continue
            if wire is not None:
                tensor, shard, kind = self._export_tensor(wire, stack, local=True)
                counts[kind] += 1
                yield wire, tensor, shard
                del tensor, stack
                continue
            if local and isinstance(stack, DTensor) and not _is_replicated(stack):
                counts["gathered"] += 1
                logger.info(
                    f"Expert stack of {len(slots)} experts ({slots[0][0]}, ...): all-gathered for the weight sync"
                )
            full = stack.to(device, non_blocking=True)
            if isinstance(full, DTensor):
                full = full.full_tensor()
            full = full.to(torch.bfloat16, non_blocking=True)
            for e, (hf_name, _shape) in enumerate(slots):
                yield hf_name, full[e].clone(), None
            del full
        if ep_stack_groups:
            incomplete = {k: sorted(v) for k, v in sorted(ep_stack_groups.items())}
            raise RuntimeError(f"tpu-sync: incomplete MoE expert stack projections at export end: {incomplete}")
        if local:
            if get_device_name() == "tpu":
                log_gpu_memory_usage("After the tpu-sync weight export", logger=logger)
            logger.info(
                f"Weight export: {counts['local']} local shards, {counts['replicated']} replicated tensors (fused "
                f"q/k/v are all-gathered inside torchtitan's state_dict()), {counts['gathered']} all-gathered here"
            )

    def _export_tensor(self, name: str, param: Any, local: bool) -> tuple[torch.Tensor, Optional[tuple[int, int]], str]:
        """``(tensor, shard, kind)`` of one dense weight (or whole expert stack) exported as ``name``.

        With ``local``, an FSDP/EP ``Shard(0)`` block (``fsdp_dim0_shard``) is exported as is (``kind`` ``"local"``,
        ``shard`` its ``(num_shards, shard_index)``); every other sharded layout is gathered (``"gathered"``, logged);
        a replicated or plain tensor is sent full (``"replicated"``). Without ``local``, everything is gathered.
        """
        keep_dtype = local and getattr(param, "_tpu_sync_keep_dtype", False)
        wire_dtype = param.dtype if keep_dtype else torch.bfloat16
        if not isinstance(param, DTensor):
            if getattr(param, "_tpu_sync_owned", False) and param.dtype == wire_dtype:
                return param.to(self._device, non_blocking=True), None, "replicated"
            converted = param.to(self._device, dtype=wire_dtype, non_blocking=True)
            return _owned(converted, aliases_param=converted is param), None, "replicated"
        shard = fsdp_dim0_shard(param) if local else None
        if shard is not None:
            local_block = param.to_local()
            if getattr(param, "_tpu_sync_owned", False) and local_block.dtype == wire_dtype:
                return local_block.to(self._device, non_blocking=True), shard, "local"
            if wire_dtype == torch.bfloat16:
                return _bf16_on(local_block, self._device), shard, "local"
            out = local_block.to(self._device, dtype=wire_dtype, non_blocking=True)
            return _owned(out, aliases_param=out is local_block), shard, "local"
        kind = "replicated" if _is_replicated(param) else "gathered"
        if local and kind == "gathered":
            logger.info(
                f"{name}: all-gathered for the weight sync (mesh ndim={param.device_mesh.ndim}, "
                f"placements={param.placements}, shape={tuple(param.shape)}, local={tuple(param.to_local().shape)})"
            )
        converted = param.to(self._device, dtype=wire_dtype, non_blocking=True)
        full = converted.full_tensor()
        if _is_split_mesh_layer(param):
            return _reuploaded(full), None, kind
        return _owned(full, aliases_param=converted is param), None, kind
