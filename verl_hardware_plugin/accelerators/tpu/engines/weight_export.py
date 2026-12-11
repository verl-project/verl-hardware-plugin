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

import dataclasses
import logging
import math
import os
from collections import Counter
from typing import Any, Callable, Iterable, Iterator, Optional

import torch
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard

from verl.utils.distributed.device import get_device_name
from verl.utils.profiler.performance import log_gpu_memory_usage
from verl_hardware_plugin.accelerators.tpu.rollout.moe_weights import (
    EP_EXPERT_TENSORS,
    FP8_MOE_DTYPE,
    ExpertWireQuant,
    ep_formatted_shapes,
    format_ep_expert_weight,
)

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# Opt-in memory-lean export modes of ``TrainerWeights.local_shards()`` (both off by default; see ``ep_local_plan`` and
# ``TrainerWeights._dense_block``):
# * EP expert stacks that are not whole-expert dim-0 blocks (torchtitan's SimpleFSDP shards the experts on dim 1 once
#   ``efsdp * ep`` exceeds the expert count, e.g. 512 experts on 1,024 ranks) are exported as this rank's own block of
#   the formatted (FP8) tensor instead of all-gathering every expert on every rank. ``1`` (``rows``): unique n-D blocks
#   (an expert's rows split over the ranks that share it); ``whole``: whole experts as dim-0 blocks, each held by every
#   rank that shares it (tpu-sync's replicated sources, no n-D grid; twice the memory of ``rows`` for 2.4T).
EP_EXPORT_LOCAL_SHARDS_ENV = "VERL_TPU_EP_EXPORT_LOCAL_SHARDS"
EP_LOCAL_ROWS, EP_LOCAL_WHOLE = "rows", "whole"
# * Dense tensors that would be exported whole (all-gathered, or replicated such as q/k/v after torchtitan's fusing
#   state-dict hooks) are exported as this rank's equal dim-0 block when the world size divides their rows.
EXPORT_DENSE_LOCAL_BLOCKS_ENV = "VERL_TPU_EXPORT_DENSE_LOCAL_BLOCKS"
# Height (rows) that a row block of an expert's formatted weight must be a multiple of: the TPU tile height of 8-bit
# dtypes (32; 8 / 16 for 4 / 2-byte dtypes), so the block is a contiguous run of whole tiles on either end.
EP_ROW_BLOCK_ALIGN = 32
# Whether this process already logged its export summary (once, on rank 0, at WARNING so it shows by default).
_summary_logged = False


def env_flag(name: str, default: bool = False) -> bool:
    """Whether environment variable ``name`` is set to a true value (``1`` / ``true`` / ``on`` / ``yes``)."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "on", "yes")


def ep_local_mode(value: Any = None) -> Optional[str]:
    """``EP_LOCAL_ROWS``, ``EP_LOCAL_WHOLE`` or ``None`` (off) for ``value``; ``None`` reads the environment variable.

    ``True`` / ``1`` / ``true`` / ``on`` / ``yes`` / ``rows`` select ``rows``; ``whole`` selects ``whole``.
    """
    if value is None:
        value = os.getenv(EP_EXPORT_LOCAL_SHARDS_ENV, "")
    if isinstance(value, bool):
        return EP_LOCAL_ROWS if value else None
    text = str(value).strip().lower()
    if text in ("1", "true", "on", "yes", EP_LOCAL_ROWS):
        return EP_LOCAL_ROWS
    if text == EP_LOCAL_WHOLE:
        return EP_LOCAL_WHOLE
    if text not in ("", "0", "false", "off", "no"):
        logger.warning(f"{EP_EXPORT_LOCAL_SHARDS_ENV}={value!r} is not 0/1/rows/whole; the EP export gathers")
    return None


@dataclasses.dataclass(frozen=True)
class NdShard:
    """This rank's block of a tensor split into ``mesh_shape[d]`` equal blocks along every dim ``d``.

    ``index`` is the block's row-major position in that grid, which is how tpu-sync's ``global_shard_indices`` index
    the grid of ``VariableMetadataProto.mesh_shape`` (``nd_slice_math.compute_nd_shard_slices``). ``replica`` > 0
    marks a copy of a block that another rank (replica 0) also registers: tpu-sync load-balances such replicated
    sources, and the parity check counts the block once. Not a tuple on purpose: code that unpacks a legacy
    ``(num_shards, shard_index)`` dim-0 shard fails loudly on it.
    """

    mesh_shape: tuple[int, ...]
    index: int
    replica: int = 0

    def __post_init__(self) -> None:
        if not self.mesh_shape or any(int(m) < 1 for m in self.mesh_shape):
            raise ValueError(f"NdShard: invalid mesh_shape {self.mesh_shape}")
        if not 0 <= self.index < self.num_blocks:
            raise ValueError(f"NdShard: index {self.index} outside the {self.num_blocks} blocks of {self.mesh_shape}")
        if self.replica < 0:
            raise ValueError(f"NdShard: negative replica {self.replica}")

    @property
    def num_blocks(self) -> int:
        return math.prod(self.mesh_shape)

    def coords(self) -> tuple[int, ...]:
        """The block's position along every dim."""
        coords, rest = [], self.index
        for size in reversed(self.mesh_shape):
            coords.append(rest % size)
            rest //= size
        return tuple(reversed(coords))

    def global_shape(self, local_shape: Iterable[int]) -> list[int]:
        local = [int(d) for d in local_shape]
        if len(local) != len(self.mesh_shape):
            raise ValueError(f"NdShard: block of rank {len(local)} on a grid of rank {len(self.mesh_shape)}")
        return [d * m for d, m in zip(local, self.mesh_shape, strict=True)]


# The shard of an exported tensor: ``None`` (full), a legacy ``(num_shards, shard_index)`` dim-0 block, or an NdShard.
ExportShard = Optional[tuple[int, int] | NdShard]


@dataclasses.dataclass(frozen=True)
class EpLocalPlan:
    """Which part of an EP expert stack this rank exports (``ep_local_plan``).

    The rank formats experts ``[expert_start, expert_start + num_local)`` (``local_offset`` into its EP rank's local
    stack) and keeps block ``row_part`` of ``row_parts`` equal row blocks of each formatted expert (and the matching
    column block of its scale). With ``replicas`` > 1 (``whole`` mode), ``replicas`` ranks export the same whole
    expert(s) and this rank is copy ``replica``.
    """

    num_experts: int
    expert_start: int
    local_offset: int
    num_local: int
    row_parts: int = 1
    row_part: int = 0
    replicas: int = 1
    replica: int = 0

    def _block(self) -> int:
        return self.expert_start // self.num_local

    def weight_shard(self) -> tuple[int, int] | NdShard:
        """The formatted weight [E, K, N]: expert blocks on dim 0, row blocks on dim 1."""
        num_blocks = self.num_experts // self.num_local
        if self.replicas > 1:
            return NdShard((num_blocks, 1, 1), self._block(), self.replica)
        if self.row_parts == 1:
            return num_blocks, self._block()
        return NdShard((num_blocks, self.row_parts, 1), self._block() * self.row_parts + self.row_part)

    def scale_shard(self) -> tuple[int, int] | NdShard:
        """The scale [E, K / block or 1, N]: expert blocks on dim 0, column blocks on dim 2."""
        num_blocks = self.num_experts // self.num_local
        if self.replicas > 1:
            return NdShard((num_blocks, 1, 1), self._block(), self.replica)
        if self.row_parts == 1:
            return num_blocks, self._block()
        return NdShard((num_blocks, 1, self.row_parts), self._block() * self.row_parts + self.row_part)


def ep_local_plan(
    param: Any,
    kind: str,
    quant: Optional[ExpertWireQuant] = None,
    hf_shape: Optional[Iterable[int]] = None,
    mode: str = EP_LOCAL_ROWS,
) -> tuple[Optional[EpLocalPlan], str]:
    """``(plan, "")`` to export this rank's own part of the EP expert stack ``param``, else ``(None, why)``.

    ``param`` is an expert stack DTensor in HF orientation (``kind="w13"`` [E, 2I, H], ``"w2"`` [E, H, I];
    ``hf_shape`` overrides its shape, e.g. the fused gate/up shape of a separate gate or up stack). Its experts must be
    plain ``Shard(0)`` on exactly one mesh dim (EP, ``ep`` blocks of ``E_l = E / ep`` experts); every other mesh dim
    (efsdp, dp_replicate) may be replicated or shard a non-expert dim, and those ``R`` ranks of an EP rank split its
    ``E_l`` experts among them (all of them gather the EP rank's whole stack first, see ``ep_local_stack``):

    * ``R <= E_l`` (``E_l % R == 0``): ``E_l / R`` whole experts each, a dim-0 block;
    * ``R > E_l`` (``R % E_l == 0``), ``mode="rows"``: each expert's formatted rows (dim 1, the contracting dim) split
      over ``h = R / E_l`` ranks (and its scale's columns), e.g. Qwen3.8-2.4T (512 experts, 1,024 ranks): ``h = 2``,
      w13 [1, 4096, 4096] and w2 [1, 1024, 8192] FP8 blocks (24 MiB per layer and rank instead of 24 GiB). Every rank
      holds a different block, so the blocks tile the formatted tensor once (an n-D tpu-sync grid);
    * ``R > E_l``, ``mode="whole"``: each of the ``h`` ranks exports the whole expert (a dim-0 block that ``h`` ranks
      register: tpu-sync's replicated sources), 48 MiB per layer and rank for 2.4T.

    Static: no communication.
    """
    if not isinstance(param, DTensor) or param.ndim != 3:
        return None, "not a 3-D DTensor"
    mesh = param.device_mesh
    placements = tuple(param.placements)
    if len(placements) != mesh.ndim:
        return None, f"placements {placements} do not match the {mesh.ndim}-D mesh"
    coordinate = mesh.get_coordinate()
    if coordinate is None:
        return None, "this rank is not in the parameter's mesh"
    ep_dims, other_dims = [], []
    for d, placement in enumerate(placements):
        if mesh.size(d) == 1:
            continue
        if isinstance(placement, Shard) and placement.dim == 0:
            ep_dims.append(d)
        elif placement.is_replicate() or isinstance(placement, Shard):
            other_dims.append(d)
        else:
            return None, f"unsupported placement {placement} on mesh dim {d}"
    if len(ep_dims) != 1 or type(placements[ep_dims[0]]) is not Shard:
        return None, f"experts are not plain Shard(0) on exactly one mesh dim ({placements})"
    ep_dim = ep_dims[0]
    ep_size = mesh.size(ep_dim)
    shape = tuple(int(d) for d in (param.shape if hf_shape is None else hf_shape))
    num_experts = shape[0]
    if num_experts % ep_size or int(param.shape[0]) != num_experts:
        return None, f"{num_experts} experts do not split evenly over EP={ep_size}"
    local_experts = num_experts // ep_size
    if int(param.to_local().shape[0]) != local_experts:
        return None, f"local block holds {int(param.to_local().shape[0])} experts, expected {local_experts}"
    group, i_rep = 1, 0
    for d in other_dims:
        group *= mesh.size(d)
        i_rep = i_rep * mesh.size(d) + int(coordinate[d])
    i_ep = int(coordinate[ep_dim])
    if local_experts % group == 0:
        num_local = local_experts // group
        offset = i_rep * num_local
        return EpLocalPlan(num_experts, i_ep * local_experts + offset, offset, num_local), ""
    if group % local_experts:
        return None, f"{group} ranks per EP rank do not divide or split its {local_experts} experts"
    row_parts = group // local_experts
    offset = i_rep // row_parts
    if mode == EP_LOCAL_WHOLE:
        plan = EpLocalPlan(
            num_experts, i_ep * local_experts + offset, offset, 1, replicas=row_parts, replica=i_rep % row_parts
        )
        return plan, ""
    weight_shape, scale_shape = ep_formatted_shapes(kind, shape, quant)
    rows, cols = weight_shape[1], (scale_shape or weight_shape)[2]
    if rows % row_parts or (rows // row_parts) % EP_ROW_BLOCK_ALIGN:
        return None, f"formatted rows {rows} do not split into {row_parts} blocks of a multiple of {EP_ROW_BLOCK_ALIGN}"
    if scale_shape is not None and cols % row_parts:
        return None, f"scale columns {cols} do not split into {row_parts} blocks"
    return (
        EpLocalPlan(num_experts, i_ep * local_experts + offset, offset, 1, row_parts, i_rep % row_parts),
        "",
    )


def ep_local_target_placements(param: DTensor) -> tuple[Any, ...]:
    """``param``'s placements with every non-expert mesh dim replicated: its EP rank's whole stack on every rank."""
    mesh = param.device_mesh
    return tuple(
        p if mesh.size(d) == 1 or (isinstance(p, Shard) and p.dim == 0) else Replicate()
        for d, p in enumerate(param.placements)
    )


def ep_local_stack(param: DTensor, plan: EpLocalPlan) -> torch.Tensor:
    """This rank's experts of ``plan`` (a view of its EP rank's whole local stack, gathered over the other dims).

    A collective over every non-expert mesh dim that shards a non-expert dim (e.g. torchtitan's efsdp ``Shard(1)``),
    so every rank of the mesh must call it for the same parameter; a no-op when they are replicated (e.g. the gate_up
    that Qwen3.5's state-dict adapter fused, which its concatenation already gathered).
    """
    target = ep_local_target_placements(param)
    if target == tuple(param.placements):
        stack = param.to_local()
    else:
        stack = param.redistribute(param.device_mesh, target).to_local()
    return stack.narrow(0, plan.local_offset, plan.num_local)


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
      ``VERL_TPU_EXPORT_DENSE_LOCAL_BLOCKS=1`` exports such tensors as this rank's dim-0 block when the world size
      divides their rows (``TrainerWeights._dense_block``).
    * **Uneven dim-0 cuts**: ``None``, gathered. torch gives the remainder rows to the leading ranks, which is not
      the equal-block layout tpu-sync assumes.
    * **FSDP x TP, HSDP** (2-D meshes) and other ``_StridedShard`` layouts: ``None``, gathered. TODO: register these
      as n-D blocks (``mesh_shape`` / ``global_shard_indices`` per dimension) once tpu-sync is confirmed to describe
      them.
    * **Expert stacks** (torchtitan's fused ``[E, ...]`` MoE weights): with an ``expert_stack_wire`` hook (Qwen3 MoE,
      ``rollout.qwen3_moe_layout``), ``local_shards()`` sends each stack as one 3-D tensor. An FSDP/EP ``Shard(0)``
      of whole experts, as this function recognizes it, is a dim-0 block of it and is exported locally. Any other
      layout of the stack (e.g. torchtitan's dim-1 expert sharding when the FSDP degree exceeds the expert count, or
      an uneven expert split) is gathered first, unless ``VERL_TPU_EP_EXPORT_LOCAL_SHARDS=1`` exports this rank's own
      block of it (``ep_local_plan``). Without the hook, stacks are gathered and split into one HF tensor per expert.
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


def _truly_sharded(param: Any) -> bool:
    """True if ``param`` is a DTensor that shards some dim over a mesh dim of more than one rank."""
    return isinstance(param, DTensor) and any(
        isinstance(p, Shard) and param.device_mesh.size(d) > 1 for d, p in enumerate(param.placements)
    )


def _world_grid() -> Optional[tuple[int, int]]:
    """``(world_size, rank)`` of the default process group, or ``None`` without one."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return None
    return torch.distributed.get_world_size(), torch.distributed.get_rank()


def _bf16_on(tensor: torch.Tensor, device: Any) -> torch.Tensor:
    """A bf16 copy of ``tensor`` on ``device`` that never aliases the trainer's parameter storage."""
    out = tensor.to(device, dtype=torch.bfloat16, non_blocking=True)
    if out is tensor or out._base is not None:
        # Already bf16 on the device (or a view): .to() returned the parameter/view itself. The receiver reads the
        # exported tensor as a standalone buffer after the export returns, so it must own its storage and not change
        # under a later optimizer step.
        out = out.clone()
    return out


def _owned(tensor: torch.Tensor, aliases_param: bool) -> torch.Tensor:
    """``tensor``, or a copy of it if it may alias the parameter or is a view into a larger buffer.

    The exported tensors are bound to tpu-sync as whole buffers, read after the export returns. With bf16 parameters
    (``engine_kwargs.tpu.param_dtype``), the bf16 cast is a no-op: a replicated parameter's ``full_tensor()`` is then
    the parameter itself, or a view of it (e.g. Qwen3.5's q / k / v rows of the fused ``in_proj_qkv``), which
    tpu-sync rejects and a later optimizer step would mutate.
    """
    return tensor.clone() if aliases_param or tensor._base is not None else tensor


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

    Opt-in memory-lean ``local_shards()`` modes (keyword arguments; ``None`` reads the environment variable):

    * ``ep_local_shards`` (``VERL_TPU_EP_EXPORT_LOCAL_SHARDS=1`` / ``rows``, or ``whole``): an EP expert stack that is
      not a whole-expert dim-0 block is exported as this rank's own block of the formatted tensor (``ep_local_plan``;
      ``shard`` a dim-0 block or an ``NdShard``) instead of all-gathering every expert on every rank. Falls back to
      the gather (with a warning) when the layout does not split evenly.
    * ``dense_local_blocks`` (``VERL_TPU_EXPORT_DENSE_LOCAL_BLOCKS=1``): a 2-D dense DTensor that would be exported
      whole (gathered, or replicated) is exported as this rank's dim-0 block ``(world, rank)`` when the world size
      divides its rows and its rows are a multiple of 128 long (``dense_block_grid`` overrides ``(world, rank)``, for
      tests), and a gathered tensor is not copied a second time.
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
        ep_local_shards: Optional[bool | str] = None,
        dense_local_blocks: Optional[bool] = None,
        dense_block_grid: Optional[tuple[int, int]] = None,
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
        self._ep_local: Optional[str] = ep_local_mode(ep_local_shards)
        dense_blocks = env_flag(EXPORT_DENSE_LOCAL_BLOCKS_ENV) if dense_local_blocks is None else dense_local_blocks
        self._dense_grid: Optional[tuple[int, int]] = (dense_block_grid or _world_grid()) if dense_blocks else None
        self._iter: Optional[Iterator[tuple[str, torch.Tensor]]] = None
        self._exported = False

    @property
    def needs_moe_quant_probe(self) -> bool:
        """Whether ``send_weights`` should consult the rollout's ``describe_vllm_params`` for MoE quantization."""
        return bool(getattr(self, "_rollout_ep", False)) and getattr(self, "_rollout_fp8_moe", None) is not False

    @property
    def may_export_nd_blocks(self) -> bool:
        """Whether ``local_shards()`` may yield ``NdShard`` grids with several sharded dims (``ep_local_shards=rows``).

        ``send_weights`` then checks once that the installed tpu-sync places them (``tpu_sync_api.nd_block_support``).
        """
        return getattr(self, "_ep_local", None) == EP_LOCAL_ROWS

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

    def local_shards(self) -> Iterator[tuple[str, torch.Tensor, ExportShard]]:
        """Yields ``(hf_name, tensor, shard)``; see the class docstring."""
        return self._export(local=True)

    def _materialize_for_ep(
        self,
        name: str,
        param: Any,
        counts: dict[str, int],
        kind: Optional[str] = None,
        hf_shape: Optional[tuple[int, ...]] = None,
    ) -> tuple[torch.Tensor, ExportShard | EpLocalPlan]:
        """Resolves ``param`` to a plain tensor (rank-local when dim-0 sharded, else gathered in bf16) + shard.

        With ``ep_local_shards`` and the expert ``kind`` (``"w13"`` / ``"w2"``), a layout that ``ep_local_plan`` can
        split returns this rank's experts (bf16) and the ``EpLocalPlan`` instead of the gathered stack.
        """
        if not isinstance(param, DTensor):
            counts["replicated"] += 1
            return param.to(self._device, non_blocking=True), None
        shard = fsdp_dim0_shard(param)
        if shard is not None:
            counts["local"] += 1
            return param.to_local().to(self._device, non_blocking=True), shard
        kind_of_export = "replicated" if _is_replicated(param) else "gathered"
        if self._ep_local and kind is not None and kind_of_export == "gathered":
            plan, why = ep_local_plan(param, kind, self._moe_wire_quant, hf_shape, mode=self._ep_local)
            if plan is not None:
                counts["ep_local"] += 1
                logger.debug(
                    f"{name}: EP local export of experts [{plan.expert_start}, {plan.expert_start + plan.num_local}) "
                    f"of {plan.num_experts}, row block {plan.row_part} of {plan.row_parts}, copy {plan.replica} of "
                    f"{plan.replicas} (placements={param.placements}, local={tuple(param.to_local().shape)})"
                )
                if ep_local_target_placements(param) != tuple(param.placements):
                    # Gathered over efsdp below: halve that all-gather for FP32 parameters.
                    param = param.to(self._device, dtype=torch.bfloat16, non_blocking=True)
                experts = ep_local_stack(param, plan).to(self._device, dtype=torch.bfloat16, non_blocking=True)
                return experts, plan
            logger.warning(f"{name}: {EP_EXPORT_LOCAL_SHARDS_ENV} is on but the stack is all-gathered: {why}")
        counts[kind_of_export] += 1
        if kind_of_export == "gathered":
            logger.info(
                f"{name}: all-gathered before EP export (mesh ndim={param.device_mesh.ndim}, "
                f"placements={param.placements}, shape={tuple(param.shape)}, local={tuple(param.to_local().shape)})"
            )
        return param.to(self._device, dtype=torch.bfloat16, non_blocking=True).full_tensor(), None

    def _format_ep_tensor(
        self, prefix: str, ep: Any, raw: torch.Tensor, shard: ExportShard | EpLocalPlan
    ) -> list[tuple[str, torch.Tensor, ExportShard]]:
        """The ``(name, tensor, shard)`` of the formatted (FP8 or bf16) EP expert weight and of its scale."""
        quant = self._moe_wire_quant
        # Always round to bf16 before FP8 quantization so rollout matches the trainer's bf16 forward pass.
        # Under FP32 master weights, bf16-initialized values sitting on or near FP8 rounding midpoints can be
        # flipped coherently in the gradient direction by sub-bf16 Adam steps (~5e-7) if quantized from raw FP32.
        base = raw.to(torch.bfloat16)
        if isinstance(shard, EpLocalPlan):
            formatted, scale = format_ep_expert_weight(
                base, ep.kind, quant, row_parts=shard.row_parts, row_part=shard.row_part
            )
            weight_shard, scale_shard = shard.weight_shard(), shard.scale_shard()
        else:
            formatted, scale = format_ep_expert_weight(base, ep.kind, quant)
            weight_shard = scale_shard = shard
        del base
        out: list[tuple[str, torch.Tensor, ExportShard]] = [(prefix + ep.ep, formatted, weight_shard)]
        if scale is not None:
            out.append((prefix + ep.scale, scale, scale_shard))
        return out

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
                # Only the chunk keeps the stashed expert stacks, so each one is freed once exported.
                del ep_stashed
            names_per_param = Counter(id(p) for p in chunk.values())
            for name in list(chunk.keys()):
                # Popped into the yielded tuple only: this frame holds no reference while the consumer exports it.
                num_names = names_per_param[id(chunk[name])]
                yield name, chunk.pop(name), num_names

    def _export(self, local: bool) -> Iterator[tuple[str, torch.Tensor, ExportShard]]:
        if self._exported:
            raise RuntimeError("TrainerWeights can only be exported once; call get_per_tensor_param() again")
        self._exported = True
        device = self._device
        # A parameter reachable under several names (tied input embedding and LM head) is exported once.
        # The entries keep their parameter referenced, so its id is not reused while it is a key.
        exported: dict[int, tuple[torch.Tensor, ExportShard, Any]] = {}
        counts = {"local": 0, "replicated": 0, "gathered": 0, "ep_local": 0, "sliced": 0}
        for name, param, num_names in self._dense_items(local):
            if local and name.startswith("__ep__:"):
                orig_name = name.removeprefix("__ep__:")
                ep, raw_param = param
                prefix = orig_name[: -len(ep.hf)]
                plain, shard = self._materialize_for_ep(orig_name, raw_param, counts, kind=ep.kind)
                del raw_param, param
                items = self._format_ep_tensor(prefix, ep, plain, shard)
                # Free the (possibly gathered) input before the consumer moves on to the next tensor.
                del plain
                yield from items
                del items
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
        # experts, so fsdp_dim0_shard does not recognize it and it is gathered (unless ep_local_shards).
        ep_stack_groups: dict[str, dict[str, tuple[torch.Tensor, ExportShard | EpLocalPlan]]] = {}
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
                stack_shape = tuple(int(d) for d in stack.shape)
                if proj == "down_proj":
                    ep_kind, hf_shape = "w2", stack_shape
                else:
                    # gate / up are halves of the fused w13 [E, 2I, H] that the row blocks are planned on.
                    ep_kind, hf_shape = "w13", (stack_shape[0], 2 * stack_shape[1], stack_shape[2])
                plain, shard = self._materialize_for_ep(wire, stack, counts, kind=ep_kind, hf_shape=hf_shape)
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
                    items = self._format_ep_tensor(layer_prefix, EP_EXPERT_TENSORS[0], gate_up, gs)
                    del gate_up
                    yield from items
                    items = self._format_ep_tensor(layer_prefix, EP_EXPERT_TENSORS[1], down, ds)
                    del down
                    yield from items
                    del items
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
            summary = (
                f"Weight export: {counts['local']} local shards, {counts['replicated']} replicated tensors (fused "
                f"q/k/v are all-gathered inside torchtitan's state_dict()), {counts['gathered']} all-gathered here, "
                f"{counts['ep_local']} EP expert stacks exported as rank blocks ({EP_EXPORT_LOCAL_SHARDS_ENV}="
                f"{self._ep_local or 0}), {counts['sliced']} whole tensors exported as rank blocks "
                f"({EXPORT_DENSE_LOCAL_BLOCKS_ENV}={int(self._dense_grid is not None)})"
            )
            logger.info(summary)
            global _summary_logged
            grid = _world_grid()
            if (self._ep_local or self._dense_grid is not None) and not _summary_logged and (grid or (1, 0))[1] == 0:
                # Once per process, on rank 0, visible at the default log level: which export mode ran.
                _summary_logged = True
                logger.warning(summary)

    def _dense_block(self, param: Any) -> Optional[tuple[int, int, tuple[int, int]]]:
        """``(row_start, rows, (world, rank))`` of this rank's dim-0 block of a whole-exported ``param``, or ``None``.

        Only with ``dense_local_blocks``, for 2-D DTensors (the same full value on every rank) whose rows the world size
        divides and whose rows are a multiple of 128 elements long (the TPU lane width: tiny trailing dims, such as the
        depthwise convolutions' [C, 1, 4], stay whole, like the 1-D tensors whose small blocks tpu-sync mis-delivered).
        Every rank holds a different block, so the blocks tile the tensor once, and tpu-sync places them like any local
        FSDP shard.
        """
        if self._dense_grid is None or not isinstance(param, DTensor) or param.ndim != 2 or int(param.shape[1]) % 128:
            return None
        world, rank = self._dense_grid
        rows = int(param.shape[0])
        if world <= 1 or rows % world:
            return None
        per_rank = rows // world
        return rank * per_rank, per_rank, (world, rank)

    def _export_tensor(self, name: str, param: Any, local: bool) -> tuple[torch.Tensor, ExportShard, str]:
        """``(tensor, shard, kind)`` of one dense weight (or whole expert stack) exported as ``name``.

        With ``local``, an FSDP/EP ``Shard(0)`` block (``fsdp_dim0_shard``) is exported as is (``kind`` ``"local"``,
        ``shard`` its ``(num_shards, shard_index)``); every other sharded layout is gathered (``"gathered"``, logged);
        a replicated or plain tensor is sent full (``"replicated"``). Without ``local``, everything is gathered. With
        ``dense_local_blocks`` a gathered or replicated tensor may be cut to this rank's block (``"sliced"``).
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
        block = self._dense_block(param) if local else None
        if block is not None:
            start, rows, block_shard = block
            # A replicated DTensor's local tensor is the whole value: cut it without a gather.
            whole = param.to_local() if kind == "replicated" else param.to(self._device, dtype=wire_dtype).full_tensor()
            piece = whole.narrow(0, start, rows)
            del whole
            out = piece.to(self._device, dtype=wire_dtype, non_blocking=True)
            if out is piece or out._base is not None:
                out = out.clone()
            return out, block_shard, "sliced"
        if local and kind == "gathered":
            logger.info(
                f"{name}: all-gathered for the weight sync (mesh ndim={param.device_mesh.ndim}, "
                f"placements={param.placements}, shape={tuple(param.shape)}, local={tuple(param.to_local().shape)})"
            )
        converted = param.to(self._device, dtype=wire_dtype, non_blocking=True)
        aliases = converted is param
        if aliases and self._dense_grid is not None and kind == "gathered" and _truly_sharded(param):
            # full_tensor() of a sharded DTensor is a fresh all-gather output: no second (model-sized) copy.
            aliases = False
        return _owned(converted.full_tensor(), aliases_param=aliases), None, kind
