# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Every TPU-specific option of the plugin: options that verl's own (GPU) config has no field for.

Each option lives in the verl config, in the per-backend ``engine_kwargs`` dict of the component it configures,
the same channel verl uses for its own backends:

* TorchTitan engine: ``actor_rollout_ref.{actor,ref}.torchtitan.engine_kwargs.tpu.*`` -> ``TPUEngineOptions``.
  verl's ``TorchtitanEngineConfig`` has no ``engine_kwargs`` field yet; the platform adds it
  (``engines.tpu_utils.extend_torchtitan_engine_config``)::

      +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.use_splash_attention=True
      +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.tpu_eager_mode=DEFER_AND_FUSE

* ``tpu-sync`` weight sync: ``actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.tpu-sync.*`` ->
  ``TPUSyncOptions``. verl passes these kwargs to the checkpoint engine's constructor; the driver reads the same
  entry of the config::

      +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.tpu-sync.parallelism=8

* vLLM rollout: no TPU-only options. ``actor_rollout_ref.rollout.engine_kwargs.vllm`` goes to vLLM as is.

The config reaches every worker through verl, so nothing needs to be forwarded through the environment. Both
parsers reject unknown keys and values of the wrong type, so a typo fails loudly. For compatibility the older
channels are still read, each with a one-time deprecation warning: the top-level ``torchtitan.<option>`` fields,
and the ``VERL_TPU_*`` / ``VERL_TPU_SYNC_RELEASE_BUFFERS`` environment variables (which still take precedence over the
config, as before).

Process-wide settings that are not part of any verl config stay environment variables, forwarded to every worker by
the platform: the libtpu / XLA flags (``LIBTPU_INIT_ARGS``, ``XLA_FLAGS``), ``VERL_TPU_CHIPS_PER_HOST``
(``tpu_chips_per_host_override``) and the in-process rollout's switch ``VERL_TPU_ROLLOUT_INPROC``
(``inproc_rollout_enabled``).
"""

from __future__ import annotations

import dataclasses
import logging
import math
import os
from collections.abc import Iterable, Mapping
from typing import Any, Optional

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# Key of the TPU options in ``TorchtitanEngineConfig.engine_kwargs``.
TPU_ENGINE_KWARGS_KEY = "tpu"
# Parallel transfer streams per worker, unless engine_kwargs.tpu-sync.parallelism overrides it.
TPU_SYNC_DEFAULT_PARALLELISM = 8
# Consecutive tensors per transfer stage of the controller, unless engine_kwargs.tpu-sync.group_size overrides it.
TPU_SYNC_DEFAULT_GROUP_SIZE = 16
# Chunk sizes of TorchTitan's fused conv1d + GatedDeltaNet override (engine_kwargs.tpu.gdn_fused_chunk_size).
GDN_FUSED_CHUNK_SIZES = (64, 128)

_warned: set[str] = set()


def _warn_once(key: str, message: str, level: int = logging.WARNING) -> None:
    if key not in _warned:
        _warned.add(key)
        logger.log(level, message)


def _to_plain_dict(value: Any) -> Any:
    """Recursively converts mappings and iterables into plain dicts and lists."""
    if isinstance(value, Mapping):
        return {str(k): _to_plain_dict(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        return [_to_plain_dict(v) for v in value]
    return value


class _IntTuple:
    """Parses a comma-separated string or iterable of positive integers into a sorted unique tuple."""

    @staticmethod
    def parse(value: Any) -> tuple[int, ...]:
        if isinstance(value, str):
            parts = [p.strip() for p in value.replace(" ", ",").split(",") if p.strip()]
        elif isinstance(value, Iterable) and not isinstance(value, Mapping | bytes | bytearray):
            parts = list(value)
        else:
            raise ValueError(value)
        if not parts:
            raise ValueError(value)
        parsed: list[int] = []
        for item in parts:
            if isinstance(item, bool):
                raise ValueError(value)
            n = int(item)
            if n <= 0:
                raise ValueError(value)
            parsed.append(n)
        return tuple(sorted(set(parsed)))


def _parse(name: str, kind: type, value: Any, source: str, label: str = "TPU") -> Any:
    """Converts ``value`` (a config value or an environment string) to ``kind``; ``None`` / ``""`` is unset."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return None
    try:
        if kind is dict:
            if isinstance(value, Mapping):
                return _to_plain_dict(value)
            raise ValueError(f"expected a mapping, got {type(value).__name__}")
        if hasattr(kind, "parse"):
            return kind.parse(value)
        if kind is bool:
            if isinstance(value, bool):
                return value
            lowered = str(value).lower()
            if lowered in ("1", "true", "yes", "on"):
                return True
            if lowered in ("0", "false", "no", "off"):
                return False
            raise ValueError(value)
        if kind is int:
            if isinstance(value, bool):
                raise ValueError(value)
            parsed = int(value)
            if parsed <= 0:
                raise ValueError(value)
            return parsed
        if kind is float:
            if isinstance(value, bool):
                raise ValueError(value)
            parsed_float = float(value)
            if not math.isfinite(parsed_float) or parsed_float <= 0:
                raise ValueError(value)
            return parsed_float
        # Strings are passed through; e.g. tpu_eager_mode="NONE" explicitly disables the eager mode.
        return str(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid {label} option {name}={value!r} from {source}") from e


def _parse_section(
    raw: Optional[Mapping[str, Any]], kinds: Mapping[str, type], source: str, label: str
) -> dict[str, Any]:
    """Parses one ``engine_kwargs`` section; raises on unknown keys."""
    raw = dict(raw or {})
    unknown = sorted(set(raw) - set(kinds))
    if unknown:
        raise ValueError(f"Unknown {label} option(s) {unknown} in {source}; supported: {sorted(kinds)}")
    return {name: _parse(name, kinds[name], value, source, label) for name, value in raw.items()}


def _apply_legacy_env(
    values: dict[str, Any], kinds: Mapping[str, type], env_vars: Mapping[str, str], target: str
) -> None:
    """Applies the deprecated environment variables over ``values``, warning once per variable."""
    for name, env_name in env_vars.items():
        raw_env = os.environ.get(env_name)
        env = _parse(name, kinds[name], raw_env, env_name)
        if env is not None:
            _warn_once(
                f"env:{env_name}",
                f"{env_name}={raw_env!r} overrides the config and is deprecated; set {target}.{name} instead.",
            )
            values[name] = env


# ---------------------------------------------------------------------------------------------------------------
# TorchTitan engine: actor_rollout_ref.{actor,ref}.torchtitan.engine_kwargs.tpu
# ---------------------------------------------------------------------------------------------------------------


class BlockSizeTriple:
    """Values of ``engine_kwargs.tpu.lce_fwd_block_sizes``: three positive ints ``(b, h, v)``.

    Accepts a list / tuple of three ints or a ``"b,h,v"`` string (e.g. from an environment variable in a recipe).
    """

    @classmethod
    def parse(cls, value: Any) -> tuple[int, int, int]:
        if isinstance(value, Mapping):
            raise ValueError(value)
        parts = value.split(",") if isinstance(value, str) else list(value)
        if len(parts) != 3:
            raise ValueError(value)
        sizes: list[int] = []
        for part in parts:
            size = int(part.strip()) if isinstance(part, str) else part
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                raise ValueError(value)
            sizes.append(size)
        return (sizes[0], sizes[1], sizes[2])


@dataclasses.dataclass(frozen=True)
class TPUEngineOptions:
    """TPU options of the TorchTitan engine. ``None`` means "use the default derived from the rest of the config".

    Attributes:
        use_splash_attention: Use the Pallas splash attention kernel (default: ``use_torch_compile`` or
            ``context_parallel_size > 1``).
        use_simple_fsdp: Shard with SimpleFSDP (default: ``use_torch_compile`` when PP is 1).
        use_fused_linear_cross_entropy: Compute log-probs with Tokamax's fused linear + softmax + cross-entropy
            Pallas kernel, without materializing the ``[tokens, vocab]`` logits (default: on for MoE models, where
            it is required and the engine raises if it cannot be used; else ``use_torch_compile`` when TP is 1).
        fuse_qkv: Fuse attention Q/K/V projections in the model (default: ``True``; ``False`` avoids
            the FSDP all-gather inside ``FusedQKVLinear._split_qkv_on_save`` during ``state_dict()``).
        tpu_eager_mode: ``torch_tpu`` eager mode, ``DEFER_AND_FUSE`` or ``DEFER_NEVER``
            (default: ``DEFER_AND_FUSE`` with ``use_torch_compile``).
        context_parallel_strategy: Context-parallel attention strategy when ``context_parallel_size > 1``:
            ``all_gather`` (load-balanced KV all-gather with Splash Attention, default) or ``ulysses`` (all-to-all).
        context_parallel_gdn_strategy: How the context-parallel GatedDeltaNet (Qwen3.5) moves its inputs between
            the token and head layouts: ``all_to_all`` or ``allgather_reducescatter`` (default: unset, torchtitan's
            ``GatedDeltaNetContextParallelTransform`` default). Passed to the transform as ``strategy``; needs
            ``context_parallel_size > 1``, a model with GatedDeltaNet layers, and a torchtitan whose transform has
            that field (an older one is rejected when this is set). A performance A/B option, independent of
            ``context_parallel_strategy``.
        context_parallel_gdn_reduce_dtype: dtype of both the forward ``out_proj`` reduce-scatter and the backward
            input-gradient reduce-scatter under ``context_parallel_gdn_strategy='allgather_reducescatter'``,
            ``float32`` or ``bfloat16`` (default: unset, the transform's default). Passed as ``reduce_dtype``, with
            the same torchtitan requirement; rejected under ``all_to_all``, when ``context_parallel_size <= 1``, or
            on models without GatedDeltaNet layers.
        optim_impl: torchtitan optimizer implementation (default: ``fused``, ``for-loop`` with TP).
        seq_bucket_size: Packed sequence length bucket in tokens (default: ``pad_to_length_bucket`` when
            ``pad_to_length`` is set, else 256).
        model_kernels: Optional torchtitan TPU kernels of the model (``engines.tpu_model_kernels``): ``auto``
            (default: what the installed torchtitan provides), ``none``, ``all``, or a comma-separated subset.
        ep_capacity_factor: With ``expert_parallel_size > 1``, cap each EP rank's expert rows at this multiple of its
            balanced routed rows (torchtitan's ``TpuAllToAllTokenDispatcher``; routes past the cap are dropped).
            Default: unset, dropless buffers, which matches the dropless vLLM rollout.
        qwen3_pallas_experts: Legacy Qwen3-30B-A3B flag; Pallas is required, so ``False`` is rejected.
        moe_paired_gemm: Legacy Qwen3-30B-A3B alias used only when ``moe_paired_grouped_mm`` is unset.
        mixed_precision_param: TorchTitan mixed-precision parameter dtype, ``bfloat16`` or ``float32``;
            unset preserves its default and FP32 master parameters.
        fp32_logits: Preserve FP32 LM-head accumulators with BF16 operands (satisfied automatically at
            ``temperature == 1.0`` when ``use_fused_linear_cross_entropy`` is active, and also enables FP32
            accumulation in the fused path's entropy helpers; patches the eager LM head otherwise). With
            ``temperature != 1.0``, the fused kernel rounds ``hidden / temperature`` to BF16 before the matmul,
            so its log-probs are less precise than the eager FP32 head (~2e-2 max ``|Δlogp|`` at temperature
            0.7 on TPU v7x vs. ~1e-5 at 1.0); set ``use_fused_linear_cross_entropy=False`` if that matters and
            the ``[tokens, vocab]`` logits fit. ``False`` requests materialized BF16 logits: it needs an explicit
            ``use_fused_linear_cross_entropy=False`` on models that require fused log-probs (Qwen3 MoE), is
            rejected under ``trainer_mode=graph_trainer``, and otherwise turns off the automatic
            ``use_torch_compile`` fused default (e.g. Qwen3.5) with a warning.
        rollout_expert_parallel: Export MoE experts in vLLM's expert-parallel layout so the rollout receives
            them straight into its expert weights with no HBM staging copy (default: ``False``, see
            ``rollout/moe_weights.py``; supported by Qwen3.5 and Qwen3 MoE). Temporary for large MoEs whose expert
            shard cannot afford a second HBM staging copy alongside weights + KV cache (e.g. Qwen3.5-397B-A17B); remove
            once ``tpu-sync`` stages on host DRAM and H2Ds directly into vLLM weights (the default ``False`` path
            already supports vLLM EP).
        rollout_fp8_moe: Trainer-side expert quantization for ``rollout_expert_parallel`` when the rollout runs
            vllm-torchtpu's quantized MoE (e.g. ``QUANTIZE_ON_LOAD_PREFIXES=experts`` with
            ``VLLM_RAY_EXTRA_ENV_VARS_TO_COPY=QUANTIZE_ON_LOAD_PREFIXES``). Unset (default): when
            ``rollout_expert_parallel=True`` and the rollout reports quantized MoE via ``describe_vllm_params``, the
            trainer automatically quantizes each expert stack in the rollout's ``(quant_dtype, block_size)`` format and
            sends quantized weights (received zero-copy into ``w13_weight`` / ``w2_weight``) plus FP32 scales (copied
            into ``w*_weight_scale_inv``), halving expert wire bytes and avoiding a bf16 staging copy. ``True`` forces
            trainer-side quantization (and implies ``rollout_expert_parallel=True`` when unset); ``False`` disables
            trainer-side quantization.
        param_dtype: Storage dtype of the trained parameters, their gradients and (with the default AdamW) the
            optimizer states: ``float32`` (default) or ``bfloat16``. ``bfloat16`` halves the parameter and gradient
            memory (pure bf16 training, no fp32 master), e.g. for models whose fp32 training state does not fit.
        optimizer_host_offload: Keep the optimizer states in host memory (default: ``False``). Unlike verl's
            ``optimizer_offload``, the whole state never has to fit on the device. With ``fp32_master=True`` and
            ``AdamW``, FP32 masters and moments stay resident on CPU and step with CPU ``fused=True`` ``AdamW`` while
            pipelining pinned ``bfloat16`` gradient D2H and stepped-weight H2D one parameter chunk at a time.
        fp32_master: With ``param_dtype=bfloat16``, the optimizer steps FP32 master weights with FP32 AdamW states
            and casts the result into the bf16 parameters (default: ``False``). Without it, bf16 weights absorb no
            update smaller than half a bf16 ulp (lr 1e-6 updates mostly round to zero). With
            ``optimizer_host_offload`` the masters stay resident in host memory with the optimizer states.
        ep_transport: EP token transport of torchtitan's ``TpuAllToAllTokenDispatcher`` when
            ``expert_parallel_size > 1``: ``auto`` (default: ``ring_of_experts`` when ``expert_parallel_size <=
            num_experts_per_tok``, else ``ragged_all_to_all``), ``ring_of_experts`` (all-gather tokens, Pallas
            gather / reduce, reduce-scatter) or ``ragged_all_to_all`` (send each routed token to its expert's rank,
            static-shape buffers).
        enable_tpu_topo_mesh: Preserve the physical 3D ICI torus ``(x, y, z)`` rank order in torchtitan's device
            mesh (``ParallelismConfig.enable_tpu_topo_mesh``; default: ``False``). Needs a torch whose ``DeviceMesh``
            takes ``preserve_rank_order`` (torch >= 2.15).
        ep_token_chunks: With ``expert_parallel_size > 1``, pipeline each MoE layer's dispatch -> experts -> combine
            over this many token chunks (torchtitan's ``TpuRoutedExperts``), overlapping one chunk's expert matmuls
            with the next chunk's EP collectives (default: unset, no chunking).
        ep_paired_grouped_mm: With ``expert_parallel_size > 1``, keep the paired (w1 + w3) Pallas grouped matmul
            (default: ``False``, unpaired under EP).
        ac_save_splash_and_routing: When ``True`` and activation checkpointing is enabled, use a TPU ``SelectiveAC``
            policy that saves only Pallas ``SplashAttention`` forward outputs (``(out, lse)``) and MoE router
            ``aten.topk`` assignments while recomputing all projections, norms, GatedDeltaNet recurrences and MoE
            collectives/matmuls (matching TorchTitan's ``tpu_selective`` ``("moe.routing",
            "attention.inner_attention")`` benchmark memory policy).
        static_micro_batch_len: Pad every packed micro-batch to at least this many tokens (rounded up to the
            sequence bucket), e.g. the ``use_dynamic_bsz`` token budget, so the trainer compiles one sequence shape
            instead of one per length bucket it meets (default: unset, off). When ``gdn_auto_row_slot_len`` is set,
            must be ``>= gdn_auto_row_slot_len`` and divisible by ``gdn_auto_row_slot_len``.
        static_max_response_len: Pad every micro-batch's response-length bucket to at least this many tokens (e.g.
            ``max_response_length``), so response-shaped tensors also keep one shape (default: unset, off).
        loss_row_bucketing: Pad the PPO loss inputs of every micro-batch with fully masked rows up to a common row
            count (``tpu_padded_num_seqs``: the most sequences in any micro-batch of the mini-batch on any rank,
            rounded up to a power of two), so the loss programs do not recompile whenever ``use_dynamic_bsz`` changes
            the number of sequences per micro-batch (default: ``True``). Applied only with verl's ``ppo_loss`` and a
            policy loss that ignores fully masked rows (``losses.loss_inputs.loss_rows_can_be_padded``); ``geo_mean``,
            ``bypass_mode`` and custom ``register_policy_loss`` losses keep the exact row count. ``False`` turns it off.
        static_micro_batch_num_seqs: With ``loss_row_bucketing``, pad the PPO loss inputs to at least this many rows
            (e.g. the largest number of sequences a micro-batch can hold), so the loss keeps one row shape
            (default: unset, the power-of-two bucket only).
        splash_max_block_size: Largest Splash attention block size, a power of two >= 128 (default: ``512``,
            torchtitan's). Long packed micro-batches run faster with ``1024``.
        splash_attention: Fields of TorchTitan's ``SplashAttentionKernelConfig`` (``tpu_job_config.py``) that tune the
            ``SplashAttention`` modules the engine installs, e.g. ``{sa_use_tokamax: true, sa_max_block: 2048}``
            (default: unset, TorchTitan's defaults). The engine builds ``SplashAttentionKernelConfig(**cfg)`` and
            passes ``workarounds.splash_knobs_from_config(...)`` as ``SplashAttention(knobs=...)``. Only the fields
            ``splash_knobs_from_config`` reads are accepted (``engines.tpu_utils.SPLASH_KNOB_FIELDS``); unknown
            fields and fields the engine's ``SplashAttention`` would ignore raise. Needs ``use_splash_attention``
            and a TorchTitan whose ``SplashAttention`` takes ``knobs`` (``google-pytorch/torchtitan#281``).
        mixed_precision_reduce: dtype of the FSDP gradient reduce-scatter, ``float32`` (default, torchtitan's) or
            ``bfloat16`` (half the traffic; a performance A/B option).
        moe_paired_grouped_mm: Qwen3 MoE: run the W1/W3 expert projections with torchtitan's paired Pallas grouped
            matmul, sharing the routed-token loads (default: ``False``).
        moe_native_weight_layout: Qwen3 MoE: store the expert weights in the kernel-native ``(E, K, N)`` layout;
            ``state_dict()`` / ``load_state_dict()`` still use the canonical layout and names (default: ``False``).
        moe_reuse_inverse_perm: TPU MoE (EP=1 combine): carry the dispatch's inverse permutation to the combine
            instead of recomputing it (``reuse_inverse_perm`` of TorchTitan's ``tpu_moe_dispatch_options`` override,
            ``google-pytorch/torchtitan#282``; default: unset, off).
        moe_bf16_combine: TPU MoE (EP=1 combine): sum the top-k routes in BF16 (``bf16_combine`` of the same
            override; default: unset, off).
        moe_router_vpu_gather_bwd: TPU MoE router: scatter-free VPU backward for the router's gather (TorchTitan's
            ``tpu_moe_router_vpu_gather_bwd`` override, ``google-pytorch/torchtitan#282``; default: unset, off).
        moe_paired_fused_dinput: TPU MoE with the paired Pallas grouped matmul: fuse the W1/W3 input gradients into
            one kernel (TorchTitan's ``paired_grouped_mm_fused_dinput`` override, ``google-pytorch/torchtitan#283``;
            default: unset, off).
        lce_fwd_block_sizes: Forward ``(b, h, v)`` tiles of the fused linear cross-entropy log-prob kernel, as a list
            of three positive ints or ``"b,h,v"`` (default: unset, the backward tiles). Passed as ``fwd_block_sizes``
            to TorchTitan's ``linear_softmax_cross_entropy_loss`` (``google-pytorch/torchtitan#283``); raises with an
            older TorchTitan.
        cp_full_positions: Under context parallelism, pass the pre-``cp_shard`` unsharded 1-D ``positions`` to
            ``model.forward`` as ``cp_full_positions`` (``google-pytorch/torchtitan#216``), eliminating per-layer
            ``all_gather(positions)`` across both Ulysses and KV all-gather CP (default: unset, off). Fails loudly if
            the installed torchtitan lacks ``cp_full_positions`` or on 3-D MRoPE / multimodal batches.
        gdn_auto_row_slot_len: Dynamic per-micro-batch row-slot length (e.g. ``32768``) for models whose ``forward``
            accepts ``gated_delta_document_resets`` (``google-pytorch/torchtitan#216``). Micro-batches whose single-doc
            sequences start at position ``0`` and fit ``gdn_auto_row_slot_len`` rows are permuted into slots and run
            unsegmented (``set_unflatten_seq_len(slot_len)``, ``gated_delta_document_resets=False``); single-document
            micro-batches starting at position ``0`` run unsegmented at ``padded_len``; multi-document or continuation
            micro-batches run segmented. Ranks agree via bitwise-AND all-reduce so SPMD collectives share one compiled
            shape. Mutually exclusive with ``gdn_row_slot_len``; requires ``use_fused_linear_cross_entropy``,
            ``tensor_parallel_size == 1``, contiguous CP layout (no ``headtail`` balancer), and any configured
            ``static_micro_batch_len`` / ``static_log_prob_micro_batch_len`` to be ``>= gdn_auto_row_slot_len`` and
            divisible by ``gdn_auto_row_slot_len``.
        gdn_fused_chunk_size: With the ``kda`` model kernel, use TorchTitan's fused conv1d + GatedDeltaNet override
            (``tokamax.ops.gated_delta_net``, ``google-pytorch/torchtitan#272``) with this chunk size (``64`` or
            ``128``) instead of the Mosaic KDA kernels (default: unset, Mosaic KDA kernels). Fails loudly if the model
            has no ``kda`` kernel. The fused op keeps more forward residuals per GatedDeltaNet layer, so lower
            ``graph_trainer.save_last_n_layers.gated_delta`` (e.g. ``1``) to keep peak HBM in check.
        fuse_gdn_projections: Set ``fuse_input_projections=True`` on every GatedDeltaNet config in ``model_spec.model``
            before build (``google-pytorch/torchtitan#216``), fusing the six bias-free input projections into one
            matmul (default: unset, off). Requires ``tensor_parallel_size == 1`` (``TP == 1``) and fails loudly if TP is
            enabled or if no module config declares ``fuse_input_projections``.
        sort_micro_batches_by_slot: Order each mini-batch's micro-batches by ``(slot_category, -total_tokens, idx)``
            using the shared slot classifier so micro-batches compiling to the same slot / segmentation program run
            back to back (default: unset, off).
        static_log_prob_micro_batch_len: Static packed micro-batch length in tokens for forward-only
            (old / reference log-prob) passes, overriding ``static_micro_batch_len`` when ``forward_only=True``
            (default: unset, off). When ``gdn_auto_row_slot_len`` is set, must be ``>= gdn_auto_row_slot_len`` and
            divisible by ``gdn_auto_row_slot_len``.
        gdn_row_slot_len: Qwen3.5: start every sequence of a packed micro-batch at a multiple of this many tokens
            and run the GatedDeltaNet over rows of this length (one sequence per row) instead of restarting it at
            packed documents through Tokamax ``segment_ids`` (default: unset, off). Needs every sequence <= this
            length, ``static_micro_batch_len`` = sequences per micro-batch x this, and ``context_parallel_size == 1``
            (use ``gdn_auto_row_slot_len`` with ``context_parallel_strategy='ulysses'`` under CP).
        frozen_param_regex: Parameters whose FQN matches this regex (``re.search``) are not trained: their
            gradients are dropped before the gradient norm and the optimizer step, e.g. ``moe.router.gate`` freezes
            the MoE router (default: unset, train every parameter).
        trainer_mode: How the actor's training step runs: ``eager_blocks`` (default: TorchTitan ``Trainer``,
            per-TransformerBlock ``torch.compile`` and eager loss / backward) or ``graph_trainer`` (TorchTitan's
            ``TpuGraphTrainer`` traces forward + RL loss + backward of a micro-batch into one graph and compiles it
            whole, see ``engines/graph_trainer_mode.py``). ``graph_trainer`` needs ``use_simple_fsdp`` and either
            ``static_micro_batch_len`` or ``graph_trainer_shape_buckets`` and trains actors only.
        graph_trainer: Settings passed straight to TorchTitan's ``TpuGraphTrainerCompileConfig(**cfg)``
            (e.g. ``memory_policy``, ``save_regions``, ``fsdp_barrier_policy``, ``graph_split``).
            Ignored when ``trainer_mode`` is not ``graph_trainer``.
        graph_trainer_shape_buckets: Multi-shape token buckets (comma-separated string or sequence of positive ints,
            e.g. ``4096,6144,8192``) for ``trainer_mode=graph_trainer`` (requires TorchTitan ``max_traced_shapes``).
            Each micro-batch is padded across ranks to the smallest bucket >= its token count instead of always
            padding to one ``static_micro_batch_len``. Mutually exclusive with ``static_micro_batch_len``.
        kda_document_budget: ``trainer_mode=graph_trainer`` with ``kda``: the Tokamax KDA ``max_num_segments`` (packed
            documents per micro-batch + 1) pinned for the run (default: the first step's count + 1). With
            ``gdn_fused_chunk_size`` the fused op keeps every document apart: the budget then only applies to inputs
            that fall back to the Mosaic KDA kernels, is not needed by ``precompile_train_step``, and later steps may
            pack more documents than it.
        precompile_train_step: ``trainer_mode=graph_trainer`` with standalone rollout replicas (``separate_async``):
            trace and compile the training step on a synthetic micro-batch right after the initial weight sync, while
            the first rollout batch is generated, instead of in the first ``update_actor`` (default: ``False``; see
            ``engines/train_step_precompile.py``). Workers that host a rollout engine skip it.
        checkpoint_async_mode: TorchTitan DCP ``checkpoint.async_mode`` on the trainer (``"disabled"``, ``"async"``,
            or ``"async_with_pinned_mem"``). ``"async"`` blocks on device-to-host staging and runs disk writes in the
            background; ``"async_with_pinned_mem"`` (zero-overhead) overlaps both staging and disk writes with the next
            training step, waiting for staging before ``optimizer_step`` and before any CPU offload. When unset, falls
            back to ``VERL_TORCHTITAN_ASYNC_CHECKPOINT`` and ``checkpoint.async_save``.
    """

    use_splash_attention: Optional[bool] = None
    use_simple_fsdp: Optional[bool] = None
    use_fused_linear_cross_entropy: Optional[bool] = None
    fuse_qkv: Optional[bool] = None
    tpu_eager_mode: Optional[str] = None
    context_parallel_strategy: Optional[str] = None
    context_parallel_gdn_strategy: Optional[str] = None
    context_parallel_gdn_reduce_dtype: Optional[str] = None
    optim_impl: Optional[str] = None
    seq_bucket_size: Optional[int] = None
    model_kernels: Optional[str] = None
    ep_capacity_factor: Optional[float] = None
    qwen3_pallas_experts: Optional[bool] = None
    moe_paired_gemm: Optional[bool] = None
    mixed_precision_param: Optional[str] = None
    fp32_logits: Optional[bool] = None
    rollout_expert_parallel: Optional[bool] = None
    rollout_fp8_moe: Optional[bool] = None
    param_dtype: Optional[str] = None
    optimizer_host_offload: Optional[bool] = None
    fp32_master: Optional[bool] = None
    ep_transport: Optional[str] = None
    enable_tpu_topo_mesh: bool = False
    ep_token_chunks: Optional[int] = None
    ep_paired_grouped_mm: Optional[bool] = None
    ep_overflow_mode: Optional[str] = None
    ep_chunk_dw_fp32: Optional[bool] = None
    ep_max_inflight_chunks: Optional[int] = None
    ep_roe_reduce_block_size: Optional[int] = None
    ep_roe_3d_tokens: Optional[bool] = None
    ac_save_splash_and_routing: Optional[bool] = None
    static_micro_batch_len: Optional[int] = None
    static_max_response_len: Optional[int] = None
    loss_row_bucketing: Optional[bool] = None
    static_micro_batch_num_seqs: Optional[int] = None
    splash_max_block_size: Optional[int] = None
    splash_attention: Optional[dict[str, Any]] = None
    mixed_precision_reduce: Optional[str] = None
    moe_paired_grouped_mm: Optional[bool] = None
    moe_native_weight_layout: Optional[bool] = None
    moe_reuse_inverse_perm: Optional[bool] = None
    moe_bf16_combine: Optional[bool] = None
    moe_router_vpu_gather_bwd: Optional[bool] = None
    moe_paired_fused_dinput: Optional[bool] = None
    lce_fwd_block_sizes: Optional[tuple[int, int, int]] = None
    cp_full_positions: Optional[bool] = None
    gdn_auto_row_slot_len: Optional[int] = None
    gdn_fused_chunk_size: Optional[int] = None
    fuse_gdn_projections: Optional[bool] = None
    sort_micro_batches_by_slot: Optional[bool] = None
    static_log_prob_micro_batch_len: Optional[int] = None
    gdn_row_slot_len: Optional[int] = None
    frozen_param_regex: Optional[str] = None
    trainer_mode: Optional[str] = None
    graph_trainer: Optional[dict[str, Any]] = None
    graph_trainer_shape_buckets: Optional[tuple[int, ...]] = None
    kda_document_budget: Optional[int] = None
    precompile_train_step: Optional[bool] = None
    checkpoint_async_mode: Optional[str] = None

    def __post_init__(self) -> None:
        if self.static_micro_batch_num_seqs is not None and (
            isinstance(self.static_micro_batch_num_seqs, bool) or self.static_micro_batch_num_seqs < 1
        ):
            raise ValueError(
                f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.static_micro_batch_num_seqs must be >= 1, "
                f"got {self.static_micro_batch_num_seqs!r}"
            )
        if self.gdn_fused_chunk_size is not None and (
            isinstance(self.gdn_fused_chunk_size, bool) or self.gdn_fused_chunk_size not in GDN_FUSED_CHUNK_SIZES
        ):
            raise ValueError(
                f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.gdn_fused_chunk_size must be one of {GDN_FUSED_CHUNK_SIZES}, "
                f"got {self.gdn_fused_chunk_size!r}"
            )
        if self.lce_fwd_block_sizes is not None:
            try:
                valid = BlockSizeTriple.parse(self.lce_fwd_block_sizes) == tuple(self.lce_fwd_block_sizes)
            except (TypeError, ValueError):
                valid = False
            if not valid:
                raise ValueError(
                    f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.lce_fwd_block_sizes must be three positive ints (b, h, v), "
                    f"got {self.lce_fwd_block_sizes!r}"
                )
        if self.splash_attention is not None and not (
            isinstance(self.splash_attention, Mapping) and all(isinstance(k, str) for k in self.splash_attention)
        ):
            raise ValueError(
                f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.splash_attention must map SplashAttentionKernelConfig field "
                f"names to values, got {self.splash_attention!r}"
            )


_ENGINE_KINDS: dict[str, Any] = {
    "use_splash_attention": bool,
    "use_simple_fsdp": bool,
    "use_fused_linear_cross_entropy": bool,
    "fuse_qkv": bool,
    "tpu_eager_mode": str,
    "context_parallel_strategy": str,
    "context_parallel_gdn_strategy": str,
    "context_parallel_gdn_reduce_dtype": str,
    "optim_impl": str,
    "seq_bucket_size": int,
    "model_kernels": str,
    "ep_capacity_factor": float,
    "qwen3_pallas_experts": bool,
    "moe_paired_gemm": bool,
    "mixed_precision_param": str,
    "fp32_logits": bool,
    "rollout_expert_parallel": bool,
    "rollout_fp8_moe": bool,
    "param_dtype": str,
    "optimizer_host_offload": bool,
    "fp32_master": bool,
    "ep_transport": str,
    "enable_tpu_topo_mesh": bool,
    "ep_token_chunks": int,
    "ep_paired_grouped_mm": bool,
    "ep_overflow_mode": str,
    "ep_chunk_dw_fp32": bool,
    "ep_max_inflight_chunks": int,
    "ep_roe_reduce_block_size": int,
    "ep_roe_3d_tokens": bool,
    "ac_save_splash_and_routing": bool,
    "static_micro_batch_len": int,
    "static_max_response_len": int,
    "loss_row_bucketing": bool,
    "static_micro_batch_num_seqs": int,
    "splash_max_block_size": int,
    "splash_attention": dict,
    "mixed_precision_reduce": str,
    "moe_paired_grouped_mm": bool,
    "moe_native_weight_layout": bool,
    "moe_reuse_inverse_perm": bool,
    "moe_bf16_combine": bool,
    "moe_router_vpu_gather_bwd": bool,
    "moe_paired_fused_dinput": bool,
    "lce_fwd_block_sizes": BlockSizeTriple,
    "cp_full_positions": bool,
    "gdn_auto_row_slot_len": int,
    "gdn_fused_chunk_size": int,
    "fuse_gdn_projections": bool,
    "sort_micro_batches_by_slot": bool,
    "static_log_prob_micro_batch_len": int,
    "gdn_row_slot_len": int,
    "frozen_param_regex": str,
    "trainer_mode": str,
    "graph_trainer": dict,
    "graph_trainer_shape_buckets": _IntTuple,
    "kda_document_budget": int,
    "precompile_train_step": bool,
    "checkpoint_async_mode": str,
}
assert set(_ENGINE_KINDS) == {f.name for f in dataclasses.fields(TPUEngineOptions)}

# String options with a fixed set of values (lower-cased, checked by get_tpu_engine_options).
_ENGINE_CHOICES: dict[str, tuple[str, ...]] = {
    "context_parallel_strategy": ("all_gather", "ulysses"),
    "context_parallel_gdn_strategy": ("all_to_all", "allgather_reducescatter"),
    "context_parallel_gdn_reduce_dtype": ("float32", "bfloat16"),
    "ep_transport": ("auto", "ring_of_experts", "ragged_all_to_all"),
    "checkpoint_async_mode": ("disabled", "async", "async_with_pinned_mem"),
    "ep_overflow_mode": ("drop", "chunked"),
}

# engine_kwargs.tpu.trainer_mode values.
TRAINER_MODE_EAGER_BLOCKS = "eager_blocks"
TRAINER_MODE_GRAPH_TRAINER = "graph_trainer"
_TRAINER_MODES = (TRAINER_MODE_EAGER_BLOCKS, TRAINER_MODE_GRAPH_TRAINER)

# Deprecated channels, read for compatibility: option -> environment variable / top-level config field.
_ENGINE_LEGACY_ENV_VARS = {
    "use_splash_attention": "VERL_TPU_USE_SPLASH_ATTENTION",
    "use_simple_fsdp": "VERL_TPU_USE_SIMPLE_FSDP",
    "use_fused_linear_cross_entropy": "VERL_TPU_USE_FUSED_LINEAR_CROSS_ENTROPY",
    "tpu_eager_mode": "VERL_TPU_EAGER_MODE",
    "optim_impl": "VERL_TPU_OPTIM_IMPL",
    "seq_bucket_size": "VERL_TPU_SEQ_BUCKET_SIZE",
    "qwen3_pallas_experts": "VERL_TPU_QWEN3_PALLAS_EXPERTS",
    "moe_paired_gemm": "VERL_MOE_PAIRED_GEMM",
    "fp32_logits": "VERL_TPU_FP32_LOGITS",
    "ep_overflow_mode": "VERL_TPU_EP_OVERFLOW_MODE",
    "ep_chunk_dw_fp32": "VERL_TPU_EP_CHUNK_DW_FP32",
    "ep_max_inflight_chunks": "VERL_TPU_EP_MAX_INFLIGHT_CHUNKS",
    "ep_roe_reduce_block_size": "VERL_TPU_EP_ROE_REDUCE_BLOCK_SIZE",
}
_ENGINE_LEGACY_CONFIG_FIELDS = (
    "use_splash_attention",
    "use_simple_fsdp",
    "use_fused_linear_cross_entropy",
    "fuse_qkv",
    "tpu_eager_mode",
    "mixed_precision_param",
    "fp32_logits",
)


def get_tpu_engine_options(engine_config: Any) -> TPUEngineOptions:
    """Returns the TPU options of ``engine_config``: ``engine_kwargs.tpu``, then the deprecated channels.

    Precedence per option: ``VERL_TPU_*`` environment variable (deprecated) > ``engine_kwargs.tpu`` >
    top-level config field (deprecated) > ``None`` (the caller's default).

    Raises:
        ValueError: on an unknown key in ``engine_kwargs.tpu`` or a value of the wrong type.
    """
    engine_kwargs = getattr(engine_config, "engine_kwargs", None) or {}
    raw = engine_kwargs.get(TPU_ENGINE_KWARGS_KEY) if isinstance(engine_kwargs, Mapping) else None
    values = _parse_section(raw, _ENGINE_KINDS, f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}", "TPU engine")

    for name in _ENGINE_LEGACY_CONFIG_FIELDS:
        legacy = getattr(engine_config, name, None)
        if legacy is not None and values.get(name) is None:
            _warn_once(
                f"cfg:{name}",
                f"torchtitan.{name} is deprecated; "
                f"set torchtitan.engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.{name} instead.",
            )
            values[name] = _parse(name, _ENGINE_KINDS[name], legacy, f"torchtitan.{name}", "TPU engine")

    _apply_legacy_env(
        values, _ENGINE_KINDS, _ENGINE_LEGACY_ENV_VARS, f"torchtitan.engine_kwargs.{TPU_ENGINE_KWARGS_KEY}"
    )
    mixed_precision_param = values.get("mixed_precision_param")
    if mixed_precision_param not in (None, "bfloat16", "float32"):
        raise ValueError("TPU engine mixed_precision_param must be bfloat16, float32, or null")
    if values.get("param_dtype") not in (None, "float32", "bfloat16"):
        raise ValueError(
            f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.param_dtype must be float32 or bfloat16, "
            f"got {values['param_dtype']!r}"
        )
    if values.get("fp32_master") and values.get("param_dtype") != "bfloat16":
        raise ValueError(f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.fp32_master needs param_dtype=bfloat16")
    if values.get("rollout_fp8_moe") is True:
        if values.get("rollout_expert_parallel") is False:
            raise ValueError(
                f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.rollout_fp8_moe=True conflicts with "
                "rollout_expert_parallel=False"
            )
        if values.get("rollout_expert_parallel") is None:
            values["rollout_expert_parallel"] = True
    for name, choices in _ENGINE_CHOICES.items():
        if values.get(name) is not None:
            choice = values[name].strip().lower()
            if choice not in choices:
                raise ValueError(
                    f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.{name} must be one of {choices}, got {values[name]!r}"
                )
            values[name] = choice
    if (
        values.get("context_parallel_gdn_reduce_dtype") is not None
        and values.get("context_parallel_gdn_strategy") == "all_to_all"
    ):
        raise ValueError(
            f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.context_parallel_gdn_reduce_dtype only applies when "
            "context_parallel_gdn_strategy='allgather_reducescatter', got context_parallel_gdn_strategy='all_to_all'"
        )
    for pos_int_key in ("gdn_auto_row_slot_len", "static_log_prob_micro_batch_len"):
        if values.get(pos_int_key) is not None and values[pos_int_key] < 1:
            raise ValueError(
                f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.{pos_int_key} must be >= 1, got {values[pos_int_key]!r}"
            )
    if values.get("gdn_auto_row_slot_len") and values.get("gdn_row_slot_len"):
        raise ValueError(
            f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.gdn_auto_row_slot_len and gdn_row_slot_len are mutually exclusive"
        )
    shape_buckets = values.get("graph_trainer_shape_buckets")
    if shape_buckets is not None and values.get("static_micro_batch_len") is not None:
        raise ValueError(
            f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.static_micro_batch_len and "
            "graph_trainer_shape_buckets are mutually exclusive"
        )
    auto_slot_len = values.get("gdn_auto_row_slot_len")
    if auto_slot_len:
        for static_key in ("static_micro_batch_len", "static_log_prob_micro_batch_len"):
            static_val = values.get(static_key)
            if static_val is not None and (static_val < auto_slot_len or static_val % auto_slot_len != 0):
                raise ValueError(
                    f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.{static_key} ({static_val}) must be >= "
                    f"gdn_auto_row_slot_len ({auto_slot_len}) and divisible by gdn_auto_row_slot_len"
                )
        if shape_buckets is not None:
            for bucket in shape_buckets:
                if bucket < auto_slot_len or bucket % auto_slot_len != 0:
                    raise ValueError(
                        f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.graph_trainer_shape_buckets entry ({bucket}) must be "
                        f">= gdn_auto_row_slot_len ({auto_slot_len}) and divisible by gdn_auto_row_slot_len"
                    )
    for positive_key in ("ep_token_chunks", "ep_max_inflight_chunks", "ep_roe_reduce_block_size"):
        if values.get(positive_key) is not None and values[positive_key] < 1:
            raise ValueError(
                f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.{positive_key} must be >= 1, got {values[positive_key]!r}"
            )
    if values.get("static_micro_batch_num_seqs") is not None and values["static_micro_batch_num_seqs"] < 1:
        raise ValueError(
            f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.static_micro_batch_num_seqs must be >= 1, "
            f"got {values['static_micro_batch_num_seqs']!r}"
        )
    _normalize_trainer_mode(values)
    if values.get("precompile_train_step") and values.get("trainer_mode") != TRAINER_MODE_GRAPH_TRAINER:
        raise ValueError(
            f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}.precompile_train_step needs "
            f"trainer_mode={TRAINER_MODE_GRAPH_TRAINER}"
        )
    return TPUEngineOptions(**values)


def _normalize_trainer_mode(values: dict[str, Any]) -> None:
    """Checks ``trainer_mode`` (lower-cased in place)."""
    key = f"engine_kwargs.{TPU_ENGINE_KWARGS_KEY}"
    val = values.get("trainer_mode")
    if val is None:
        return
    if not isinstance(val, str):
        raise ValueError(f"{key}.trainer_mode must be a string, got {type(val).__name__}")
    mode = val.strip().lower()
    if mode not in _TRAINER_MODES:
        raise ValueError(f"{key}.trainer_mode must be one of {_TRAINER_MODES}, got {val!r}")
    values["trainer_mode"] = mode


# ---------------------------------------------------------------------------------------------------------------
# tpu-sync weight sync: actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.tpu-sync
# ---------------------------------------------------------------------------------------------------------------


class ParityMode:
    """Values of ``engine_kwargs.tpu-sync.verify_parity`` (see ``weight_sync/tpu_sync_parity.py``).

    * ``off`` (default): no check.
    * ``norm``: on every sync from step 1, compare per-tensor L1/L2 norms between trainer and rollout.
    * ``exact``: on the step-0 sync, compare every received tensor bit for bit with the parameter vLLM loaded.
    * ``all``: both.

    A bool is accepted for compatibility: ``True`` means ``norm``, ``False`` means ``off``. An enabled check that
    finds a mismatch, or cannot collect the stats it needs, raises ``TPUSyncParityError`` and stops the run.
    """

    MODES = ("off", "norm", "exact", "all")
    _ALIASES = {"false": "off", "0": "off", "no": "off", "none": "off", "true": "norm", "1": "norm", "yes": "norm"}

    @classmethod
    def parse(cls, value: Any) -> str:
        if isinstance(value, bool):
            return "norm" if value else "off"
        mode = str(value).strip().lower()
        mode = cls._ALIASES.get(mode, mode)
        if mode not in cls.MODES:
            raise ValueError(value)
        return mode


class ReceiveIntoVllmMode:
    """Values of ``engine_kwargs.tpu-sync.receive_into_vllm`` (see ``weight_sync/vllm_layout.py``).

    * ``auto`` (default): receive straight into vLLM's parameters when the rollout is vLLM and the trainer's
      weights can be exported in vLLM's layout without cross-rank exchange; fall back to rollout staging buffers
      otherwise (e.g. SGLang, MoE / hybrid linear-attention models, ``FSDP != TP``, replicated GQA KV heads, or
      ``tie_word_embeddings``).
    * ``on``: require direct receive into vLLM's parameters; raise when unsupported.
    * ``off``: always use rollout staging buffers.

    A bool is accepted for compatibility: ``True`` means ``on``, ``False`` means ``off``.
    """

    MODES = ("auto", "on", "off")
    _ALIASES = {"false": "off", "0": "off", "no": "off", "none": "off", "true": "on", "1": "on", "yes": "on"}

    @classmethod
    def parse(cls, value: Any) -> str:
        if isinstance(value, bool):
            return "on" if value else "off"
        mode = str(value).strip().lower()
        mode = cls._ALIASES.get(mode, mode)
        if mode not in cls.MODES:
            raise ValueError(value)
        return mode


@dataclasses.dataclass(frozen=True)
class TPUSyncOptions:
    """Options of the ``tpu-sync`` checkpoint engine.

    Attributes:
        parallelism: Parallel transfer streams per worker.
        group_size: Number of consecutive tensors the tpu-sync controller plans and schedules as one stage of the
            transfer (``1`` makes every tensor its own stage).
        verify_parity: Weight-sync check, one of ``ParityMode.MODES`` (``off`` by default): ``norm`` compares
            trainer and rollout weight norms after every sync, ``exact`` compares every tensor the rollout
            received on the step-0 sync bit for bit with the checkpoint vLLM loaded, ``all`` runs both. A failed
            check raises ``TPUSyncParityError`` before generation resumes.
        release_buffers_after_sync: Unbind the send buffers (a bf16 copy of this rank's weights) after every
            transfer, so training gets that HBM back between syncs.
        tie_word_embeddings: Whether ``lm_head`` is tied to the input embedding, so it need not be sent.
            ``None`` sends ``lm_head``, which is correct for tied and untied models alike.
        return_after_d2h: Return to the trainer as soon as its weights are copied to host memory, and finish the sync
            (the transfer to the rollout hosts, the install and the resume) in the background while training goes on.
            The next sync waits for it first. Applies from the second sync on and needs a ``tpu-sync-torch`` whose
            ``WeightSynchronizer.d2h()`` returns a future (verl#8626); with an older ``tpu-sync-torch`` the sync runs
            to the end as before. Relies on ``CheckpointEngineManager.wait_for_weight_update`` (verl#8530) before
            validation and at the end of training.
        receive_into_vllm: One of ``ReceiveIntoVllmMode.MODES`` (``auto`` by default). When active, the rollout
            receives every tensor straight into vLLM's parameters with no HBM staging copy: the trainer exports its
            weights in vLLM's layout (fused, transposed, one virtual tensor per vLLM parameter), so each rollout rank's
            TP slice is its vLLM weight. ``auto`` enables it for dense vLLM models whose trainer layout needs no
            cross-rank exchange (e.g. ``FSDP == TP``) and falls back to staging otherwise; ``on`` (``True``) requires
            it and ``off`` (``False``) disables it. It never fills ``lm_head`` from the embedding: with
            ``tie_word_embeddings`` set, ``auto`` resolves to ``off`` and ``on`` is rejected (``get_tpu_sync_options``).
        direct_install_quantized_moe: Install quantized rollout MoE experts (e.g. vllm-torchtpu's FP8 MoE with
            ``QUANTIZE_ON_LOAD_PREFIXES=experts``) directly: each rollout rank requantizes the bf16 expert slices it
            received with the rollout's own quantizer and writes the live weights and scales (``True``, default).
            ``False`` installs them through vLLM's checkpoint loaders instead (every rank all-gathers every tensor;
            much slower), e.g. to rule out the direct install while debugging.
        keep_kv_across_sync: Keep the in-flight requests and their KV cache across a weight sync (``False`` by
            default). The rollout pauses vLLM with ``mode="keep"`` and does not clear its caches, so the requests
            continue decoding with the new weights after the resume, on top of the KV the old weights computed;
            no request is aborted or prefilled again. ``False`` aborts the in-flight requests and resets the prefix
            cache (the client re-submits them and they are prefilled again with the new weights). A request is
            tagged with the weight version current when it finishes. Needs vLLM >= 0.32.
    """

    parallelism: int = TPU_SYNC_DEFAULT_PARALLELISM
    group_size: int = TPU_SYNC_DEFAULT_GROUP_SIZE
    verify_parity: str = "off"
    release_buffers_after_sync: bool = True
    tie_word_embeddings: Optional[bool] = None
    return_after_d2h: bool = True
    receive_into_vllm: str = "auto"
    direct_install_quantized_moe: bool = True
    keep_kv_across_sync: bool = False

    @property
    def verify_norms(self) -> bool:
        """Whether the per-step norm check runs (``norm`` or ``all``)."""
        return self.verify_parity in ("norm", "all")

    @property
    def verify_exact(self) -> bool:
        """Whether the step-0 bit-exact check runs (``exact`` or ``all``)."""
        return self.verify_parity in ("exact", "all")


_SYNC_KINDS: dict[str, type] = {
    "parallelism": int,
    "group_size": int,
    "verify_parity": ParityMode,
    "release_buffers_after_sync": bool,
    "tie_word_embeddings": bool,
    "receive_into_vllm": ReceiveIntoVllmMode,
    "return_after_d2h": bool,
    "direct_install_quantized_moe": bool,
    "keep_kv_across_sync": bool,
}
assert set(_SYNC_KINDS) == {f.name for f in dataclasses.fields(TPUSyncOptions)}

_SYNC_LEGACY_ENV_VARS = {"release_buffers_after_sync": "VERL_TPU_SYNC_RELEASE_BUFFERS"}


def get_tpu_sync_options(engine_kwargs: Optional[Mapping[str, Any]], backend: str = "tpu-sync") -> TPUSyncOptions:
    """Returns the ``tpu-sync`` options from the checkpoint engine's kwargs for the configured ``backend``.

    ``engine_kwargs`` is the backend's own entry (what verl passes to the engine constructor, or
    ``checkpoint_engine.engine_kwargs[backend]`` on the driver). Precedence per option:
    ``VERL_TPU_SYNC_RELEASE_BUFFERS`` (deprecated) > ``engine_kwargs.<backend>`` > the default.

    With ``tie_word_embeddings`` set, ``receive_into_vllm=auto`` (the default) resolves to ``off`` and logs why, once:
    receiving straight into vLLM's parameters never fills ``lm_head`` from the embedding, so the rollout needs its
    staging buffers and the tied copy. That is the fallback ``auto`` takes for every setup it cannot serve; ``on``
    raises instead.

    Raises:
        ValueError: on an unknown key, a value of the wrong type, or ``receive_into_vllm=on`` (``True``) together with
            ``tie_word_embeddings``.
    """
    target = f"checkpoint_engine.engine_kwargs.{backend}"
    values = _parse_section(engine_kwargs, _SYNC_KINDS, target, "tpu-sync")
    _apply_legacy_env(values, _SYNC_KINDS, _SYNC_LEGACY_ENV_VARS, target)
    if values.get("tie_word_embeddings") and values.get("receive_into_vllm") != "off":
        if values.get("receive_into_vllm") == "on":
            raise ValueError(
                f"{target}: receive_into_vllm=on (True) cannot be combined with tie_word_embeddings=True. With "
                "receive_into_vllm nothing fills vLLM's lm_head from the embedding: a separate lm_head would keep its "
                "checkpoint weights, and a tensor that lm_head shares with the embedding would receive nothing "
                "either (the rollout lists it as lm_head.weight, which the trainer does not send). Leave "
                "tie_word_embeddings unset, so that the trainer sends lm_head, or set receive_into_vllm to auto (the "
                "default) or off: with tie_word_embeddings both use the rollout staging buffers."
            )
        # auto, set or the default. The trainer ranks' engine and the driver both parse the options, so both sides
        # agree before the first sync. The driver parses them at every sync, so the line is logged once per process.
        values["receive_into_vllm"] = "off"
        _warn_once(
            f"{target}:receive_into_vllm=auto+tie_word_embeddings",
            f"{target}: receive_into_vllm=auto falling back to rollout staging buffers (tie_word_embeddings is set, "
            "and receiving straight into vLLM's parameters never fills lm_head from the embedding)",
            logging.INFO,
        )
    return TPUSyncOptions(**{name: value for name, value in values.items() if value is not None})


# ---------------------------------------------------------------------------------------------------------------
# Platform: process-wide settings outside the verl config
# ---------------------------------------------------------------------------------------------------------------


def tpu_chips_per_host_override() -> Optional[int]:
    """``VERL_TPU_CHIPS_PER_HOST``: chips per host of a worker pool, when it cannot be inferred from the pool size.

    The platform resolves the TPU topology before any verl config exists, so this stays an environment variable.
    """
    return _parse("VERL_TPU_CHIPS_PER_HOST", int, os.environ.get("VERL_TPU_CHIPS_PER_HOST"), "VERL_TPU_CHIPS_PER_HOST")


# The in-process colocated rollout (``rollout/inproc``): opt-in, default off.
INPROC_ROLLOUT_ENV = "VERL_TPU_ROLLOUT_INPROC"


def inproc_rollout_enabled(environ: Optional[Mapping[str, str]] = None) -> bool:
    """``VERL_TPU_ROLLOUT_INPROC``: the in-process colocated rollout is on only when it is exactly ``"1"``.

    The only parser of the switch: the TPU registration, the platform's worker environment and the in-process rollout
    package all call it, so a value means the same at every gate. Any other value, ``" 1"`` included, is off. It is an
    environment variable because the registration reads it when verl imports the plugin, before any config exists.
    """
    env = os.environ if environ is None else environ
    return env.get(INPROC_ROLLOUT_ENV, "") == "1"
