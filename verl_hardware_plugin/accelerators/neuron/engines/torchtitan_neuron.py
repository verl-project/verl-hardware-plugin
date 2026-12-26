# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Direct NeuronTorchTitan adapter for verl's actor and reference workers."""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager, nullcontext
from functools import partial, wraps
from pathlib import Path
from shutil import rmtree
from tempfile import gettempdir
from uuid import uuid4

import torch
from torch.distributed.tensor import DTensor

from verl.trainer.config import CheckpointConfig

try:
    from verl.utils.tensor import tensordict_utils as tu
except ModuleNotFoundError as exc:
    if exc.name != "verl.utils.tensor":
        raise
    from verl.utils import tensordict_utils as tu
from verl.utils.ulysses import Gather
from verl.workers.config import HFModelConfig, TorchtitanOptimizerConfig
from verl.workers.engine.base import EngineRegistry
from verl.workers.engine.torchtitan import transformer_impl as titan_impl
from verl.workers.engine.torchtitan.transformer_impl import TorchTitanEngineWithLMHead
from verl.workers.engine.utils import detach_tree

from ..weight_sync.device_buckets import mesh_axis_groups
from .batch import host_jagged, padded_inputs
from .checkpoint import NeuronCheckpointManager
from .compat import configure_torch_compile_for_neuron
from .config import NeuronTorchtitanEngineConfig
from .data_parallel import batch_backend
from .lora import AdapterGather, adapter_tensors, converter_config, disabled_adapters, lora_spec
from .seq_buckets import resolve_seq_ladder, seq_width_for
from .tensor_parallel import token_statistics

_actor_engine: TorchTitanNeuronEngineWithLMHead | None = None
logger = logging.getLogger(__name__)

# When set, each rank records its allocation history and dumps a memory snapshot here on a device error.
MEMORY_SNAPSHOT_DIR = "VERL_NEURON_MEMORY_SNAPSHOT_DIR"


def record_memory_history():
    if os.environ.get(MEMORY_SNAPSHOT_DIR):
        torch.neuron._record_memory_history("all", context="alloc", max_entries=200_000)


def dump_memory_snapshot(tag):
    directory = os.environ.get(MEMORY_SNAPSHOT_DIR)
    if not directory:
        return None
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    path = Path(directory) / f"rank{rank:03d}_{tag}.pickle"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.neuron._dump_snapshot(str(path))
    except Exception:  # the snapshot must not hide the error that triggered it
        logger.exception("Could not write the Neuron memory snapshot %s", path)
        return None
    logger.warning("Wrote the Neuron memory snapshot %s", path)
    return path


def snapshot_memory_on_error(forward_step):
    @wraps(forward_step)
    def wrapper(engine, micro_batch, loss_function, forward_only):
        try:
            return forward_step(engine, micro_batch, loss_function, forward_only)
        except RuntimeError:
            dump_memory_snapshot("forward_only" if forward_only else "train")
            raise

    return wrapper


def actor_engine() -> TorchTitanNeuronEngineWithLMHead:
    if _actor_engine is None:
        raise RuntimeError("The Neuron actor must initialize before its checkpoint engine")
    return _actor_engine


@contextmanager
def native_config_overrides(
    hf_config, optimizer_config=None, parallel_dims=None, *, sequence_parallel=False, fuse_qkv=True, lora=None
):
    """Scope Neuron defaults to construction of this worker's TorchTitan trainer."""
    from torchtitan.models import qwen3

    original_registry = qwen3.model_registry
    original_layers = qwen3._build_qwen3_layers

    def build_layers(*args, **kwargs):
        kwargs["fuse_qkv"] = fuse_qkv  # the Qwen3 flavors hard-code fuse_qkv=True
        return original_layers(*args, **kwargs)

    def model_registry(*args, **kwargs):
        if lora is not None:
            kwargs["converters"] = [*(kwargs.get("converters") or ()), converter_config(lora)]
        spec = original_registry(*args, **kwargs)
        spec.model.enable_weight_tying = bool(hf_config.tie_word_embeddings)
        return spec

    training_config = titan_impl.TrainingConfig

    def make_training_config(*args, **kwargs):
        kwargs["enable_cpu_offload"] = False
        if optimizer_config is not None:
            kwargs["max_norm"] = optimizer_config.clip_grad
            if optimizer_config.total_training_steps > 0:
                kwargs["steps"] = optimizer_config.total_training_steps
        return training_config(*args, **kwargs)

    overrides = [
        (titan_impl, "CheckpointManager", NeuronCheckpointManager),
        (titan_impl, "CompileConfig", partial(titan_impl.CompileConfig, backend="neuron")),
        (
            titan_impl,
            "ParallelismConfig",
            partial(
                titan_impl.ParallelismConfig,
                enable_sequence_parallel=sequence_parallel,
                context_parallel_load_balancer=None,
            ),
        ),
        (titan_impl, "TrainingConfig", make_training_config),
        (qwen3, "model_registry", model_registry),
        (qwen3, "_build_qwen3_layers", build_layers),
        (
            titan_impl.OptimizersContainer,
            "Config",
            partial(titan_impl.OptimizersContainer.Config, implementation="for-loop"),
        ),
    ]
    if parallel_dims is not None:
        overrides.append((titan_impl.Trainer, "init_distributed", lambda trainer: parallel_dims))
    saved = []
    try:
        for owner, name, replacement in overrides:
            saved.append((owner, name, getattr(owner, name)))
            setattr(owner, name, replacement)
        yield
    finally:
        for owner, name, original in reversed(saved):
            setattr(owner, name, original)


@EngineRegistry.register(model_type="language_model", backend="torchtitan", device="neuron", vendor="aws")
class TorchTitanNeuronEngineWithLMHead(TorchTitanEngineWithLMHead):
    def __init__(
        self,
        model_config: HFModelConfig,
        engine_config: NeuronTorchtitanEngineConfig,
        optimizer_config: TorchtitanOptimizerConfig,
        checkpoint_config: CheckpointConfig,
    ):
        if not isinstance(engine_config, NeuronTorchtitanEngineConfig):
            raise ValueError("Use the NeuronTorchtitanEngineConfig overlay for actor and reference engines")
        if model_config.hf_config.model_type != "qwen3":
            raise ValueError("Trainium v1 supports dense Qwen3 only")
        if model_config.use_remove_padding:
            raise ValueError("Trainium causal SDPA requires model.use_remove_padding=false")
        from ..runtime import ACTOR_CORE_ORDER

        if os.environ.get(ACTOR_CORE_ORDER) == "tp8_fsdp8" and engine_config.tensor_parallel_size != 8:
            raise ValueError(f"{ACTOR_CORE_ORDER}=tp8_fsdp8 places ranks for tensor_parallel_size=8 only")
        for field in ("num_attention_heads", "num_key_value_heads", "vocab_size", "intermediate_size"):
            if getattr(model_config.hf_config, field) % engine_config.tensor_parallel_size:
                raise ValueError(f"Trainium requires {field} divisible by tensor_parallel_size")
        self.seq_ladder = resolve_seq_ladder(engine_config)
        if engine_config.use_torch_compile:
            layers = model_config.hf_config.num_hidden_layers
            configure_torch_compile_for_neuron((2 * layers + 8) * len(self.seq_ladder))
        parallel_dims = None
        if engine_config.forward_only and _actor_engine is not None:
            dimensions = (
                "tensor_parallel_size",
                "data_parallel_shard_size",
                "data_parallel_replicate_size",
                "context_parallel_size",
                "expert_parallel_size",
                "pipeline_parallel_size",
                "spmd_backend",
                "enable_sequence_parallel",
                "fuse_qkv",
            )
            if any(getattr(engine_config, name) != getattr(_actor_engine.engine_config, name) for name in dimensions):
                raise ValueError("A colocated Trainium reference must use the actor's parallel dimensions")
            parallel_dims = _actor_engine.parallel_dims
        # verl computes reference log-probs with the actor's adapters disabled when LoRA is on.
        self.lora = None if engine_config.forward_only else lora_spec(model_config)
        self.adapter_gather = None
        if self.lora is not None and not engine_config.fuse_qkv:
            raise ValueError("Trainium LoRA targets the fused QKV linear; keep fuse_qkv=true")
        with native_config_overrides(
            model_config.hf_config,
            optimizer_config,
            parallel_dims,
            sequence_parallel=engine_config.enable_sequence_parallel,
            fuse_qkv=engine_config.fuse_qkv,
            lora=self.lora,
        ):
            super().__init__(model_config, engine_config, optimizer_config, checkpoint_config)
        # FSDP shards over dp_shard x cp. verl scales its loss by DP only.
        # Its base adapter handles dp_shard > 1; also cover replicated DP with CP.
        dp_size = self.get_data_parallel_size()
        if engine_config.data_parallel_shard_size <= 1 and dp_size > 1:
            for model_part in self.trainer.model_parts:
                titan_impl.enable_fsdp_gradient_division(model_part, dp_size)

    def save_model_to_cpu(self):
        from .snapshots import save_model_parts

        return save_model_parts(self.module)

    def restore_model_from_cpu(self, saved_state):
        from .snapshots import restore_model_parts

        restore_model_parts(self.module, saved_state)

    def _init_device_mesh(self):
        self.parallel_dims = self.trainer.parallel_dims
        self.device_mesh = self.parallel_dims.world_mesh
        torch.autograd.set_multithreading_enabled(False)
        # TorchTitan orders the data-loading mesh as (pp, batch, cp, tp).
        # CP and TP peers receive the same samples from verl. Only the batch
        # axis can participate in token counts, loss metrics and microbatch sizing.
        model_parallel_size = self.parallel_dims.tp * self.parallel_dims.cp
        if model_parallel_size == 1:
            self._data_parallel_group = torch.distributed.group.WORLD
        else:
            backend = batch_backend() if self.parallel_dims.cp > 1 else "cpu:gloo,neuron:neuron"
            for model_rank in range(model_parallel_size):
                ranks = list(range(model_rank, torch.distributed.get_world_size(), model_parallel_size))
                group = torch.distributed.new_group(ranks, backend=backend)
                if torch.distributed.get_rank() in ranks:
                    self._data_parallel_group = group

    def _get_data_parallel_mesh(self):
        # Use its coordinate only: TorchTitan builds the batch mesh with a fake backend.
        return self.parallel_dims.get_optional_mesh("batch")

    def get_data_parallel_size(self):
        return self.parallel_dims.dp_shard * self.parallel_dims.dp_replicate

    def get_data_parallel_group(self):
        return self._data_parallel_group

    def initialize(self):
        global _actor_engine
        self.trainer.checkpointer.folder = str(Path(gettempdir()) / f"verl-neuron-initial-{uuid4().hex}")
        super().initialize()
        if self.engine_config.forward_only:
            self.trainer.optimizers = None
            self.trainer.lr_schedulers = None
            for module in self.module:
                module.requires_grad_(False)
        else:
            _actor_engine = self
        for state in self.checkpointer.states.values():
            if hasattr(state, "cached_state_dict"):
                state.cached_state_dict = {}
        record_memory_history()

    def model_forward_step(self, *, inputs, extra_inputs=None, extra_kwargs=None):
        if len(self.module) != 1:
            raise ValueError("Trainium requires a single non-pipelined model part")
        return self.module[0](inputs, **(extra_inputs or {}), **(extra_kwargs or {}))

    @snapshot_memory_on_error
    def forward_step(self, micro_batch, loss_function, forward_only):
        pad_token_id = int(tu.get_non_tensor_data(micro_batch, "pad_token_id", 0))
        longest = int(micro_batch["input_ids"].offsets().diff().max())
        inputs, positions, labels, offsets = padded_inputs(
            micro_batch["input_ids"], seq_width_for(self.seq_ladder, longest), pad_token_id
        )
        device = self.trainer.device
        inputs, positions, labels = inputs.to(device), positions.to(device), labels.to(device)
        cp_mesh = self.parallel_dims.get_optional_mesh("cp")
        if cp_mesh is not None:
            from torchtitan.distributed.context_parallel import prepare_context_parallel_input

            # Shift labels and construct global positions before splitting so the
            # last token of a shard still predicts the first token of its neighbor.
            inputs, labels, kwargs = prepare_context_parallel_input(
                inputs, labels, {"positions": positions}, cp_mesh, device, load_balancer_type=None
            )
            positions = kwargs["positions"]
        with torch.autocast(device_type="neuron", dtype=torch.bfloat16):
            logits = self.model_forward_step(
                inputs=inputs, extra_inputs={"positions": positions}, extra_kwargs={"attention_masks": None}
            )
            temperature = micro_batch["temperature"]
            if isinstance(temperature, torch.Tensor):
                temperature = temperature.to(device)
                if temperature.ndim == 1:
                    temperature = temperature[:, None, None]
            calculate_entropy = tu.get_non_tensor_data(micro_batch, "calculate_entropy", False)
            log_probs, entropy = token_statistics(
                logits, labels, temperature, calculate_entropy, self.engine_config.log_prob_chunk_size
            )
            if cp_mesh is not None:
                # Each CP rank evaluates the same full verl loss. Backward selects
                # its local slice once; FSDP sums those gradients across CP ranks.
                group = cp_mesh.get_group()
                log_probs = Gather.apply(group, log_probs.contiguous(), 1, False)
                if entropy is not None:
                    entropy = Gather.apply(group, entropy.contiguous(), 1, False)
            model_output = {"log_probs": host_jagged(log_probs, offsets)}
            if calculate_entropy:
                model_output["entropy"] = host_jagged(entropy, offsets)
            if loss_function is None:
                if not forward_only:
                    raise ValueError("Training requires a loss function")
                loss, metrics = torch.zeros(()), {}
            else:
                loss, metrics = loss_function(
                    model_output=model_output, data=micro_batch, dp_group=self.get_data_parallel_group()
                )
        return loss, {"model_output": detach_tree(model_output), "loss": loss.detach().item(), "metrics": metrics}

    def hf_parameters(self):
        params = {}
        for module in self.module:
            params.update(module.state_dict())
        converted = self._to_hf_named_params(params)
        if self.model_config.hf_config.tie_word_embeddings:
            converted["lm_head.weight"] = converted["model.embed_tokens.weight"]
        return dict(sorted(converted.items()))

    def weight_sync_metadata(self):
        if self.lora is not None:
            return [(name, tuple(value.shape), "bfloat16") for name, value in self._adapter_tensors().items()]
        return [(name, tuple(value.shape), "bfloat16") for name, value in self.hf_parameters().items()]

    def _adapter_tensors(self):
        if self.adapter_gather is None:
            groups = mesh_axis_groups(self.parallel_dims)
            self.adapter_gather = AdapterGather(self.module, groups, self.checkpointer.pg, self.trainer.device)
        factors = self.adapter_gather(self.module)
        return adapter_tensors(self.module, factors, self.checkpointer.sd_adapter.to_hf, self.model_config.hf_config)

    def disable_adapter(self):
        if self.lora is None:
            return nullcontext()
        return disabled_adapters(self.module)

    def get_per_tensor_param(self, **kwargs):
        if self.lora is not None:
            # The base is frozen and already resident on every rollout worker.
            return iter(self._adapter_tensors().items()), None
        cpu_threshold = self.engine_config.weight_sync_cpu_gather_threshold_bytes

        def tensors():
            for name, value in self.hf_parameters().items():
                # Rollout consumes BF16. Cast local shards before gathering so
                # large FP32 embeddings do not exceed Neuron collective limits.
                value = value.detach().to(dtype=torch.bfloat16)
                if isinstance(value, DTensor):
                    if cpu_threshold and value.numel() * value.element_size() >= cpu_threshold:
                        # Large Qwen3-14B exports hit a native collective DMA
                        # alignment failure. Keep the full gather on the host;
                        # iter_weight_buckets copies bounded slices to Neuron.
                        value = value.to("cpu").full_tensor()
                    else:
                        value = value.full_tensor()
                yield name, value.contiguous()

        return tensors(), None

    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None, **kwargs):
        if hdfs_path:
            raise NotImplementedError("Trainium checkpoints require a shared local filesystem")
        Path(local_path).mkdir(parents=True, exist_ok=True)
        self.checkpointer.folder = str(local_path)
        self.checkpointer.interval = 1
        self.trainer.step = global_step
        if max_ckpt_to_keep is not None:
            self.checkpointer.keep_latest_k = max_ckpt_to_keep
        if not self.checkpointer.save(curr_step=global_step):
            raise RuntimeError("TorchTitan did not write the requested checkpoint")
        torch.distributed.barrier()
        # verl gives every update a different actor directory; TorchTitan's
        # retention only scans step-* children of its current directory.
        paths = getattr(self, "_saved_checkpoint_paths", [])
        path = str(Path(local_path).resolve())
        paths = [previous for previous in paths if previous != path] + [path]
        if max_ckpt_to_keep is not None and max_ckpt_to_keep > 0 and len(paths) > max_ckpt_to_keep:
            if torch.distributed.get_rank() == 0:
                for previous in paths[:-max_ckpt_to_keep]:
                    rmtree(previous)
            paths = paths[-max_ckpt_to_keep:]
        self._saved_checkpoint_paths = paths

    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False, **kwargs):
        if hdfs_path:
            raise NotImplementedError("Trainium checkpoints require a shared local filesystem")
        if not Path(local_path).is_dir():
            raise FileNotFoundError(local_path)
        self.checkpointer.folder = str(local_path)
        if not self.checkpointer.load(step=-1):
            raise RuntimeError(f"No complete TorchTitan checkpoint in {local_path}")
        torch.distributed.barrier()

    def to(self, device, model=True, optimizer=True, grad=True):
        # With optimizer offload, only optimizer_step loads the optimizer state, not the train-mode context.
        super().to(device=device, model=model, optimizer=optimizer and not self._offload_optimizer(), grad=grad)

    def _offload_optimizer(self):
        return bool(self.engine_config.optimizer_offload) and not self.engine_config.forward_only

    def optimizer_step(self):
        from torchtitan.distributed import utils

        from verl.utils.fsdp_utils import load_fsdp_optimizer, offload_fsdp_optimizer

        try:
            parameters = [parameter for module in self.module for parameter in module.parameters()]
            # Apply the GA trainer's TP replica synchronization before clipping and updating.
            if self.parallel_dims.tp > 1 and hasattr(utils, "sync_tp_replicate_grads"):
                utils.sync_tp_replicate_grads(parameters)
            norm = utils.clip_grad_norm_(
                parameters,
                self.config.training.max_norm,
                foreach=False,
                pp_mesh=None,
                ep_enabled=False,
            )
            # First host sync after backward: asynchronous device errors from backward surface here.
            finite = torch.isfinite(norm).item()
        except RuntimeError:
            dump_memory_snapshot("backward")
            raise
        if not finite:
            raise FloatingPointError("Trainium actor gradient norm is not finite")
        offload = self._offload_optimizer()
        # The state lives in the inner optimizers; OptimizersContainer's own state is empty.
        optimizers = list(getattr(self.optimizer, "optimizers", [self.optimizer]))
        try:
            if offload:
                for optimizer in optimizers:
                    load_fsdp_optimizer(optimizer, self.trainer.device)
            self.optimizer.step()
            if offload:
                for optimizer in optimizers:
                    offload_fsdp_optimizer(optimizer)
                if hasattr(torch, "neuron"):
                    torch.neuron.synchronize()  # the host copies are non-blocking
                    torch.neuron.empty_cache()
            return norm.item()
        except RuntimeError:
            dump_memory_snapshot("optimizer_step")
            raise
