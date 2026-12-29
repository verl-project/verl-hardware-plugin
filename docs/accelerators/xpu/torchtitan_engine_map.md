# TorchTitan engine map: what is generic, what is Intel, what can be removed

The TorchTitan engine files live under `accelerators/xpu/`, but most of the code is not XPU specific. This page tags
every part, so that a part can be found, upstreamed to verl core, or deleted when its cause is gone.

Tags:

- **G** generic: verl to TorchTitan 0.4 glue. Nothing in it names a device. It is a candidate for verl core, which still
  pins `torchtitan==0.3.0` and imports modules TorchTitan 0.4 removed. Not run on CUDA; "generic" comes from reading the code.
- **S** Intel setup: needed to run on XPU, but not a bug workaround. Stays as long as the engine is registered for `xpu`.
- **W** workaround: avoids a bug in another project. Each has a "delete when" condition.

Function names are the stable reference.

## `engines/torchtitan_xpu_v04_workarounds.py` (all **W**)

Holds the five workarounds that used to sit in the main engine file: `_force_sum_reduction_on_all_fsdp_modules`,
`_single_divide_on_singleton_groups`, `_register_qkv_dtype_hooks` with `_align_qkv_dtype_pre_hook`, and
`_maybe_disable_flex_autotune`. Its docstring has the same "delete when" table. Deleting a workaround means deleting its
function here and its call in `torchtitan_xpu_v04.py`.

## `engines/torchtitan_xpu_v04.py` (TorchTitan 0.4 and main)

| Part | Tag | Notes |
|------|-----|-------|
| `derive_torchtitan_name_and_flavor`, `_match_flavor`, `_torchtitan_name`, `_hf_num_experts`, `build_torchtitan_model_config`, `_qwen3_config_from_sizes` | G | Hugging Face config to TorchTitan model config |
| `_moe_router_configs`, `_disable_moe_aux_loss` | G | MoE router and aux-loss handling |
| `_parallelism_config`, `_training_config`, `_training_engine_kwargs`, `_graphs_flag` | G | TorchTitan 0.4 and main config layouts |
| `_cp_load_balancer_config`, `_restore_token_order`, `ContextParallelGather`, `_needs_gather` | G | Context parallelism; the env var carries an `XPU` name only |
| `_GatherVocab`, `_token_logprobs_and_entropy`, `_vocab_parallel_logprobs_and_entropy`, `_ChunkedLogProbHead` | G | Sliced and vocab-parallel log-probs |
| `_reshard_all_fsdp_modules`, `enable_fsdp_gradient_division` | G | verl needs gradients averaged over dp ranks; TorchTitan sets divide factor 1.0 |
| Class `TorchTitanXPUV04Engine`: `__init__`, `initialize`, data-parallel and offload accessors, `forward_backward_batch`, `prepare_model_inputs`, `prepare_model_outputs`, `forward_step`, `optimizer_*`, `lr_scheduler_step`, checkpoint methods | G | verl `BaseEngine` implemented on TorchTitan's `TrainingEngine` |
| `get_per_tensor_param`, `get_per_tensor_param_shard`, `get_per_tensor_param_delta_shard`, `_hf_named_state`, `_iter_hf_experts`, `_to_hf_named_params`, `_lora_mode`, `_peft_config`, `_iter_lora_weights` | G | Weight export to the rollout engine |
| `_EngineCtx`, `TorchTitanXPUV04EngineWithLMHead`, `@EngineRegistry.register(... device="xpu", vendor="intel")` | S | Registration for `xpu`. A core version would register per device |
| `_memlog` (`VERL_XPU_TORCHTITAN_MEMLOG`) | S | Debug aid, uses `torch.xpu.*` |
| `to()`: `torch.xpu.synchronize()` and `empty_cache()` | S | Offload path calls `torch.xpu` directly; core would use verl's device helper |
| Warning for `attn_type=varlen` ("needs the XPU varlen kernel") and the flex-only advice | S | Torch 2.15 has no XPU varlen kernel; torch 2.17 nightly has |
| `_loss_scale` and `_dp_division_pending` in `__init__` | W | Scales the loss when there is no shard axis, because of the same double division. Related to the row above; check whether it is still needed once torch has the fix |

## `engines/torchtitan_xpu_v04_pp.py` (pipeline parallelism)

| Part | Tag | Notes |
|------|-----|-------|
| `run_schedule`, `schedule` (1F1B and GPipe), `PipelineComm.send`/`recv` with the shape header, `PipelineComm.stream` | G | Own schedule, because verl's packed micro-batches change length every step and TorchTitan's schedules size buffers once |
| `TiedLastStageAdapter`, `tied_embedding_group`, `tied_weight`, `check_tied_shards`, `check_tied` | G | Tied embeddings under PP (TorchTitan rejects weight tying under PP) |
| `allow_schedule_without_metadata_cleanup` | W | TorchTitan main calls a torch method that torch 2.15 lacks. Delete when torch has it |
| `disable_per_edge_p2p` | W | XCCL cannot split per-edge pipeline groups (TorchTitan #5750). Delete when XCCL can |
| Staging buffers in `PipelineComm` (`VERL_XPU_TORCHTITAN_PP_STAGING`) | W | Fresh tensors make oneCCL IPC imports grow device memory every step. Delete when the IPC cache growth is fixed |
| Receive the oldest gradient before sending the next activation (in `run_schedule`) | W | Blocking XCCL send/recv deadlocks the textbook order. Delete when send/recv no longer blocks |
| `PipelineComm.sum_with_peer_stage`, `sum_tied_grads` (`VERL_XPU_TORCHTITAN_PP_TIED_SUM`) | W | A oneCCL all-reduce sometimes left one stage with a wrong sum. Delete when the all-reduce is fixed; the code also calls `torch.xpu.synchronize()` |

## `engines/torchtitan_xpu_v04_lora.py` (LoRA)

All **G**: TorchTitan's `LoRATransform`, adapter split, merged weights and PEFT export. Only the docstring says XPU.

## Other files

| File | Tag | Notes |
|------|-----|-------|
| `engines/torchtitan_xpu.py` | S | Engine for TorchTitan 0.3.x, which verl core already has. It only adds the XPU workarounds |
| `registration.py` | S | Registers the engines; exactly one registers for a given TorchTitan |
| `CCL_BUFFER_CACHE=0` (a setting, not code) | W | oneCCL's buffer cache grows without bound on uneven all-to-all (expert parallelism). Delete when it is bounded |

## Rough size

By function size, about 75 lines moved to `torchtitan_xpu_v04_workarounds.py`; `torchtitan_xpu_v04.py` keeps about 30 lines of **S**. The other roughly 1,250
lines are **G**. In `torchtitan_xpu_v04_pp.py` about 100 of 378 lines are **W**; the rest is **G**. The per-file
split is an estimate from reading function bodies, not a measurement.
