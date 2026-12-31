# TorchTitan engine map: what is shared, what is Intel only

For TorchTitan 0.4 and later. The import direction is one way, so the shared part can be moved (for example to verl core)
without touching it:

```text
torchtitan_v04/            shared, names no device
  engine.py                TorchTitanV04Engine, 4 override points
  pipeline.py              1F1B / GPipe schedule, PipelineComm
  lora.py                  LoRA on TorchTitan's LoRATransform
  register_cuda.py         opt-in registration for NVIDIA GPUs
        ^
        | subclass
torchtitan_xpu_v04.py      registers for xpu, fills in the override points
        |
        v
torchtitan_xpu_v04_workarounds.py   one function or class per bug in another project
```

## Shared: `engines/torchtitan_v04/`

| File | What it does |
|------|--------------|
| `engine.py` | Hugging Face config to TorchTitan model config; the 0.4.0 and main config layouts; verl's `BaseEngine` on `TrainingEngine`; packed-sequence inputs; log-probs in slices instead of full logits; context parallelism; checkpoints and offload; full, sharded and delta weight export |
| `pipeline.py` | A schedule for micro-batches whose length changes every step (TorchTitan's schedules size their buffers once); tied embeddings under PP, which TorchTitan rejects; weight export from all stages |
| `lora.py` | verl's LoRA settings on TorchTitan's `LoRATransform`; adapter load, merged weights and PEFT export |

Override points of `TorchTitanV04Engine`: `pipeline_comm_cls`, `_before_build`, `_after_parallelize`,
`_enable_gradient_division`. All have a working default.

Two items in the shared part depend on the torch version, not on the device: TorchTitan main calls two functions that
torch 2.15 lacks. `allow_schedule_without_metadata_cleanup` covers building the pipeline schedule and
`_optimizer_load_on_older_torch` covers resuming from a checkpoint. Delete them when the minimum torch has the functions.

## Intel only: `engines/torchtitan_xpu_v04.py`

Registers the engine for `xpu` and calls the workarounds from the override points. It also warns about attention types
that XPU does not support yet.

## Workarounds: `engines/torchtitan_xpu_v04_workarounds.py`

To remove one: delete its function here and its call in `torchtitan_xpu_v04.py`.

The `ReduceOp.AVG` workaround is not in this file. The FSDP, VeOmni and both TorchTitan engines use PyTorch FSDP2 and
share one copy, `force_sum_reduction_on_all_fsdp_modules` in `engines/_fsdp2_common.py`. oneCCL does not plan to support
AVG on its scheduler path, so delete it only when no supported setup reaches that path (multi-node runs with
`CCL_ENABLE_SYCL_KERNELS=0` do today).

| Function | Bug | Delete when |
|----------|-----|-------------|
| `single_divide_on_all_fsdp_modules`, `single_divide_on_singleton_groups` | FSDP2 divides a one-rank group's gradient twice when SUM is forced | torch has pytorch#203693 |
| `register_qkv_dtype_hooks` | q/k dtype differs from v in flex attention; seen with the 0.3 engine only, a safeguard here | q/k/v are confirmed equal on every supported TorchTitan 0.4+ (they are on main) |
| `maybe_disable_flex_autotune` | flex max-autotune makes the first step take many minutes; cause not investigated | the autotune is fast enough |
| `disable_per_edge_p2p` | XCCL cannot split per-edge pipeline groups before torch 2.17 | TorchTitan v0.4.0 is dropped (main has torchtitan#5750) |
| `XPUPipelineComm` staging buffers | oneCCL IPC imports of fresh tensors grow device memory every step | the IPC cache growth is fixed |
| `XPUPipelineComm.sum_tied` | a oneCCL all-reduce sometimes left one stage with a wrong sum | the all-reduce is fixed |

`CCL_BUFFER_CACHE=0` (a setting, not code) bounds oneCCL's buffer cache under expert parallelism.

## TorchTitan 0.3.x: `engines/torchtitan_xpu.py`

A subclass of verl's stock engine, which covers 0.3.x. `registration.py` registers whichever of the two fits the installed
TorchTitan.
