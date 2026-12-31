# Intel XPU User Guide

Last updated: 12/31/2026.

## Introduction

This document describes how to use verl for reinforcement learning training on Intel XPU
(Arc Pro / Data Center GPU Max). Intel XPU support ships as an external plugin package
(`verl_hardware_plugin`), not baked into the verl source tree.

## Directory Structure

```text
verl_hardware_plugin/accelerators/xpu/
├── platform_xpu.py                  # Platform metadata + profiler hook
├── registration.py                  # Engine registration on import
├── engines/fsdp_xpu.py              # FSDP/FSDP2 actor + critic engines
├── engines/megatron_xpu.py          # Megatron engine registration (Work in Progress — not yet validated end-to-end)
├── engines/torchtitan_xpu.py        # TorchTitan 0.3.x engine
├── engines/torchtitan_v04/          # TorchTitan >= 0.4 engine, shared part: names no device (engine, pipeline, lora)
├── engines/torchtitan_xpu_v04.py    # ... its XPU layer: registration and hooks
├── engines/torchtitan_xpu_v04_workarounds.py  # ... workarounds for oneCCL / PyTorch bugs, each with "delete when"
├── patches/reduce_avg_allreduce_patch.py  # xccl ReduceOp.AVG workaround
├── patches/ray_device_pin_patch.py        # pins each Ray worker to its assigned device (otherwise every rank lands on xpu:0)
├── patches/fused_logprob_patch.py         # switches verl's fused Triton log-prob kernels to the tensor-descriptor path (Triton >= 3.9)
├── patches/fused_logprob_dispatch_patch.py # lets verl's fused log-prob dispatcher accept xpu (it lists only cuda and npu)
├── profilers/itt_profile_xpu.py     # ITT range markers + VtuneProfiler
└── profilers/register_vtune.py      # claims `profiler.tool: vtune`
```

```text
docs/accelerators/xpu/
├── README.md              # This file
├── install_guidance.md    # Installation guide
├── quick_start.md         # Quick start
└── profiling.md           # Intel VTune (ITT) profiling
```

## Getting Started

- [Installation Guide](./install_guidance.md) — prerequisites and environment setup
- [Quick Start](./quick_start.md) — run a GRPO training example and verify the platform
- [Profiling](./profiling.md) — capture an Intel VTune (ITT) trace

## Platform Summary

| Item | Description |
|------|-------------|
| Device type | `xpu` |
| Vendor identifier | `intel` |
| Communication backend | `xccl` (oneCCL) |
| Device visibility env var | `ZE_AFFINITY_MASK` |
| Ray resource name | `GPU` |
| IPC support | No |

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `VERL_PLATFORM` | Optional. Auto-detection already selects `intel` once the plugin is installed and `torch.xpu` is available; set `intel` only to force the choice |
| `VERL_USE_EXTERNAL_PLUGINS` | `auto` (default) discovers this plugin via entry_points; `none` disables discovery |
| `ZE_AFFINITY_MASK` | Selects physical device indices visible to this process, e.g. `0,1` |
| `ONEAPI_DEVICE_SELECTOR` | Must be left unset alongside `ZE_AFFINITY_MASK` — see [quick_start.md](./quick_start.md) |

## Fused log-prob kernels (`actor_rollout_ref.model.use_fused_kernels`, `impl_backend: triton`)

verl's fused Triton lm_head + log-prob/entropy kernel loads tiles with pointer arithmetic, which Intel's Triton does not
lower to 2D block loads. On a B60 the stock kernel needs about 1.3-1.5 s for 4096 tokens (forward + backward); the plugin
patch `fused_logprob_patch` brings it to about 0.12 s by enabling verl's own tensor-descriptor path and a tile measured
on B60. It applies only when all of these hold; otherwise verl's kernels run unchanged:

- Triton >= 3.9 with `tl.make_tensor_descriptor` (ships with torch 2.15 XPU wheels; torch 2.14 has Triton 3.8, where the
  tensor-descriptor path is 13x slower, so the patch stays off);
- every visible device has the same measured tile (today: B60 and B70; other devices keep verl's defaults until someone measures them);
- `VERL_XPU_FUSED_LOGPROB_PATCH` is not `0`.

`VERL_XPU_FUSED_LOGPROB_TILE="BM,BN,BK,num_warps,num_stages"` overrides the tile, for example to try an unlisted device.

verl's dispatcher for this backend (`_get_backend_kernels` in `verl/workers/kernel/linear_cross_entropy/triton/lce_kernel.py`)
lists only `cuda` and `npu` and raises `Unsupported device type: xpu` otherwise. The patch `fused_logprob_dispatch_patch`
makes `xpu` use the same kernels as `cuda`. It does nothing if verl already accepts `xpu`; switch it off with
`VERL_XPU_FUSED_LOGPROB_DISPATCH_PATCH=0`.

The same patch also switches those kernels from `triton.language.extra.cuda.libdevice` to the backend-dispatching
`triton.language.extra.libdevice`, which Triton resolves to Intel's math library for XPU kernels (and to CUDA's for
CUDA kernels). The CUDA one compiles softcap (`libdevice.tanh`) to an NVIDIA function Intel's Triton cannot link, and
the kernel then fails to load with `ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED`. A verl that already imports the
backend-dispatching module is left alone.

On XPU it also makes the default backward accumulate dHidden in fp32 across vocabulary chunks, as it does on CUDA.
verl enables that only when `hidden.is_cuda`, so on XPU dHidden was rounded to bf16 after every 9504-column vocabulary
chunk (16 chunks at vocab 151936: 0.73% vs 0.23% error against fp64 on B60, no measurable time cost). The patch logs a WARNING
if verl's code changed so this can no longer be applied; `VERL_XPU_FUSED_LOGPROB_FP32_DHIDDEN=0` switches only this
part off.

## TorchTitan engine (`model_engine=torchtitan`)

The plugin registers its own TorchTitan engine for `xpu`; verl's stock engine imports modules that TorchTitan 0.4
removed. Whichever TorchTitan is installed decides which file registers: `torchtitan_xpu.py` for 0.3.x,
`torchtitan_xpu_v04.py` for 0.4 and later. The 0.4 engine uses TorchTitan to build, parallelize, checkpoint and
optimize the model; verl keeps its own micro-batch loop and loss.

Tested on B60 with TorchTitan `v0.4.0` and with TorchTitan `main` at `e57a7673` (2026-12-27), both on torch 2.15.
The engine reads the configuration layout of whichever TorchTitan is installed (main moved the FSDP options into
`parallelism.storage_sharding` and the dtypes into `PrecisionConfig`). TorchTitan `main` also needs its own
dependencies (`spmd_types`, `torch_remat`, `torch_checkpointing`; see its `pyproject.toml`) and targets a torch
nightly; on torch 2.15 the engine supplies the two functions main calls that torch 2.15 lacks (one for building the
pipeline schedule, one for resuming from a checkpoint).

Requirements for the 0.4 engine:

- a verl that has the `verl.utils.distributed` package (verl PR #8978, merged 2026-12-03). With an older verl the engine
  cannot be imported; the plugin logs a warning with the import error and `model_engine=torchtitan` ends with
  `Unknown backend: torchtitan`;
- `dpctl` in the image. Without it Ray does not count Intel GPUs as `GPU` and verl stops with
  `Total available GPU 0 is less than total desired GPU`.

Settings to use on XPU (for both `actor_rollout_ref.actor.torchtitan` and `actor_rollout_ref.ref.torchtitan`):

| Setting | Why |
|---------|-----|
| `attn_type=flex` | on torch 2.15; `attn_type=varlen` needs the XPU varlen kernel, which the torch 2.17 nightly has and 2.15 does not |
| `VERL_XPU_TORCHTITAN_FLEX_AUTOTUNE=0` | without it the flex kernel compiles with max-autotune and the first step takes many minutes |
| `ref.torchtitan.param_offload=True` | for 4B and larger models on a 24 GB card; the reference model otherwise runs out of memory next to vLLM |
| `CCL_BUFFER_CACHE=0` | for expert parallelism (MoE all-to-all); oneCCL's buffer cache grows without bound on uneven all-to-all |

Parallel layouts: `data_parallel_shard_size` (FSDP2), `tensor_parallel_size`, `context_parallel_size`,
`pipeline_parallel_size` and `expert_parallel_size`, plus LoRA through `model.lora_rank` (TorchTitan's
`LoRATransform`). Pipeline parallelism combines with FSDP2, tensor parallelism and expert parallelism (tested
PP2×TP2 and PP2×EP2 on 4 cards); TP=8 was tested on 8 cards.

Engine-specific environment variables (`VERL_XPU_*` exist only in the XPU layer, `VERL_TORCHTITAN_*` in the shared engine):

| Variable | Default | Purpose |
|----------|---------|---------|
| `VERL_XPU_TORCHTITAN_FLEX_AUTOTUNE` | `1` | `0` compiles the flex kernel without max-autotune |
| `VERL_TORCHTITAN_PP_SCHEDULE` | `1f1b` | `gpipe` runs all forwards before all backwards; it keeps every micro-batch's activations and needs far more memory |
| `VERL_XPU_TORCHTITAN_PP_STAGING` | `1` | stage send/recv through persistent buffers; `0` sends fresh tensors, which makes oneCCL's IPC imports grow device memory every step |
| `VERL_XPU_TORCHTITAN_PP_TIED_SUM` | `p2p` | how the first and last stage add their tied embedding gradients; `allreduce` uses a oneCCL all-reduce, which sometimes left one stage with a wrong sum |
| `VERL_TORCHTITAN_PP_TIED_CHECK` | `1` | after every tied-gradient sum and optimizer step, compare the two stages' copies (three norms) and warn if they differ; `0` turns it off |
| `VERL_TORCHTITAN_CP_LOAD_BALANCER` | contiguous | `headtail` or `ptrr` picks a TorchTitan context-parallel load balancer |
| `VERL_TORCHTITAN_MEMLOG` | off | `1` prints per-phase device memory, including memory outside PyTorch's allocator |

### What is reusable and what is Intel only

verl's stock `torchtitan` engine imports modules TorchTitan 0.4 removed, so it cannot start with TorchTitan 0.4 on any
device. The code that fixes this is device neutral and kept apart from the Intel code:

| Part | Where | Lines (about) |
|------|-------|-------|
| Shared engine: verl on TorchTitan's `TrainingEngine` with FSDP2, TP, CP, PP, EP, LoRA and weight export | `engines/torchtitan_v04/` | 1,860 |
| XPU layer: registration and three hooks | `engines/torchtitan_xpu_v04.py` | 50 |
| Workarounds for oneCCL and PyTorch bugs | `engines/torchtitan_xpu_v04_workarounds.py` | 220 |

The shared part never imports the other two, and a unit test checks that it names no accelerator. Another device needs a
subclass and a registration; `torchtitan_v04/register_cuda.py` does that for NVIDIA GPUs and is opt-in:

```bash
export VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin.accelerators.xpu.engines.torchtitan_v04.register_cuda
python -m verl.trainer.main_ppo model_engine=torchtitan ...
```

See [torchtitan_engine_map.md](./torchtitan_engine_map.md) for what each file does.

### Workarounds, and what makes each one go away

The engine also carries workarounds for bugs in other projects. Each one is small and can be deleted once its cause
is fixed.

| Workaround | Bug it avoids | Owner | Delete when |
|------------|---------------|-------|-------------|
| FSDP2 reductions use SUM (`set_force_sum_reduction_for_comms`) | oneCCL has no `ReduceOp.AVG` on its scheduler path: it raises or returns wrong values | oneCCL (no fix planned on that path) | no supported setup uses that path (multi-node with `CCL_ENABLE_SYCL_KERNELS=0` does today) |
| One-rank FSDP groups divide the gradient once | FSDP2 divides a one-rank group's gradient twice when SUM is forced (torch 2.15), which halves expert gradients when `expert_parallel_size` equals the data-parallel size | PyTorch FSDP2 (fixed in PyTorch `main` by pytorch#203693) | torch includes that fix; the workaround is then a no-op |
| Qwen3 q/k are cast to v's dtype before flex attention | autocast leaves q/k in fp32 in the 0.3 engine; with TorchTitan main q/k/v already arrive in bf16 and the cast does nothing | verl's 0.3 engine | the 0.3 engine is dropped |
| `VERL_XPU_TORCHTITAN_FLEX_AUTOTUNE=0` | the flex kernel compiles with max-autotune and the first step takes many minutes | not investigated | not investigated |
| `attn_type=flex` instead of `varlen` | no XPU varlen kernel in torch 2.15 | PyTorch XPU | torch 2.17 nightly has it (varlen then works) |
| Pipeline stages send and receive through persistent buffers (`VERL_XPU_TORCHTITAN_PP_STAGING`) | fresh tensors make oneCCL IPC imports grow device memory every step | oneCCL | the IPC cache growth is fixed |
| The tied embedding gradient is summed point-to-point (`VERL_XPU_TORCHTITAN_PP_TIED_SUM`) | a oneCCL all-reduce sometimes left one stage with a wrong sum | oneCCL | the all-reduce is fixed |
| `CCL_BUFFER_CACHE=0` for expert parallelism | oneCCL's buffer cache grows without bound on uneven all-to-all | oneCCL | the cache is bounded |

MoE rollout also needs the vLLM weight-reload fix (`vllm_moe_reload_patch`, a separate change).

## Docker

An Intel GPU image (verl + this plugin + vLLM) is built from `docker/xpu/` in verl-core. A system oneAPI install is
not needed at runtime. Build and run commands are in the [installation guide](./install_guidance.md).

## Related Documentation

- [verl plugin system](../../development.md)
