# Intel XPU User Guide

Last updated: 10/30/2026.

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
lower to 2D block loads. On a B60 the stock kernel needs about 0.44 s for 4096 tokens (forward + backward, hidden size
1536, verl main of 2026-12-31); the plugin patch `fused_logprob_patch` brings it to about 0.12 s by enabling verl's own
tensor-descriptor path and a tile measured on B60. It applies only when all of these hold; otherwise verl's kernels run unchanged:

- Triton >= 3.9 with `tl.make_tensor_descriptor` (ships with torch 2.15 XPU wheels; torch 2.14 has Triton 3.8, where the
  tensor-descriptor path is 13x slower, so the patch stays off);
- every visible device has the same measured tile (today: B60 and B70; other devices keep verl's defaults until someone measures them);
- `VERL_XPU_FUSED_LOGPROB_PATCH` is not `0`.

`VERL_XPU_FUSED_LOGPROB_TILE="BM,BN,BK,num_warps,num_stages"` overrides the tile, for example to try an unlisted device.

verl sets some tile sizes in the kernel's autotune config and passes others in the kernel call, and this changes between
releases. The patch replaces each size wherever verl has it. `test_fused_logprob_patch_real_kernels.py` runs verl's real
forward and backward code without a GPU to catch a verl change that the patch does not handle.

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

It also copies `hidden` or `weight` before the kernels run when it is bf16/fp16 and its address is not 4-byte aligned (a
view at an odd element offset). Tensor-descriptor loads and PyTorch's XPU matmul return wrong values for such data
without an error (seen on B60, torch 2.15, Triton 3.9). Tensors at an aligned address are not copied.

## Docker

An Intel GPU image (verl + this plugin + vLLM) is built from `docker/xpu/` in verl-core. A system oneAPI install is
not needed at runtime. Build and run commands are in the [installation guide](./install_guidance.md).

## Related Documentation

- [verl plugin system](../../development.md)
