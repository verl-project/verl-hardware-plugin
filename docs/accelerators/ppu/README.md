# Zhenwu PPU User Guide

## Introduction

This integration uses an unmodified verl `v0.9.1` checkout
(`1876b06d0a3e4e71e06230be10af14492ca8a75b`) with FSDP or Megatron training and
SGLang async rollout on PPU-ZW810E.

## Platform Summary

| Item | Description |
| --- | --- |
| Validated device | PPU-ZW810E (96 GiB per card in the recorded run) |
| Platform key | `ppu` |
| Device type | `cuda` (CUDA-compatible) |
| Vendor identifier | `zhenwu_ppu` |
| Communication backend | NCCL API backed by PCCL |
| Visibility / Ray resource | `CUDA_VISIBLE_DEVICES` / `GPU` |
| Platform selection | Set `VERL_PLATFORM=ppu` explicitly in the driver and workers |

## Getting Started

- [Installation Guide](install_guidance.md) — build `Dockerfile.sglang.ppu` on the official SDK 2.2.0 runtime or install into an existing runtime, and verify device access.
- [Quick Start](quick_start.md) — run Qwen3-0.6B GRPO on eight PPUs with FSDP or Megatron.
- [FAQ](faq.md) — diagnose platform selection, Ray scheduling, and weight synchronization.

Set these before importing verl or starting Ray workers. The container sets them by default:

```bash
export VERL_PLATFORM=ppu
export VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin
export VERL_USE_EXTERNAL_PLUGINS=none
export VERL_USE_UV=0
```

Set `CUDA_VISIBLE_DEVICES` to the devices allocated to your job. The plugin uses
Ray's built-in `GPU` resource; no custom `PPU` resource is needed. The GRPO launcher uses
local devices 0–7 and starts a local Ray instance.

## Usage

The container keeps unmodified verl `v0.9.1` at `/opt/verl-ppu/verl` and
this plugin at `/opt/verl-ppu/plugin`. The image already sets `VERL_SOURCE`,
`PYTHONPATH`, and the PPU plugin environment variables above. After mounting
the checkpoint and GSM8K data at `/models/Qwen3-0.6B` and `/data/gsm8k`, run
the Qwen3-0.6B GRPO example from the plugin directory:

```bash
cd /opt/verl-ppu/plugin
export MODEL_DIR=/models/Qwen3-0.6B
export DATA_DIR=/data/gsm8k
bash scripts/accelerators/ppu/run_qwen3_0_6b_grpo.sh fsdp
# Or use Megatron:
bash scripts/accelerators/ppu/run_qwen3_0_6b_grpo.sh megatron
```

When running outside the image, set `VERL_SOURCE` to a clean verl `v0.9.1`
checkout at commit `1876b06d0a3e4e71e06230be10af14492ca8a75b`; the launcher adds
both the plugin root and `VERL_SOURCE` to `PYTHONPATH`. See the
[Installation Guide](install_guidance.md) and [Quick Start](quick_start.md)
for image build, container startup, data preparation, and output details.

## v0.9.1 Adaptation List

- `PlatformPPU` overrides only vendor identity and runtime/device detection.
  Communication, rollout environment defaults, and profiling come from
  `PlatformCUDA`. Leave `USE_FLAGCX` unset or set it to `0` for the validated
  NCCL/PCCL path. Enabling FlagCX changes backend selection in verl v0.9.1;
  it has not been validated on PPU.
- The PPU launcher leaves `NCCL_NVLS_ENABLE` to the caller and defaults
  `SGLANG_MEMORY_SAVER_CUDA_GRAPH` to `false`. This targets the memory saver
  interaction, not all CUDA graphs. See the [FAQ](faq.md) for tested settings and limitations.
- When PPU is selected on a PPU runtime, registration redirects only the stock
  SGLang async rollout adapter. It does not import SGLang until the rollout
  resolves that adapter. The image installs the upstream PPU SGLang package
  unmodified. The [SGLang IPC patch](../../../verl_hardware_plugin/accelerators/ppu/patches/sglang_ipc_patch.py)
  adds a barrier on the inference tensor-parallel group after every named-tensor
  bucket only if the SGLang helper does not already have one. It calls
  `torch.cuda.ipc_collect()` after the final bucket before the cache flush.
  The plugin does not touch delta or dedicated LoRA weight sync, other platforms,
  or installed source files.

The [PPU IPC regression tests](../../../tests/accelerators/ppu/test_sglang_ipc_patch.py)
cover registration isolation, the pinned API contract, weight sync ordering,
and idempotence. They can run with `python3 -m pytest -q tests/accelerators/ppu`
against verl `v0.9.1` without importing SGLang or requiring devices.

## Qwen3-0.6B example

The [GSM8K reward comparison](benchmarks/qwen3_0_6b_gsm8k_grpo.md) shows the
first 100 GRPO steps for FSDP and Megatron with SGLang. See the
[quick start](quick_start.md#run-grpo) for the command for each backend.
