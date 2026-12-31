# Zhenwu PPU FAQ

## Why does verl select NVIDIA even though `ppu-smi` sees cards?

The PPU auto-detection probe runs `ppu-smi`. The built-in NVIDIA probe runs
first and can also succeed on a CUDA-compatible PPU when `nvidia-smi` works.
Explicit selection still checks the vendor PyTorch build and device availability
without requiring SMI in CPU-only workers. Set `VERL_PLATFORM=ppu` and
`VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin` before starting the driver and
Ray workers. If using an existing Ray cluster, verify the same settings and
Python environment in the workers. Check the runtime with:

```bash
ppu-smi
python3 - <<'PY'
from importlib.metadata import version
import torch
import verl
from verl.plugin.platform import get_platform

p = get_platform()
print('platform:', p.vendor_name, p.device_name, p.ray_resource_name())
print('verl:', version('verl'), verl.__file__)
print('torch:', version('torch'), 'visible devices:', torch.cuda.device_count())
print('sglang:', version('sglang'), 'sglang-kernel:', version('sglang-kernel'))
PY
```

The expected platform is `zhenwu_ppu cuda GPU`. Use PyTorch distribution metadata
for the vendor build suffix; `torch.__version__` may not include it.
If zero devices are visible, check container device mappings and
`CUDA_VISIBLE_DEVICES` before debugging verl.

## Why are Ray placement groups pending or why does Ray hang on startup?

PPU uses Ray's built-in `GPU` resource, not a custom `PPU` resource. Check that
`trainer.n_gpus_per_node`, the visible device list, and the requested tensor parallel sizes
match. Use `ray status` for an existing cluster. For single-node offline
runs, the [quick start](quick_start.md) starts a local Ray instance and passes
its IPv4 address explicitly. Keep `RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1`
for that documented configuration.

## Why does the SGLang adapter reject my runtime, or stall during weight sync?

The adapter checks verl `0.9.1` and SGLang `0.5.12`. Vendor local build suffixes
such as `0.5.12+v0.2.0.ppu2.2.0` are accepted, while dev and pre-release versions
are rejected. Verify the installed versions and the pinned packages in the
[installation guide](install_guidance.md).

The image installs SGLang unmodified. When verl resolves the registered SGLang
rollout adapter on a PPU runtime, the plugin wraps two helpers at runtime. The
`get_named_tensor_buckets` wrapper yields the named-tensor IPC buckets and calls
`torch.cuda.ipc_collect()` after normal exhaustion of the final bucket, before
the generation cache is flushed. The `sgl_update_weights` wrapper synchronizes
the inference tensor-parallel group after every bucket. All inference TP ranks
must join the same group.

The plugin logs `Installed PPU SGLang per-bucket IPC barrier` and `Installed PPU
SGLang final IPC cleanup` at INFO level. If a helper already contains the
corresponding `barrier` or `ipc_collect` call, the plugin leaves it unchanged
instead of stacking wrappers. Use the worker logs to check where the transfer
stops and confirm that `VERL_PLATFORM=ppu` and
`VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin` are set in every process.

## Does a zero reward or gradient mean that weight sync is broken?

Not necessarily. GRPO needs different rewards within a prompt's group to give
that group a learning signal. Inspect the answers for response truncation and
the GSM8K `####` final-answer format. For Qwen3-0.6B, try a longer generation
budget, disable thinking, or use an easier subset without changing the reward
function. A completed sync does not prove that weights changed. Check for a finite,
nonzero `actor/grad_norm` and compare the same weight samples before and after
the update.

## How can I check CUDA and IPC without loading a model?

From the plugin checkout, run the following on two allocated PPUs in a separate
shell. The first command checks single-device CUDA APIs; `pccl` checks
collectives on two ranks. `registration` checks the driver and a Ray worker.
`tp2` verifies cross-process tensor contents and synchronization on both ranks.

```bash
export VERL_SOURCE=${VERL_SOURCE:-/path/to/verl-v0.9.1}
export CUDA_VISIBLE_DEVICES=0,1
python3 tests/accelerators/ppu/run_cuda_compatibility_checks.py
python3 tests/accelerators/ppu/run_cuda_compatibility_checks.py --checks pccl
check=tests/accelerators/ppu/run_hardware_checks.py
timeout -k 60s 10m python3 "$check" registration
timeout -k 60s 10m python3 -m torch.distributed.run --standalone --local-addr=127.0.0.1 --nproc-per-node=2 "$check" tp2
```

## Which CUDA features worked on PPU?

On the [tested ZW810E stack](install_guidance.md#hardware-verification-and-optional-dependencies),
`PlatformPPU` only needed to override vendor identity and device detection.
The inherited CUDA methods passed device selection (including reversed device
order), memory allocation, host registration and unregistration, graph capture
and replay, and cross-process IPC checks. Allocator snapshots confirmed that
expandable segments were active. Asight captured the NVTX range, profiler
start/stop calls and GPU kernels. This verifies the hooks, not NVIDIA tooling.

Both the driver and a Ray worker selected `zhenwu_ppu`. Two-rank PCCL AllGather,
ReduceScatter and AllReduce returned the expected values. The TP2 IPC check
transferred three 64 MiB buckets per rank, with three barriers and one final
cleanup per rank.

## Can SGLang use decode CUDA graphs with Memory Saver?

Yes, but leave graph capture outside Memory Saver on this stack. The following
settings passed two GRPO steps with SGLang TP2:

- `actor_rollout_ref.rollout.enforce_eager=False`
- `+actor_rollout_ref.rollout.engine_kwargs.sglang.disable_piecewise_cuda_graph=True`
- `SGLANG_MEMORY_SAVER_CUDA_GRAPH=false` in the rollout worker environment

Memory Saver still managed weights and KV cache. Its standalone pause/resume
check also passed. Setting `SGLANG_MEMORY_SAVER_CUDA_GRAPH=true` triggered a
Python assertion during capture: the installed Megatron overlay selects
`hook_mode="torch"` on import, but `torch_memory_saver.cuda_graph()` requires
`hook_mode="preload"`. This is a software conflict, not a general PPU graph
limitation. The GRPO launcher uses eager execution.

## Must I set `NCCL_NVLS_ENABLE=0` on PPU?

The launcher did not need to set it explicitly. Two-step TP2 eager training
passed with the variable unset at launch and with it set to `0`. In both runs
the SGLang scheduler processes saw `0`, so these runs do not establish behavior
with the variable absent in workers. Check worker environments before drawing
conclusions from driver settings. Both runs used `NCCL_CUMEM_ENABLE=0`.

## What is outside the validated scope?

This integration covers colocated FSDP + SGLang and Megatron + SGLang with
named-tensor IPC. vLLM, disaggregated or multi-node training, dedicated
LoRA/delta weight transfer, and NVIDIA profiling are not validated by these
guides. See the [Qwen3-0.6B example](benchmarks/qwen3_0_6b_gsm8k_grpo.md)
for the 100-step reward comparison.
