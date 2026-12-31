# NIXL checkpoint engine on XPU-only hosts

Lets `rollout.checkpoint_engine.backend: nixl` run on a host that has an Intel XPU and no CUDA, with no change to the user's config.

Code: `verl_hardware_plugin/accelerators/xpu/engines/xpu_nixl_checkpoint_engine.py`, registered from `verl_hardware_plugin/accelerators/xpu/registration.py`.

## When it applies

Only when torch sees an XPU and no CUDA device. A CUDA node keeps verl's own `nixl` engine, including the trainer node of a CUDA-trainer / XPU-rollout run. `mooncake` has its own XPU engine (see `mooncake_checkpoint_engine.md`). `sharded_p2p` does not use this engine: it takes its transport from `PlatformXPU.default_p2p_backend()`.

## What it does

verl's engine imports `cupy` at module level, defaults its buckets to `device="cuda"` and calls `torch.cuda.synchronize()`. On an XPU-only host the import fails, so `nixl` is not registered at all. The XPU engine registers under the same name and changes only:

| verl behaviour | On an XPU-only host |
|---|---|
| `device="cuda"` (engine default, or set in `engine_kwargs`) | `cpu`: host buckets, registered with NIXL as host memory |
| `device="xpu"` set explicitly | kept; see below |
| `pin_memory=True` for every non-CUDA bucket | kept for host buckets, dropped for XPU buckets, because torch can only pin host memory |
| module-level `import cupy` | if `cupy` cannot be imported, an empty stand-in module is there only while verl's module is imported, so other libraries still see that `cupy` is missing |
| `torch.cuda.synchronize()` | `torch.xpu.synchronize()` |
| `build_topology` with one rollout worker | rollout agents are sliced off first; verl's negative offsets return the whole list when there is a single worker |

Every translation is logged. `VERL_XPU_NIXL_DEVICE=cpu|xpu` overrides the choice.

## Device-memory buckets (`device="xpu"`)

They need NIXL built on a UCX with Level Zero support: UCX `--with-ze`, then NIXL from source. The stock `nixl` wheel is CUDA-only and cannot register XPU memory. Set `UCX_TLS` to include `ze_copy`; the engine sets `UCX_MEMTYPE_CACHE=n` if unset and warns when `UCX_TLS` lacks a `ze` transport. The stock wheel cannot do this, so the mode is opt-in and host buckets are the default. It also needs the shared-memory copy workaround for the Intel driver (`shm_weight_copy_patch`); without it, runs lost the device on the second or third weight update.

## Not covered

- A CUDA trainer with exactly one XPU rollout worker: the checkpoint manager then uses verl's own topology code on the CUDA node, which this engine does not change, and the setup stops before the first transfer. Use two or more rollout workers until verl's `build_topology` is fixed.

## If upstream changes

- **verl's engine becomes device-agnostic.** `register()` checks the verl source for `torch.cuda.synchronize` and `pin_memory=True` and skips the `torch` redirection when both are gone. The `device` translation and the topology slice are then the only active parts; delete the module once verl's default device comes from the platform.
- **A platform transport hook** (verl#8940, RFC verl#8919) would replace the per-engine device handling here.
