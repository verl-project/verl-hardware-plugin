# Mooncake checkpoint engine on XPU-only hosts

Lets `rollout.checkpoint_engine.backend: mooncake` run on a host that has an Intel XPU and no CUDA, with no change to the user's config.

Code: `verl_hardware_plugin/accelerators/xpu/engines/xpu_mooncake_checkpoint_engine.py`, registered from `verl_hardware_plugin/accelerators/xpu/registration.py`.

## Requirement: an XPU build of Mooncake

The PyPI wheel (`mooncake-transfer-engine`) is CUDA-linked and cannot be imported on an XPU host. XPU support exists only in Mooncake's TENT transport and must be built from source:

    pip install . -Ccmake.define.CMAKE_C_COMPILER=icx -Ccmake.define.CMAKE_CXX_COMPILER=icpx \
        -Ccmake.define.USE_TENT=ON -Ccmake.define.USE_XPU=ON -Ccmake.define.USE_CUDA=OFF

(oneAPI `icpx` required.) If `mooncake` cannot be imported, the engine is simply not registered.

## When it applies

Only when torch sees an XPU and no CUDA device, and `mooncake` imports. A CUDA node keeps verl's own engine.

## What it changes

| verl behaviour | On an XPU-only host |
|---|---|
| `device="cuda"` (engine default, or in `engine_kwargs`) | `cpu`: host buckets registered with Mooncake as DRAM |
| `device="xpu"` set explicitly | kept |
| protocol `"rdma"` | `"tcp"` when `/sys/class/infiniband` is empty, otherwise `"rdma"` |
| `MC_USE_TENT` | set to `1` if unset |
| `RDMAV_FORK_SAFE` | set to `1` if unset while `MC_USE_TENT=1`: TENT aborts with `ibv_fork_init: No such file or directory` inside a verl worker otherwise (B60 to B60 across nodes) |

Overrides: `VERL_XPU_MOONCAKE_DEVICE=cpu|xpu`, `VERL_XPU_MOONCAKE_PROTOCOL=tcp|rdma`.

## Not covered

- RDMA and dma-buf transfers between nodes were not measured.
- A CUDA trainer with an XPU rollout: this engine is not registered on the CUDA node, and the Intel to NVIDIA route is not validated.
- `device="xpu"` buckets over a real weight sync were not measured.
