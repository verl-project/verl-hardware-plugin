# Zhenwu PPU installation

The [Dockerfile.sglang.ppu](../../../scripts/accelerators/ppu/docker/Dockerfile.sglang.ppu)
layers the external plugin and pristine verl `v0.9.1` over the official Flytiger
PPU SDK 2.2.0 image
(`pkg.flytiger-eco.com/docker_release/llm:sdk2.2.0-pytorch2.11.0-ubuntu24.04-cuda13.0-sglang0.5.17-py312-20261001`).
The file name and package versions follow the official
[`v0.9.1-SAIL` Dockerfile.sglang.ppu](https://github.com/flytiger-eco/verl-for-sail/blob/v0.9.1-SAIL/docker/Dockerfile.sglang.ppu).
The recipe does not provision drivers, build the SDK, or install CUDA extras
from upstream PyPI.

Unlike the vendor fork, this repository installs pristine verl and does not
patch verl or SGLang source files. PPU platform registration and the SGLang IPC
barrier and cleanup hooks are provided at runtime by the external
`verl-hardware-plugin` package.

## Prerequisites

- **Hardware:** Zhenwu PPU-ZW810E. The [quick start](quick_start.md) and reward
  comparison use eight 96 GiB PPUs on one node. The optional [hardware checks](faq.md#how-can-i-check-cuda-and-ipc-without-loading-a-model)
  require only one or two devices. Other card models and multi-node configurations
  are not validated here.
- **Host:** a matching vendor driver and the device nodes assigned to the job.
  Use a prepared PPU SDK 2.2.0 runtime with PCCL. PyTorch exposes PCCL through
  the NCCL process-group API; do not replace the vendor builds with stock CUDA wheels.
- **Runtime:** Ubuntu 24.04 / Python 3.12 with vendor PyTorch `2.11.0`, SGLang
  `SGLANG_VERSION=0.5.12+v0.2.0.ppu2.2.0`, `sglang-kernel`
  `SGLANG_KERNEL_VERSION=0.4.2.post2+v0.2.0.ppu2.2.0`, and CuPy
  `13.6.0+v0.1.0.ppu2.2.0`. The base image ships SGLang `0.5.17` and a matching
  newer kernel; the Dockerfile replaces them with the SGLang `0.5.12` pair used
  by verl `v0.9.1`. Keep the matching vendor Triton, Transformer Engine and
  FlashAttention builds.
- **Megatron and FLA:** the Dockerfile pins `megatron-core` at
  `MEGATRON_COMMIT=ba7b5ebce12af60627a80985792a1449ce45f46c`,
  `megatron-bridge` at
  `MEGATRON_BRIDGE_COMMIT=f83545d981f32310d96c3614008a99389d7ccc71`,
  `mbridge` at `MBRIDGE_COMMIT=641a5a01de71080b2200d10e369090e40c9a351c`,
  and `fla-core` / `flash-linear-attention` at `FLA_VERSION=0.5.2`. The build
  verifies the installed Git commits from package metadata rather than relying
  on release versions alone.
- **Attention stack:** the Dockerfile upgrades `transformer_engine` to
  `2.16+v0.1.0.ppu2.2.0` and removes the base image's `flash-attn-4`
  distribution so TransformerEngine and Megatron select the PPU-built
  FlashAttention 2 kernels instead of unsupported CuTe-DSL kernels.
- **Tools:** Git, `pip`, `setuptools` and `wheel`.

## Hardware verification and optional dependencies

The December 16, 2026 hardware checks used PPU-ZW810E (96 GiB), SDK 2.1.0,
driver `1.5.3-5239a4`, PCCL `2.1.0-11.bugfix.0.g54e08933.acclp`, verl `0.9.1`,
PyTorch `2.10.0+ppu2.1.0.cu130`, and SGLang `0.5.12+ppu2.1.0.cu130`. The
current Dockerfile targets the official SDK 2.2.0 image above; run the
container check below on the target host after building it.
Use a plugin checkout that includes the [shared rollout loader fix](https://github.com/verl-project/verl-hardware-plugin/pull/247).

Two-step compatibility checks also ran with Transformers `5.8.1` and Megatron-Bridge
`0.5.1`. Use the Dockerfile pins for the eight-card reward comparison.

CuPy `13.6.0+v0.1.0.ppu2.2.0` is installed by the Dockerfile but is not required
by the launcher or training path. Run `run_cuda_compatibility_checks.py --checks cupy`
only if you need to verify the direct CuPy NCCL communicator. See the [FAQ](faq.md)
for runtime findings.

## Build the image

1. Use the default official SDK 2.2.0 base image, or pass
   `--build-arg PPU_BASE_IMAGE=...` to select a mirror or digest of the same
   runtime. Do not mix SDK 2.1.0 and SDK 2.2.0 vendor packages.
2. The build needs access to the base image, the Flytiger Artifactory package
   index, the Aliyun PyPI mirror used for FLA packages, and GitHub for verl and
   the Megatron repositories. Pass a trusted Git mirror with
   `--build-arg VERL_GIT_URL=...` if needed; it must contain the same `v0.9.1`
   tag and commit. Do not put credentials in build arguments.
3. From the root of the plugin checkout, build with Docker Buildx:

```bash
docker buildx build --load \
    --build-arg VERL_GIT_URL="${VERL_GIT_URL:-https://github.com/verl-project/verl.git}" \
    --file scripts/accelerators/ppu/docker/Dockerfile.sglang.ppu \
    --tag verl-ppu-sglang:v0.9.1 .
```

The image installs pristine upstream verl `v0.9.1` at commit
`1876b06d0a3e4e71e06230be10af14492ca8a75b`, the pinned Megatron/FLA/SGLang and
PPU native packages, and the external plugin from this repository. It does not
use a local wheelhouse or patch installed SGLang sources: SGLang is installed
unpatched, and the plugin wraps verl's SGLang weight-sync helpers at runtime to
add the per-bucket IPC barrier and final `ipc_collect()`. The final build guard
checks package versions, Megatron Git commits, key imports, the clean upstream
verl checkout, plugin registration, and the installed SGLang IPC wrappers.

## Start the container

Run the image on a host with a compatible Zhenwu PPU driver. This example
maps one whole card for a device check. Replace `/dev/alixpu_ppu0` with the node
assigned to your job. For multiple cards, add one `--device` flag per allocated
PPU and keep the two common nodes. If your driver configuration requires
additional device nodes, pass those as well. Adjust `--shm-size` for your Ray
workload and host capacity.

```bash
docker run --rm -it --init --shm-size=16g \
    --device=/dev/alixpu \
    --device=/dev/alixpu_ctl \
    --device=/dev/alixpu_ppu0 \
    --entrypoint /bin/bash \
    verl-ppu-sglang:v0.9.1
```

For training, add read-only bind mounts for the staged checkpoint and Parquet
dataset (for example, `-v "$MODEL_DIR:/models/Qwen3-0.6B:ro"` and
`-v "$DATA_DIR:/data/gsm8k:ro"` before the image name). The image already sets
`VERL_PLATFORM=ppu`, `VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin`,
`VERL_USE_EXTERNAL_PLUGINS=none`, and `VERL_USE_UV=0`. The default working
directory is `/opt/verl-ppu/verl`; the plugin source and the GRPO launcher are
under `/opt/verl-ppu/plugin`.

## Verify in the container

After startup, check device visibility, installed versions, and the external
PPU SGLang IPC wrappers:

```bash
ppu-smi
python3 - <<'PY'
from importlib.metadata import version

import torch
from verl.plugin.platform import get_platform
from verl.workers.rollout.base import get_rollout_class
from verl.workers.rollout.sglang_rollout import sglang_rollout

platform = get_platform()
assert platform.vendor_name == 'zhenwu_ppu', platform.vendor_name
assert torch.cuda.is_available() and torch.cuda.device_count() > 0

adapter = get_rollout_class('sglang')
assert adapter is sglang_rollout.ServerAdapter
assert 'barrier' in sglang_rollout.sgl_update_weights.__code__.co_names
assert (
    'ipc_collect' in sglang_rollout.get_named_tensor_buckets.__code__.co_names
    or 'ipc_collect' in adapter.update_weights.__code__.co_names
)

print('platform:', platform.vendor_name, 'devices:', torch.cuda.device_count())
print('torch:', version('torch'), 'sglang:', version('sglang'),
      'sglang-kernel:', version('sglang-kernel'))
PY
```

The recorded [Qwen3-0.6B eight-PPU benchmark](benchmarks/qwen3_0_6b_gsm8k_grpo.md)
used the earlier SDK 2.1.0 vendor runtime, not the SDK 2.2.0 image built from this
Dockerfile.

## Install into an existing PPU runtime

Use this path if your SDK 2.2.0 runtime and Python dependencies are already
installed (for example, from an internal package index). Set `VERL_GIT_URL` to an
accessible mirror in a restricted network, or skip the clone if `VERL_SOURCE`
already points to a clean checkout of the pinned revision. Neither editable
install resolves dependencies or contacts a package index.

```bash
export PLUGIN_SOURCE=/path/to/verl-hardware-plugin
export VERL_SOURCE=/opt/verl-v0.9.1
export VERL_GIT_URL=https://github.com/verl-project/verl.git  # or an accessible mirror
git clone --depth 1 --branch v0.9.1 "$VERL_GIT_URL" "$VERL_SOURCE"
test "$(git -C "$VERL_SOURCE" rev-parse HEAD)" = 1876b06d0a3e4e71e06230be10af14492ca8a75b &&
    python3 -m pip install --no-index --no-deps --no-build-isolation -e "$VERL_SOURCE" -e "$PLUGIN_SOURCE"
```

Outside Docker, verify the installed Megatron commits against the ARG values in
the Dockerfile before launching. The launcher does not rebuild or validate the
SDK.
If a notebook exports `BASH_ENV` that resets `PATH`, activate the SDK environment
and `unset BASH_ENV` before invoking the launcher with `bash`.

Apply the environment settings in the [user guide](README.md). In an existing
runtime, the plugin supplies the same SGLang IPC wrapper when verl resolves the
SGLang rollout adapter; SGLang source changes are not required. Do not run
`uv sync` in this runtime.
