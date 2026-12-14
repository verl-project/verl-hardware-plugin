#!/usr/bin/env bash
# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
environment_root=${1:?Usage: setup_neuron_public.sh /absolute/environment/root}
[[ "$environment_root" == /* ]] || { echo "Use an absolute environment root." >&2; exit 1; }
uv_bin=${UV_BIN:-uv}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-"$environment_root/python"}
mkdir -p "$environment_root/sources"
environment="$environment_root/venv"
if [[ ! -x "$environment/bin/python" ]]; then
    "$uv_bin" venv --managed-python --python 3.12.13 "$environment"
fi
export VERL_NEURON_PYTHON="$environment/bin/python"

checkout_source() {
    local name=$1 url=$2 revision=$3 directory="$environment_root/sources/$1"
    if [[ ! -d "$directory/.git" ]]; then
        git init -q "$directory"
        git -C "$directory" remote add origin "$url"
        git -C "$directory" fetch -q --depth 1 origin "$revision"
        git -C "$directory" checkout -q --detach FETCH_HEAD
    fi
    [[ "$(git -C "$directory" rev-parse HEAD)" == "$revision" ]] || {
        echo "$name: existing checkout does not match $revision" >&2; exit 1;
    }
    git -C "$directory" diff --quiet HEAD || { echo "$name has local changes" >&2; exit 1; }
}

readarray -t revisions < <("$VERL_NEURON_PYTHON" - "$ROOT/compat/neuron.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    pins = json.load(stream)
for key in ("verl_commit", "torchtitan_neuron_commit", "vllm_neuron_commit"):
    print(pins[key])
PY
)
checkout_source verl https://github.com/verl-project/verl.git "${revisions[0]}"
checkout_source torchtitan-neuron https://github.com/aws-neuron/torchtitan-neuron.git "${revisions[1]}"
checkout_source vllm-neuron https://github.com/vllm-project/vllm-neuron.git "${revisions[2]}"
# Keep the checkout pristine for repeatable installs; patch a separate install tree.
verl_install=$(mktemp -d "$environment_root/verl-install.XXXXXX")
git -C "$environment_root/sources/verl" archive HEAD | tar -x -C "$verl_install"
"$VERL_NEURON_PYTHON" "$ROOT/scripts/accelerators/neuron/patch_verl_scheduler.py" "$verl_install"

excluded_packages=(
    # NIXL's metapackage requests both CUDA variants. Neuron uses only CUDA 12.
    nixl-cu13
    # Unused audio/video and profiling dependencies in verl/vLLM metadata.
    # vLLM 0.32's torchaudio pin also conflicts with its own PyTorch version.
    torchaudio torchcodec pynvvideocodec nvtx
    # GPU kernels/loaders from vLLM's CUDA wheel, unused by the native backend.
    flashinfer-python tilelang nvidia-cudnn-frontend fastsafetensors instanttensor
    nvidia-cutlass-dsl quack-kernels tokenspeed-mla humming-kernels
)

# SDK 2.34 provides a PyTorch 2.13 runtime family, required by vLLM 0.32 and its lite runtime.
# TorchTitan-Neuron advertises PyTorch 2.14; this combined 2.13 environment still needs hardware validation.
"$uv_bin" pip install --python "$VERL_NEURON_PYTHON" --torch-backend cpu \
    --index https://pip.repos.neuron.amazonaws.com --index-strategy unsafe-best-match \
    --excludes <(printf '%s\n' "${excluded_packages[@]}") \
    "torch==2.13.0+cpu" "torch-neuronx==2.13.3.1.53673+12cb4e6" \
    "libtorch-neuronx-lite==2.13.0.1.0.4452+284c23a0" \
    "vllm==0.32.0" "torch-xla==2.13.0" "torchvision==0.28.0+cpu" \
    "ray==2.55.0" "TransferQueue==0.1.11" \
    "transformers==5.16.1" "torchdata==0.11.0" "spmd-types==0.2.1" \
    "triton==3.8.0" "protobuf==6.33.6" \
    "neuronx-cc==2.29.16866.0+afdc7c06" "nki==0.8.0+44686950052.g5b291982" \
    "nixl==1.3.2" "nixl-cu12==1.3.2" "nvidia-cuda-runtime-cu12==12.9.79" \
    "setuptools==79.0.1" wheel orjson \
    -e "$verl_install[verl-core]" \
    -e "$environment_root/sources/torchtitan-neuron" \
    -e "$environment_root/sources/vllm-neuron" -e "$ROOT"
cp "$ROOT/compat/neuron.json" "$environment/neuron-source-revisions.json"
"$VERL_NEURON_PYTHON" - <<'PY'
import sys
import sysconfig
from pathlib import Path
prefix = Path(sys.prefix)
runtime = prefix / "lib/python3.12/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12"
links = prefix / "lib/nixl-cuda-stubs"
links.mkdir(exist_ok=True)
link = links / "libcudart.so.12"
if not link.exists():
    link.symlink_to(runtime)
# TorchXLA, imported by the public lite runtime, links against libpython.
shared_python = Path(sysconfig.get_config_var("LIBDIR")) / sysconfig.get_config_var("LDLIBRARY")
if shared_python.exists():
    for name in {shared_python.name, sysconfig.get_config_var("INSTSONAME")} - {None}:
        python_link = prefix / "lib" / name
        if not python_link.exists():
            python_link.symlink_to(shared_python)
PY

"$VERL_NEURON_PYTHON" "$ROOT/scripts/accelerators/neuron/check_neuron_environment.py"
printf 'source %q\nexport VERL_NEURON_PYTHON="$VIRTUAL_ENV/bin/python"\n' "$environment/bin/activate"
