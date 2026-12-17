# syntax=docker/dockerfile:1
# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

# Use a prepared PPU SDK 2.1.0 Megatron/SGLang runtime, not a generic CUDA image.
# PPU_BASE_IMAGE has no usable default. See docs/accelerators/ppu/install_guidance.md.
ARG PPU_BASE_IMAGE=scratch
FROM ${PPU_BASE_IMAGE}

ARG VERL_GIT_URL=https://github.com/verl-project/verl.git
# Ignore notebook startup profiles and older checkouts inherited from the base.
ENV BASH_ENV="" \
    PYTHONPATH="" \
    VERL_SOURCE=/opt/verl-ppu/verl \
    CUDA_HOME=/usr/local/PPU_SDK/CUDA_SDK \
    NVTE_CUDA_INCLUDE_DIR=/usr/local/PPU_SDK/CUDA_SDK/include \
    SGLANG_SAIL_FLA_CUDA=0 \
    VEOMNI_VERBOSITY=ERROR \
    VERL_PLATFORM=ppu \
    VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin \
    VERL_USE_EXTERNAL_PLUGINS=none \
    VERL_USE_UV=0

WORKDIR /opt/verl-ppu

# The named context can be empty when the base already has both matching vendor builds.
# Mount rather than COPY the wheelhouse so its artifacts do not enter the image.
RUN --mount=type=bind,source=scripts/accelerators/ppu/docker,target=/mnt/ppu \
    --mount=type=bind,from=ppu_wheels,source=.,target=/mnt/ppu-wheels <<'SH'
set -eu
grep -Eq '^version: 2\.1\.0(-[^[:space:]]+)?[[:space:]]*$' /usr/local/PPU_SDK/release.yaml || {
    echo 'Expected a Flytiger PPU SDK 2.1.0 base image.' >&2
    exit 1
}
if [ -n "$(find /mnt/ppu-wheels -maxdepth 1 -type f -name '*.whl' -print -quit)" ]; then
    python3 -m pip --isolated install --no-cache-dir --no-index --no-deps --force-reinstall \
        --find-links=/mnt/ppu-wheels 'sglang==0.5.12+ppu2.1.0.cu130' \
        'sglang-kernel==0.4.2.post2+ppu2.1.0.cu130'
fi

# Validate the prepared SDK without importing torch or requiring a PPU.
python3 - <<'PY'
import hashlib
import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, distribution, version
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import unquote, urlsplit

if sys.version_info[:2] != (3, 12):
    raise SystemExit('Expected the Python 3.12 PPU runtime.')
expected = {
    'torch': '2.10.0+ppu2.1.0.cu130',
    'triton': '3.6.0+ppu2.1.0.cu130',
    'transformer-engine': '2.13+ppu2.1.0.cu130',
    'flash-attn': '2.8.2+ppu2.1.0.cu130',
    'flash-attn-3': '3.0.0b1+ppu2.1.0.cu130',
    'sglang': '0.5.12+ppu2.1.0.cu130',
    'sglang-kernel': '0.4.2.post2+ppu2.1.0.cu130',
    'ray': '2.55.1',
    'transformers': '5.9.0',
    'datasets': '4.0.0',
    'transferqueue': '0.1.9',
    'fla-core': '0.5.2',
    'flash-linear-attention': '0.5.2',
}
for name, want in expected.items():
    try:
        have = version(name)
    except PackageNotFoundError:
        raise SystemExit(f'PPU runtime package missing: {name}=={want}') from None
    if have != want:
        raise SystemExit(f'Expected {name}=={want}; found {have}. Use the matching PPU runtime.')

# Release numbers alone do not identify the tested Megatron builds.
# Each entry records the full Git commit and the offline wheel SHA-256.
megatron_sources = {
    "mbridge": (
        "641a5a01de71080b2200d10e369090e40c9a351c",
        "72e4345b8f179ebf0a581a8ea858ce947525fd7be0abcc1cb47fe49e98ec6dec",
    ),
    "megatron-bridge": (
        "f83545d981f32310d96c3614008a99389d7ccc71",
        "53eab6cd17933f91248a9301b6a56f673aae3edf795383f864ad8b0f704dfada",
    ),
    "megatron-core": (
        "ba7b5ebce12af60627a80985792a1449ce45f46c",
        "73f7772e6251be928c1857f85d8dd47dd07582663e91291d66b0a3527f26a1b2",
    ),
}

def verify_source(name, commit, wheel_sha256):
    origin = json.loads(distribution(name).read_text('direct_url.json') or '{}')
    if 'vcs_info' in origin:
        vcs = origin['vcs_info']
        return vcs.get('vcs') == 'git' and vcs.get('commit_id') == commit
    if origin.get('dir_info', {}).get('editable'):
        url = urlsplit(origin['url'])
        if url.scheme != 'file' or url.netloc not in ('', 'localhost'):
            return False
        git = ['git', '-C', unquote(url.path)]
        head = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip()
        return head == commit and not subprocess.check_output([*git, 'status', '--porcelain', '--untracked-files=normal'])
    archive = origin.get('archive_info', {})
    digest = archive.get('hashes', {}).get('sha256')
    return digest == wheel_sha256 if digest else archive.get('hash') == f'sha256={wheel_sha256}'

for name, (commit, digest) in megatron_sources.items():
    if not verify_source(name, commit, digest):
        raise SystemExit(f'Cannot verify {name}: expected Git {commit} or wheel sha256:{digest}')

relative = 'sglang/srt/weight_sync/utils.py'
sglang = distribution('sglang')
entry = next((file for file in sglang.files or () if str(file) == relative), None)
spec = find_spec('sglang')
if spec is None or spec.origin is None or entry is None:
    raise SystemExit('Cannot locate the installed SGLang weight-sync helper.')
helper = Path(spec.origin).parent / 'srt' / 'weight_sync' / 'utils.py'
if entry.locate().resolve() != helper.resolve():
    raise SystemExit(f'An SGLang source overlay shadows the installed wheel: {helper}')
# Accept only the known vendor helper or the exact result of the old PPU IPC backport.
original_sha256 = 'd451cce6405abf51895326102ca1d224087d317c2cba2cc35b101524c8356601'
patched_sha256 = '1b8fb01e12aa804a3d490fea084975b3ff4221f75a59f5d3eb12a9a3cb8348dd'
before = hashlib.sha256(helper.read_bytes()).hexdigest()
if before == original_sha256:
    patch = Path('/mnt/ppu/sglang-0001-weight-sync-ipc-barrier.patch')
    site_packages = helper.parents[3]
    subprocess.run(['git', 'apply', '--check', patch], cwd=site_packages, check=True)
    subprocess.run(['git', 'apply', patch], cwd=site_packages, check=True)
    print('Applied the SGLang per-bucket IPC barrier to the PPU vendor build.')
elif before == patched_sha256:
    print('The PPU vendor SGLang build already has the expected IPC barrier; skipping reapplication.')
else:
    raise SystemExit(f'Unexpected SGLang helper sha256:{before}; supply the original PPU wheels in ppu_wheels.')
actual = hashlib.sha256(helper.read_bytes()).hexdigest()
if actual != patched_sha256:
    raise SystemExit(f'SGLang IPC patch verification failed: sha256:{actual}.')
print(f'Checked the patched SGLang weight-sync helper: sha256:{actual}')
PY
SH

# Install the pinned upstream trainer used by the eight-PPU example.
RUN git clone --depth 1 --branch v0.9.1 "$VERL_GIT_URL" "$VERL_SOURCE" \
    && test "$(git -C "$VERL_SOURCE" rev-parse HEAD)" = 1876b06d0a3e4e71e06230be10af14492ca8a75b \
    && python3 -m pip --isolated install --no-index --no-deps --no-build-isolation -e "$VERL_SOURCE"

# Build from the plugin repository root; do not bake the model, data, or wheelhouse into the image.
COPY pyproject.toml README.md /opt/verl-ppu/plugin/
COPY verl_hardware_plugin/ /opt/verl-ppu/plugin/verl_hardware_plugin/
RUN python3 -m pip --isolated install --no-index --no-deps --no-build-isolation -e /opt/verl-ppu/plugin \
    && test -z "$(git -C "$VERL_SOURCE" status --porcelain -- verl/)"

COPY scripts/accelerators/ppu/run_qwen3_0_6b_grpo.sh /opt/verl-ppu/plugin/scripts/accelerators/ppu/
ENV PYTHONPATH=/opt/verl-ppu/verl:/opt/verl-ppu/plugin
WORKDIR /opt/verl-ppu/verl
