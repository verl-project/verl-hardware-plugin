#!/usr/bin/env python3
# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Check the shared public environment without loading a device runtime."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

PROBE = """
import importlib.metadata as m, importlib.util, json, platform, sys
packages = ['torch', 'ray', 'verl', 'TransferQueue', 'neuronx-cc', 'nki',
            'torch-neuronx', 'torchtitan-neuron', 'libtorch-neuronx-lite',
            'vllm-neuron', 'vllm', 'nixl-cu12', 'nixl-cu13']
versions = {}
for name in packages:
    try:
        versions[name] = m.version(name)
    except m.PackageNotFoundError:
        pass
print(json.dumps(dict(python=list(sys.version_info[:2]), executable=sys.executable, prefix=sys.prefix,
                     libc=platform.libc_ver(), packages=versions,
                     forbidden=importlib.util.find_spec('neuron_rl_core') is not None)))
"""


def check_system():
    driver = Path("/sys/module/neuron/version")
    report = {"neuron_driver": driver.read_text().strip() if driver.exists() else None}
    fabric = Path("/opt/amazon/efa/bin/fi_info")
    if fabric.exists():
        output = subprocess.check_output([str(fabric), "--version"], text=True)
        match = re.search(r"^libfabric:\s*(\S+)", output, re.MULTILINE)
        report["libfabric"] = match[1] if match else None
    else:
        report["libfabric"] = None
    for package in ("aws-neuronx-runtime-lib", "aws-neuronx-collectives"):
        result = subprocess.run(["dpkg-query", "-W", "-f=${Version}", package], capture_output=True, text=True)
        report[package] = result.stdout.strip() if result.returncode == 0 else None
    return report


def _check_source_revisions(report):
    pins = json.loads((Path(__file__).resolve().parents[3] / "compat/neuron.json").read_text())
    # A venv's bin/python can be a symlink to the base interpreter outside the environment.
    installed_pins = Path(report["prefix"]) / "neuron-source-revisions.json"
    if not installed_pins.exists() or json.loads(installed_pins.read_text()) != pins:
        raise SystemExit("Neuron source revisions do not match compat/neuron.json; rerun setup in a fresh environment")
    return pins


def _import_training_engine(executable, prefix):
    """Import the engine as a training worker does.

    Use the trainer role, no vLLM platform plugin (it would load the lite runtime next to torch_neuronx), and the
    venv's libpython, which TorchXLA links against. The installer and the README call this check from a shell that
    has none of these.
    """
    library_path = os.pathsep.join(filter(None, [str(Path(prefix) / "lib"), os.environ.get("LD_LIBRARY_PATH")]))
    subprocess.check_call(
        [executable, "-c", "import verl_hardware_plugin.accelerators.neuron.engines.torchtitan_neuron"],
        env={
            **os.environ,
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
            "VERL_USE_EXTERNAL_PLUGINS": "none",
            "VERL_NEURON_PROCESS_ROLE": "trainer",
            "VLLM_PLUGINS": "",
            "LD_LIBRARY_PATH": library_path,
        },
    )


def check(require_hardware=False):
    executable = os.environ["VERL_NEURON_PYTHON"]
    report = json.loads(
        subprocess.check_output([executable, "-c", PROBE], env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"})
    )
    packages = report["packages"]
    expected = {
        "torch": "2.13.0+cpu",
        "ray": "2.55.0",
        "TransferQueue": "0.1.12",
        "neuronx-cc": "2.29.16866.0+afdc7c06",
        "nki": "0.8.0+44686950052.g5b291982",
        "nixl-cu12": "1.3.2",
        "torch-neuronx": "2.13.3.1.53673+12cb4e6",
        "torchtitan-neuron": "0.2.2+neuron.2",
        "vllm": "0.32.0",
        "vllm-neuron": "0.32.0.1.3.0",
        "libtorch-neuronx-lite": "2.13.0.1.0.4452+284c23a0",
    }
    if report["python"] != [3, 12]:
        raise SystemExit("The public recipe requires Python 3.12")
    if report["libc"][0] != "glibc":
        raise SystemExit("The public Neuron recipe requires a glibc-based Linux environment")
    if report["forbidden"]:
        raise SystemExit("Remove neuron-rl-core from the public environment")
    if "nixl-cu13" in packages:
        raise SystemExit("Remove nixl-cu13 so NIXL uses the pinned CUDA 12 backend")
    for name, version in expected.items():
        if packages.get(name) != version:
            raise SystemExit(f"Expected {name}=={version}, found {packages.get(name)}")
    pins = _check_source_revisions(report)
    _import_training_engine(executable, report["prefix"])
    reports = {"environment": report, "source_revisions": pins}
    reports["system"] = check_system()
    if require_hardware:
        expected = {
            "neuron_driver": "2.32.6.0",
            "libfabric": "2.7.0amzn2.0",
            "aws-neuronx-runtime-lib": "2.36.8.0-bc66b3e06",
            "aws-neuronx-collectives": "2.36.0.0-b015ace79",
        }
        for name, version in expected.items():
            if reports["system"][name] != version:
                raise SystemExit(
                    f"Public RL requires {name}={version}, found {reports['system'][name]}. "
                    "Use the documented runtime versions and matching host driver."
                )
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", action="store_true", help="also enforce the tested driver/EFA/runtime versions")
    check(require_hardware=parser.parse_args().hardware)
