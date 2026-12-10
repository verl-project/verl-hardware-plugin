#!/usr/bin/env python3
# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Apply the narrow scheduler-import fix to the pinned verl source checkout.

Temporary until verl imports the scheduler from TorchTitan's lr_scheduler module.
No runtime module aliases or exception suppression are used. Unknown source fails closed.
"""

import argparse
from pathlib import Path

OLD = "from torchtitan.components.optimizer import LRSchedulersContainer, OptimizersContainer, ParamGroupConfig"
NEW = (
    "from torchtitan.components.lr_scheduler import LRSchedulersContainer\n"
    "from torchtitan.components.optimizer import OptimizersContainer, ParamGroupConfig"
)


def patch(root: Path) -> None:
    target = root / "verl/workers/engine/torchtitan/transformer_impl.py"
    source = target.read_text(encoding="utf-8")
    if OLD in source:
        if source.count(OLD) != 1:
            raise ValueError("Ambiguous TorchTitan optimizer import; inspect upstream before updating")
        target.write_text(source.replace(OLD, NEW), encoding="utf-8")
    elif NEW not in source:
        raise ValueError("Unknown TorchTitan scheduler import; inspect upstream before updating")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verl_root", type=Path)
    patch(parser.parse_args().verl_root)
