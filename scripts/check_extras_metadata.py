#!/usr/bin/env python3
# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Check that a built wheel carries the per-backend extras, without knowing any backend's pins.

    python scripts/check_extras_metadata.py dist/verl_hardware_plugin-*.whl

For every extra mapped in pyproject.toml ([tool.setuptools.dynamic.optional-dependencies]) the wheel metadata must
list exactly the requirements written in that extra's file(s). So a backend can change its pins freely; this check only
fails when the wheel and the files disagree, when a backend has no extra, or when a requirements file holds something
pip cannot use in an extra (an option line such as --extra-index-url).
"""

import pathlib
import sys
import zipfile
from email.parser import Parser

from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def file_requirements(path: pathlib.Path) -> set[str]:
    reqs = set()
    for raw in path.read_text().splitlines():
        line = raw.split(" #", 1)[0].strip() if not raw.lstrip().startswith("#") else ""
        if not line:
            continue
        if line.startswith("-"):
            raise SystemExit(f"{path}: option lines are not allowed in an extra's file: {line!r}")
        reqs.add(str(Requirement(line)))
    return reqs


def wheel_requirements(meta) -> dict[str, set[str]]:
    by_extra: dict[str, set[str]] = {e: set() for e in meta.get_all("Provides-Extra", [])}
    for line in meta.get_all("Requires-Dist", []):
        req = Requirement(line)
        if req.marker is None:
            continue
        for extra in by_extra:
            if req.marker.evaluate({"extra": extra}) and not req.marker.evaluate({"extra": ""}):
                req.marker = None
                by_extra[extra].add(str(req))
                break
    return by_extra


def main(wheel_path: str) -> int:
    with zipfile.ZipFile(wheel_path) as z:
        name = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
        meta = Parser().parsestr(z.read(name).decode())
    in_wheel = wheel_requirements(meta)

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    mapped = pyproject["tool"]["setuptools"]["dynamic"]["optional-dependencies"]
    backends = {p.parent.name for p in (ROOT / "verl_hardware_plugin" / "accelerators").glob("*/__init__.py")}

    problems = []
    for backend in sorted(backends - set(in_wheel)):
        problems.append(f"backend {backend!r} has no extra in the wheel")
    for extra, spec in sorted(mapped.items()):
        expected = set()
        for rel in spec["file"]:
            expected |= file_requirements(ROOT / rel)
        got = in_wheel.get(extra)
        if got is None:
            problems.append(f"extra {extra!r} is mapped in pyproject.toml but missing from the wheel")
        elif got != expected:
            problems.append(f"extra {extra!r}: wheel has {sorted(got)} but its file(s) say {sorted(expected)}")

    print("extras in the wheel:", ", ".join(f"{e}({len(r)})" for e, r in sorted(in_wheel.items())))
    for p in problems:
        print("FAIL:", p)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
