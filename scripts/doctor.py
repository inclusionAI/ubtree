#!/usr/bin/env python3
"""Check basic prerequisites for a serving profile without loading a model."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import tomllib

from _common import ROOT, catalog, profile


def inspect_runtime(model: str) -> dict:
    settings = profile(model)
    args = settings["args"]
    tp_size = int(args[args.index("--tp-size") + 1])
    metadata = tomllib.loads(
        (ROOT / "inference/sglang/python/pyproject.toml").read_text()
    )
    issues = []
    packages = {}
    for requirement in metadata["project"]["dependencies"]:
        if "==" not in requirement:
            continue
        name, expected = requirement.split("==", 1)
        if name not in {"torch", "transformers", "sglang-kernel"}:
            continue
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        packages[name] = {"required": expected, "installed": installed}
        if installed is None or installed.split("+", 1)[0] != expected:
            issues.append(f"Install {name}=={expected} in the inference environment.")
    if platform.system() != "Linux":
        issues.append("The supplied CUDA profiles require Linux.")
    visible = 0
    if shutil.which("nvidia-smi"):
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            visible = len(result.stdout.strip().splitlines())
        else:
            issues.append("nvidia-smi failed; check the NVIDIA driver.")
    else:
        issues.append("nvidia-smi is unavailable; check the NVIDIA driver.")
    assignment = os.environ.get("CUDA_VISIBLE_DEVICES")
    if assignment is not None:
        requested = [item.strip() for item in assignment.split(",") if item.strip()]
        visible = min(visible, len([item for item in requested if item != "-1"]))
    if visible < tp_size:
        issues.append(f"This profile needs {tp_size} GPUs; {visible} are visible.")
    return {
        "status": "READY" if not issues else "ACTION_NEEDED",
        "model": model,
        "tp_size": tp_size,
        "visible_gpus": visible,
        "python": platform.python_version(),
        "packages": packages,
        "issues": issues,
        "scope": "Basic prerequisites only; server startup validates CUDA kernels.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", choices=sorted(catalog()), nargs="?", default="ling3-tiny"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = inspect_runtime(args.model)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"{report['model']}: {report['status']} (TP{report['tp_size']})")
        for issue in report["issues"]:
            print(f"  - {issue}")
        if report["issues"]:
            print(
                "Use a dedicated environment and run: python scripts/install.py inference"
            )
        print(report["scope"])
    return 0 if report["status"] == "READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
