#!/usr/bin/env python3
"""Install one component in the currently activated dedicated environment."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from _common import ROOT, read_json


def install_plan(component, python=None):
    if component not in {"inference", "training"}:
        raise ValueError("Choose inference or training.")
    python = python or sys.executable
    lock = read_json(ROOT / "sources.lock.json")
    changes = {}
    if component == "inference":
        path = ROOT / lock["inference"]["path"] / "python"
        # This source snapshot has no upstream .git directory. Do not infer
        # an SGLang version from the enclosing UBTree project's Git history.
        changes["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG"] = (
            "0.0.0.dev0+ubtree.g" + lock["inference"]["commit"][:10]
        )
    else:
        path = ROOT / lock["training"]["path"]
    return [python, "-m", "pip", "install", "-e", str(path)], changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=["inference", "training"])
    parser.add_argument("--python")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    command, changes = install_plan(args.component, args.python)
    if args.dry_run:
        print(json.dumps({"argv": command, "env": changes}, indent=2))
        return 0
    else:
        return subprocess.run(
            command, env={**os.environ, **changes}, check=False
        ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
