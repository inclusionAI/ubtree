#!/usr/bin/env python3
"""Verify source snapshots and, optionally, a packaged or downloaded checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
from pathlib import Path

from _common import ROOT, catalog, read_json, sha256, verify_weights


def verify_sources():
    result = {}
    lock = read_json(ROOT / "sources.lock.json")
    edits = read_json(ROOT / "manifests/release_changes.json")["files"]
    for component in ("training", "inference"):
        metadata = lock[component]
        source = ROOT / metadata["path"]
        entries = read_json(ROOT / metadata["files_manifest"])
        if len(entries) != metadata["file_count"]:
            raise ValueError(f"{component}: invalid file count")
        by_path = {entry["path"]: entry for entry in entries}
        for change in edits:
            if change["component"] != component:
                continue
            if change["action"] == "omit":
                if change["path"] in by_path or (source / change["path"]).exists():
                    raise ValueError("Omitted deployment file is present")
            elif by_path[change["path"]]["git_blob"] != change["release_git_blob"]:
                raise ValueError("Release edit differs from its recorded hash")
        for entry in entries:
            path = source / entry["path"]
            if entry["mode"] == "120000":
                if not path.is_symlink():
                    raise ValueError(f"Missing source symlink: {path}")
                data = os.readlink(path).encode()
            else:
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"Missing regular source file: {path}")
                data = path.read_bytes()
                executable = bool(path.stat().st_mode & stat.S_IXUSR)
                if executable != (entry["mode"] == "100755"):
                    raise ValueError(f"Source mode mismatch: {path}")
            blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data)
            if blob.hexdigest() != entry["git_blob"]:
                raise ValueError(f"Source content mismatch: {path}")
        result[component] = {
            "commit": metadata["commit"],
            "files": len(entries),
            "status": "PASS",
        }
    return result


def verify_model(directory, name):
    metadata = catalog()[name]
    checked = verify_weights(directory, name)
    config = read_json(directory / "config.json")
    if config["architectures"] != [metadata["architecture"]]:
        raise ValueError("Unexpected checkpoint architecture")
    if (
        config.get("block_size", config.get("dflash_config", {}).get("block_size"))
        != 16
    ):
        raise ValueError("Unexpected draft block size")
    # Also check every release-side document and license when SHA256SUMS exists.
    sums = directory / "SHA256SUMS"
    if sums.is_file():
        for line in sums.read_text().splitlines():
            if not line.strip():
                continue
            expected, relative = line.split(maxsplit=1)
            relative = relative.removeprefix("*")
            path = directory / relative
            if (
                path.resolve().parent != directory.resolve()
                and directory.resolve() not in path.resolve().parents
            ):
                raise ValueError("Checksum path escapes checkpoint directory")
            actual = metadata["files"].get(relative, {}).get("sha256")
            if actual is None:
                actual = sha256(path)
            if actual != expected:
                raise ValueError(f"Release checksum mismatch: {relative}")
    return {"model": name, "verified_weight_files": checked, "status": "PASS"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-sources", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model", choices=sorted(catalog()))
    args = parser.parse_args()
    if bool(args.checkpoint) != bool(args.model):
        parser.error("--checkpoint and --model must be provided together")
    result = {}
    if not args.skip_sources:
        result["sources"] = verify_sources()
    if args.checkpoint:
        result["checkpoint"] = verify_model(args.checkpoint.resolve(), args.model)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
