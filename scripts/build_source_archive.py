#!/usr/bin/env python3
"""Build a source-only, reproducible archive from explicit release file sets."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import tarfile
from pathlib import Path

from _common import ROOT, read_json, sha256

TOP_FILES = (
    ".gitignore",
    ".gitattributes",
    ".nojekyll",
    "README.md",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "CITATION.cff",
    "sources.lock.json",
    "models.json",
    "index.html",
    "UBTree.pdf",
    "pyproject.toml",
    "CONTRIBUTING.md",
)
TOP_DIRS = (
    "configs",
    "docs",
    "scripts",
    "examples",
    "tests",
    "assets",
    "models",
    "manifests",
    ".github",
    "static",
)
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".cache"}
WEIGHT_SUFFIXES = {".safetensors", ".ckpt", ".pt", ".pth"}


def release_files():
    paths = {ROOT / name for name in TOP_FILES if (ROOT / name).is_file()}
    for name in TOP_DIRS:
        directory = ROOT / name
        if not directory.is_dir():
            continue
        for current, dirs, files in os.walk(directory, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for entry in list(dirs):
                path = Path(current) / entry
                if path.is_symlink():
                    paths.add(path)
                    dirs.remove(entry)
            for entry in files:
                path = Path(current) / entry
                if path.suffix in WEIGHT_SUFFIXES or path.suffix == ".pyc":
                    continue
                paths.add(path)
    lock = read_json(ROOT / "sources.lock.json")
    for component in ("training", "inference"):
        metadata = lock[component]
        source = ROOT / metadata["path"]
        # These are original tracked blobs, including ignored upstream fixtures.
        paths.update(
            source / item["path"]
            for item in read_json(ROOT / metadata["files_manifest"])
        )
    return sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix())


def build(destination):
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    sums = destination.with_name(destination.name + ".sha256")
    if destination.exists() or sums.exists():
        raise FileExistsError(destination)
    paths = release_files()
    from check_public_release import scan_paths

    report = scan_paths(paths)
    if report["status"] != "PASS":
        raise ValueError("Public-file check failed: " + json.dumps(report["findings"]))
    # No add(recursive=True): only the selected files enter the archive.
    with destination.open("xb") as raw:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6
        ) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|") as archive:
                for path in paths:
                    relative = path.relative_to(ROOT).as_posix()
                    info = archive.gettarinfo(
                        str(path),
                        arcname="ubtree/" + relative,
                    )
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    info.mtime = 0
                    if info.isfile():
                        with path.open("rb") as stream:
                            archive.addfile(info, stream)
                    else:
                        archive.addfile(info)
    digest = sha256(destination)
    with sums.open("x") as stream:
        stream.write(f"{digest}  {destination.name}\n")
    return {
        "archive": str(destination),
        "files": len(paths),
        "size_bytes": destination.stat().st_size,
        "sha256": digest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.output), indent=2))


if __name__ == "__main__":
    main()
