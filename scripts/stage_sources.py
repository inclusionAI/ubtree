#!/usr/bin/env python3
"""Optionally stage the published source manifests' files, never caches."""

from __future__ import annotations

import argparse
import json
import subprocess

from _common import ROOT, read_json


def source_paths():
    lock = read_json(ROOT / "sources.lock.json")
    return [
        metadata["path"] + "/" + entry["path"]
        for key in ("training", "inference")
        for metadata in [lock[key]]
        for entry in read_json(ROOT / metadata["files_manifest"])
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        action="store_true",
        help="Verify and add those files to the local Git index",
    )
    args = parser.parse_args()
    paths = source_paths()
    if args.stage:
        from build_source_archive import release_files
        from check_public_release import git_files, scan_index, scan_paths
        from verify import verify_sources

        verify_sources()
        report = scan_paths(release_files() + git_files())
        if report["status"] != "PASS" or scan_index()["status"] == "FAIL":
            parser.error(
                "Public-file check failed; run scripts/check_public_release.py"
            )
        payload = b"\0".join((":(literal)" + path).encode() for path in paths) + b"\0"
        subprocess.run(
            ["git", "add", "--force", "--pathspec-from-file=-", "--pathspec-file-nul"],
            input=payload,
            cwd=ROOT,
            check=True,
        )
    print(
        json.dumps(
            {
                "published_source_files": len(paths),
                "local_index_updated": args.stage,
                "commit_or_remote_operation": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
