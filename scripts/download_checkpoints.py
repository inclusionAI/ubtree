#!/usr/bin/env python3
"""Download a published draft at its fixed HF revision and verify its identity."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from _common import ROOT, catalog, verify_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", choices=sorted(catalog()), nargs="+")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints")
    args = parser.parse_args()
    # Reject unpublished selections before downloading any other model.
    for name in args.models:
        if not catalog()[name]["hf_repo"]:
            parser.error(
                f"{name} has a local release package and no published HF revision. "
                "See docs/checkpoints.md."
            )
    from huggingface_hub import snapshot_download

    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        metadata = catalog()[name]
        destination = root / metadata["directory"]
        if destination.exists():
            checked = verify_weights(destination, name)
        else:
            with tempfile.TemporaryDirectory(
                prefix=".ubtree-download-", dir=root
            ) as temp:
                temporary = Path(temp) / "model"
                snapshot_download(
                    repo_id=metadata["hf_repo"],
                    revision=metadata["revision"],
                    local_dir=temporary,
                    allow_patterns=[
                        *metadata["files"],
                        "README.md",
                        "LICENSE",
                        ".gitattributes",
                        "assets/ubtree_pipeline.png",
                    ],
                )
                checked = verify_weights(temporary, name)
                temporary.rename(destination)
        print(
            json.dumps(
                {
                    "model": name,
                    "directory": str(destination),
                    "verified_files": checked,
                }
            )
        )


if __name__ == "__main__":
    main()
