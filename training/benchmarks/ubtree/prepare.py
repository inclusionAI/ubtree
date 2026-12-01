"""Pin the academic release's seed-0 JSONL subsets in a portable manifest."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from benchmarks.ubtree.protocol import COUNTS, PROTOCOL, REGIMES, load_workload, sha256


def prepare(cache_dir, output_dir):
    source, destination = Path(cache_dir), Path(output_dir)
    if destination.exists():
        raise FileExistsError("refusing to overwrite a pinned workload directory")
    # Validate everything before creating output. These are already selected
    # subsets; reshuffling them would no longer reproduce the academic release.
    hashes = {name: sha256(source / f"{name}.jsonl") for name in COUNTS}
    for name in COUNTS:
        load_workload(source / f"{name}.jsonl", name, hashes[name])
    destination.mkdir(parents=True)
    (destination / "data").mkdir()
    for name in COUNTS:
        shutil.copyfile(
            source / f"{name}.jsonl", destination / "data" / f"{name}.jsonl"
        )
    manifest = dict(
        protocol=PROTOCOL,
        subset_seed=0,
        max_new_tokens=2048,
        models={
            regime: dict(
                target=f"models/{regime}/target",
                draft=f"models/{regime}/ubtree",
                train_temperature=1,
                provenance="REPLACE: training run and exported checkpoint",
            )
            for regime in REGIMES
        },
        datasets={
            name: dict(
                path=f"data/{name}.jsonl",
                sha256=hashes[name],
                source="flashflow-ubtree academic seed0_128 release",
            )
            for name in COUNTS
        },
    )
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-cache", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    prepare(args.reference_cache, args.output_dir)


if __name__ == "__main__":
    main()
