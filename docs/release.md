# Maintaining a public release

Run the project checks before preparing a source release:

```bash
ruff check scripts examples tests
ruff format --check scripts examples tests
python -m unittest discover -s tests -v
python scripts/verify.py
python scripts/check_public_release.py
```

The public-file check examines the source allowlist and tracked Git files.
It rejects internal host references, personal storage paths, recognizable
credentials, external source symlinks, and local artifacts.
Reports contain relative filenames, line numbers, and rule names; matched
values are never printed. Original author and license attribution is retained.

## Source archive

```bash
python scripts/build_source_archive.py /path/to/ubtree-source.tar.gz
```

The builder runs the public-file check and packages only the explicit release
file set. Environments, downloaded checkpoints, local logs, Git metadata, and
generated caches are excluded. An existing output is never overwritten.
A SHA256 sidecar is written beside the archive.

Both component snapshots are selected from their published file manifests,
including originally tracked fixtures that upstream ignore patterns could hide.

## Git review

After reviewing the source:

```bash
git add .
python scripts/stage_sources.py --stage
git diff --cached --stat
python scripts/check_public_release.py --tracked-only
```

The source staging helper verifies the manifests and public-file checks before
updating the local index. It selects the recorded source files and excludes
generated caches. Without `--stage`, it only prints a count.
It makes no commit and performs no remote operation.

## Checkpoints

Keep weights outside the code repository. All three drafts are published on
HF; their repository IDs, immutable revisions, and file identities are pinned
in `models.json`. Qwen is available at [inclusionAI/Qwen3.8-27B-UBTree](https://huggingface.co/inclusionAI/Qwen3.8-27B-UBTree).

Keep the Qwen model repository limited to `model.safetensors`, `config.json`,
`README.md`, `LICENSE`, `.gitattributes`, and the model card's
`assets/ubtree_pipeline.png`. Benchmark results, release metadata, and launch
scripts belong in the code repository. See [checkpoints](checkpoints.md) for
the layout and verification.

For a new model revision, compare the published config and weight identities
with the intended checkpoint, then update its repository ID and fixed revision
in `models.json` together with the documentation and integration checks.
