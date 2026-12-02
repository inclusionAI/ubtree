# Maintaining a public release

Run the project checks before preparing a source release:

```bash
ruff check scripts examples tests
ruff format --check scripts examples tests
python -m unittest discover -s tests -v
python scripts/verify.py
python scripts/check_public_release.py --check-head
python scripts/build_site.py /path/to/new-site-directory
```

The public-file check examines the source allowlist and tracked Git files.
It rejects internal host references, personal storage paths, recognizable
credentials, external source symlinks, and local artifacts.
Reports contain relative filenames, line numbers, and rule names; matched
values are never printed. Original author and license attribution is retained.

All source directories are scanned. Public upstream examples and hardware
support use rule-specific exceptions in
`manifests/public_content_exceptions.json`, each tied to an exact Git blob and
a public source revision. New or modified source files require review;
credentials and private infrastructure references are always rejected. The
exception policy is checked from the actual Git index when staged files are
scanned.

To add an exception, verify the matching content against its public source,
record that immutable source URL, list only the required rules, and pin the
reviewed file's Git blob. Publication-only source edits also need corresponding
updates to the source manifest and `manifests/release_changes.json`.

`--check-head` checks the current commit's author and committer contact
metadata. Previously published Git history and hosted build artifacts require
a separate coordinated cleanup. Source archives contain no Git history.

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
`assets/ubtree_pipeline.png`. Keep raw measurement records, hardware inventory,
private release metadata, and training logs outside publishable directories.
Public model cards contain aggregate benchmark tables and serving settings.
The checkpoint downloader selects only the known inference files and model
card assets. See [checkpoints](checkpoints.md) for the layout and verification.

For a new model revision, compare the published config and weight identities
with the intended checkpoint, then update its repository ID and fixed revision
in `models.json` together with the documentation and integration checks.

## Website publication

`configs/site-files.json` lists the complete website artifact. The build and
CI check reject extra files and links to unpublished local resources. Only
this generated directory is uploaded to Pages; see [website](website.md).
