# Contributing

Use Python 3.11 or newer. Run these checks from the project directory:

```bash
python -m pip install ruff==0.15.22
ruff check scripts examples tests
ruff format --check scripts examples tests
python -m unittest discover -s tests -v
python scripts/verify.py
```

The integration tests run without downloading models or installing the GPU
runtime. Add tests for changes to launch options, checkpoint selection, or
request behavior. See [validation](docs/validation.md) for runtime checks.

Training and inference are vendored components. Keep their original source
revisions, copyright notices, and licenses available. When changing a
vendored file, update its hash in the corresponding file manifest and record
its upstream and vendored hashes in `manifests/source_modifications.json`.
For a newly added file, update the manifest and file count in
`sources.lock.json`. See [source provenance](docs/source.md) for the layout.

Use model identifiers and generic example paths in documentation and
configuration. Keep downloaded checkpoints, environments, and generated
outputs outside tracked source files.

The `CI` workflow runs lint, source verification, integration tests, and the
website build. See [website maintenance](docs/website.md) to update the project
page or its README media.
