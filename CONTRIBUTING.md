# Contributing

Use Python 3.11 or newer. The release integration can be checked without
downloading a model or installing the GPU runtime:

```bash
python -m pip install ruff==0.15.22
ruff check scripts examples tests
ruff format --check scripts examples tests
python -m unittest discover -s tests -v
python scripts/verify.py
python scripts/check_public_release.py
```

Training and inference are vendored dependencies. Keep changes to their
algorithms and kernels separate from release integration work.
Document release-only changes in `manifests/release_changes.json` and update
the corresponding file manifest when a vendored file changes.
Original notices and upstream source identities must remain available.

Use relative paths, model identifiers, or clearly generic example paths in
documentation and configuration. The public-file check runs on source files
and binary assets; it reports locations without printing matched values.
Keep local environments, credentials, downloaded weights, and machine-specific
validation logs outside the source archive.
