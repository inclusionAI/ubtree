# Environments

Training and inference are independent components. Their pinned requirements
differ; install each in its own environment.

| Component | Source | Torch | Transformers |
| --- | --- | --- | --- |
| Inference | `inference/sglang/python/pyproject.toml` | 2.14.1 | 5.19.0 |
| Training | `training/pyproject.toml` | 2.13.0 | 5.12.1 |

Both require Python 3.11 or newer. Inference also pins `sglang-kernel==0.4.10`
and CUDA 13-related dependencies in its upstream metadata. Choose a driver,
CUDA compiler, GPU, and build tools compatible with those packages.
The upstream SGLang build discovers Rust extensions; install Rust/Cargo and
the dependencies required by those extensions before installation.

From the project root:

```bash
python3.12 -m venv .venv-inference
source .venv-inference/bin/activate
python -m pip install --upgrade pip
python scripts/install.py inference
python -m pip check
python scripts/doctor.py ling3-tiny
```

For training, open a separate terminal:

```bash
python3.12 -m venv .venv-training
source .venv-training/bin/activate
python -m pip install --upgrade pip
python scripts/install.py training
python -m pip check
```

The training branch declares its own `sglang==0.5.18` dependency. Installing
that environment does not replace the bundled inference implementation.
Do not install both editable components into the same environment.

Use `python scripts/install.py inference --dry-run` to inspect the command.
The installer keeps the upstream dependency pins. Resolve installation
errors in the dedicated environment before starting a server.

The doctor checks the selected profile's basic dependency pins and GPU count
without loading a model. It reports actionable missing requirements. Startup
of the actual server verifies the CUDA kernels and model loading.

The vendored inference snapshot has no original Git metadata. Its installer
sets `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG` to
`0.0.0.dev0+ubtree.g329c30b659`. This is a local snapshot identifier, not an
upstream SGLang release version. Source identity is the full SHA in
`sources.lock.json`.

The launch script sets `PYTHONPATH` to `inference/sglang/python` and disables
plugins. You can confirm the import in an activated inference environment:

```bash
PYTHONPATH="$PWD/inference/sglang/python" SGLANG_PLUGINS=none \
python -c 'import sglang; print(sglang.__file__)'
```

Use GPUs and a CUDA toolchain supported by the bundled FA3 runtime.
The supplied profiles keep full decode CUDA Graphs.
