<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="static/img/ubtree-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="static/img/ubtree-logo-light.svg">
    <img src="static/img/ubtree-logo-light.svg" width="324" height="72" alt="UBTree">
  </picture>
</h1>

<p align="center"><strong>Parallel Tree Drafting via Unigram and Bigram Models for Speculative Decoding</strong></p>

<p align="center">
  <a href="https://www.inclusion-ai.org/ubtree/">Website</a> ·
  <a href="https://arxiv.org/abs/2609.39972">Paper</a> ·
  <a href="#models">Models</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#generation-demos">Demos</a> ·
  <a href="docs/training.md">Training</a> ·
  <a href="docs/installation.md">Installation guide</a>
</p>

<p align="center">
  <a href="https://www.inclusion-ai.org/">
    <img src="static/img/logoinclusionai.png" width="184" alt="Inclusion AI">
  </a>
</p>

UBTree combines a parallel **unigram proposer** with a learned **bigram
selector** to build candidate token trees for speculative decoding. The target
model verifies the tree and returns the accepted continuation.

This repository includes **SpecForge training**, **native SGLang inference**,
and ready-made serving profiles for Ling3 Tiny, Ling3 Flash, and Qwen3.8-27B.

## Models

| Target model | UBTree draft | Serving profile |
| --- | --- | --- |
| [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) | [HF model card & weights](https://huggingface.co/inclusionAI/Ling-3.0-tiny-UBTree) | 1 GPU · TP1 · 49 nodes |
| [Ling-3.0-flash](https://huggingface.co/inclusionAI/Ling-3.0-flash) | [HF model card & weights](https://huggingface.co/inclusionAI/Ling-3.0-flash-UBTree) | 4 GPUs · TP4 · 32 nodes |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | [HF model card & weights](https://huggingface.co/inclusionAI/Qwen3.8-27B-UBTree) | 8 GPUs · TP8 · 32 nodes |

Each draft runs with its matching target. Weights are distributed separately
from the code. All supplied profiles use BF16, an unquantized B16 draft, FA3,
full decode CUDA Graphs, and one concurrent request. Tree node counts include
the root. See [checkpoints](docs/checkpoints.md) for revisions and hashes and
[serving profiles](docs/serving.md) for the complete settings.

## Quick start

Start with **Ling3 Tiny on one GPU**. Use Linux, Python 3.11+, and an
NVIDIA GPU/CUDA toolchain supported by the bundled FA3 runtime. The native
SGLang build also requires Rust/Cargo; see the
[installation guide](docs/installation.md) for pinned dependencies and build
requirements.

### 1. Install inference

```bash
git clone https://github.com/inclusionAI/ubtree.git
cd ubtree
python3.12 -m venv .venv-inference
source .venv-inference/bin/activate
python -m pip install --upgrade pip
python scripts/install.py inference
```

Training uses a separate environment. The inference installer installs the
bundled SGLang source as an editable Python package.

### 2. Download the draft and start the server

```bash
python scripts/doctor.py ling3-tiny
python scripts/download_checkpoints.py ling3-tiny
CUDA_VISIBLE_DEVICES=0 python scripts/serve.py ling3-tiny
```

The launcher loads the matching target from HF if it is not already cached.
The server listens on `http://127.0.0.1:30000` by default.

### 3. Send a request

Once loading finishes, open another terminal in the project directory and
activate the same environment:

```bash
source .venv-inference/bin/activate
python examples/chat.py ling3-tiny --prompt "What is 17 times 23?"
```

Use `--target-model-path` and `--draft-model-path` to select local model
folders. For command overrides and request options, see the
[serving guide](docs/serving.md). The [validation scope](docs/validation.md)
documents completed checks; fresh-environment installation and GPU generation
have not been revalidated on this pinned runtime.

## Run Flash or Qwen3.8

Use the same inference environment as above.

<details>
<summary><strong>Ling3 Flash · 4 GPUs</strong></summary>

```bash
python scripts/doctor.py ling3-flash
python scripts/download_checkpoints.py ling3-flash
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/serve.py ling3-flash
```

In another terminal, activate the environment and run:

```bash
python examples/chat.py ling3-flash --prompt "What is 17 times 23?"
```

</details>

<details>
<summary><strong>Qwen3.8-27B · 8 GPUs</strong></summary>

```bash
python scripts/doctor.py qwen38-27b
python scripts/download_checkpoints.py qwen38-27b
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python scripts/serve.py qwen38-27b
```

In another terminal, activate the environment and run:

```bash
python examples/chat.py qwen38-27b \
  --prompt "What is 17 times 23?" --max-new-tokens 8192
```

The Qwen profile enables the optimized tree-construction and GDN verification
paths. See its [model card](models/qwen38-27b/README.md) for the recorded
TP8 comparison with DFlash2 and its measurement conditions.

</details>

Ling3 request examples disable thinking; Qwen3.8 uses xhigh thinking.
Inspect a launch command without starting a server with
`python scripts/serve.py qwen38-27b --dry-run`.

## Generation demos

Single-prompt comparisons from the project website. The GIFs retain the
videos' playback timing; the on-screen timers show generation time.
Click an animation to view its MP4.

### Ling3 Tiny

[![Ling3 Tiny generation comparison: AR, DFlash, DSpark, and UBTree](static/video/ling3-tiny.gif)](static/video/ling3-tiny.mp4)

### Ling3 Flash

[![Ling3 Flash generation comparison: AR, DFlash, DSpark, and UBTree](static/video/ling3-flash.gif)](static/video/ling3-flash.mp4)

## How it works

1. **Propose:** a DFlash backbone predicts candidate tokens for future
   positions in parallel.
2. **Build:** the bigram selector scores adjacent candidate pairs, and tree
   construction retains branches within the verification budget.
3. **Verify:** the target checks the tree and commits the accepted continuation.

<p align="center">
  <img src="static/img/ubtree_diagram.png" width="960" alt="UBTree architecture: parallel unigram proposals, bigram selection, a verification tree, and tree-native training">
</p>

The training method supervises alternative branches with high-temperature
target traces and a renormalized KL objective. See the
[paper](https://arxiv.org/abs/2609.39972) and the
[interactive walkthrough](https://www.inclusion-ai.org/ubtree/).
Figure: [Liang et al., Figure 2](https://arxiv.org/html/2609.39972v1#S2.F2),
reused under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Training

The [training guide](docs/training.md) covers a separate SpecForge environment,
data preparation, proposer training, selector initialization, and joint
backbone/selector training. It includes launch-plan examples for choosing
your own process topology.

The supplied recipes cover full-attention Qwen3 targets. Ling3 and Qwen3.8
serving checkpoints use their existing native export formats; see
[training and serving formats](docs/training.md#training-and-serving-model-formats).

## Project layout

| Directory | Contents |
| --- | --- |
| `training/` | SpecForge source and UBTree recipes |
| `inference/sglang/` | SGLang fork with native UBTree support |
| `configs/serving/` | Tiny, Flash, and Qwen serving profiles |
| `models/`, `models.json` | Model cards, small configs, revisions, and hashes |
| `scripts/`, `examples/` | Install, download, check, launch, and request commands |
| `docs/` | Installation, serving, training, validation, and release guides |
| `index.html`, `static/` | Website, diagrams, logos, and demos |

Both component sources are included as pinned snapshots. The inference
installer registers `inference/sglang/python` as the `sglang` package, and
the launchers select that copy. Source commits and publication-only edits
are recorded in [sources.lock.json](sources.lock.json) and
[source provenance](docs/source.md).

See [CONTRIBUTING.md](CONTRIBUTING.md) for code style, tests, and public-file
checks, or [website maintenance](docs/website.md) to update the project page.

## Citation and licenses

Please cite the [UBTree paper](https://arxiv.org/abs/2609.39972) when using this
work. [CITATION.cff](CITATION.cff) provides the citation metadata.

Release integration and draft weights use MIT. SpecForge retains MIT,
SGLang retains Apache-2.0, and vendored components retain their original
notices. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Acknowledgements

This codebase is built upon [SpecForge](https://github.com/sgl-project/SpecForge).
We thank the SpecForge team for their open-source training framework for
speculative decoding.
