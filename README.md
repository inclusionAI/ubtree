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
  <a href="#benchmark-results">Benchmarks</a> ·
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

## Benchmark results

Published results from the HF model cards, using **BF16, greedy decoding,
and concurrency 1**. For Tiny/Flash, E2E speedup is relative to the matched
target-only **autoregressive (AR)** baseline.

### Ling3 Tiny (TP1)

All methods use **B16** and no-thinking decoding; UBTree uses **49 tree nodes**.
Each cell shows **acceptance length / E2E speedup / TPS (tok/s)**.
[HF model card](https://huggingface.co/inclusionAI/Ling-3.0-tiny-UBTree/blob/b66e47ee6a91f13ee5c884d07fb50580a22a1efb/README.md#benchmark-results).

| Dataset | UBTree | DFlash | DSpark |
|---|---:|---:|---:|
| GSM8K | **9.53 / 3.055× / 1376.4** | 6.57 / 2.665× / 1200.7 | 7.53 / 2.718× / 1224.7 |
| MATH-500 | **9.86 / 3.518× / 1648.2** | 5.74 / 2.643× / 1238.2 | 6.96 / 2.826× / 1323.7 |
| AIME 2025 | **8.44 / 3.152× / 1495.4** | 4.76 / 2.261× / 1072.5 | 5.37 / 2.263× / 1073.7 |
| HumanEval | **10.04 / 3.411× / 1572.9** | 6.39 / 2.770× / 1277.5 | 7.59 / 2.914× / 1344.0 |
| MBPP | **9.35 / 3.062× / 1390.8** | 5.87 / 2.473× / 1123.3 | 7.16 / 2.678× / 1216.5 |
| LiveCodeBench | **7.46 / 2.794× / 1321.0** | 4.11 / 1.948× / 921.2 | 4.84 / 2.030× / 959.8 |
| **Avg. (6 datasets)** | **9.11 / 3.165× / 1467.4** | 5.57 / 2.460× / 1138.9 | 6.57 / 2.572× / 1190.4 |

### Ling3 Flash (TP4)

All methods use **B16** and no-thinking decoding; UBTree uses **32 tree nodes**.
Each cell shows **acceptance length / E2E speedup / TPS (tok/s)**.
[HF model card](https://huggingface.co/inclusionAI/Ling-3.0-flash-UBTree/blob/8e4f4b110839cb73e0b670b2f3fcae388475b114/README.md#benchmark-results).

| Dataset | UBTree | DFlash | DSpark |
|---|---:|---:|---:|
| GSM8K | **9.70 / 3.227× / 903.3** | 7.44 / 2.927× / 819.2 | 8.00 / 2.899× / 811.4 |
| MATH-500 | **9.58 / 3.761× / 1127.3** | 7.07 / 3.284× / 984.4 | 7.69 / 3.252× / 974.8 |
| AIME 2025 | **8.18 / 3.497× / 1065.6** | 5.75 / 2.864× / 872.9 | 6.39 / 2.883× / 878.8 |
| HumanEval | **10.40 / 3.479× / 1004.3** | 7.79 / 3.128× / 903.1 | 8.03 / 3.014× / 870.1 |
| MBPP | **9.55 / 3.415× / 989.5** | 7.01 / 3.011× / 872.6 | 6.89 / 2.730× / 791.1 |
| LiveCodeBench | **7.53 / 3.191× / 967.4** | 5.13 / 2.543× / 771.0 | 5.53 / 2.484× / 753.2 |
| **Avg. (6 datasets)** | **9.16 / 3.428× / 1009.6** | 6.70 / 2.960× / 870.5 | 7.09 / 2.877× / 846.6 |

For Tiny/Flash, TPS includes prefill and generation;
acceptance length includes the anchor. Speculative acceptance length and TPS
are independent medians over three runs; AR uses one run per dataset.
Avg. values are arithmetic means across the six datasets before display
rounding, including the mean of per-dataset E2E speedups.

### Qwen3.8-27B (TP8)

Both methods use **8 × NVIDIA L20X** and **xhigh thinking**. UBTree uses
**B16 / 32 nodes**; DFlash2 uses **B8 / 8 nodes**.
Each cell shows **acceptance length / TPS (tok/s)**.
[HF model card](https://huggingface.co/inclusionAI/Qwen3.8-27B-UBTree/blob/488782b33f0a46e028277241dadb9534cbf9bfb6/README.md#benchmark-results).

| Dataset | UBTree | DFlash2 |
|---|---:|---:|
| GSM8K | **7.562 / 890.98** | 4.994 / 677.64 |
| MATH-500 | **7.133 / 926.78** | 4.599 / 676.14 |
| AIME 2025 | **6.230 / 830.40** | 4.318 / 650.52 |
| HumanEval | **6.666 / 882.16** | 4.580 / 683.21 |
| MBPP | **6.175 / 804.58** | 4.760 / 695.92 |
| LiveCodeBench | **5.523 / 736.15** | 3.866 / 582.52 |
| **Avg. (6 datasets)** | **6.548 / 845.18** | 4.520 / 660.99 |

One measured run per dataset, with an 8,192-token output cap. TPS includes
prefill, thinking, and answer generation; acceptance length includes the
root/bonus token. Avg. values are arithmetic means of the six reported
per-dataset values. The recorded SGLang runtime is `389ee80ca4`;
see the [evaluation details](models/qwen38-27b/benchmark_results_tp8.json).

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
