# Checkpoints

[models.json](../models.json) pins the target/draft pairs, original raw steps,
weight identities, config hashes, and published draft revisions.

| Draft | Raw step | Stored parameters | Weight size | Distribution |
| --- | --- | ---: | ---: | --- |
| Ling-3.0-tiny-UBTree | 18490 | 183,127,326 | 366,261,868 bytes | [HF](https://huggingface.co/inclusionAI/Ling-3.0-tiny-UBTree) |
| Ling-3.0-flash-UBTree | 18978 | 481,983,774 | 963,974,788 bytes | [HF](https://huggingface.co/inclusionAI/Ling-3.0-flash-UBTree) |
| Qwen3.8-27B-UBTree-B16 | 12314 | 1,841,887,774 | 3,683,782,908 bytes | [HF](https://huggingface.co/inclusionAI/Qwen3.8-27B-UBTree) |

All three contain BF16 draft weights. Target weights, optimizer states, and
training datasets are distributed separately. Embeddings and the LM head
come from the matching target.

## Download published drafts

```bash
python scripts/download_checkpoints.py ling3-tiny ling3-flash qwen38-27b
```

Downloads use the exact HF revisions in the model catalog and verify both
`model.safetensors` and `config.json`. An existing destination is reused only
after its contents pass the same size/SHA256 checks.
`HF_ENDPOINT` can be set explicitly when a deployment needs an HF mirror.

The pinned Tiny/Flash revisions include updated model cards; their model and
config identities match the original releases. The source-side small configs
are provided under `models/` for inspection.

## Qwen38-27B

The draft is published as [inclusionAI/Qwen3.8-27B-UBTree](https://huggingface.co/inclusionAI/Qwen3.8-27B-UBTree). The project pins
[revision `488782b33f0a`](https://huggingface.co/inclusionAI/Qwen3.8-27B-UBTree/tree/488782b33f0a46e028277241dadb9534cbf9bfb6) in `models.json`.
The HF weight SHA256 and config bytes match the original step-12,314 release.
The code repository contains only small checkpoint metadata files.

```bash
python scripts/download_checkpoints.py qwen38-27b
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python scripts/serve.py qwen38-27b
```

This is the full-SFT native DFlash-v1 → UBTree mainline, raw final
`step_12314`: five DFlash epochs initialized the joint model from
`step_30785`, followed by two joint epochs. The draft is
`Qwen3UBTreeModel`, B16/K64/W12, with 65 BF16 tensors including seven selector
tensors. It is distinct from the separate DFlash2-based run with the same
step number.

Weight SHA256:

```text
e99c84ca72249032ab608029cecb3b1b5366a9566a522453cf058cbf84fb6d3d
```

The published model snapshot contains six files:

```text
Qwen3.8-27B-UBTree/
├── .gitattributes
├── LICENSE
├── README.md
├── config.json
├── model.safetensors
└── assets/
    └── ubtree_pipeline.png
```

Inference requires only `config.json` and `model.safetensors`; the other files
support the model card, licensing, and Git LFS. Benchmark JSON, release
metadata, and launch helpers stay in the code project's
[models/qwen38-27b](../models/qwen38-27b/) directory. The serving profile lives
in [configs/serving/qwen38-27b.json](../configs/serving/qwen38-27b.json).

Verify the unchanged weights and config against the project catalog:

```bash
python scripts/verify.py --skip-sources --model qwen38-27b \
  --checkpoint checkpoints/Qwen3.8-27B-UBTree
```

The launcher first checks `checkpoints/Qwen3.8-27B-UBTree`, then uses the
pinned HF draft directly if no local download exists. Existing local model
folders can be selected with `--draft-model-path` and `--target-model-path`;
the original `Qwen3.8-27B-UBTree-B16-release` folder is still compatible.
