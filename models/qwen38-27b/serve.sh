#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Native SGLang xiaoqiu/ubtree_qwen38_recent, commit 329c30b65946a51c46c60bb197419cbf3c44ecf6
set -euo pipefail

PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Optional source selection when using the standalone model upload folder.
if [[ -n "${UBTREE_PROJECT_DIR:-}" ]]; then
  if [[ ! -f "${UBTREE_PROJECT_DIR}/inference/sglang/python/sglang/launch_server.py" ]]; then
    echo "UBTREE_PROJECT_DIR does not contain the bundled SGLang source" >&2
    exit 1
  fi
  export PYTHONPATH="${UBTREE_PROJECT_DIR}/inference/sglang/python"
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export SGLANG_PLUGINS=none
export SGLANG_OPT_FA3_VERIFY_METADATA_IN_GRAPH=1
export SGLANG_OPT_UBTREE_FA3_TREE_ONLY_MASK=1
export SGLANG_OPT_UBTREE_FUSED_SUFFIX_MERGE=0
export SGLANG_OPT_UBTREE_GDN_VERIFY_TF32X3=0
export SGLANG_USE_UBTREE_BEST_FIRST_TREE=1
export SGLANG_OPT_UBTREE_PARALLEL_TREE_CONV=1
export SGLANG_OPT_UBTREE_GDN_SHARED_PREP=1
export SGLANG_OPT_UBTREE_GDN_LAYOUT_VIEWS=1
export SGLANG_OPT_UBTREE_FUSED_GATE_UP=1
export SGLANG_OPT_UBTREE_FUSED_TREE_ATTENTION=1
export NCCL_GRAPH_MIXING_SUPPORT=0

exec "${PYTHON_BIN:-python}" -m sglang.launch_server \
  --model-path "${TARGET_MODEL_PATH:-Qwen/Qwen3.8-27B}" \
  --speculative-draft-model-path "$PACKAGE_DIR" \
  --served-model-name qwen38-27b \
  --host "${HOST:-127.0.0.1}" \
  --port "${PORT:-30000}" \
  --dp-size 1 \
  --pp-size 1 \
  --ep-size 1 \
  --attention-backend fa3 \
  --page-size 1 \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --mamba-ssm-dtype float32 \
  --max-running-requests 1 \
  --mem-fraction-static 0.80 \
  --disable-radix-cache \
  --cuda-graph-backend-prefill disabled \
  --cuda-graph-backend-decode full \
  --disable-cuda-graph-padding \
  --linear-attn-verify-backend triton \
  --trust-remote-code \
  --speculative-algorithm UBTREE \
  --speculative-dflash-block-size 16 \
  --speculative-draft-attention-backend fa3 \
  --speculative-draft-model-quantization unquant \
  --context-length 16384 \
  --max-total-tokens 16384 \
  --chunked-prefill-size 8192 \
  --cuda-graph-max-bs-decode 1 \
  --model-impl sglang \
  --language-only \
  --skip-server-warmup \
  --enforce-disable-flashinfer-allreduce-fusion \
  --random-seed 0 \
  --return-output-ids \
  --tp-size 8 \
  --speculative-num-draft-tokens 32 \
  "$@"
