"""Initialize a native UBTree joint-training checkpoint from a DFlash proposer."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from specforge.modeling.auto import AutoDraftModel, AutoDraftModelConfig
from specforge.modeling.draft.dflash import DFlashDraftModel
from specforge.modeling.draft.ubtree import UBTreeDraftModel


def initialize(proposer_path, draft_config_path, output_dir, *, seed=42):
    destination = Path(output_dir)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("initialization output must be empty; refusing to overwrite")
    proposer, info = AutoDraftModel.from_pretrained(
        proposer_path, output_loading_info=True, torch_dtype=torch.bfloat16
    )
    if type(proposer) is not DFlashDraftModel:
        raise ValueError(
            "joint UBTree initialization requires a DFlash (not DFlash2) proposer"
        )
    if info["missing_keys"] or info["unexpected_keys"] or info.get("mismatched_keys"):
        raise ValueError(f"incomplete proposer checkpoint: {info}")
    config = AutoDraftModelConfig.from_file(draft_config_path)
    # State shapes cannot catch changes to RoPE or selected target layers.
    for key in (
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "num_hidden_layers",
        "head_dim",
        "vocab_size",
        "rope_theta",
        "rope_scaling",
        "rope_parameters",
        "rms_norm_eps",
    ):
        if getattr(config, key, None) != getattr(proposer.config, key, None):
            raise ValueError(f"proposer/config mismatch: {key}")
    if (
        config.block_size != proposer.block_size
        or config.dflash_config["target_layer_ids"] != proposer.target_layer_ids
    ):
        raise ValueError("proposer block size or target layers differ")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = UBTreeDraftModel(config).to(dtype=torch.bfloat16)
    incompatible = model.load_state_dict(proposer.state_dict(), strict=False)
    expected = {key for key in model.state_dict() if key.startswith("bigram_selector.")}
    if set(incompatible.missing_keys) != expected or incompatible.unexpected_keys:
        raise ValueError(f"unexpected proposer state: {incompatible}")
    model.save_pretrained(destination)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposer", required=True)
    parser.add_argument("--draft-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    initialize(args.proposer, args.draft_config, args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
