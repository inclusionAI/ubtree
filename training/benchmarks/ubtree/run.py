"""Run paired AR/UBTree cells from Table 1, one request per CUDA device."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from pathlib import Path

from benchmarks.ubtree.protocol import (
    COUNTS,
    PROTOCOL,
    REGIMES,
    TEMPERATURES,
    sha256,
    summarize,
    validate_manifest,
)


def checkpoint_fingerprint(path):
    # Hash actual tensors, not merely config names. Done once, before timing.
    paths = sorted(
        p for p in Path(path).iterdir() if p.suffix in (".json", ".safetensors", ".bin")
    )
    if not any(p.suffix in (".safetensors", ".bin") for p in paths):
        raise ValueError(f"no checkpoint tensors: {path}")
    return {p.name: sha256(p) for p in paths}


def run(args, manifest, workloads):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from specforge.inference.ubtree.generate import autoregressive, generate
    from specforge.modeling.auto import AutoDraftModel
    from specforge.modeling.draft.ubtree import UBTreeDraftModel

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Table 1 evaluation requires a CUDA GPU (H200 for paper comparison)"
        )
    root = Path(args.manifest).resolve().parent
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(
            "refusing to append to or overwrite an existing experiment"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    model_spec = manifest["models"][args.regime]
    target_path = root / model_spec["target"]
    draft_path = root / model_spec["draft"]
    model_hashes = dict(
        target=checkpoint_fingerprint(target_path),
        draft=checkpoint_fingerprint(draft_path),
    )
    tokenizer = AutoTokenizer.from_pretrained(target_path, local_files_only=True)
    target = (
        AutoModelForCausalLM.from_pretrained(
            target_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .to("cuda")
        .eval()
    )
    draft, info = AutoDraftModel.from_pretrained(
        draft_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        output_loading_info=True,
    )
    if (
        not isinstance(draft, UBTreeDraftModel)
        or info["missing_keys"]
        or info["unexpected_keys"]
        or info.get("mismatched_keys")
    ):
        raise ValueError(f"not a complete UBTree checkpoint: {info}")
    draft = draft.to("cuda").eval()
    metadata = draft.config.dflash_config["bigram_selector"]
    for key, expected in dict(
        rank=256,
        factorizer_hidden_width=1024,
        training_kl_support_k=256,
        candidate_k=64,
        tree_supertree_width=12,
        tree_budget=64,
        tree_depth_bonus=0.0,
    ).items():
        if metadata.get(key) != expected:
            raise ValueError(f"paper protocol requires {key}={expected}")
    if draft.block_size != 16:
        raise ValueError("paper protocol requires block_size=16")
    thinking = args.regime.endswith("reasoning")
    stops = target.generation_config.eos_token_id
    stops = [stops] if isinstance(stops, int) else stops
    if not stops:
        raise ValueError("target must define EOS IDs")
    environment = dict(
        protocol=PROTOCOL,
        manifest_sha256=sha256(args.manifest),
        python=platform.python_version(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        model_hashes=model_hashes,
        shard=args.shard,
        num_shards=args.num_shards,
        regime=args.regime,
        temperature=args.temperature,
        timing="exclude prefill and first token; synchronized wall time",
        graph="unified selector and tree",
        seed=0,
    )
    try:
        environment["git_revision"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
        environment["git_dirty"] = bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        environment["git_revision"] = "unknown"
    destination.with_suffix(destination.suffix + ".meta.json").write_text(
        json.dumps(environment, indent=2) + "\n"
    )
    # Warm target kernels, proposer, selector codebooks and the unified graph.
    warm = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Explain why the sky is blue."}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=thinking,
        return_tensors="pt",
    ).to("cuda")
    for method in ("ar", "ubtree"):
        fn = (
            autoregressive
            if method == "ar"
            else lambda model, ids, **kw: generate(draft, model, ids, **kw)
        )
        fn(
            target,
            warm,
            max_new_tokens=32,
            stop_token_ids=[],
            temperature=args.temperature,
        )
    with destination.open("x", encoding="utf-8") as handle:
        for name in COUNTS:
            for question, row in enumerate(workloads[name]):
                if question % args.num_shards != args.shard:
                    continue
                # Each method carries its own generated assistant history into
                # turn two, matching MT-Bench rather than flattening dialogues.
                histories = {"ar": [], "ubtree": []}
                for turn, text in enumerate(row["turns"]):
                    for method in (
                        ("ar", "ubtree") if question % 2 == 0 else ("ubtree", "ar")
                    ):
                        messages = histories[method]
                        messages.append({"role": "user", "content": text})
                        ids = tokenizer.apply_chat_template(
                            messages,
                            tokenize=True,
                            add_generation_prompt=True,
                            enable_thinking=thinking,
                            return_tensors="pt",
                        ).to("cuda")
                        torch.manual_seed(question * 2 + turn)
                        kwargs = dict(
                            max_new_tokens=2048,
                            stop_token_ids=stops,
                            temperature=args.temperature,
                        )
                        result = (
                            autoregressive(target, ids, **kwargs)
                            if method == "ar"
                            else generate(draft, target, ids, **kwargs)
                        )
                        completion = result.output_ids[0, ids.shape[1] :].tolist()
                        answer = tokenizer.decode(completion, skip_special_tokens=True)
                        messages.append({"role": "assistant", "content": answer})
                        record = dict(
                            protocol=PROTOCOL,
                            manifest_sha256=environment["manifest_sha256"],
                            regime=args.regime,
                            temperature=args.temperature,
                            dataset=name,
                            question=question,
                            turn=turn,
                            method=method,
                            decode_seconds=result.decode_seconds,
                            decode_tokens=result.decode_tokens,
                            acceptance_lengths=result.acceptance_lengths,
                            prompt_tokens=ids.shape[1],
                            output_token_ids=completion,
                            text=answer,
                        )
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        handle.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument("--regime", choices=REGIMES, required=True)
    evaluate.add_argument(
        "--temperature", type=int, choices=TEMPERATURES, required=True
    )
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--shard", type=int, default=0)
    evaluate.add_argument("--num-shards", type=int, default=1)
    evaluate.add_argument("--dry-run", action="store_true")
    aggregate = commands.add_parser("summarize")
    aggregate.add_argument("results", nargs="+")
    args = parser.parse_args()
    if args.command == "summarize":
        rows = []
        for path in args.results:
            with open(path, encoding="utf-8") as handle:
                rows.extend(json.loads(line) for line in handle if line.strip())
        print(json.dumps(summarize(rows), indent=2))
        return
    if args.num_shards <= 0 or not 0 <= args.shard < args.num_shards:
        parser.error("require 0 <= shard < num-shards")
    root = Path(args.manifest).resolve().parent
    manifest = json.loads(Path(args.manifest).read_text())
    workloads = validate_manifest(manifest, root)
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    regime=args.regime,
                    temperature=args.temperature,
                    counts={name: len(rows) for name, rows in workloads.items()},
                    shard=args.shard,
                    num_shards=args.num_shards,
                ),
                indent=2,
            )
        )
        return
    run(args, manifest, workloads)


if __name__ == "__main__":
    main()
