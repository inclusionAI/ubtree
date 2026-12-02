"""Paper Table 1 workload identities and macro-averaged metrics (no GPU imports)."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

COUNTS = {
    "gsm8k": 128,
    "math500": 128,
    "aime": 30,
    "humaneval": 128,
    "mbpp": 128,
    "lcb": 128,
    "mt-bench": 80,
}
REGIMES = ("qwen3-4b-instruct", "qwen3-8b-instruct", "qwen3-4b-reasoning")
TEMPERATURES = (0, 1)
PROTOCOL = "ubtree-table1-prefill-excluded-v1"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_workload(path, name, expected_sha256):
    """Require the exact preselected seed-0 cache; never silently resample."""
    if sha256(path) != expected_sha256:
        raise ValueError(f"dataset digest mismatch: {name}")
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if len(rows) != COUNTS[name]:
        raise ValueError(
            f"{name} requires exactly {COUNTS[name]} rows; got {len(rows)}"
        )
    for index, row in enumerate(rows):
        turns = row.get("turns")
        expected = 2 if name == "mt-bench" else 1
        if (
            not isinstance(turns, list)
            or len(turns) != expected
            or not all(isinstance(t, str) and t.strip() for t in turns)
        ):
            raise ValueError(f"invalid turns: {name}:{index}")
    return rows


def validate_manifest(manifest, root):
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError(f"protocol must be {PROTOCOL}")
    if set(manifest.get("models", {})) != set(REGIMES):
        raise ValueError("manifest must contain all three Table 1 model regimes")
    if set(manifest.get("datasets", {})) != set(COUNTS):
        raise ValueError("manifest must contain all seven Table 1 datasets")
    for regime, model in manifest["models"].items():
        for key in ("target", "draft"):
            if not model.get(key):
                raise ValueError(f"{regime} requires {key}")
            path = Path(model[key])
            if not path.is_absolute():
                path = root / path
            if not path.is_dir():
                raise FileNotFoundError(
                    f"{regime}: local {key} snapshot missing: {path}"
                )
        if model.get("train_temperature") != 1:
            raise ValueError(
                "both inference temperatures must use a T_train=1 checkpoint"
            )
        if not model.get("provenance"):
            raise ValueError("record checkpoint training/source provenance")
    return {
        name: load_workload(root / item["path"], name, item["sha256"])
        for name, item in manifest["datasets"].items()
    }


def summarize(rows):
    """Reject partial/duplicate/mixed runs before producing the 42-cell table.

    TPOT is averaged per question/turn, never token-pooled. A first-token EOS
    has no tokens in this timing window and is explicitly invalid, rather than
    being silently dropped or assigned a fabricated TPOT.
    """
    grouped = defaultdict(dict)
    identities = set()
    for row in rows:
        if row["protocol"] != PROTOCOL:
            raise ValueError("incompatible timing protocol")
        identities.add(row["manifest_sha256"])
        regime, temp, name, method = (
            row[k] for k in ("regime", "temperature", "dataset", "method")
        )
        if (
            regime not in REGIMES
            or temp not in TEMPERATURES
            or name not in COUNTS
            or method not in ("ar", "ubtree")
        ):
            raise ValueError("unexpected experiment cell")
        key = (regime, temp, name)
        sample = (row["question"], row["turn"], method)
        if sample in grouped[key]:
            raise ValueError(f"duplicate result: {key} {sample}")
        seconds = row["decode_seconds"]
        tokens = row["decode_tokens"]
        if (
            not isinstance(tokens, int)
            or tokens <= 0
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            raise ValueError(f"invalid/empty timing window: {key} {sample}")
        if method == "ubtree":
            lengths = row["acceptance_lengths"]
            if (
                not lengths
                or any(not isinstance(n, int) or not 1 <= n <= 16 for n in lengths)
                or sum(lengths) != tokens
            ):
                raise ValueError(
                    "acceptance must count matched tokens + target bonus in the same window"
                )
        grouped[key][sample] = row
    if len(identities) != 1:
        raise ValueError("results must come from exactly one immutable manifest")
    table = []
    for regime in REGIMES:
        for temp in TEMPERATURES:
            cells = []
            for name, count in COUNTS.items():
                data = grouped[(regime, temp, name)]
                expected = {
                    (q, t, m)
                    for q in range(count)
                    for t in range(2 if name == "mt-bench" else 1)
                    for m in ("ar", "ubtree")
                }
                if set(data) != expected:
                    raise ValueError(f"incomplete cell: {regime}/{temp}/{name}")
                method_rows = {
                    m: [data[key] for key in sorted(data) if key[2] == m]
                    for m in ("ar", "ubtree")
                }
                tpots = {
                    m: mean(r["decode_seconds"] / r["decode_tokens"] for r in items)
                    for m, items in method_rows.items()
                }
                acceptance = mean(
                    mean(r["acceptance_lengths"]) for r in method_rows["ubtree"]
                )
                cell = dict(
                    regime=regime,
                    temperature=temp,
                    dataset=name,
                    speedup=tpots["ar"] / tpots["ubtree"],
                    acceptance=acceptance,
                    ar_tpot=tpots["ar"],
                    ubtree_tpot=tpots["ubtree"],
                )
                cells.append(cell)
                table.append(cell)
            table.append(
                dict(
                    regime=regime,
                    temperature=temp,
                    dataset="average",
                    speedup=mean(c["speedup"] for c in cells),
                    acceptance=mean(c["acceptance"] for c in cells),
                )
            )
    return table
