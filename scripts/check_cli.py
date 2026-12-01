#!/usr/bin/env python3
"""Parse release launch arguments using the bundled SGLang CLI; load no model."""

from __future__ import annotations

import argparse
import json
import os
import sys

from _common import ROOT, catalog

# These assignments happen before importing SGLang.
os.environ["SGLANG_PLUGINS"] = "none"
sys.path.insert(0, str(ROOT / "inference/sglang/python"))
from serve import build_launch
from sglang.srt.server_args import ServerArgs


def main():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    results = {}
    for model in sorted(catalog()):
        command, _ = build_launch(
            model,
            target="/models/target with spaces",
            draft="/models/draft with spaces",
            dry_run=True,
        )
        parsed = parser.parse_args(command[3:])
        if parsed.speculative_algorithm != "UBTREE":
            raise ValueError("Profile did not select native UBTree")
        results[model] = {
            "status": "PASS",
            "tp_size": parsed.tp_size,
            "verify_nodes": parsed.speculative_num_draft_tokens,
            "block_size": parsed.speculative_dflash_block_size,
        }
    print(
        json.dumps(
            {
                "scope": "CLI registration and parsing only; no resolution/model/server",
                "source": str(ROOT / "inference/sglang/python"),
                "profiles": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
