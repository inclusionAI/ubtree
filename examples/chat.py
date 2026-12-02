#!/usr/bin/env python3
"""Send a text request using the matching target tokenizer and chat template."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _common import catalog, profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(catalog()))
    parser.add_argument("--target-model-path")
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--prompt", default="What is 17 times 23?")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print request settings without loading a tokenizer",
    )
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.max_new_tokens is not None and args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    if urlparse(args.base_url).scheme not in {"http", "https"}:
        parser.error("--base-url must start with http:// or https://")
    metadata = catalog()[args.model]
    settings = profile(args.model)
    sampling = dict(settings["sampling_params"])
    if args.max_new_tokens is not None:
        sampling["max_new_tokens"] = args.max_new_tokens
    request_settings = {
        "target": args.target_model_path or metadata["target"],
        "chat_template_kwargs": settings["chat_template_kwargs"],
        "sampling_params": sampling,
    }
    if args.dry_run:
        print(json.dumps(request_settings, indent=2))
        return
    base_url = args.base_url.rstrip("/")
    try:
        # Check readiness before attempting a tokenizer download.
        with urlopen(base_url + "/health", timeout=min(args.timeout, 10)):
            pass
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            request_settings["target"],
            trust_remote_code=True,
        )
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=False,
            add_generation_prompt=True,
            **settings["chat_template_kwargs"],
        )
        payload = {
            "input_ids": tokenizer.encode(prompt, add_special_tokens=False),
            "sampling_params": sampling,
        }
        request = Request(
            base_url + "/generate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=args.timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        parser.exit(1, f"Server returned HTTP {error.code}; check its startup logs.\n")
    except (URLError, TimeoutError):
        parser.exit(
            1,
            "Cannot reach a ready server. Start it with: "
            f"python scripts/serve.py {args.model}\n",
        )
    except ModuleNotFoundError:
        parser.exit(
            1, "Activate the inference environment and install its dependencies.\n"
        )
    print(result["text"])
    print(json.dumps(result.get("meta_info", {}), ensure_ascii=False), file=sys.stderr)


if __name__ == "__main__":
    main()
