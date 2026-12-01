#!/usr/bin/env python3
"""Launch the bundled native SGLang implementation with a model-specific profile."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

from _common import ROOT, catalog, profile

QWEN_OPTIMIZATIONS = (
    "SGLANG_USE_UBTREE_BEST_FIRST_TREE",
    "SGLANG_OPT_UBTREE_PARALLEL_TREE_CONV",
    "SGLANG_OPT_UBTREE_GDN_SHARED_PREP",
    "SGLANG_OPT_UBTREE_GDN_LAYOUT_VIEWS",
    "SGLANG_OPT_UBTREE_FUSED_GATE_UP",
    "SGLANG_OPT_UBTREE_FUSED_TREE_ATTENTION",
)


def build_launch(
    model,
    *,
    target=None,
    draft=None,
    host=None,
    port=None,
    python=None,
    extra=(),
    environ=None,
    dry_run=False,
):
    metadata = catalog()[model]
    settings = profile(model)
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("The port must be between 1 and 65535.")
    ambient = os.environ if environ is None else environ
    source = ROOT / "inference/sglang/python"
    if not (source / "sglang/launch_server.py").is_file():
        raise ValueError(f"Bundled SGLang source is missing: {source}")
    local_draft = ROOT / "checkpoints" / metadata["directory"]
    selected_draft = draft
    using_hub = False
    if selected_draft is None:
        if local_draft.is_dir():
            selected_draft = str(local_draft)
        elif metadata["hf_repo"]:
            selected_draft = metadata["hf_repo"]
            using_hub = True
        else:
            selected_draft = str(local_draft)
            if not dry_run:
                raise ValueError(
                    "The Qwen draft is packaged separately. Pass "
                    "--draft-model-path /path/to/Qwen3.8-27B-UBTree-B16-release. "
                    "See docs/checkpoints.md."
                )
    selected_target = target or metadata["target"]
    using_hub = using_hub or selected_draft == metadata["hf_repo"]
    if not dry_run:
        for label, selected in (("target", selected_target), ("draft", selected_draft)):
            if Path(selected).is_absolute() or selected.startswith(("./", "../", "~")):
                directory = Path(selected).expanduser()
                if not (directory / "config.json").is_file():
                    raise ValueError(
                        f"The {label} folder needs a config.json: {directory}"
                    )
                if label == "draft" and not any(
                    (directory / name).is_file()
                    for name in ("model.safetensors", "model.safetensors.index.json")
                ):
                    raise ValueError("The draft folder has no model weights.")
                if label == "target":
                    selected_target = str(directory)
                else:
                    selected_draft = str(directory)
    command = [
        python or sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        selected_target,
        "--speculative-draft-model-path",
        selected_draft,
        "--served-model-name",
        model,
        "--host",
        host or settings["host"],
        "--port",
        str(port if port is not None else settings["port"]),
    ]
    if using_hub:
        command += ["--speculative-draft-model-revision", metadata["revision"]]
    command += settings["args"]
    command += list(extra)
    changes = {
        "PYTHONPATH": str(source),
        "SGLANG_PLUGINS": "none",
        "SGLANG_OPT_FA3_VERIFY_METADATA_IN_GRAPH": "1",
        "SGLANG_OPT_UBTREE_FA3_TREE_ONLY_MASK": "1",
        "SGLANG_OPT_UBTREE_FUSED_SUFFIX_MERGE": "0",
        "SGLANG_OPT_UBTREE_GDN_VERIFY_TF32X3": "0",
    }
    changes.update({name: "0" for name in QWEN_OPTIMIZATIONS})
    changes.update(settings["env"])
    # Respect scheduler/user GPU assignments. No automatic reduction in TP.
    changes["CUDA_VISIBLE_DEVICES"] = ambient.get(
        "CUDA_VISIBLE_DEVICES", settings["cuda_visible_devices"]
    )
    return command, changes


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        split = argv.index("--")
        argv, extra = argv[:split], argv[split + 1 :]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(catalog()))
    parser.add_argument("--target-model-path")
    parser.add_argument("--draft-model-path")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--python", help="Interpreter from the inference environment")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print argv and managed environment; start no server",
    )
    args = parser.parse_args(argv)
    try:
        command, changes = build_launch(
            args.model,
            target=args.target_model_path,
            draft=args.draft_model_path,
            host=args.host,
            port=args.port,
            python=args.python,
            extra=extra,
            dry_run=args.dry_run,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.dry_run:
        print(json.dumps({"argv": command, "env": changes}, indent=2))
        return
    print(shlex.join(command), file=sys.stderr, flush=True)
    os.execvpe(command[0], command, {**os.environ, **changes})


if __name__ == "__main__":
    main()
