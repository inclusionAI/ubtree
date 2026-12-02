"""Checks for the release integration without model or third-party dependencies."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import download_checkpoints
from _common import catalog
from build_source_archive import release_files
from install import install_plan
from serve import QWEN_OPTIMIZATIONS, build_launch
from stage_sources import source_paths


def option(command, name):
    return command[command.index(name) + 1]


class ReleaseIntegrationTests(unittest.TestCase):
    def test_release_profiles_keep_model_specific_budgets(self):
        for name, tp, nodes, context in [
            ("ling3-tiny", 1, 49, 4096),
            ("ling3-flash", 4, 32, 4096),
            ("qwen38-27b", 8, 32, 16384),
        ]:
            with self.subTest(model=name):
                command, env = build_launch(name, dry_run=True, environ={})
                self.assertEqual(option(command, "--tp-size"), str(tp))
                self.assertEqual(
                    option(command, "--speculative-num-draft-tokens"), str(nodes)
                )
                self.assertEqual(option(command, "--context-length"), str(context))
                self.assertEqual(
                    option(command, "--speculative-dflash-block-size"), "16"
                )
                self.assertEqual(option(command, "--dtype"), "bfloat16")
                self.assertEqual(
                    option(command, "--speculative-draft-model-quantization"), "unquant"
                )
                self.assertEqual(option(command, "--attention-backend"), "fa3")
                self.assertEqual(
                    option(command, "--speculative-draft-attention-backend"), "fa3"
                )
                self.assertEqual(option(command, "--cuda-graph-backend-decode"), "full")
                self.assertEqual(env["SGLANG_OPT_FA3_VERIFY_METADATA_IN_GRAPH"], "1")

    def test_latest_qwen_optimizations_are_explicit(self):
        _, env = build_launch("qwen38-27b", dry_run=True, environ={})
        self.assertTrue(all(env[name] == "1" for name in QWEN_OPTIMIZATIONS))
        self.assertEqual(env["NCCL_GRAPH_MIXING_SUPPORT"], "0")
        self.assertEqual(env["SGLANG_OPT_UBTREE_FA3_TREE_ONLY_MASK"], "1")
        self.assertEqual(env["SGLANG_OPT_UBTREE_GDN_VERIFY_TF32X3"], "0")

    def test_inherited_plugins_and_pythonpath_cannot_select_other_code(self):
        _, env = build_launch(
            "ling3-tiny",
            environ={"PYTHONPATH": "/private/old/plugin", "SGLANG_PLUGINS": "ubtree"},
            dry_run=True,
        )
        self.assertEqual(env["SGLANG_PLUGINS"], "none")
        self.assertEqual(env["PYTHONPATH"], str(ROOT / "inference/sglang/python"))
        self.assertFalse(any(env[name] == "1" for name in QWEN_OPTIMIZATIONS))

    def test_gpu_assignment_is_preserved(self):
        _, env = build_launch(
            "ling3-flash",
            environ={"CUDA_VISIBLE_DEVICES": "4,5,6,7"},
            dry_run=True,
        )
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "4,5,6,7")

    def test_paths_remain_single_arguments_and_no_hub_revision_for_local_draft(self):
        command, _ = build_launch(
            "ling3-tiny",
            target="/a model/target",
            draft="/a model/draft",
            host="0.0.0.0",
            port=32123,
            python="/an env/bin/python",
            dry_run=True,
        )
        self.assertEqual(command[0], "/an env/bin/python")
        self.assertEqual(option(command, "--model-path"), "/a model/target")
        self.assertEqual(
            option(command, "--speculative-draft-model-path"), "/a model/draft"
        )
        self.assertEqual(option(command, "--port"), "32123")
        self.assertNotIn("--speculative-draft-model-revision", command)

    def test_published_hub_draft_uses_immutable_revision(self):
        for name, metadata in catalog().items():
            with (
                self.subTest(model=name),
                patch("serve.Path.is_dir", return_value=False),
            ):
                command, _ = build_launch(name, environ={})
                self.assertEqual(metadata["release_state"], "public")
                self.assertRegex(metadata["revision"], r"^[0-9a-f]{40}$")
                self.assertEqual(
                    option(command, "--speculative-draft-model-path"),
                    metadata["hf_repo"],
                )
                self.assertEqual(
                    option(command, "--speculative-draft-model-revision"),
                    metadata["revision"],
                )

    def test_download_limits_hub_files_to_inference_and_model_card_assets(self):
        calls = []

        def download(**kwargs):
            calls.append(kwargs)
            Path(kwargs["local_dir"]).mkdir(parents=True)

        with tempfile.TemporaryDirectory() as folder:
            with (
                patch.object(
                    sys,
                    "argv",
                    ["download_checkpoints.py", "qwen38-27b", "--output-dir", folder],
                ),
                patch.dict(
                    sys.modules,
                    {"huggingface_hub": SimpleNamespace(snapshot_download=download)},
                ),
                patch(
                    "download_checkpoints.verify_weights",
                    return_value=["config.json", "model.safetensors"],
                ),
                redirect_stdout(io.StringIO()),
            ):
                download_checkpoints.main()
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["revision"], catalog()["qwen38-27b"]["revision"])
        self.assertEqual(
            set(calls[0]["allow_patterns"]),
            {
                "config.json",
                "model.safetensors",
                "README.md",
                "LICENSE",
                ".gitattributes",
                "assets/ubtree_pipeline.png",
            },
        )

    def test_downloaded_qwen_is_preferred_to_hub(self):
        local = ROOT / "checkpoints" / catalog()["qwen38-27b"]["directory"]
        with patch("serve.Path.is_dir", return_value=True):
            command, _ = build_launch("qwen38-27b", environ={}, dry_run=True)
        self.assertEqual(option(command, "--speculative-draft-model-path"), str(local))
        self.assertNotIn("--speculative-draft-model-revision", command)

    def test_additional_args_are_passed_without_shell(self):
        extra = [
            "--mem-fraction-static",
            "0.75",
            "--served-model-name",
            "model with spaces",
        ]
        command, _ = build_launch("ling3-tiny", extra=extra, dry_run=True)
        self.assertEqual(command[-len(extra) :], extra)

    def test_components_install_separately_and_pin_source_version(self):
        inference, env = install_plan("inference", "/env/inference/python")
        training, training_env = install_plan("training", "/env/training/python")
        self.assertEqual(inference[-1], str(ROOT / "inference/sglang/python"))
        self.assertEqual(training[-1], str(ROOT / "training"))
        self.assertIn("329c30b659", env["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG"])
        self.assertEqual(training_env, {})

    def test_request_modes_and_output_caps(self):
        for name in sorted(catalog()):
            output = subprocess.check_output(
                [sys.executable, str(ROOT / "examples/chat.py"), name, "--dry-run"],
                text=True,
            )
            data = json.loads(output)
            self.assertFalse(data["sampling_params"]["ignore_eos"])
            self.assertEqual(data["sampling_params"]["top_k"], 1)
            expected_qwen = name == "qwen38-27b"
            self.assertEqual(
                data["chat_template_kwargs"]["enable_thinking"], expected_qwen
            )
            self.assertEqual(
                data["sampling_params"]["max_new_tokens"],
                8192 if expected_qwen else 2048,
            )

    def test_small_configs_match_declared_model_identity(self):
        for name, metadata in catalog().items():
            config = json.loads((ROOT / "models" / name / "config.json").read_text())
            self.assertEqual(config["architectures"], [metadata["architecture"]])
            block = config.get(
                "block_size", config.get("dflash_config", {}).get("block_size")
            )
            self.assertEqual(block, 16)
            self.assertEqual(metadata["checkpoint"]["weights"], "raw")

    def test_source_archive_includes_all_original_blobs_and_no_model_folder(self):
        selected = {p.relative_to(ROOT).as_posix() for p in release_files()}
        lock = json.loads((ROOT / "sources.lock.json").read_text())
        for component in ("training", "inference"):
            metadata = lock[component]
            manifest = json.loads((ROOT / metadata["files_manifest"]).read_text())
            for item in manifest:
                self.assertIn(metadata["path"] + "/" + item["path"], selected)
        self.assertFalse(
            any(
                p.startswith(("checkpoints/", "release_artifacts/", ".git/"))
                for p in selected
            )
        )
        self.assertIn("scripts/serve.py", selected)
        self.assertIn("index.html", selected)

    def test_staging_selects_only_original_sources(self):
        paths = source_paths()
        lock = json.loads((ROOT / "sources.lock.json").read_text())
        self.assertEqual(
            len(paths),
            sum(lock[name]["file_count"] for name in ("training", "inference")),
        )
        self.assertEqual(len(paths), len(set(paths)))
        self.assertTrue(
            all(p.startswith(("training/", "inference/sglang/")) for p in paths)
        )
        self.assertFalse(any("/__pycache__/" in p or p.endswith(".pyc") for p in paths))

    def test_standalone_qwen_script_matches_project_profile(self):
        script = ROOT / "models/qwen38-27b/serve.sh"
        expected, managed = build_launch(
            "qwen38-27b",
            target="/target path/Qwen3.8-27B",
            draft=str(script.parent),
            environ={},
            dry_run=True,
        )
        with tempfile.TemporaryDirectory(prefix="ubtree-release-argv-") as temporary:
            temporary = Path(temporary)
            capture = temporary / "captured.json"
            stub = temporary / "capture python"
            stub.write_text(
                "#!/usr/bin/env python3\n"
                "import json,os,sys\n"
                "from pathlib import Path\n"
                "Path(os.environ['UBTREE_TEST_CAPTURE']).write_text(json.dumps({"
                "'argv':sys.argv[1:],'env':{k:os.environ.get(k) for k in "
                + repr(list(managed))
                + "}}))\n"
            )
            stub.chmod(0o755)
            env = {
                k: v
                for k, v in os.environ.items()
                if k not in {"CUDA_VISIBLE_DEVICES", "HOST", "PORT"}
            }
            env.update(
                PYTHON_BIN=str(stub),
                UBTREE_TEST_CAPTURE=str(capture),
                UBTREE_PROJECT_DIR=str(ROOT),
                TARGET_MODEL_PATH="/target path/Qwen3.8-27B",
            )
            subprocess.run(["bash", str(script)], env=env, check=True)
            actual = json.loads(capture.read_text())
            self.assertEqual(actual["argv"], expected[1:])
            self.assertEqual(actual["env"], managed)


if __name__ == "__main__":
    unittest.main()
