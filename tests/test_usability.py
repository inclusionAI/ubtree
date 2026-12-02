"""Check launcher validation and runtime prerequisite messages."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import doctor
from serve import build_launch


class UsabilityTests(unittest.TestCase):
    def test_invalid_port_is_actionable(self):
        with self.assertRaisesRegex(ValueError, "between 1 and 65535"):
            build_launch("ling3-tiny", port=0, dry_run=True)

    def test_missing_model_folder_is_reported_before_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "config.json"):
                build_launch("ling3-tiny", target=folder, draft=folder)

    def test_explicit_published_draft_id_keeps_the_fixed_revision(self):
        command, _ = build_launch(
            "ling3-tiny",
            draft="inclusionAI/Ling-3.0-tiny-UBTree",
            dry_run=True,
        )
        self.assertIn("--speculative-draft-model-revision", command)

    def test_doctor_reports_insufficient_gpus_without_allocating(self):
        versions = {
            "torch": "2.14.1+cu130",
            "transformers": "5.19.0",
            "sglang-kernel": "0.4.10",
        }
        with (
            patch(
                "doctor.importlib.metadata.version", side_effect=versions.__getitem__
            ),
            patch("doctor.shutil.which", return_value="/usr/bin/nvidia-smi"),
            patch(
                "doctor.subprocess.run",
                return_value=SimpleNamespace(returncode=0, stdout="0\n1\n2\n3\n"),
            ),
            patch.dict("doctor.os.environ", {}, clear=True),
            patch("doctor.platform.system", return_value="Linux"),
        ):
            report = doctor.inspect_runtime("qwen38-27b")
        self.assertEqual(report["status"], "ACTION_NEEDED")
        self.assertIn("This profile needs 8 GPUs; 4 are visible.", report["issues"])

    def test_request_rejects_invalid_options_without_network(self):
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "examples/chat.py"),
                "ling3-tiny",
                "--max-new-tokens",
                "0",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("--max-new-tokens must be positive", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
