"""Publication boundary checks use synthetic data, never real credentials."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_public_release
import doctor
from build_source_archive import build
from check_public_release import scan_content, scan_paths
from serve import build_launch


class PublicContentTests(unittest.TestCase):
    def test_internal_measurement_artifacts_and_references_are_rejected(self):
        record = "benchmark_" + "results_tp99.json"
        metadata = "release_" + "info.json"
        for filename in [record, metadata]:
            with self.subTest(filename=filename):
                findings = scan_content("models/example/" + filename, b"{}")
                self.assertEqual(findings[0]["rule"], "internal-benchmark-artifact")
                findings = scan_content(
                    "README.md", f"[details](models/example/{filename})".encode()
                )
                self.assertEqual(findings[0]["rule"], "internal-benchmark-reference")

    def test_hardware_details_are_rejected_without_echoing_the_value(self):
        hardware = "NVIDIA " + "T9000"
        metadata = '"gpu_' + 'model": "example accelerator"'
        for value, rule in [
            (hardware, "benchmark-hardware-model"),
            (metadata, "benchmark-hardware-metadata"),
        ]:
            findings = scan_content("models/example/README.md", value.encode())
            self.assertEqual(findings[0]["rule"], rule)
            self.assertNotIn(value, json.dumps(findings))

    def test_new_vendor_files_are_checked_without_a_directory_exemption(self):
        record = "benchmark_" + "results.json"
        hardware = "NVIDIA " + "T9000"
        for component in ["training", "inference/sglang"]:
            findings = scan_content(
                f"{component}/benchmarks/{record}", hardware.encode()
            )
            self.assertIn("internal-benchmark-artifact", {r["rule"] for r in findings})
            self.assertIn("benchmark-hardware-model", {r["rule"] for r in findings})
        self.assertEqual(scan_content("README.md", b"Use an NVIDIA GPU."), [])

    def test_personal_mount_and_root_paths_are_rejected_in_configs(self):
        values = ["/" + "disk7/person/models/target", "/" + "root/person/project/data"]
        for value in values:
            findings = scan_content("training/examples/config.yaml", value.encode())
            self.assertTrue(findings)
            self.assertNotIn(value, json.dumps(findings))

    def test_public_exception_is_rule_specific_and_invalidated_by_content_changes(self):
        name = "inference/sglang/test/example.py"
        data = ("NVIDIA " + "T9000").encode()
        entry = {
            "path": name,
            "git_blob": hashlib.sha1(
                b"blob " + str(len(data)).encode() + b"\0" + data
            ).hexdigest(),
            "rules": ["benchmark-hardware-model"],
            "source": "https://github.com/sgl-project/sglang/blob/"
            + "1" * 40
            + "/test/example.py",
            "reason": "Synthetic upstream provenance fixture.",
        }
        exceptions = check_public_release.parse_exceptions(
            json.dumps({"files": [entry]}).encode()
        )
        self.assertEqual(scan_content(name, data, exceptions=exceptions), [])
        changed = data + ("\n/" + "disk7/person/data").encode()
        rules = {r["rule"] for r in scan_content(name, changed, exceptions=exceptions)}
        self.assertIn("public-exception-content-changed", rules)
        self.assertIn("personal-mount-path", rules)
        entry["rules"] = ["model-hub-token"]
        with self.assertRaises(ValueError):
            check_public_release.parse_exceptions(
                json.dumps({"files": [entry]}).encode()
            )

    def test_new_commit_private_contact_metadata_is_reported_without_values(self):
        email = "author" + "@" + "antgroup.com"
        device = "author" + "@workstation.local"
        with patch(
            "check_public_release.subprocess.run",
            return_value=SimpleNamespace(stdout=email + "\0" + device + "\n"),
        ):
            findings = check_public_release.scan_head_identity()
        self.assertEqual(len(findings), 2)
        self.assertNotIn(email, json.dumps(findings))
        self.assertNotIn(device, json.dumps(findings))
        public = "author@users.noreply.github.com"
        with patch(
            "check_public_release.subprocess.run",
            return_value=SimpleNamespace(stdout=public + "\0" + public + "\n"),
        ):
            self.assertEqual(check_public_release.scan_head_identity(), [])

    @unittest.skipUnless(shutil.which("git"), "Git is needed for index checks")
    def test_index_check_uses_staged_exception_policy(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            subprocess.run(
                ["git", "init", "--quiet", str(root)], check=True, capture_output=True
            )
            name = "inference/sglang/test/example.py"
            data = ("NVIDIA " + "T9000").encode()
            path = root / name
            path.parent.mkdir(parents=True)
            path.write_bytes(data)
            policy = root / check_public_release.EXCEPTIONS_FILE
            policy.parent.mkdir()
            policy.write_text('{"files": []}')
            subprocess.run(["git", "-C", str(root), "add", "."], check=True)
            entry = {
                "path": name,
                "git_blob": hashlib.sha1(
                    b"blob " + str(len(data)).encode() + b"\0" + data
                ).hexdigest(),
                "rules": ["benchmark-hardware-model"],
                "source": "https://github.com/sgl-project/sglang/blob/"
                + "1" * 40
                + "/test/example.py",
                "reason": "Synthetic upstream fixture.",
            }
            policy.write_text(json.dumps({"files": [entry]}))
            with patch.object(check_public_release, "ROOT", root):
                report = check_public_release.scan_index()
            self.assertEqual(report["status"], "FAIL")
            subprocess.run(["git", "-C", str(root), "add", str(policy)], check=True)
            policy.write_text('{"files": []}')
            with patch.object(check_public_release, "ROOT", root):
                report = check_public_release.scan_index()
            self.assertEqual(report["status"], "PASS")

    def test_synthetic_internal_values_are_reported_without_echoing(self):
        host = "code." + "alipay.com"
        location = "/" + "dllab/share/user/example"
        secret = "gh" + "p_" + "a" * 36
        provider_key = "sk-" + "a" * 40
        cloud_key = "LT" + "AI" + "a" * 20
        findings = scan_content(
            "example.json",
            f"{host}\n{location}\n{secret}\n{provider_key}\n{cloud_key}\n".encode(),
        )
        self.assertEqual(
            {row["rule"] for row in findings},
            {
                "internal-host",
                "shared-storage-path",
                "github-token",
                "provider-api-key",
                "cloud-provider-key",
            },
        )
        report = json.dumps(findings)
        for value in [host, location, secret, provider_key, cloud_key]:
            self.assertNotIn(value, report)

    def test_binary_asset_strings_are_scanned(self):
        host = ("aistudio." + "alipay.com").encode()
        self.assertEqual(
            scan_content("image.bin", b"\x00PNG\x00" + host)[0]["rule"],
            "internal-host",
        )

    def test_key_assertions_are_distinguished_from_key_material(self):
        header = "-----BEGIN " + "PRIVATE KEY-----"
        self.assertEqual(scan_content("fixture.py", repr(header).encode()), [])
        data = (header + "\n" + "A" * 80 + "\n-----END PRIVATE KEY-----").encode()
        self.assertEqual(
            scan_content("key.pem", data)[0]["rule"], "private-key-material"
        )

    def test_real_local_credentials_are_excluded_by_filename(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / ".env"
            path.write_text("TOKEN=placeholder")
            report = scan_paths([path], root=root)
            self.assertEqual(report["findings"][0]["rule"], "local-or-credential-file")

    def test_external_symlinks_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "external"
            path.symlink_to(root.parent)
            report = scan_paths([path], root=root)
            self.assertEqual(
                report["findings"][0]["rule"], "external-or-broken-symlink"
            )

    @unittest.skipUnless(shutil.which("git"), "Git is needed for index checks")
    def test_tracked_additions_are_checked_outside_archive_allowlist(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            subprocess.run(
                ["git", "init", "--quiet", str(root)], check=True, capture_output=True
            )
            path = root / "unexpected.json"
            path.write_text("https://" + "code." + "alipay.com/example")
            subprocess.run(["git", "-C", str(root), "add", path.name], check=True)
            with patch.object(check_public_release, "ROOT", root):
                files = check_public_release.git_files()
            self.assertEqual(files, [path])
            self.assertEqual(scan_paths(files, root=root)["status"], "FAIL")

    def test_archive_refuses_failing_public_check_before_writing(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "source.tar.gz"
            with (
                patch("build_source_archive.release_files", return_value=[]),
                patch(
                    "check_public_release.scan_paths",
                    return_value={
                        "status": "FAIL",
                        "findings": [{"rule": "synthetic"}],
                    },
                ),
                self.assertRaisesRegex(ValueError, "Public-file check failed"),
            ):
                build(output)
            self.assertFalse(output.exists())

    @unittest.skipUnless(shutil.which("git"), "Git is needed for index checks")
    def test_staged_value_is_found_after_worktree_is_cleaned(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            subprocess.run(
                ["git", "init", "--quiet", str(root)], check=True, capture_output=True
            )
            path = root / "example.json"
            secret = "hf" + "_" + "a" * 36
            path.write_text(secret)
            subprocess.run(["git", "-C", str(root), "add", path.name], check=True)
            path.write_text("{}")
            self.assertEqual(scan_paths([path], root=root)["status"], "PASS")
            with patch.object(check_public_release, "ROOT", root):
                report = check_public_release.scan_index()
            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(report["findings"][0]["rule"], "model-hub-token")
            self.assertNotIn(secret, json.dumps(report))

    def test_omitted_adapters_do_not_enter_the_published_snapshot(self):
        self.assertFalse((ROOT / "training/submit.py").exists())
        self.assertFalse((ROOT / "training/jobs").exists())
        self.assertFalse((ROOT / "training/tests/test_jobs").exists())
        changes = json.loads((ROOT / "manifests/release_changes.json").read_text())
        self.assertTrue(any(row["action"] == "omit" for row in changes["files"]))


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
