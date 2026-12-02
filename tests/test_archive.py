"""Check source archive validation and reproducibility."""

from __future__ import annotations

import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_source_archive import build


class SourceArchiveTests(unittest.TestCase):
    def test_invalid_snapshot_fails_before_an_archive_is_written(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "source.tar.gz"
            with (
                patch("build_source_archive.release_files", return_value=[]),
                patch(
                    "verify.verify_sources", side_effect=ValueError("Source mismatch")
                ),
                self.assertRaisesRegex(ValueError, "Source mismatch"),
            ):
                build(output)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_name(output.name + ".sha256").exists())

    def test_identical_source_produces_identical_archives(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "README.md"
            source.write_text("# Example\n")
            with (
                patch("build_source_archive.ROOT", root),
                patch("build_source_archive.release_files", return_value=[source]),
                patch("verify.verify_sources", return_value={}),
            ):
                first = build(root / "first.tar.gz")
                second = build(root / "second.tar.gz")
            self.assertEqual(first["sha256"], second["sha256"])
            with tarfile.open(first["archive"], "r:gz") as archive:
                self.assertEqual(archive.getnames(), ["ubtree/README.md"])
                self.assertEqual(
                    archive.extractfile("ubtree/README.md").read(), source.read_bytes()
                )


if __name__ == "__main__":
    unittest.main()
