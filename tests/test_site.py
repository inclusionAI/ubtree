"""Check the boundary between the code release and the deployed website."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_site import build, validate_site


class WebsiteTests(unittest.TestCase):
    def fixture(self, root):
        (root / "configs").mkdir()
        (root / "static").mkdir()
        (root / ".nojekyll").write_text("")
        (root / "index.html").write_text(
            '<link href="static/site.css"><a href="https://github.com/inclusionAI/ubtree">Code</a>'
        )
        (root / "static/site.css").write_text("body { color: green; }")
        names = [".nojekyll", "index.html", "static/site.css"]
        (root / "configs/site-files.json").write_text(json.dumps({"files": names}))
        return names

    def test_only_listed_website_assets_are_published(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            names = self.fixture(root)
            (root / "static/unreviewed.json").write_text(
                '{"experiment": "unpublished"}'
            )
            (root / "training").mkdir()
            (root / "training/notes.txt").write_text("private fixture")
            destination = root / "dist/site"
            self.assertEqual(build(destination, root=root)["files"], len(names))
            self.assertEqual(
                {
                    p.relative_to(destination).as_posix()
                    for p in destination.rglob("*")
                    if p.is_file()
                },
                set(names),
            )
            (destination / "unexpected.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "allowlist"):
                validate_site(destination, set(names))

    def test_symlink_cannot_smuggle_an_unlisted_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            css = root / "static/site.css"
            css.unlink()
            css.symlink_to(root / "index.html")
            with self.assertRaisesRegex(ValueError, "regular files"):
                build(root / "dist/site", root=root)
            self.assertFalse((root / "dist/site").exists())

    def test_missing_page_resource_fails_and_removes_partial_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            (root / "index.html").write_text('<img src="models/private.png">')
            with self.assertRaisesRegex(ValueError, "outside its allowlist"):
                build(root / "dist/site", root=root)
            self.assertFalse((root / "dist/site").exists())

    def test_existing_output_and_source_directories_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            destination = root / "dist/site"
            destination.mkdir(parents=True)
            marker = destination / "keep.txt"
            marker.write_text("keep")
            with self.assertRaises(ValueError):
                build(destination, root=root)
            self.assertEqual(marker.read_text(), "keep")
            with self.assertRaises(ValueError):
                build(root / "static/new-site", root=root)


if __name__ == "__main__":
    unittest.main()
