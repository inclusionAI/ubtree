#!/usr/bin/env python3
"""Build a static website from an explicit, privacy-checked file allowlist."""

from __future__ import annotations

import argparse
import json
import shutil
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from _common import ROOT, read_json
from check_public_release import scan_paths


class PageLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in {"src", "href", "poster"} and value:
                self.links.append(value)


def selected_files(root: Path = ROOT) -> list[Path]:
    files = read_json(root / "configs/site-files.json")["files"]
    if len(files) != len(set(files)):
        raise ValueError("Duplicate website file")
    selected = []
    for name in files:
        relative = Path(name)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or name != relative.as_posix()
        ):
            raise ValueError("Invalid website file path")
        if name not in {
            "index.html",
            ".nojekyll",
            "UBTree.pdf",
        } and not name.startswith("static/"):
            raise ValueError(
                "Code, configs, and model metadata cannot enter the website"
            )
        path = root / relative
        if not path.is_file() or any(
            p.is_symlink() for p in [path, *path.parents] if p.is_relative_to(root)
        ):
            raise ValueError("Website sources must be regular files")
        selected.append(path)
    if not {"index.html", ".nojekyll"} <= set(files):
        raise ValueError("Missing website entry points")
    return selected


def validate_site(directory: Path, names: set[str]) -> dict:
    actual = set()
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError("Website symlinks are not allowed")
        if path.is_file():
            actual.add(path.relative_to(directory).as_posix())
    if actual != names:
        raise ValueError("Website output differs from its explicit allowlist")
    links = PageLinks()
    links.feed((directory / "index.html").read_text())
    for link in links.links:
        url = urlsplit(link)
        if url.scheme or url.netloc or not url.path:
            continue
        if unquote(url.path).removeprefix("./") not in names:
            raise ValueError("Website references a file outside its allowlist")
    report = scan_paths([directory / name for name in names], root=directory)
    if report["status"] != "PASS":
        raise ValueError(
            "Website public-file check failed: " + json.dumps(report["findings"])
        )
    return {"status": "PASS", "files": len(names)}


def build(destination: Path, *, root: Path = ROOT) -> dict:
    root = root.resolve()
    destination = destination.resolve()
    if destination.exists() or root.is_relative_to(destination):
        raise ValueError("Use a new output directory, outside the source inputs")
    if destination.is_relative_to(root) and not destination.is_relative_to(
        root / "dist"
    ):
        raise ValueError("Website outputs inside the project must be under dist/")
    files = selected_files(root)
    report = scan_paths(files, root=root)
    if report["status"] != "PASS":
        raise ValueError(
            "Website public-file check failed: " + json.dumps(report["findings"])
        )
    destination.mkdir(parents=True)
    try:
        for source in files:
            target = destination / source.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        return validate_site(
            destination, {p.relative_to(root).as_posix() for p in files}
        )
    except Exception:
        shutil.rmtree(destination)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.output), indent=2))


if __name__ == "__main__":
    main()
