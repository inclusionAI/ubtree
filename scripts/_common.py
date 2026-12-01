"""Shared release metadata; imports only the Python standard library."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def catalog():
    return read_json(ROOT / "models.json")["models"]


def profile(model: str):
    return read_json(ROOT / catalog()[model]["serving_profile"])


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_weights(directory: Path, model: str):
    directory = directory.resolve()
    metadata = catalog()[model]
    checked = []
    for name, expected in metadata["files"].items():
        path = directory / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing regular checkpoint file: {path}")
        if path.stat().st_size != expected["size_bytes"]:
            raise ValueError(f"Checkpoint size mismatch: {path}")
        if sha256(path) != expected["sha256"]:
            raise ValueError(f"Checkpoint SHA256 mismatch: {path}")
        checked.append(name)
    return checked
