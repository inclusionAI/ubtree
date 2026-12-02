#!/usr/bin/env python3
"""Check publishable files for internal references, credentials, and local data."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from collections.abc import Iterable
from pathlib import Path

from _common import ROOT
from build_source_archive import release_files

# Report rule names and line numbers only, never the matched values.
RULES = {
    "internal-host": re.compile(
        r"(?:code|aistudio)\.alipay\.com|[\w.-]+\.(?:alipay-inc|aliyun-inc)\.com",
        re.IGNORECASE,
    ),
    "shared-storage-path": re.compile(r"/(?:dllab|xboxtrain|ossfs)(?:/|\b)"),
    "private-container-registry": re.compile(
        r"acr-[\w-]*vpc[\w.-]*\.cr\.aliyuncs\.com", re.IGNORECASE
    ),
    "personal-home-path": re.compile(
        r"/(?:home|Users)/(?!user/|username/|ubuntu/|runner/|test/|example/|"
        r"devuser/|sf/|cache/|weights/|code/)"
        r"[A-Za-z][\w.-]+/"
    ),
    "github-token": re.compile(
        r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b"
    ),
    "model-hub-token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "cloud-access-key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "provider-api-key": re.compile(
        r"\bsk-(?:proj-|svcacct-|ant-api\d+-)?[A-Za-z0-9_-]{32,}\b"
    ),
    "cloud-provider-key": re.compile(r"\bLTAI[A-Za-z0-9]{16,}\b"),
    "private-key-material": re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"
        r"(?:\s*\n|\\n)"
        r"[A-Za-z0-9+/=\r\n]{32,}"
    ),
}
# Project-owned release material contains aggregate results only. Vendored
# benchmark tooling retains its original public hardware support and fixtures.
INTERNAL_ARTIFACT = re.compile(
    r"\b(?:benchmark_results(?:_[\w-]+)?|release_info)\.(?:jsonl?|csv|tsv)\b",
    re.IGNORECASE,
)
RELEASE_RULES = {
    "internal-benchmark-reference": INTERNAL_ARTIFACT,
    "benchmark-hardware-model": re.compile(
        r"\b(?:NVIDIA|AMD\s+Instinct)\s+"
        r"(?:[A-Za-z]+\d[\w.-]*|Tesla|GeForce|Quadro|RTX)\b",
        re.IGNORECASE,
    ),
    "benchmark-hardware-metadata": re.compile(
        r"""["'](?:gpu_(?:name|model|type)|hardware)["']\s*:\s*["'{]""",
        re.IGNORECASE,
    ),
}
PRIVATE_NAMES = {".env", ".netrc", ".pypirc", "id_rsa", "id_ed25519", "credentials"}
LOCAL_DIRECTORIES = {
    ".git",
    ".venv",
    ".venv-inference",
    ".venv-training",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "checkpoints",
    "release_artifacts",
    "dist",
}


def local_file(name: str) -> bool:
    path = Path(name)
    return (
        any(
            part in LOCAL_DIRECTORIES or part.startswith(".venv-")
            for part in path.parts
        )
        or path.name in PRIVATE_NAMES
        or (
            path.name.startswith(".env.")
            and path.name not in {".env.example", ".env.template"}
        )
    )


def scan_content(name: str, data: bytes) -> list[dict]:
    """Inspect text and embedded binary strings without disclosing their values."""
    findings = []
    rules = RULES
    if Path(name).parts[0] not in {"training", "inference"}:
        rules = RULES | RELEASE_RULES
        if INTERNAL_ARTIFACT.fullmatch(Path(name).name):
            findings.append({"file": name, "rule": "internal-benchmark-artifact"})
    text = data.decode("utf-8", errors="replace")
    for rule, pattern in rules.items():
        for match in pattern.finditer(text):
            findings.append(
                {
                    "file": name,
                    "line": text.count("\n", 0, match.start()) + 1,
                    "rule": rule,
                }
            )
    return findings


def scan_paths(paths: Iterable[Path], *, root: Path = ROOT) -> dict:
    findings = []
    checked = 0
    for path in sorted(set(paths)):
        name = path.relative_to(root).as_posix()
        if local_file(name):
            findings.append({"file": name, "rule": "local-or-credential-file"})
            continue
        if not path.is_file() and not path.is_symlink():
            findings.append({"file": name, "rule": "missing-release-file"})
            continue
        if path.is_file() and path.stat().st_size > 50 * 1024 * 1024:
            findings.append({"file": name, "rule": "large-local-artifact"})
            continue
        if path.is_symlink():
            try:
                target = path.resolve()
            except (OSError, RuntimeError):
                findings.append({"file": name, "rule": "external-or-broken-symlink"})
                continue
            if not target.is_relative_to(root.resolve()) or not target.exists():
                findings.append({"file": name, "rule": "external-or-broken-symlink"})
                continue
            data = path.readlink().as_posix().encode()
        else:
            data = path.read_bytes()
        checked += 1
        findings.extend(scan_content(name, data))
    return {
        "status": "PASS" if not findings else "FAIL",
        "checked_files": checked,
        "findings": findings,
    }


def git_files() -> list[Path]:
    """Include tracked additions even when they are outside the archive allowlist."""
    result = subprocess.run(
        ["git", "ls-files", "--cached", "-z"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        return []
    return [ROOT / name.decode() for name in result.stdout.split(b"\0") if name]


def scan_index() -> dict:
    """Inspect actual staged blobs, including values removed from the worktree."""
    result = subprocess.run(
        ["git", "ls-files", "--stage", "-z"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        return {"status": "SKIPPED", "checked_files": 0, "findings": []}
    entries = []
    findings = []
    for row in result.stdout.split(b"\0"):
        if not row:
            continue
        attributes, name = row.split(b"\t", 1)
        mode, blob, stage = attributes.decode().split()
        name = name.decode()
        if stage != "0" or mode not in {"100644", "100755", "120000"}:
            findings.append({"file": name, "rule": "unsupported-index-entry"})
        elif local_file(name):
            findings.append({"file": name, "rule": "local-or-credential-file"})
        else:
            entries.append((name, mode, blob))
    blobs = sorted({blob for _, _, blob in entries})
    sizes = {}
    data = {}
    if blobs:
        info = subprocess.run(
            ["git", "cat-file", "--batch-check"],
            cwd=ROOT,
            input="".join(blob + "\n" for blob in blobs).encode(),
            capture_output=True,
            check=True,
        )
        for line in info.stdout.splitlines():
            blob, kind, size = line.decode().split()
            if kind != "blob":
                raise ValueError("Unexpected staged object type")
            sizes[blob] = int(size)
        readable = [blob for blob in blobs if sizes[blob] <= 50 * 1024 * 1024]
        if readable:
            content = subprocess.run(
                ["git", "cat-file", "--batch"],
                cwd=ROOT,
                input="".join(blob + "\n" for blob in readable).encode(),
                capture_output=True,
                check=True,
            ).stdout
            offset = 0
            for _ in readable:
                end = content.index(b"\n", offset)
                blob, kind, size = content[offset:end].decode().split()
                start = end + 1
                data[blob] = content[start : start + int(size)]
                offset = start + int(size) + 1
    for name, mode, blob in entries:
        if blob not in data:
            findings.append({"file": name, "rule": "large-local-artifact"})
            continue
        if mode == "120000":
            target = Path(
                os.path.normpath(str(ROOT / Path(name).parent / data[blob].decode()))
            )
            if not target.is_relative_to(ROOT):
                findings.append({"file": name, "rule": "external-or-broken-symlink"})
        for finding in scan_content(name, data[blob]):
            findings.append({**finding, "source": "index"})
    return {
        "status": "PASS" if not findings else "FAIL",
        "checked_files": len(entries),
        "findings": findings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tracked-only",
        action="store_true",
        help="Check the local Git index instead of the complete release file set",
    )
    args = parser.parse_args()
    index = scan_index()
    if args.tracked_only and index["status"] == "SKIPPED":
        parser.error("No Git index found; omit --tracked-only for a source folder.")
    if args.tracked_only:
        report = index
    else:
        report = scan_paths(git_files() + release_files())
        report["checked_index_files"] = index["checked_files"]
        report["findings"].extend(index["findings"])
        report["status"] = "PASS" if not report["findings"] else "FAIL"
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
