"""Builds the zip uploaded to Kaggle as a private dataset: an explicit list of code files, nothing else.

    uv run python kaggle/build_bundle.py                                  # writes dist/farevo-bundle.zip
    uv run python kaggle/build_bundle.py --out dist/farevo-bundle-4.zip   # a second bundle, the first untouched

The zip holds ``manifest.json`` and an ``evo/`` folder, which is a verbatim subset of this repository (the notebooks look
for that shape and install from ``evo/``). No ``.env``, database, data or key file can get in: only the listed paths are
read, and the build stops if a file looks like it holds a credential.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

from far.version import compute_tree_hash

from farevo.config import farevo_source_hash

REPO = Path(__file__).resolve().parents[1]
FOLDER = "evo"  # the folder inside the zip that the notebooks install from

# Everything the notebooks need, relative to the repository root. Directories are taken whole, minus caches.
INCLUDE = (
    "pyproject.toml",
    "uv.lock",  # the notebooks install exactly these versions
    "README.md",  # pyproject.toml names it as the readme, so the build needs it
    "LICENSE",  # likewise
    "src/farevo",
    "testbed/pyproject.toml",
    "testbed/src/far",
    "docs/reference/task-versions.lock.json",
)
SKIP_DIRS = frozenset({"__pycache__", ".venv", ".mypy_cache", ".ruff_cache", ".pytest_cache"})
FORBIDDEN_SUFFIXES = frozenset({".env", ".sqlite", ".db", ".pem", ".key", ".pyc"})
SECRET = re.compile(
    rb"AIza[0-9A-Za-z_\-]{30,}|gsk_[0-9A-Za-z]{30,}|\bsk-[0-9A-Za-z_\-]{30,}|hf_[0-9A-Za-z]{30,}"
    rb"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


def bundle_files(root: Path = REPO) -> Iterator[Path]:
    for entry in INCLUDE:
        path = root / entry
        if path.is_file():
            yield path
        elif path.is_dir():
            yield from sorted(
                p
                for p in path.rglob("*")
                if p.is_file() and not SKIP_DIRS.intersection(p.relative_to(path).parts)
            )
        else:
            msg = f"missing from the repository: {entry}"
            raise FileNotFoundError(msg)


def checked_bytes(path: Path) -> bytes:
    name = path.name.lower()
    if name.startswith(".env") or path.suffix.lower() in FORBIDDEN_SUFFIXES:
        msg = f"refusing to bundle {path}"
        raise ValueError(msg)
    data = path.read_bytes()
    if SECRET.search(data):
        msg = f"refusing to bundle {path}: it contains something that looks like a credential"
        raise ValueError(msg)
    return data


def _git(root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=False
        )
    except OSError:  # git is not installed
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def build(target: Path, root: Path = REPO) -> dict[str, object]:
    """Zip the listed files under ``root`` with a manifest of where they came from. Returns the manifest."""
    files = {
        f"{FOLDER}/{p.relative_to(root).as_posix()}": checked_bytes(p) for p in bundle_files(root)
    }
    manifest: dict[str, object] = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": {
            "sha": _git(root, "rev-parse", "HEAD"),
            "dirty": bool(_git(root, "status", "--porcelain")),
        },
        "far_tree_hash": compute_tree_hash(),
        "farevo_hash": farevo_source_hash(),
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
        bundle.writestr("manifest.json", json.dumps(manifest, indent=2))
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the zip uploaded to Kaggle as a private dataset."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "dist" / "farevo-bundle.zip",
        help="where to write it (default: the bundle the data sessions use; give another name to keep that one)",
    )
    target = parser.parse_args(argv).out
    manifest = build(target)
    files = manifest["files"]
    assert isinstance(files, dict)
    print(f"Wrote {target} ({target.stat().st_size / 1e3:.0f} kB, {len(files)} files)")
    print(f"testbed tree {manifest['far_tree_hash']}, farevo {manifest['farevo_hash']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
