"""Code provenance stamped on every experiment/trajectory (reproducibility).

The git sha alone is not enough while work is uncommitted (every run is then ``dirty``), so the stamp also
carries ``tree_hash``: a sha256 over ``src/far/**/*.py`` and ``uv.lock`` that pins the exact code that ran.
"""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
from functools import lru_cache

from far.config import BACKEND_DIR, REPO_ROOT
from far.domain.trajectory import CodeVersion


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def compute_tree_hash() -> str:
    """sha256 over the backend source tree and lockfile (LF-normalised, path-qualified, sorted)."""
    digest = hashlib.sha256()
    files = sorted((BACKEND_DIR / "src" / "far").rglob("*.py"))
    lock = BACKEND_DIR / "uv.lock"
    if lock.exists():
        files.append(lock)
    for path in files:
        digest.update(path.relative_to(BACKEND_DIR).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


@lru_cache(maxsize=1)
def get_code_version() -> CodeVersion:
    """Git sha + dirty flag + source-tree hash (``unversioned`` sha until the first commit exists)."""
    tree_hash = compute_tree_hash()
    sha = _git("rev-parse", "HEAD")
    if not sha:
        return CodeVersion(tree_hash=tree_hash)
    return CodeVersion(git_sha=sha, dirty=bool(_git("status", "--porcelain")), tree_hash=tree_hash)


async def resolve_code_version() -> CodeVersion:
    """Warm the cache in a thread so no ``git`` subprocess ever blocks the event loop."""
    return await asyncio.to_thread(get_code_version)
