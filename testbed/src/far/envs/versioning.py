"""Task versions: a dependency-aware hash of the task's own source, locked in a committed file.

``version = sha256(ENV_API_VERSION + task module bytes + every imported far.envs.kit.* / far.envs.alfworld.*
module's bytes)[:12]``. Bytes (LF-normalised) are hashed rather than an AST dump because AST dumps vary
between Python minor versions. Touching a *kit* module bumps the versions of the tasks that import it,
which is intended: the kit is part of task semantics. ``docs/reference/task-versions.lock.json`` records
the accepted versions; ``test_task_versions_locked`` fails until ``uv run poe tasks:lock`` is run, which
also makes the lock file the freeze mechanism for results (no git tags needed).
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

ENV_API_VERSION = 1  # bump when the environment contract changes semantics
LOCK_PATH = Path(__file__).resolve().parents[4] / "docs" / "reference" / "task-versions.lock.json"
_TRACKED_PREFIXES = ("far.envs.kit", "far.envs.alfworld")


def _read(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def _module_path(dotted: str) -> Path | None:
    try:
        spec = importlib.util.find_spec(dotted)
    except (ImportError, ValueError):
        return None
    return Path(spec.origin) if spec and spec.origin and spec.origin.endswith(".py") else None


def _imported_modules(source: bytes) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module)
            found.update(
                f"{node.module}.{alias.name}" for alias in node.names
            )  # `from pkg import submodule`
    return {m for m in found if m.startswith(_TRACKED_PREFIXES)}


def dependencies(module_file: Path) -> dict[str, bytes]:
    """Tracked project modules the file imports, transitively: ``{dotted name: LF-normalised bytes}``."""
    seen: dict[str, bytes] = {}
    queue = sorted(_imported_modules(_read(module_file)))
    while queue:
        dotted = queue.pop()
        path = _module_path(dotted)
        if dotted in seen or path is None:
            continue
        seen[dotted] = _read(path)
        queue.extend(sorted(_imported_modules(seen[dotted]) - seen.keys()))
    return seen


def module_version(module: ModuleType) -> str:
    """Dependency-aware version of a task module."""
    path = Path(module.__file__ or "")
    digest = hashlib.sha256(f"api{ENV_API_VERSION}\n".encode())
    digest.update(_read(path))
    for dotted, content in sorted(dependencies(path).items()):
        digest.update(f"\n--{dotted}--\n".encode())
        digest.update(content)
    return digest.hexdigest()[:12]


def source_version(*texts: str, files: tuple[Path, ...] = ()) -> str:
    """Version of a task that is data plus shared code (ALFWorld episodes): hash of the data and the code files."""
    digest = hashlib.sha256(f"api{ENV_API_VERSION}\n".encode())
    for text in texts:
        digest.update(text.encode())
        digest.update(b"\n")
    for path in sorted(files):
        digest.update(f"\n--{path.name}--\n".encode())
        digest.update(_read(path))
    return digest.hexdigest()[:12]


def lock_payload(versions: Mapping[str, str]) -> str:
    """Canonical text of the lock file (stable ordering, UTF-8/LF)."""
    return json.dumps(dict(sorted(versions.items())), indent=2) + "\n"


def read_lock(path: Path) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def lock_problems(current: Mapping[str, str], locked: Mapping[str, str]) -> list[str]:
    """Human-readable differences between the code's versions and the committed lock."""
    problems = [
        f"{t}: code {v} != locked {locked[t]}"
        for t, v in current.items()
        if t in locked and locked[t] != v
    ]
    problems += [f"{t}: not in the lock file" for t in current if t not in locked]
    problems += [f"{t}: locked but no longer registered" for t in locked if t not in current]
    return problems
