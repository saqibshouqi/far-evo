"""Compact, deterministic rendering and lookup of small record tables (lists of dicts)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from far.envs.kit.errors import refuse


def render(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    """``col | col`` header plus one line per row; ``(no rows)`` when empty."""
    if not rows:
        return "(no rows)"
    lines = [" | ".join(columns)]
    lines += [" | ".join(str(row.get(c, "")) for c in columns) for row in rows]
    return "\n".join(lines)


def find(rows: Sequence[Mapping[str, Any]], key: str, value: object, what: str) -> Any:
    """The first row whose ``key`` equals ``value``, or a refusal naming ``what`` (e.g. ``"receipt"``)."""
    for row in rows:
        if row.get(key) == value:
            return row
    return refuse(f"no such {what}: {value!r}")


def money(cents: int) -> str:
    """Integer cents as dollars: ``1234 -> $12.34``."""
    sign = "-" if cents < 0 else ""
    return f"{sign}${abs(cents) // 100}.{abs(cents) % 100:02d}"
