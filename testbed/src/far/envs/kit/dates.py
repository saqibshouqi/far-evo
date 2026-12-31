"""Pure date arithmetic on ISO strings (tasks carry a fixed "today" in their state; there is no clock)."""

from __future__ import annotations

from datetime import date, timedelta

from far.envs.kit.errors import refuse


def parse(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError:
        return refuse(f"not an ISO date (YYYY-MM-DD): {value!r}")


def days_between(start: str, end: str) -> int:
    """Whole days from ``start`` to ``end`` (negative when ``end`` is earlier)."""
    return (parse(end) - parse(start)).days


def add_days(value: str, days: int) -> str:
    return (parse(value) + timedelta(days=days)).isoformat()


def minutes(clock: str) -> int:
    """``"HH:MM"`` as minutes after midnight."""
    try:
        hours, mins = clock.split(":")
        total = int(hours) * 60 + int(mins)
    except ValueError:
        return refuse(f"not a time (HH:MM): {clock!r}")
    if not 0 <= total < 24 * 60:
        return refuse(f"time out of range: {clock!r}")
    return total


def clock(total_minutes: int) -> str:
    return f"{total_minutes // 60:02d}:{total_minutes % 60:02d}"
