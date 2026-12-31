"""Refusals: how a tool says "no" (the agent sees an error observation and the state is rolled back)."""

from __future__ import annotations

from typing import NoReturn

from far.envs.base import ToolError


def refuse(message: str) -> NoReturn:
    raise ToolError(message)


def require(condition: object, message: str) -> None:
    """Refuse the call unless ``condition`` holds."""
    if not condition:
        raise ToolError(message)
