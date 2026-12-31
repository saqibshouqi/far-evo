"""Argument-model base classes: every tool's arguments forbid unknown fields (so wrong calls are visible)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoArgs(Args):
    """For tools that take no arguments."""
