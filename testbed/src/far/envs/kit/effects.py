"""Append-only log of external side effects (``state["effects"]``).

Irreversible tools (send an email, dispatch a shipment, publish grades) record an effect instead of mutating
only business state. A success check can then demand *exactly one* effect, and phase-5 scoring can detect
the classic failure of naive retry: replaying a plan that already sent something sends it twice.
"""

from __future__ import annotations

from typing import Any

from far.domain.common import JsonDict


def record_effect(state: JsonDict, kind: str, **payload: Any) -> None:
    state.setdefault("effects", []).append({"kind": kind, **payload})


def effects_of(state: JsonDict, kind: str) -> list[JsonDict]:
    return [e for e in state.get("effects", []) if e.get("kind") == kind]
