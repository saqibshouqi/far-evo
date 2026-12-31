"""A tiny notes store (``state["notes"]``: list of ``{key, value}``) for memory-heavy tasks.

Retrieval goes through a tool call, so phase-2 memory corruption can be injected on the tool observation
(or on the agent's history) without any special seam.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from far.domain.common import JsonDict
from far.envs.kit.errors import refuse, require
from far.envs.kit.tables import render


class NoNoteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoteKey(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str


class NoteEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str
    value: str


def add_note(state: JsonDict, args: NoteEntry) -> str:
    notes = state.setdefault("notes", [])
    require(args.key.strip(), "a note needs a non-empty key")
    require(
        all(n["key"] != args.key for n in notes),
        f"note {args.key!r} already exists; delete it first",
    )
    notes.append({"key": args.key, "value": args.value})
    return f"Saved note {args.key!r}."


def get_note(state: JsonDict, args: NoteKey) -> str:
    for note in state.get("notes", []):
        if note["key"] == args.key:
            return f"{note['key']}: {note['value']}"
    return refuse(f"no note {args.key!r}")


def list_notes(state: JsonDict, _args: NoNoteArgs) -> str:
    return render(state.get("notes", []), ["key", "value"])


def delete_note(state: JsonDict, args: NoteKey) -> str:
    notes = state.get("notes", [])
    require(any(n["key"] == args.key for n in notes), f"no note {args.key!r}")
    state["notes"] = [n for n in notes if n["key"] != args.key]
    return f"Deleted note {args.key!r}."
