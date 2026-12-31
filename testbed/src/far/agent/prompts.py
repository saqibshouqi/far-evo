"""Versioned prompt rendering. Context is a pure function of (prompt_version, task, history).

Never edit a released template in place (golden-file tests pin it): add ``react-json-v3`` instead.
``react-json-v1`` is kept byte-identical for reproducibility of Week-1 data; ``react-json-v2`` (the default)
shows enum values, optional arguments, defaults and per-argument descriptions, and renders an optional
per-task ``guidance`` block (few-shot demonstrations).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from far.domain.llm import Message
from far.domain.trajectory import FINISH_TOOL, HistoryEntry
from far.envs.base import TaskSpec, ToolSpec

PROMPT_VERSION = "react-json-v2"

_SYSTEM_V1 = """\
You are an autonomous agent that solves a task by calling tools, one step at a time.

On every turn reply with EXACTLY ONE JSON object and nothing else:
{{"thought": "<brief reasoning about what to do next>", "action": {{"tool": "<tool name>", "args": {{<arguments>}}}}}}

Available tools:
{tools}
- {finish}(answer: string): End the task and report your final answer. Call it only when the task is complete.

After each action you receive an observation with the result. Errors are observations too: read them, \
fix your next action, and do not repeat a failed call unchanged."""

_SYSTEM_V2 = """\
You are an autonomous agent that solves a task by calling tools, one step at a time.

On every turn reply with EXACTLY ONE JSON object and nothing else:
{{"thought": "<brief reasoning about what to do next>", "action": {{"tool": "<tool name>", "args": {{<arguments>}}}}}}

Available tools (an argument marked ? is optional):
{tools}
- {finish}(answer: string): End the task and report your final answer. Call it only when the task is complete.
{guidance}
After each action you receive an observation with the result. Errors are observations too: read them, \
fix your next action, and do not repeat a failed call unchanged. A very long observation ends with \
"... [truncated N chars]"; ask for a narrower view if you need the rest."""


# -- v1 tool lines (frozen) ------------------------------------------------------------------------
def _type_of(prop: dict[str, Any]) -> str:
    if "type" in prop:
        return str(prop["type"])
    kinds = [str(p.get("type")) for p in prop.get("anyOf", []) if p.get("type") != "null"]
    return "|".join(kinds) or "any"


def _tool_line(tool: ToolSpec) -> str:
    props: dict[str, Any] = tool.args_model.model_json_schema().get("properties", {})
    signature = ", ".join(f"{name}: {_type_of(p)}" for name, p in props.items())
    return f"- {tool.name}({signature}): {tool.description}"


# -- v2 tool lines ---------------------------------------------------------------------------------
def _resolve(prop: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    """Follow ``$ref`` and unwrap ``Optional[...]`` (anyOf with null) into one plain property schema."""
    if "$ref" in prop:
        return _resolve(defs.get(str(prop["$ref"]).rsplit("/", 1)[-1], {}), defs)
    options = [p for p in prop.get("anyOf", []) if p.get("type") != "null"]
    if options and "type" not in prop:
        merged = _resolve(options[0], defs)
        return {**merged, **{k: v for k, v in prop.items() if k != "anyOf"}}
    return prop


def _arg_type(prop: dict[str, Any]) -> str:
    kind = str(prop.get("type", "any"))
    if kind == "array":
        inner = prop.get("items", {})
        return f"array of {inner.get('type', 'any')}"
    return kind


def _arg_info(
    name: str, raw: dict[str, Any], defs: dict[str, Any], required: set[str]
) -> tuple[str, str | None]:
    """Return (signature fragment, optional detail line) for one argument."""
    prop = _resolve(raw, defs)
    optional = name not in required
    fragment = f"{name}{'?' if optional else ''}: {_arg_type(prop)}"
    if "default" in prop and prop["default"] is not None:
        fragment += f" = {json.dumps(prop['default'])}"
    notes: list[str] = []
    if prop.get("description") or raw.get("description"):
        notes.append(str(prop.get("description") or raw.get("description")))
    if "enum" in prop:
        notes.append("one of: " + ", ".join(json.dumps(v) for v in prop["enum"]))
    elif "const" in prop:
        notes.append(f"must be {json.dumps(prop['const'])}")
    for key, label in (
        ("minimum", ">="),
        ("maximum", "<="),
        ("exclusiveMinimum", ">"),
        ("exclusiveMaximum", "<"),
    ):
        if key in prop:
            notes.append(f"{label} {prop[key]}")
    return fragment, (f"    {name}: " + "; ".join(notes)) if notes else None


def _tool_block_v2(tool: ToolSpec) -> str:
    schema = tool.args_model.model_json_schema()
    defs: dict[str, Any] = schema.get("$defs", {})
    required = set(schema.get("required", []))
    fragments: list[str] = []
    details: list[str] = []
    for name, raw in schema.get("properties", {}).items():
        fragment, detail = _arg_info(name, raw, defs, required)
        fragments.append(fragment)
        if detail:
            details.append(detail)
    head = f"- {tool.name}({', '.join(fragments)}): {tool.description}"
    return "\n".join([head, *details])


def _assistant_content(entry: HistoryEntry) -> str:
    if entry.action is None:
        return entry.raw_text or ""
    payload = {
        "thought": entry.thought,
        "action": {"tool": entry.action.tool, "args": entry.action.args},
    }
    return json.dumps(payload, ensure_ascii=False)


def _history_messages(
    task: TaskSpec, history: Sequence[HistoryEntry], system: str
) -> list[Message]:
    messages = [
        Message(role="system", content=system),
        Message(role="user", content=f"Task: {task.goal}"),
    ]
    for entry in history:
        messages.append(Message(role="assistant", content=_assistant_content(entry)))
        messages.append(Message(role="user", content=f"Observation: {entry.observation}"))
    return messages


def _render_v1(task: TaskSpec, history: Sequence[HistoryEntry]) -> list[Message]:
    system = _SYSTEM_V1.format(
        tools="\n".join(_tool_line(t) for t in task.tools), finish=FINISH_TOOL
    )
    return _history_messages(task, history, system)


def _render_v2(task: TaskSpec, history: Sequence[HistoryEntry]) -> list[Message]:
    guidance = f"\n{task.guidance.strip()}\n" if task.guidance.strip() else ""
    system = _SYSTEM_V2.format(
        tools="\n".join(_tool_block_v2(t) for t in task.tools),
        finish=FINISH_TOOL,
        guidance=guidance,
    )
    return _history_messages(task, history, system)


_RENDERERS: dict[str, Callable[[TaskSpec, Sequence[HistoryEntry]], list[Message]]] = {
    "react-json-v1": _render_v1,
    "react-json-v2": _render_v2,
}


def render_messages(
    prompt_version: str, task: TaskSpec, history: Sequence[HistoryEntry]
) -> list[Message]:
    try:
        renderer = _RENDERERS[prompt_version]
    except KeyError:
        msg = f"unknown prompt version {prompt_version!r}; known: {sorted(_RENDERERS)}"
        raise ValueError(msg) from None
    return renderer(task, history)


def known_prompt_versions() -> list[str]:
    return sorted(_RENDERERS)
