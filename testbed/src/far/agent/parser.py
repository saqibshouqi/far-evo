"""Tolerant extraction of the agent's ``{"thought", "action": {"tool", "args"}}`` JSON reply.

The parser is part of the "agent" (a stricter parser makes the same model look worse), so its behaviour is
versioned: ``PARSER_VERSION`` is recorded on every run. v2 accepts ``"args": null`` / ``"thought": null``
(small models emit them for no-arg tools), tolerates trailing commas, and keeps scanning past unrelated
JSON objects embedded in chatty replies.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from far.domain.enums import ParseStatus
from far.domain.trajectory import Decision, ToolCall

PARSER_VERSION = "v2"

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")
_DECODER = json.JSONDecoder()

PARSE_ERROR_MESSAGE = (
    "Your last reply was not a valid action. Reply with exactly one JSON object of the form "
    '{"thought": "...", "action": {"tool": "<tool name>", "args": {...}}} and nothing else.'
)


@dataclass(frozen=True)
class ParseOutcome:
    decision: Decision | None
    status: ParseStatus
    error: str | None = None


def _candidates(text: str) -> Iterator[tuple[str, bool]]:
    """Yield ``(json_text, needed_repair)`` from most to least faithful."""
    yield text.strip(), False
    for match in _FENCE.finditer(text):
        yield match.group(1).strip(), True
    index = 0
    while (index := text.find("{", index)) != -1:
        try:
            _, end = _DECODER.raw_decode(text, index)
        except ValueError:
            index += 1
            continue
        yield text[index:end], True
        index = end  # skip the object's own nested braces


def _variants(candidate: str) -> Iterator[tuple[str, bool]]:
    yield candidate, False
    fixed = _TRAILING_COMMA.sub(r"\1", candidate)
    if fixed != candidate:
        yield fixed, True


def _to_decision(data: Any) -> Decision | None:
    if not isinstance(data, dict):
        return None
    action = data.get("action")
    if not isinstance(action, dict) or not isinstance(action.get("tool"), str):
        return None
    args = action.get("args")
    thought = data.get("thought")
    args = {} if args is None else args
    thought = "" if thought is None else thought
    if not isinstance(args, dict) or not isinstance(thought, str):
        return None
    return Decision(thought=thought, action=ToolCall(tool=action["tool"], args=args))


def parse_decision(text: str) -> ParseOutcome:
    for candidate, repaired in _candidates(text):
        for variant, fixed in _variants(candidate):
            try:
                data = json.loads(variant)
            except ValueError:
                continue
            decision = _to_decision(data)
            if decision is not None:
                return ParseOutcome(
                    decision, ParseStatus.REPAIRED if repaired or fixed else ParseStatus.OK
                )
    return ParseOutcome(None, ParseStatus.FAILED, "no valid action JSON found in the reply")
