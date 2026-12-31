"""Step features: what a live system can work out about the action an agent is about to take.

The only inputs are the task definition and the :class:`~farevo.view.LiveView`, so no planted-fault record, model reply,
timing or task-checker message can reach a feature. The list follows the proposal: the tool and its class, the position
in the run, whether each argument appears in the task or in earlier results, tool errors and repeated calls.

The agent's thought is deliberately not used. The planted mistakes rewrite it (a fixed sentence for a skipped step, the
wrong value for the others), so a model reading it would learn the injector, not the mistake.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from far.domain.enums import ReversibilityClass
from far.domain.trajectory import FINISH_TOOL, ToolCall
from far.envs.base import TaskSpec

from farevo.view import LiveView


class ActionClass(StrEnum):
    """The proposal's five action classes, in study 1's order of rising rollback penalty."""

    R = "R"  # read only
    C = "C"  # undone from a snapshot
    K = "K"  # undone by a counter-action
    P = "P"  # leaves a trace
    I = "I"  # cannot be undone  # noqa: E741


CLASS_OF: Final[Mapping[ReversibilityClass, ActionClass]] = {
    ReversibilityClass.REPLAYABLE: ActionClass.R,
    ReversibilityClass.CHECKPOINT_REVERSIBLE: ActionClass.C,
    ReversibilityClass.COMPENSATABLE: ActionClass.K,
    ReversibilityClass.PARTIALLY_REVERSIBLE: ActionClass.P,
    ReversibilityClass.IRREVERSIBLE: ActionClass.I,
}


def action_class(task: TaskSpec, action: ToolCall | None) -> ActionClass | None:
    """The class of a proposed action. The final answer changes nothing in the world, so it counts as a read."""
    if action is None:
        return None
    if action.tool == FINISH_TOOL:
        return ActionClass.R
    tool = task.tool(action.tool)
    return None if tool is None else CLASS_OF[tool.reversibility]


# -- the values in an action's arguments ---------------------------------------------------------------------------
class ValueKind(StrEnum):
    NUMBER = "number"
    ID = "id"  # D-301, F3, 2026-04-18, 09:30: letters and digits together, no spaces
    WORD = "word"  # a short plain string such as a name or a label


@dataclass(frozen=True)
class Value:
    kind: ValueKind
    text: str  # as written, lower case for ids and words
    number: float | None = None


_NUMBER: Final = re.compile(
    r"(?:(?<![\w.])-)?\d+(?:\.\d+)?"
)  # a minus is a sign only when no word precedes it
_TOKEN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_THOUSANDS: Final = re.compile(r"(?<=\d),(?=\d{3}\b)")
_ID: Final = re.compile(
    r"(?=\S*\d)(?=\S*[A-Za-z])[A-Za-z0-9][A-Za-z0-9._#-]{1,23}"
    r"|\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?"
    r"|\d{1,2}:\d{2}"
)
_SHORT_WORDS: Final = 3
_SHORT_CHARS: Final = 24


def _as_number(text: str) -> float | None:
    cleaned = _THOUSANDS.sub("", text.strip()).lstrip("$€£")
    return float(cleaned) if _NUMBER.fullmatch(cleaned) else None


def _string_values(raw: str) -> Iterator[Value]:
    text = raw.strip()
    if not text:
        return
    number = _as_number(text)
    if number is not None:
        yield Value(ValueKind.NUMBER, text, number)
    elif _ID.fullmatch(text):
        yield Value(ValueKind.ID, text.lower())
    elif len(text) <= _SHORT_CHARS and len(text.split()) <= _SHORT_WORDS:
        yield Value(ValueKind.WORD, text.lower())
    else:  # free text: only the ids and numbers written inside it can be checked
        for token in (t.rstrip("._-") for t in _TOKEN.findall(_THOUSANDS.sub("", text))):
            if _ID.fullmatch(token):
                yield Value(ValueKind.ID, token.lower())
            elif (inner := _as_number(token)) is not None:
                yield Value(ValueKind.NUMBER, token, inner)


def values_of(raw: object) -> Iterator[Value]:
    """Every checkable value inside an argument structure (strings, numbers, and what lists and objects hold)."""
    if raw is None or isinstance(raw, bool):
        return
    if isinstance(raw, int | float):
        if math.isfinite(raw):
            yield Value(ValueKind.NUMBER, str(raw), float(raw))
    elif isinstance(raw, str):
        yield from _string_values(raw)
    elif isinstance(raw, Mapping):
        for item in raw.values():
            yield from values_of(item)
    elif isinstance(raw, list | tuple):
        for item in raw:
            yield from values_of(item)


def _scalars(raw: object) -> Iterator[str]:
    """The plain text of every scalar in an argument structure."""
    if raw is None or isinstance(raw, bool):
        return
    if isinstance(raw, str | int | float):
        yield str(raw)
    elif isinstance(raw, Mapping):
        for item in raw.values():
            yield from _scalars(item)
    elif isinstance(raw, list | tuple):
        for item in raw:
            yield from _scalars(item)


# -- what the agent could have taken a value from -----------------------------------------------------------------
@dataclass(frozen=True)
class Corpus:
    tokens: frozenset[str]
    numbers: frozenset[float]


def corpus_of(texts: Iterable[str]) -> Corpus:
    tokens: set[str] = set()
    numbers: set[float] = set()
    for text in texts:
        tokens.update(t.rstrip("._-").lower() for t in _TOKEN.findall(text))
        numbers.update(round(float(n), 9) for n in _NUMBER.findall(_THOUSANDS.sub("", text)))
    return Corpus(frozenset(tokens), frozenset(numbers))


def grounding_corpus(task: TaskSpec, view: LiveView) -> Corpus:
    """The task statement, every earlier observation, and the values the agent itself used before."""
    texts = [task.goal, *(entry.observation for entry in view.memory)]
    for entry in view.memory:
        if entry.action is not None:
            texts.extend(_scalars(entry.action.args))
    return corpus_of(texts)


def is_grounded(value: Value, corpus: Corpus) -> bool:
    """Whether the value appears in the task or in earlier results."""
    if value.kind is ValueKind.NUMBER:
        return value.number is not None and round(value.number, 9) in corpus.numbers
    parts = [p.rstrip("._-") for p in _TOKEN.findall(value.text)]
    return all(p in corpus.tokens for p in parts if p)


def call_key(call: ToolCall) -> tuple[str, str]:
    """A call as one comparable value: the tool and its arguments."""
    return call.tool, json.dumps(call.args, sort_keys=True, default=str)


# -- the features -------------------------------------------------------------------------------------------------
FEATURE_NAMES: Final[tuple[str, ...]] = (
    # position in the run
    "step",
    "budget_used",
    "steps_left",
    # the proposed action's class
    "cls_R",
    "cls_C",
    "cls_K",
    "cls_P",
    "cls_I",
    "no_class",
    # what happened before
    "prev_reads",
    "prev_writes",
    "prev_P",
    "prev_I",
    "prev_errors",
    "last_failed",
    "steps_since_write",
    "distinct_tools_prev",
    "last_obs_len",
    # the arguments
    "n_args",
    "n_numbers",
    "n_ids",
    "n_words",
    # do the arguments appear in the task or in earlier results?
    "n_ungrounded",
    "frac_ungrounded",
    "n_ungrounded_numbers",
    "n_ungrounded_ids",
    "n_ungrounded_words",
    # repeated calls and arguments that changed
    "repeat_exact",
    "repeat_prev_step",
    "n_prev_same_tool",
    "n_changed_params",
    "n_new_params",
)

POSITION_FEATURES: Final[tuple[str, ...]] = ("step", "budget_used", "steps_left")


def step_features(task: TaskSpec, view: LiveView) -> dict[str, float]:
    """The features of the action proposed at ``view.step_index``, in :data:`FEATURE_NAMES` order."""
    memory = view.memory
    action = view.action
    cls = action_class(task, action)
    earlier = [e for e in memory if e.action is not None]
    earlier_classes = [action_class(task, e.action) for e in memory]
    values = [] if action is None else list(values_of(action.args))
    corpus = grounding_corpus(task, view)
    ungrounded = [v for v in values if not is_grounded(v, corpus)]
    since_write = next(  # entries after the latest write
        (
            i
            for i, c in enumerate(reversed(earlier_classes))
            if c is not None and c is not ActionClass.R
        ),
        len(memory) + 1,  # no write yet
    )
    out: dict[str, float] = {
        "step": float(view.step_index),
        "budget_used": view.step_index / task.max_steps,
        "steps_left": float(task.max_steps - view.step_index),
        **{f"cls_{c.value}": float(cls is c) for c in ActionClass},
        "no_class": float(cls is None),
        "prev_reads": float(sum(c is ActionClass.R for c in earlier_classes)),
        "prev_writes": float(
            sum(c is not None and c is not ActionClass.R for c in earlier_classes)
        ),
        "prev_P": float(sum(c is ActionClass.P for c in earlier_classes)),
        "prev_I": float(sum(c is ActionClass.I for c in earlier_classes)),
        "prev_errors": float(sum(not e.ok for e in memory)),
        "last_failed": float(bool(memory) and not memory[-1].ok),
        "steps_since_write": float(since_write),
        "distinct_tools_prev": float(len({e.action.tool for e in earlier if e.action})),
        "last_obs_len": float(len(memory[-1].observation) if memory else 0),
        "n_args": float(0 if action is None else len(action.args)),
        "n_numbers": float(sum(v.kind is ValueKind.NUMBER for v in values)),
        "n_ids": float(sum(v.kind is ValueKind.ID for v in values)),
        "n_words": float(sum(v.kind is ValueKind.WORD for v in values)),
        "n_ungrounded": float(len(ungrounded)),
        "frac_ungrounded": len(ungrounded) / len(values) if values else 0.0,
        "n_ungrounded_numbers": float(sum(v.kind is ValueKind.NUMBER for v in ungrounded)),
        "n_ungrounded_ids": float(sum(v.kind is ValueKind.ID for v in ungrounded)),
        "n_ungrounded_words": float(sum(v.kind is ValueKind.WORD for v in ungrounded)),
    }
    out.update(_repetition(view, earlier_calls=[e.action for e in earlier if e.action]))
    return {name: out[name] for name in FEATURE_NAMES}


def _repetition(view: LiveView, earlier_calls: list[ToolCall]) -> dict[str, float]:
    action = view.action
    if action is None:
        return {
            "repeat_exact": 0.0,
            "repeat_prev_step": 0.0,
            "n_prev_same_tool": 0.0,
            "n_changed_params": 0.0,
            "n_new_params": 0.0,
        }
    key = call_key(action)
    previous = view.memory[-1].action if view.memory else None
    latest: dict[str, object] = {}
    for call in earlier_calls:  # in step order, so the most recent value of each argument wins
        latest.update(call.args)
    return {
        "repeat_exact": float(any(call_key(c) == key for c in earlier_calls)),
        "repeat_prev_step": float(previous is not None and call_key(previous) == key),
        "n_prev_same_tool": float(sum(c.tool == action.tool for c in earlier_calls)),
        "n_changed_params": float(
            sum(k in latest and latest[k] != v for k, v in action.args.items())
        ),
        "n_new_params": float(sum(k not in latest for k in action.args)),
    }
