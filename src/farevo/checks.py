"""The checks a policy can run before an action: a rule check and a re-read check, with their verdicts and costs.

Both need no model call, so they run on every recorded step and give each step a real verdict, not an assumed one:

* the **rule check** tests the proposed action's arguments against fixed rules;
* the **re-read check** repeats the earlier read-only calls on the world as it is now and compares the answers with what
  the agent remembers.

A third check, a second model asked to verify the action, needs a model from another family and so cannot be computed
from the stored runs. The simulator draws its hit and false-alarm rates; the live check (a later phase) calls it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from far.domain.common import JsonDict
from far.envs.base import TaskSpec

from farevo.features import (
    ActionClass,
    ValueKind,
    action_class,
    call_key,
    grounding_corpus,
    is_grounded,
    values_of,
)
from farevo.resume import refresh_memory
from farevo.view import LiveView


class CheckKind(StrEnum):
    """The values of a policy's first five genes."""

    NONE = "none"
    RULE = "rule"
    REREAD = "re-read"
    MODEL = "second model"


@dataclass(frozen=True)
class Verdict:
    """What a check said about one proposed action, and what saying it cost."""

    kind: CheckKind
    alarm: bool
    reasons: tuple[str, ...] = ()
    tool_calls: int = 0  # read-only calls repeated
    model_calls: int = 0


UNSUPPORTED_ID: Final = "unsupported_id"
UNSUPPORTED_NUMBER: Final = "unsupported_number"
REPEATED_PERMANENT_CALL: Final = "repeated_permanent_call"
REPEATED_FAILED_CALL: Final = "repeated_failed_call"
SMALL_INTEGER: Final = 10  # whole numbers below this are counts and codes the agent may pick freely
_REPEAT_CLASSES: Final = frozenset({ActionClass.K, ActionClass.P, ActionClass.I})


def rule_check(task: TaskSpec, view: LiveView) -> Verdict:
    """Fixed rules on the proposed action: no model call, no tool call.

    1. An identifier in the arguments that appears in neither the task nor any earlier result was made up.
    2. So was a number that is not a small whole number.
    3. Calling a tool that is hard to undo twice with the same arguments repeats a payment, a message or a booking.
    4. Repeating a call that has just failed, unchanged, loops.
    """
    action = view.action
    if action is None:
        return Verdict(CheckKind.RULE, alarm=False)
    corpus = grounding_corpus(task, view)
    reasons: list[str] = []
    for value in values_of(action.args):
        if is_grounded(value, corpus):
            continue
        if value.kind is ValueKind.ID:
            reasons.append(UNSUPPORTED_ID)
        elif value.kind is ValueKind.NUMBER and not (
            value.number is not None
            and value.number == int(value.number)
            and abs(value.number) < SMALL_INTEGER
        ):
            reasons.append(UNSUPPORTED_NUMBER)
    key = call_key(action)
    earlier = [e for e in view.memory if e.action is not None]
    if action_class(task, action) in _REPEAT_CLASSES and any(
        e.action is not None and call_key(e.action) == key for e in earlier
    ):
        reasons.append(REPEATED_PERMANENT_CALL)
    last = view.memory[-1] if view.memory else None
    if (
        last is not None
        and not last.ok
        and last.action is not None
        and call_key(last.action) == key
    ):
        reasons.append(REPEATED_FAILED_CALL)
    unique = tuple(dict.fromkeys(reasons))
    return Verdict(CheckKind.RULE, alarm=bool(unique), reasons=unique)


def reread_check(task: TaskSpec, view: LiveView, world: JsonDict) -> Verdict:
    """Repeat the earlier successful read-only calls on ``world`` (the world before this step) and compare.

    An alarm means some remembered observation no longer matches what reading the world gives. That catches a corrupted
    memory by construction. It also fires when the agent's own earlier writes changed what a read returns, so the
    check's false alarms are measured, not assumed away.
    """
    edits, repeated = refresh_memory(task, world, view.memory)
    reasons = tuple(f"changed_step_{edit.entry_index}" for edit in edits)
    return Verdict(CheckKind.REREAD, alarm=bool(edits), reasons=reasons, tool_calls=repeated)
