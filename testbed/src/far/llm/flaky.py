"""Misbehaving mock "models": deterministic stand-ins for a weak actor, for offline demos and harness tests.

* ``mock-reference``  replays the task's reference plan (always succeeds).
* ``mock-flaky-<pct>`` is *defective* in ``pct`` % of runs: in a defective run exactly one mutating plan step is
  perturbed (numeric slip, wrong argument, skipped step, repeated step, malformed JSON, unknown tool or a premature
  finish), so the run's failure rate tracks ``pct``. Whether a run is defective, where and how is a pure function of
  ``(seed, task_id)``, so a resumed run behaves exactly like the uninterrupted one.
* ``mock-garbled`` never produces parseable output (ends in ``PARSE_FAILURES``).
* ``mock-stuck`` repeats its first action forever (ends in ``MAX_STEPS``).

Mock results are never reported as findings; the analytics exclude them by default.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from random import Random
from typing import Literal

from far.domain.trajectory import FINISH_TOOL, ToolCall

REFERENCE_MODEL = "mock-reference"
GARBLED_MODEL = "mock-garbled"
STUCK_MODEL = "mock-stuck"
FLAKY_PREFIX = "mock-flaky-"
KNOWN_MODELS = (
    REFERENCE_MODEL,
    "mock-flaky-10",
    "mock-flaky-30",
    "mock-flaky-50",
    GARBLED_MODEL,
    STUCK_MODEL,
)
GARBAGE_TEXT = "I am not sure what to do next."
_FLAKY = re.compile(rf"^{re.escape(FLAKY_PREFIX)}(\d{{1,3}})$")


class Perturbation(StrEnum):
    NUMERIC_SLIP = "numeric_slip"
    WRONG_ARG = "wrong_arg"
    SKIP_STEP = "skip_step"
    REPEAT_STEP = "repeat_step"
    MALFORMED_JSON = "malformed_json"
    UNKNOWN_TOOL = "unknown_tool"
    PREMATURE_FINISH = "premature_finish"


@dataclass(frozen=True)
class Behaviour:
    kind: Literal["reference", "flaky", "garbled", "stuck"]
    rate: float = 0.0  # share of defective runs (flaky only)


def parse_behaviour(model: str) -> Behaviour:
    """Map a mock model name to its behaviour; unknown names behave like ``mock-reference``."""
    if model == GARBLED_MODEL:
        return Behaviour("garbled")
    if model == STUCK_MODEL:
        return Behaviour("stuck")
    match = _FLAKY.match(model)
    if match:
        return Behaviour("flaky", min(100, int(match.group(1))) / 100)
    return Behaviour("reference")


@dataclass(frozen=True)
class Defect:
    step: int
    kind: Perturbation


def plan_defect(
    seed: int | None, task_id: str, rate: float, mutating: Sequence[int]
) -> Defect | None:
    """Decide once per run whether, where and how the run is perturbed."""
    if not mutating:
        return None
    rng = Random(f"{seed}:{task_id}:defect")
    if rng.random() >= rate:
        return None
    return Defect(step=rng.choice(list(mutating)), kind=rng.choice(list(Perturbation)))


def _slip_number(call: ToolCall) -> ToolCall | None:
    for key, value in call.args.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        return ToolCall(tool=call.tool, args={**call.args, key: value + 1})
    return None


def _wrong_arg(call: ToolCall) -> ToolCall | None:
    for key, value in call.args.items():
        if isinstance(value, str):
            return ToolCall(tool=call.tool, args={**call.args, key: f"{value}_x"})
    return None


def perturbed_reply(plan: Sequence[ToolCall], step: int, defect: Defect) -> str | ToolCall:
    """The (bad) reply for the defect's step: raw text for malformed JSON, otherwise a tool call."""
    call = plan[step]
    kind = defect.kind
    if kind is Perturbation.MALFORMED_JSON:
        return '{"thought": "next", "action": {"tool": '  # truncated, unparseable
    if kind is Perturbation.PREMATURE_FINISH:
        return ToolCall(tool=FINISH_TOOL, args={"answer": "Done."})
    if kind is Perturbation.SKIP_STEP and step + 1 < len(plan):
        return plan[step + 1]
    if kind is Perturbation.REPEAT_STEP and step > 0:
        return plan[step - 1]
    if kind is Perturbation.NUMERIC_SLIP:
        return _slip_number(call) or _wrong_arg(call) or ToolCall(tool="no_such_tool", args={})
    if kind is Perturbation.WRONG_ARG:
        return _wrong_arg(call) or _slip_number(call) or ToolCall(tool="no_such_tool", args={})
    return ToolCall(tool="no_such_tool", args={})


def reply_text(thought: str, call: ToolCall) -> str:
    return json.dumps({"thought": thought, "action": call.model_dump()})
