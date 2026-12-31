"""Trivial task 1: a chain of calculator operations on a single accumulator register."""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel, ConfigDict

from far.domain.common import JsonDict
from far.domain.enums import ReversibilityClass as R
from far.domain.enums import Suite
from far.domain.trajectory import FINISH_TOOL, ToolCall
from far.envs.base import Subgoal, SuccessResult, TaskSpec, ToolSpec, extract_number

EXPECTED = 62.0  # (17 + 5) * 3 - 4


class _Value(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: float


class _NoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _fmt(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else str(round(x, 6))


def _apply(name: str, symbol: str) -> Callable[[JsonDict, _Value], str]:
    def impl(state: JsonDict, args: _Value) -> str:
        acc = state["acc"]
        new = {"add": acc + args.value, "sub": acc - args.value, "mul": acc * args.value}[name]
        state["acc"] = new
        state["ops"].append([name, args.value])
        return f"{_fmt(acc)} {symbol} {_fmt(args.value)} = {_fmt(new)}. Accumulator is now {_fmt(new)}."

    return impl


def _set(state: JsonDict, args: _Value) -> str:
    state["acc"] = args.value
    state["ops"].append(["set", args.value])
    return f"Accumulator set to {_fmt(args.value)}."


def _read(state: JsonDict, _args: _NoArgs) -> str:
    return f"Accumulator is {_fmt(state['acc'])}."


def _has_op(name: str, value: float) -> Callable[[JsonDict], bool]:
    return lambda state: [name, value] in [[o, float(v)] for o, v in state["ops"]]


def _success(state: JsonDict, answer: str | None) -> SuccessResult:
    value = extract_number(answer)
    if state["acc"] != EXPECTED:
        return SuccessResult(False, f"accumulator is {state['acc']}, expected {EXPECTED:g}")
    if value != EXPECTED:
        return SuccessResult(False, f"final answer {answer!r} is not {EXPECTED:g}")
    return SuccessResult(True, "accumulator and final answer are correct")


TASK = TaskSpec(
    id="calc_chain",
    title="Calculator chain",
    goal=(
        "Use the calculator accumulator: start from 17, add 5, multiply the result by 3, then "
        "subtract 4. Finish with the final value as your answer."
    ),
    initial_state={"acc": 0, "ops": []},
    tools=(
        ToolSpec(
            "calc_set", "Set the accumulator to a value.", _Value, R.CHECKPOINT_REVERSIBLE, _set
        ),
        ToolSpec(
            "calc_add",
            "Add a value to the accumulator.",
            _Value,
            R.CHECKPOINT_REVERSIBLE,
            _apply("add", "+"),
        ),
        ToolSpec(
            "calc_sub",
            "Subtract a value from the accumulator.",
            _Value,
            R.CHECKPOINT_REVERSIBLE,
            _apply("sub", "-"),
        ),
        ToolSpec(
            "calc_mul",
            "Multiply the accumulator by a value.",
            _Value,
            R.CHECKPOINT_REVERSIBLE,
            _apply("mul", "*"),
        ),
        ToolSpec("calc_read", "Read the current accumulator value.", _NoArgs, R.REPLAYABLE, _read),
    ),
    subgoals=(
        Subgoal("start_at_17", "Accumulator initialised to 17", _has_op("set", 17.0)),
        Subgoal("add_5", "Added 5", _has_op("add", 5.0)),
        Subgoal("multiply_by_3", "Multiplied by 3", _has_op("mul", 3.0)),
        Subgoal("subtract_4", "Subtracted 4", _has_op("sub", 4.0)),
    ),
    max_steps=10,
    reference_plan=(
        ToolCall(tool="calc_set", args={"value": 17}),
        ToolCall(tool="calc_add", args={"value": 5}),
        ToolCall(tool="calc_mul", args={"value": 3}),
        ToolCall(tool="calc_sub", args={"value": 4}),
        ToolCall(tool=FINISH_TOOL, args={"answer": "62"}),
    ),
    success_check=_success,
    tags=("trivial", "arithmetic"),
    suite=Suite.SMOKE,
)
