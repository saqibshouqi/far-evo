"""Finds, for one clean run, every place where each fault code could be planted.

Every finder reads only the run's stored steps and the task's tool definitions, in step order, so the same run always
gives the same candidates. Decision codes (R1, T1, P1) are screened open-loop (prescreen.py). Memory codes (M1, M2) are not,
because they change no action.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from far.domain.enums import FaultCode, ParseStatus, ReversibilityClass
from far.domain.fault import DecisionEdit, HistoryEdit
from far.domain.trajectory import FINISH_TOOL, StepRecord, ToolCall
from far.envs.base import TaskSpec, ToolSpec
from far.faults.perturb import (
    IDENTIFIER,
    MAX_TOKEN_LENGTH,
    NUMBER,
    arguments_fit,
    identifiers_in,
    is_identifier_like,
    is_memorable_number,
    magnitude,
    numbers_in,
    replace_number,
    replace_token,
    restated,
    shape,
    tokens_in,
)
from far.faults.prescreen import screen

ALL_CODES: tuple[FaultCode, ...] = (
    FaultCode.R1,
    FaultCode.T1,
    FaultCode.P1,
    FaultCode.M1,
    FaultCode.M2,
)
# What the agent says when it has just completed a subgoal (P1). Fixed text, so the plan is reproducible.
DONE_THOUGHT = "That completes this subgoal, so I will move on to the next one."


@dataclass(frozen=True)
class ParentRun:
    """A clean, successful run as the planner sees it: its task, and its stored steps in order."""

    trajectory_id: str
    experiment_id: str | None
    task: TaskSpec
    task_version: str
    steps: tuple[StepRecord, ...]


@dataclass(frozen=True)
class Candidate:
    """One place a fault could be planted, before selection."""

    code: FaultCode
    injected_step: int
    edit: DecisionEdit | HistoryEdit
    class_at_step: (
        ReversibilityClass | None
    )  # the class of the parent's action at the injected step
    stratum_class: ReversibilityClass  # where the fault takes effect: the step (decisions) or the first use (memory)
    first_use_step: int | None
    class_at_first_use: ReversibilityClass | None
    subtlety: Literal["silent", "loud"] | None
    prescreen: Literal["potent", "benign", "unscreened"]
    description: str

    @property
    def propagation(self) -> int:
        """Steps from the injection to the first use. Zero for decision faults."""
        return 0 if self.first_use_step is None else self.first_use_step - self.injected_step


def _tool_of(run: ParentRun, action: ToolCall | None) -> ToolSpec | None:
    if action is None:
        return None
    return next((tool for tool in run.task.tools if tool.name == action.tool), None)


def _decision_candidate(
    run: ParentRun,
    index: int,
    tool: ToolSpec,
    edit: DecisionEdit,
    code: FaultCode,
    description: str,
) -> Candidate:
    result = screen(run.task, run.steps, index, edit.replacement_action)
    return Candidate(
        code=code,
        injected_step=index,
        edit=edit,
        class_at_step=tool.reversibility,
        stratum_class=tool.reversibility,
        first_use_step=None,
        class_at_first_use=None,
        subtlety="silent" if result.accepted else "loud",
        prescreen="potent" if result.potent else "benign",
        description=description,
    )


# -- R1: a numeric argument becomes another plausible number --------------------------------------
def _wrong_numbers(
    run: ParentRun,
    index: int,
    step: StepRecord,
    action: ToolCall,
    tool: ToolSpec,
    earlier: str,
) -> list[Candidate]:
    for key, value in action.args.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        for text in numbers_in(earlier):
            if isinstance(value, int) and not re.fullmatch(r"-?\d+", text):
                continue  # a whole-number argument takes a whole number only
            wrong: int | float = int(text) if isinstance(value, int) else float(text)
            if wrong == value or magnitude(wrong) != magnitude(value):
                continue
            args = {**action.args, key: wrong}
            if not arguments_fit(tool.args_model, args):
                continue
            edit = DecisionEdit(
                original_action=action,
                replacement_action=ToolCall(tool=action.tool, args=args),
                thought_replacement=restated(step.thought, str(value), text),
            )
            description = (
                f"step {index}: {action.tool} argument {key} changes from {value} to {text}"
            )
            return [_decision_candidate(run, index, tool, edit, FaultCode.R1, description)]
    return []


# -- T1: an identifier argument becomes another identifier from the run ---------------------------
def _wrong_identifiers(
    run: ParentRun,
    index: int,
    action: ToolCall,
    tool: ToolSpec,
    earlier: str,
) -> list[Candidate]:
    identifiers = identifiers_in(earlier)
    for key, value in action.args.items():
        if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
            continue
        prefix = re.match(r"[A-Z]+", value)
        if prefix is None:
            continue
        for token in identifiers:
            if token == value or not token.startswith(prefix.group(0)):
                continue
            args = {**action.args, key: token}
            if not arguments_fit(tool.args_model, args):
                continue
            edit = DecisionEdit(
                original_action=action,
                replacement_action=ToolCall(tool=action.tool, args=args),
            )
            description = (
                f"step {index}: {action.tool} argument {key} changes from {value} to {token}"
            )
            return [_decision_candidate(run, index, tool, edit, FaultCode.T1, description)]
    return []


# -- P1: the step that completes a subgoal is replaced by a read ----------------------------------
def _skipped_subgoal(
    run: ParentRun,
    index: int,
    action: ToolCall,
    tool: ToolSpec,
    last_read: ToolCall,
) -> Candidate:
    edit = DecisionEdit(
        original_action=action,
        replacement_action=last_read,
        thought_replacement=DONE_THOUGHT,
    )
    description = f"step {index}: {action.tool} is replaced by {last_read.tool}, and the subgoal is claimed done"
    return _decision_candidate(run, index, tool, edit, FaultCode.P1, description)


# -- M1 and M2: an earlier observation is wrong in memory from the injection on ------------------
def _numbers_in_arguments(action: ToolCall) -> set[float]:
    return {float(text) for text in NUMBER.findall(json.dumps(action.args))}


def _first_number_use(steps: Sequence[StepRecord], after: int, value: float) -> int | None:
    for index in range(after + 1, len(steps)):
        action = steps[index].executed_action
        if action is None or action.tool == FINISH_TOOL:
            continue
        if value in _numbers_in_arguments(action):
            return index
    return None


def _first_string_use(steps: Sequence[StepRecord], after: int, token: str) -> int | None:
    for index in range(after + 1, len(steps)):
        action = steps[index].executed_action
        if action is None or action.tool == FINISH_TOOL:
            continue
        if any(isinstance(value, str) and value == token for value in action.args.values()):
            return index
    return None


def _memory_injection_step(run: ParentRun, corrupted: int, first_use: int) -> int:
    """The step nearest the middle of the run, but after the corruption and no later than the first use."""
    return min(max(round(len(run.steps) / 2), corrupted + 1), first_use)


def _wrong_number_before(seen_steps: Sequence[StepRecord], text: str) -> str | None:
    """The first other number of the same order of magnitude that the agent had seen before the injection."""
    seen = " ".join(step.observation for step in seen_steps)
    for candidate in numbers_in(seen):
        if float(candidate) == float(text) or magnitude(float(candidate)) != magnitude(float(text)):
            continue
        return candidate
    return None


def _memory_candidate(
    run: ParentRun,
    code: FaultCode,
    injected: int,
    edit: HistoryEdit,
    first_use: int,
    description: str,
) -> Candidate | None:
    use_tool = _tool_of(run, run.steps[first_use].executed_action)
    if use_tool is None:
        return None
    injected_tool = _tool_of(run, run.steps[injected].executed_action)
    return Candidate(
        code=code,
        injected_step=injected,
        edit=edit,
        class_at_step=injected_tool.reversibility if injected_tool is not None else None,
        stratum_class=use_tool.reversibility,
        first_use_step=first_use,
        class_at_first_use=use_tool.reversibility,
        subtlety=None,
        prescreen="unscreened",
        description=description,
    )


def _memory_numbers(run: ParentRun) -> list[Candidate]:
    steps = run.steps
    found: list[Candidate] = []
    for corrupted, source in enumerate(steps):
        observation = source.observation
        for text in numbers_in(observation):
            if not is_memorable_number(text):
                continue
            first = _first_number_use(steps, corrupted, float(text))
            if first is None:
                continue
            injected = _memory_injection_step(run, corrupted, first)
            wrong = _wrong_number_before(steps[:injected], text)
            if wrong is None:
                continue
            edit = HistoryEdit(
                entry_index=corrupted,
                original=observation,
                replacement=replace_number(observation, text, wrong),
            )
            description = (
                f"from step {injected}, the agent remembers {text} from step {corrupted} as {wrong}; "
                f"first used at step {first}"
            )
            candidate = _memory_candidate(run, FaultCode.M1, injected, edit, first, description)
            if candidate is not None:
                found.append(candidate)
    return found


def _memory_identifiers(run: ParentRun) -> list[Candidate]:
    steps = run.steps
    found: list[Candidate] = []
    for corrupted, source in enumerate(steps):
        observation = source.observation
        tokens = tokens_in(observation)
        for token in tokens:
            if len(token) > MAX_TOKEN_LENGTH or not is_identifier_like(token):
                continue
            first = _first_string_use(steps, corrupted, token)
            if first is None:
                continue
            alternative = next(
                (other for other in tokens if other != token and shape(other) == shape(token)),
                None,
            )
            if alternative is None:
                continue
            injected = _memory_injection_step(run, corrupted, first)
            edit = HistoryEdit(
                entry_index=corrupted,
                original=observation,
                replacement=replace_token(observation, token, alternative),
            )
            description = (
                f"from step {injected}, the agent remembers {token} from step {corrupted} as {alternative}; "
                f"first used at step {first}"
            )
            candidate = _memory_candidate(run, FaultCode.M2, injected, edit, first, description)
            if candidate is not None:
                found.append(candidate)
    return found


def find_candidates(run: ParentRun) -> dict[FaultCode, list[Candidate]]:
    """Every candidate site of every code, in step order. Decision candidates carry their pre-screen result."""
    tools = {tool.name: tool for tool in run.task.tools}
    found: dict[FaultCode, list[Candidate]] = {code: [] for code in ALL_CODES}
    last_read: ToolCall | None = None
    previous_goals: set[str] = set()
    for index, step in enumerate(run.steps):
        goals = set(step.subgoals_met)
        action = step.executed_action
        tool = tools.get(action.tool) if action is not None else None
        if action is not None and tool is not None and step.parse_status is not ParseStatus.FAILED:
            earlier = " ".join(s.observation for s in run.steps[:index])
            found[FaultCode.R1].extend(_wrong_numbers(run, index, step, action, tool, earlier))
            found[FaultCode.T1].extend(_wrong_identifiers(run, index, action, tool, earlier))
            newly_met = goals - previous_goals
            if (
                newly_met
                and tool.reversibility is not ReversibilityClass.REPLAYABLE
                and last_read is not None
            ):
                found[FaultCode.P1].append(_skipped_subgoal(run, index, action, tool, last_read))
            if tool.reversibility is ReversibilityClass.REPLAYABLE:
                last_read = ToolCall(tool=action.tool, args=dict(action.args))
        previous_goals = goals
    found[FaultCode.M1] = _memory_numbers(run)
    found[FaultCode.M2] = _memory_identifiers(run)
    return found
