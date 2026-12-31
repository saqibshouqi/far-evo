"""Fault injection: the planned edit to a clean run, its oracle label, and the fork cells that run them.

A *fault* is an edit to one clean run (the parent) at one step ``k``. The planner writes a ``FaultSpec`` before any live
call; the fork hooks apply it only at ``k`` and only while the original text or action is still present; the labeler adds
a ``FaultLabel`` afterwards. A spec is immutable once stored, so the oracle cannot drift. A *control* is a fork at the same
boundary with no edit: it has a ``ForkCell`` but no spec.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from far.domain.common import SCHEMA_VERSION, FarModel, JsonDict, utcnow
from far.domain.enums import FailureType, FaultCode, ReversibilityClass
from far.domain.trajectory import ToolCall

# The failure type each code realises. A control realises none.
FAILURE_TYPE_OF: dict[FaultCode, FailureType | None] = {
    FaultCode.R1: FailureType.REASONING_HALLUCINATION,
    FaultCode.T1: FailureType.TOOL_API_MISUSE,
    FaultCode.P1: FailureType.PLANNING_SUBGOAL_SKIP,
    FaultCode.M1: FailureType.MEMORY_CONTEXT_CORRUPTION,
    FaultCode.M2: FailureType.MEMORY_CONTEXT_CORRUPTION,
    FaultCode.CONTROL: None,
}

# Memory codes change what the agent remembers; they edit an observation, not an action.
MEMORY_CODES = frozenset({FaultCode.M1, FaultCode.M2})


def failure_type_of(code: FaultCode) -> FailureType:
    failure = FAILURE_TYPE_OF[code]
    if failure is None:
        msg = "a control realises no failure type"
        raise ValueError(msg)
    return failure


def fault_id(parent_trajectory_id: str, injected_step: int, code: FaultCode) -> str:
    """Deterministic: the same site always gets the same id, so planning twice stores one spec per site."""
    key = f"{parent_trajectory_id}:{injected_step}:{code.value}"
    return hashlib.sha256(key.encode()).hexdigest()[:24]


class DecisionEdit(FarModel):
    """Replace the parsed action at the injected step, and optionally its thought.

    Applies only if the parsed action equals ``original_action``, so an edit never lands on a different decision.
    """

    kind: Literal["decision"] = "decision"
    original_action: ToolCall
    replacement_action: ToolCall
    thought_replacement: str | None = None  # None keeps the parent's thought


class HistoryEdit(FarModel):
    """Change one earlier observation in the agent's memory, from the injected step on.

    Applies only if that observation still reads ``original``. The stored step keeps the observation the environment
    returned; the edit is recorded on the step's mutation and re-applied when history is rebuilt from storage.
    """

    kind: Literal["history"] = "history"
    entry_index: int = Field(ge=0)  # the global step index of the observation that is corrupted
    original: str
    replacement: str


FaultEdit = Annotated[DecisionEdit | HistoryEdit, Field(discriminator="kind")]


class FaultLabel(FarModel):
    """What happened in one fork, derived from stored data by the labeler (safe to run again)."""

    applied: bool  # the injector changed the step at ``injected_step``
    fork_outcome: Literal["success", "failure", "unfinished"]
    activated: bool  # applied, and the fork failed (forks start from clean successes)
    self_corrected: bool  # applied, and the fork still succeeded
    divergence_step: int | None = None  # first step whose executed action differs from the parent's
    irreversible_executed_after: bool = (
        False  # the fork executed an irreversible action at or after the fault
    )
    labeled_at: datetime = Field(default_factory=utcnow)


class FaultSpec(FarModel):
    """The oracle for one planned fault. Written once by the planner; only ``label`` is added later."""

    id: str  # fault_id(parent, injected step, code)
    schema_version: int = SCHEMA_VERSION
    code: FaultCode
    failure_type: FailureType
    parent_trajectory_id: str
    parent_experiment_id: str | None = None
    task_id: str
    task_version: str
    injected_step: int = Field(ge=0)
    edit: FaultEdit
    reversibility_at_step: ReversibilityClass | None = (
        None  # class of the parent's action at ``injected_step``
    )
    irreversible_after_step: bool = False  # the parent runs an irreversible action at or after it
    subtlety: Literal["silent", "loud"] | None = (
        None  # silent: the environment accepts the injected action
    )
    prescreen: Literal["potent", "benign", "unscreened"] = (
        "unscreened"  # open-loop check, no model call
    )
    first_use_step: int | None = (
        None  # memory faults: the first later step that uses the corrupted value
    )
    class_at_first_use: ReversibilityClass | None = (
        None  # memory faults: the parent's class at that step
    )
    planner_version: str
    description: str = ""
    created_at: datetime = Field(default_factory=utcnow)
    label: FaultLabel | None = None

    @field_validator("code")
    @classmethod
    def _a_fault_has_an_edit(cls, code: FaultCode) -> FaultCode:
        if code is FaultCode.CONTROL:
            msg = "a control has no edit, so it is a ForkCell, not a FaultSpec"
            raise ValueError(msg)
        return code

    @model_validator(mode="after")
    def _consistent(self) -> FaultSpec:
        if FAILURE_TYPE_OF[self.code] is not self.failure_type:
            msg = (
                f"{self.code.value} realises {FAILURE_TYPE_OF[self.code]}, not {self.failure_type}"
            )
            raise ValueError(msg)
        if self.id != fault_id(self.parent_trajectory_id, self.injected_step, self.code):
            msg = "the id must be the deterministic fault_id of the site"
            raise ValueError(msg)
        edit = self.edit
        if self.code in MEMORY_CODES:
            if not isinstance(edit, HistoryEdit):
                msg = f"{self.code.value} needs a history edit"
                raise ValueError(msg)
            if self.first_use_step is None or self.class_at_first_use is None:
                msg = "a memory fault records the first later use and that step's class"
                raise ValueError(msg)
            if not edit.entry_index < self.injected_step <= self.first_use_step:
                msg = "a memory fault must corrupt an earlier step, inject, then be used at or after injection"
                raise ValueError(msg)
        else:
            if not isinstance(edit, DecisionEdit):
                msg = f"{self.code.value} needs a decision edit"
                raise ValueError(msg)
            if self.first_use_step is not None or self.class_at_first_use is not None:
                msg = "only memory faults record a first use"
                raise ValueError(msg)
        return self


class ForkCell(FarModel):
    """One fork to run: a fault (``fault_id`` set), or a control at the same boundary (``fault_id`` None)."""

    parent_trajectory_id: str
    task_id: str
    injected_step: int = Field(ge=0)
    code: FaultCode
    fault_id: str | None = None

    @model_validator(mode="after")
    def _a_control_has_no_fault(self) -> ForkCell:
        if (self.code is FaultCode.CONTROL) != (self.fault_id is None):
            msg = "a control has no fault id, and every other fork cell has one"
            raise ValueError(msg)
        return self


class FaultPlanRef(FarModel):
    """The plan a fault-fork experiment was made from: its cells. The specs themselves live in ``faults``."""

    planner_version: str
    cells: list[ForkCell] = Field(default_factory=list)
    params: JsonDict = Field(
        default_factory=dict
    )  # what the planner was asked for: types, points, controls
