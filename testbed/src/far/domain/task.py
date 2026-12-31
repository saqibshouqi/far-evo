"""Serialisable task documents (the code-side definition lives in ``far.envs``)."""

from __future__ import annotations

from datetime import datetime

from pydantic import Field

from far.domain.common import SCHEMA_VERSION, FarModel, JsonDict, utcnow
from far.domain.enums import EnvKind, ReversibilityClass, Suite
from far.domain.trajectory import ToolCall


class ToolDoc(FarModel):
    name: str
    description: str
    args_schema: JsonDict
    reversibility: ReversibilityClass
    compensated_by: str | None = None  # name of the inverse tool for COMPENSATABLE tools


class SubgoalDoc(FarModel):
    id: str
    description: str


class TaskStats(FarModel):
    """Computed (never declared) facts about a task: replaces a subjective 'difficulty' label."""

    n_reference_steps: int = 0  # reference plan length incl. ``finish`` when present
    n_mutating_steps: int = 0  # plan steps that change the world state
    n_irreversible_steps: int = 0
    irreversible_at: float | None = None  # position (0..1) of the first irreversible plan step
    n_tools: int = 0
    reversibility_counts: dict[str, int] = Field(default_factory=dict)  # tools per class


class TaskDoc(FarModel):
    """Immutable snapshot of a task version; ``_id`` is ``"{task_id}@{version}"`` and never deleted."""

    id: str
    schema_version: int = SCHEMA_VERSION
    task_id: str
    version: str  # dependency-aware hash of the task module (+ the kit modules it imports); see envs/versioning
    title: str
    goal: str
    suite: Suite = Suite.CORE
    domain: str = "general"
    env_kind: EnvKind = EnvKind.DICT_WORLD
    env_meta: JsonDict = Field(default_factory=dict)  # e.g. ALFWorld game id / scene / task type
    guidance: str = ""  # task-specific few-shot text rendered by prompt v2
    tools: list[ToolDoc]
    subgoals: list[SubgoalDoc] = Field(default_factory=list)
    # first reference-plan step at which each subgoal holds (derived by replaying the plan)
    subgoal_steps: dict[str, int] = Field(default_factory=dict)
    max_steps: int
    max_observation_chars: int = 1500
    done_signalled_by_env: bool = False
    initial_state: JsonDict
    reference_plan: list[ToolCall]
    stats: TaskStats = Field(default_factory=TaskStats)
    tags: list[str] = Field(default_factory=list)
    registered_at: datetime = Field(default_factory=utcnow)

    @staticmethod
    def make_id(task_id: str, version: str) -> str:
        return f"{task_id}@{version}"
