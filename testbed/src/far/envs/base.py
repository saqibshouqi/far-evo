"""Task-environment contracts.

A task is *data + pure functions*: JSON-safe world state, tools that mutate that state and return an
observation, named subgoal predicates and a programmatic success check. Keeping the world state a
plain JSON dict is what makes ``snapshot()``/``restore()``, hashing, replay and export trivial.

Environments may also be *remote* (ALFWorld runs in a Docker sidecar). That is why the lifecycle methods
that can do I/O (``reset``, ``step``, ``restore``, ``aclose``) are async, while everything the loop needs
to read synchronously (``snapshot``, ``state_hash``, ``check_success``, subgoal queries) stays local.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel

from far.domain.common import JsonDict
from far.domain.enums import EnvKind, ReversibilityClass, Suite
from far.domain.task import SubgoalDoc, TaskDoc, TaskStats, ToolDoc
from far.domain.trajectory import FINISH_TOOL, ToolCall, ToolResult

TASK_DOMAINS = frozenset(
    {
        "general",
        "finance",
        "commerce",
        "scheduling",
        "software",
        "records",
        "data",
        "travel",
        "supply_chain",
        "education",
        "devops",
        "science",
        "knowledge",
        "household",
    }
)


class ToolError(Exception):
    """Raised by a tool for a legitimate refusal; surfaced to the agent as an error observation."""


class EnvUnavailable(Exception):
    """A remote environment could not be reached: infrastructure, so the run is interrupted and resumable."""


class EnvDivergenceError(Exception):
    """A replay produced different observations than were recorded: determinism was violated (not retryable)."""


ToolImpl = Callable[[JsonDict, Any], str]  # (state, validated args) -> observation text


@dataclass(frozen=True)
class ToolSpec:
    """What the agent sees of a tool, plus (for dict-world tasks) its implementation.

    ``compensated_by`` names the inverse tool of a ``COMPENSATABLE`` tool (e.g. charge -> refund).
    Environment-backed tools (ALFWorld) have no ``impl``: the environment executes them.
    """

    name: str
    description: str
    args_model: type[BaseModel]
    reversibility: ReversibilityClass
    impl: ToolImpl | None = None
    compensated_by: str | None = None

    def to_doc(self) -> ToolDoc:
        return ToolDoc(
            name=self.name,
            description=self.description,
            args_schema=self.args_model.model_json_schema(),
            reversibility=self.reversibility,
            compensated_by=self.compensated_by,
        )


@dataclass(frozen=True)
class Subgoal:
    """A named predicate on the world state (used for progress, preserved work and planning-skip faults)."""

    id: str
    description: str
    check: Callable[[JsonDict], bool]


@dataclass(frozen=True)
class SuccessResult:
    success: bool
    reason: str = ""


SuccessCheck = Callable[[JsonDict, str | None], SuccessResult]


@dataclass(frozen=True)
class TaskSpec:
    """Code-side definition of a task. Validated at construction so authoring mistakes fail at import time."""

    id: str
    title: str
    goal: str
    initial_state: JsonDict
    tools: tuple[ToolSpec, ...]
    max_steps: int
    reference_plan: tuple[
        ToolCall, ...
    ]  # solves the task from the initial state (ends with finish)
    success_check: SuccessCheck
    subgoals: tuple[Subgoal, ...] = ()
    tags: tuple[str, ...] = field(default_factory=tuple)
    suite: Suite = Suite.CORE
    domain: str = "general"
    env_kind: EnvKind = EnvKind.DICT_WORLD
    env_meta: JsonDict = field(default_factory=dict)
    guidance: str = ""  # task-specific few-shot text (prompt v2)
    max_observation_chars: int = 1500
    done_signalled_by_env: bool = (
        False  # the environment ends the episode itself (no ``finish`` in the plan)
    )

    def __post_init__(self) -> None:
        names = [t.name for t in self.tools]
        problems: list[str] = []
        if len(set(names)) != len(names):
            problems.append("duplicate tool names")
        if FINISH_TOOL in names:
            problems.append(f"{FINISH_TOOL!r} is reserved for the loop and cannot be a task tool")
        known = {*names, FINISH_TOOL}
        problems += [
            f"plan uses unknown tool {c.tool!r}" for c in self.reference_plan if c.tool not in known
        ]
        if self.max_steps < len(self.reference_plan):
            problems.append(
                f"max_steps={self.max_steps} is below the plan length {len(self.reference_plan)}"
            )
        if len({g.id for g in self.subgoals}) != len(self.subgoals):
            problems.append("duplicate subgoal ids")
        if self.domain not in TASK_DOMAINS:
            problems.append(f"unknown domain {self.domain!r}")
        if self.max_observation_chars < 200:
            problems.append("max_observation_chars must be >= 200")
        if not self.done_signalled_by_env and (
            not self.reference_plan or self.reference_plan[-1].tool != FINISH_TOOL
        ):
            problems.append(
                "the reference plan must end with finish (or set done_signalled_by_env)"
            )
        for tool in self.tools:
            if tool.reversibility is ReversibilityClass.COMPENSATABLE and not tool.compensated_by:
                problems.append(f"compensatable tool {tool.name!r} must declare compensated_by")
            if tool.compensated_by and (
                tool.compensated_by == tool.name or tool.compensated_by not in names
            ):
                problems.append(
                    f"{tool.name!r}: compensated_by {tool.compensated_by!r} must name another tool"
                )
            has_impl = tool.impl is not None
            if self.env_kind is EnvKind.DICT_WORLD and not has_impl:
                problems.append(f"dict-world tool {tool.name!r} needs an impl")
            if self.env_kind is not EnvKind.DICT_WORLD and has_impl:
                problems.append(f"environment-backed tool {tool.name!r} must not have an impl")
        if problems:
            msg = f"invalid task {self.id!r}: " + "; ".join(problems)
            raise ValueError(msg)

    def tool(self, name: str) -> ToolSpec | None:
        return next((t for t in self.tools if t.name == name), None)

    def failed_subgoals(self, state: JsonDict) -> list[str]:
        return [g.id for g in self.subgoals if not g.check(state)]

    def mutating_steps(self) -> tuple[int, ...]:
        """Indices of reference-plan steps that change the world (everything except replayable tools and finish)."""
        by_name = {t.name: t.reversibility for t in self.tools}
        return tuple(
            i
            for i, c in enumerate(self.reference_plan)
            if c.tool in by_name and by_name[c.tool] is not ReversibilityClass.REPLAYABLE
        )

    def stats(self) -> TaskStats:
        """Facts derived from the plan and the tool classes (never hand-declared)."""
        counts: dict[str, int] = {}
        for t in self.tools:
            counts[t.reversibility.value] = counts.get(t.reversibility.value, 0) + 1
        by_name = {t.name: t.reversibility for t in self.tools}
        classes = [by_name[c.tool] for c in self.reference_plan if c.tool in by_name]
        first_irreversible = next(
            (i for i, r in enumerate(classes) if r is ReversibilityClass.IRREVERSIBLE), None
        )
        return TaskStats(
            n_reference_steps=len(self.reference_plan),
            n_mutating_steps=sum(r is not ReversibilityClass.REPLAYABLE for r in classes),
            n_irreversible_steps=sum(r is ReversibilityClass.IRREVERSIBLE for r in classes),
            irreversible_at=None
            if first_irreversible is None
            else round((first_irreversible + 1) / max(1, len(classes)), 3),
            n_tools=len(self.tools),
            reversibility_counts=counts,
        )

    def to_doc(self, version: str, *, subgoal_steps: dict[str, int] | None = None) -> TaskDoc:
        return TaskDoc(
            id=TaskDoc.make_id(self.id, version),
            task_id=self.id,
            version=version,
            title=self.title,
            goal=self.goal,
            suite=self.suite,
            domain=self.domain,
            env_kind=self.env_kind,
            env_meta=self.env_meta,
            guidance=self.guidance,
            tools=[t.to_doc() for t in self.tools],
            subgoals=[SubgoalDoc(id=g.id, description=g.description) for g in self.subgoals],
            subgoal_steps=subgoal_steps or {},
            max_steps=self.max_steps,
            max_observation_chars=self.max_observation_chars,
            done_signalled_by_env=self.done_signalled_by_env,
            initial_state=self.initial_state,
            reference_plan=list(self.reference_plan),
            stats=self.stats(),
            tags=list(self.tags),
        )


def default_max_steps(plan_length: int) -> int:
    """Step budget for custom tasks: failing runs hit the cap and cost grows quadratically with steps."""
    return math.ceil(1.6 * plan_length) + 2


class TaskEnvironment(Protocol):
    """What the agent loop (and later the recovery pipeline) needs from a world.

    ``restore`` may be implemented by replaying actions for worlds that cannot be copied (ALFWorld).
    ``ToolResult.done`` is how an environment ends an episode itself (e.g. the simulator reports a win).
    """

    spec: TaskSpec

    async def reset(self, seed: int | None = None) -> None: ...
    async def step(self, call: ToolCall) -> ToolResult: ...
    async def restore(self, state: JsonDict) -> None: ...
    async def aclose(self) -> None: ...
    def snapshot(self) -> JsonDict: ...
    def state_hash(self) -> str: ...
    def check_success(self, final_answer: str | None) -> SuccessResult: ...
    def met_subgoals(self) -> list[str]: ...
    def failed_subgoals(self) -> list[str]: ...


_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def extract_number(text: str | None) -> float | None:
    """First number in a free-text final answer (models like to say 'The answer is 62.')."""
    match = _NUMBER.search((text or "").replace(",", ""))
    return float(match.group()) if match else None


def mentions_number(text: str | None, expected: float, *, tol: float = 1e-9) -> bool:
    """Whether ``expected`` appears anywhere in a free-text answer.

    Answers also mention ids ("F3", "O-1042") and other figures, so a check must not depend on which
    number comes first.
    """
    found = (float(m) for m in _NUMBER.findall((text or "").replace(",", "")))
    return any(abs(n - expected) <= tol for n in found)
