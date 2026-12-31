"""Generic dict-backed world: the environment used by every custom task."""

from __future__ import annotations

import copy
import hashlib
import json

from pydantic import ValidationError

from far.domain.common import JsonDict
from far.domain.enums import ErrorKind
from far.domain.trajectory import FINISH_TOOL, ToolCall, ToolResult
from far.envs.base import SuccessResult, TaskSpec, ToolError


def hash_state(state: JsonDict) -> str:
    blob = json.dumps(state, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def truncate_observation(text: str, limit: int) -> str:
    """Deterministic truncation with a visible marker, so prompts cannot grow without bound."""
    if len(text) <= limit:
        return text
    return f"{text[:limit]}... [truncated {len(text) - limit} chars]"


class DictWorldEnv:
    """Implements ``TaskEnvironment`` over a JSON-safe dict.

    ``step`` never raises for agent mistakes: unknown tools, bad arguments and ``ToolError`` come back
    as error observations (tool misuse is a studied failure type), leaving the state untouched.
    The synchronous ``step_sync`` core is shared with plan-replay helpers; the async methods satisfy the
    ``TaskEnvironment`` protocol (nothing here does I/O).
    """

    def __init__(self, spec: TaskSpec) -> None:
        self.spec = spec
        self._state: JsonDict = copy.deepcopy(spec.initial_state)

    # -- lifecycle (async to satisfy the protocol) ---------------------------------------------
    async def reset(self, seed: int | None = None) -> None:  # tasks are deterministic: seed unused
        self._state = copy.deepcopy(self.spec.initial_state)

    async def restore(self, state: JsonDict) -> None:
        self._state = copy.deepcopy(state)

    async def step(self, call: ToolCall) -> ToolResult:
        return self.step_sync(call)

    async def aclose(self) -> None:
        return None

    # -- local reads -----------------------------------------------------------------------------
    def snapshot(self) -> JsonDict:
        return copy.deepcopy(self._state)

    def state_hash(self) -> str:
        return hash_state(self._state)

    @property
    def state(self) -> JsonDict:
        """Read-only by convention; mutate only through ``step``/``restore``."""
        return self._state

    def check_success(self, final_answer: str | None) -> SuccessResult:
        return self.spec.success_check(self._state, final_answer)

    def met_subgoals(self) -> list[str]:
        return [g.id for g in self.spec.subgoals if g.check(self._state)]

    def failed_subgoals(self) -> list[str]:
        return self.spec.failed_subgoals(self._state)

    # -- interaction -----------------------------------------------------------------------------
    def step_sync(self, call: ToolCall) -> ToolResult:
        limit = self.spec.max_observation_chars
        tool = self.spec.tool(call.tool)
        if tool is None or tool.impl is None:
            known = ", ".join(t.name for t in self.spec.tools)
            return ToolResult(
                ok=False,
                output=f"Unknown tool '{call.tool}'. Available tools: {known}.",
                error_kind=ErrorKind.UNKNOWN_TOOL,
            )
        try:
            args = tool.args_model.model_validate(call.args)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc'])) or 'args'}: {e['msg']}" for e in exc.errors()
            )
            return ToolResult(
                ok=False,
                output=f"Invalid arguments for tool '{call.tool}': {problems}",
                error_kind=ErrorKind.BAD_ARGS,
            )
        before = copy.deepcopy(self._state)
        try:
            output = tool.impl(self._state, args)
        except ToolError as exc:
            self._state = before  # a refused call must not leave partial effects
            return ToolResult(
                ok=False,
                output=truncate_observation(f"Error: {exc}", limit),
                error_kind=ErrorKind.TOOL_ERROR,
            )
        return ToolResult(ok=True, output=truncate_observation(output, limit))


def plan_subgoal_steps(spec: TaskSpec) -> dict[str, int]:
    """First reference-plan step index after which each subgoal holds (replays the plan synchronously)."""
    env = DictWorldEnv(spec)
    found: dict[str, int] = {}
    for index, call in enumerate(spec.reference_plan):
        if call.tool != FINISH_TOOL:
            env.step_sync(call)
        for goal in spec.subgoals:
            if goal.id not in found and goal.check(env.state):
                found[goal.id] = index
    return found
