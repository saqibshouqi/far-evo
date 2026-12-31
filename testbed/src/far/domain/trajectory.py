"""Trajectory-side documents: steps, checkpoints, LLM calls and the trajectory itself.

Conventions (see docs/data-model.md):
* ``step_index`` is 0-based everywhere; ``checkpoint[i]`` is the world state *before* step ``i``
  (N steps -> N+1 checkpoints, the last being the final state).
* Steps store both the raw and the *delivered* value wherever a hook may intervene.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field

from far.domain.common import SCHEMA_VERSION, FarModel, JsonDict, new_id, utcnow
from far.domain.enums import (
    ErrorKind,
    MutationStage,
    Outcome,
    ParseStatus,
    ReversibilityClass,
    TerminationReason,
    TrajectoryRole,
    TrajectoryStatus,
)
from far.domain.llm import Message

FINISH_TOOL = "finish"  # pseudo-tool handled by the loop: args={"answer": "..."}


class ToolCall(FarModel):
    tool: str
    args: JsonDict = Field(default_factory=dict)


class ToolResult(FarModel):
    ok: bool
    output: str
    error_kind: ErrorKind | None = None
    done: bool = (
        False  # the environment says the episode is over; read from the RAW result by the loop
    )


class Decision(FarModel):
    """What the agent decided at one step: free-text thought + one action."""

    thought: str = ""
    action: ToolCall


class HistoryEntry(FarModel):
    """One past step as the agent *sees* it (delivered values). Context = f(prompt, task, history)."""

    step_index: int
    thought: str = ""
    action: ToolCall | None = None  # None for unparseable steps
    raw_text: str | None = None  # rendered verbatim as the assistant turn when action is None
    observation: str
    ok: bool = True


class Mutation(FarModel):
    """A change a hook made to a value. Recorded by the loop (hooks cannot forget to)."""

    order: int
    stage: MutationStage
    hook: str
    before: Any = None
    after: Any = None
    fault_id: str | None = None
    meta: JsonDict = Field(default_factory=dict)


class StepLlm(FarModel):
    model_requested: str
    model_served: str
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    retry_wait_ms: float = 0.0
    queue_wait_ms: float = 0.0
    attempts: int = 1
    request_hash: str = ""
    replayed: bool = False  # answered from storage (a fork's replayed step): no live call, no cost


class StepRecord(FarModel):
    trajectory_id: str
    step_index: int
    schema_version: int = SCHEMA_VERSION
    thought: str = ""  # delivered thought (after hooks)
    raw_text: str = ""  # raw model output
    parse_status: ParseStatus = ParseStatus.OK
    proposed_action: ToolCall | None = None  # as parsed from the model
    executed_action: ToolCall | None = None  # after transform_decision
    reversibility: ReversibilityClass | None = (
        None  # of the executed tool, copied at execution time
    )
    tool_result: ToolResult  # raw tool output
    observation: str  # delivered to the agent (after transform_observation)
    observation_ok: bool = True  # delivered ``ok`` flag (history cannot be rebuilt without it)
    subgoals_met: list[str] = Field(default_factory=list)  # subgoal ids that hold AFTER this step
    state_hash_before: str
    state_hash_after: str
    mutations: list[Mutation] = Field(default_factory=list)
    llm: StepLlm
    is_final: bool = False
    started_at: datetime = Field(default_factory=utcnow)
    ended_at: datetime = Field(default_factory=utcnow)


class Checkpoint(FarModel):
    trajectory_id: str
    step_index: int
    schema_version: int = SCHEMA_VERSION
    state: JsonDict
    state_hash: str
    agent_state: JsonDict | None = None  # reserved (memory contents) for phase 2+
    created_at: datetime = Field(default_factory=utcnow)


class LlmCallRecord(FarModel):
    """Full prompt/response of one step. Kept apart from steps: prompts grow quadratically."""

    trajectory_id: str
    step_index: int
    schema_version: int = SCHEMA_VERSION
    messages: list[Message]
    params: JsonDict = Field(default_factory=dict)
    response_text: str
    reasoning_text: str | None = None


# --------------------------------------------------------------------------------- trajectory
class ActorConfig(FarModel):
    provider: str
    model: str = Field(min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=16, le=16384)
    json_mode: bool = False


class RunConfig(FarModel):
    """Resolved configuration copied onto every trajectory so each document is self-describing."""

    actor: ActorConfig
    prompt_version: str
    max_steps: int = Field(ge=1)
    parse_failure_limit: int = Field(default=3, ge=1)
    parser_version: str = (
        "v1"  # the reply parser is part of the "agent"; v2 tolerates null args/thought
    )
    env_engine: str = (
        "dict_world"  # dict_world | alfworld-sidecar | alfworld-fake (fake is never research data)
    )


class CodeVersion(FarModel):
    git_sha: str = "unversioned"
    dirty: bool = False
    tree_hash: str | None = (
        None  # sha256 over src/far/**/*.py: pins the exact code even when uncommitted
    )


class Lineage(FarModel):
    """Child trajectories hold only their own steps; indices continue from ``fork_step_index``."""

    parent_trajectory_id: str
    fork_step_index: int
    kind: str


class OutcomeDetail(FarModel):
    reason: str = ""
    failed_subgoals: list[str] = Field(default_factory=list)


class TrajectoryError(FarModel):
    kind: str
    message: str
    retryable: bool = False


class Metrics(FarModel):
    """Per-trajectory totals. During a run they are progress hints; ``finalize`` recomputes them from steps."""

    llm_calls: int = 0  # steps that made an LLM call
    llm_attempts: int = 0  # HTTP attempts incl. retries (what free-tier request quotas count)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    peak_prompt_tokens: int = (
        0  # largest single prompt: how close the run came to the context limit
    )
    llm_latency_ms: float = 0.0
    retry_wait_ms: float = 0.0
    queue_wait_ms: float = 0.0
    wall_ms: float = 0.0
    n_tool_calls: int = 0  # steps that executed a (non-finish) tool
    n_tool_errors: int = 0  # ... of which the environment/tool refused or failed
    n_parse_failures: int = 0  # replies with no valid action
    n_parse_repaired: int = 0  # replies that needed JSON extraction/repair


class WorkerLease(FarModel):
    id: str
    lease_expires_at: datetime
    attempt: int = 1


class AttemptRecord(FarModel):
    """One execution attempt of a trajectory (resume-in-place appends a new one; nothing is overwritten)."""

    n: int
    worker: str
    started_at: datetime
    ended_at: datetime | None = None
    start_step: int = 0  # global step index this attempt started from
    end_step: int | None = None  # next step index when the attempt ended
    status: str | None = None
    termination_reason: str | None = None
    error_kind: str | None = None
    lane: str | None = (
        None  # the provider id (key lane) whose calls this attempt made, e.g. "gemini2"
    )


class Trajectory(FarModel):
    id: str = Field(default_factory=new_id)
    schema_version: int = SCHEMA_VERSION
    experiment_id: str | None = None
    task_id: str
    task_version: str
    repetition: int = 0
    role: TrajectoryRole = TrajectoryRole.PRIMARY
    lineage: Lineage | None = None
    fault_id: str | None = (
        None  # set on fault forks: the FaultSpec id (None for clean runs and controls)
    )

    # Three separate questions: where is the run (status), did the agent solve the task (outcome),
    # and why did the loop stop (termination_reason). Infra errors never become outcome=failure.
    status: TrajectoryStatus = TrajectoryStatus.QUEUED
    outcome: Outcome | None = None
    outcome_detail: OutcomeDetail | None = None
    termination_reason: TerminationReason | None = None
    error: TrajectoryError | None = None
    final_answer: str | None = None

    config: RunConfig
    seed: int
    n_steps: int = 0
    last_step_index: int | None = None
    metrics: Metrics = Field(default_factory=Metrics)

    worker: WorkerLease | None = None
    attempts: list[AttemptRecord] = Field(default_factory=list)
    env_info: JsonDict | None = (
        None  # environment provenance (sidecar/engine versions, data digest)
    )
    cancel_requested_at: datetime | None = None
    code_version: CodeVersion = Field(default_factory=CodeVersion)

    queued_at: datetime = Field(default_factory=utcnow)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    created_at: datetime = Field(default_factory=utcnow)
