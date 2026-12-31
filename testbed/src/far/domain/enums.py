"""Controlled vocabularies. Taxonomy values follow the review paper (Table II)."""

from __future__ import annotations

from enum import StrEnum


class ReversibilityClass(StrEnum):
    """State-reversibility classes of a tool (review Table II). Order = rising rollback penalty."""

    REPLAYABLE = "replayable"
    CHECKPOINT_REVERSIBLE = "checkpoint_reversible"
    COMPENSATABLE = "compensatable"
    PARTIALLY_REVERSIBLE = "partially_reversible"
    IRREVERSIBLE = "irreversible"  # boundaries crossing these are excluded outright

    @property
    def rank(self) -> int:
        return list(ReversibilityClass).index(self)


class FailureType(StrEnum):
    """The four failure types injected in the empirical work (design doc, scope decision 3)."""

    REASONING_HALLUCINATION = "reasoning_hallucination"
    TOOL_API_MISUSE = "tool_api_misuse"
    PLANNING_SUBGOAL_SKIP = "planning_subgoal_skip"
    MEMORY_CONTEXT_CORRUPTION = "memory_context_corruption"


class FaultCode(StrEnum):
    """One planned realisation of a failure type (the v1 catalogue has one per type), or a control."""

    R1 = "R1"  # reasoning: a number in a tool argument becomes a plausible wrong value
    T1 = "T1"  # tool misuse: an identifier becomes another identifier from the same run
    P1 = "P1"  # planning: the step that completes a subgoal becomes a read, and the thought claims it is done
    M1 = "M1"  # memory: a figure in an earlier observation is wrong in the agent's history from the fault on
    M2 = "M2"  # memory: an id or label in an earlier observation is another item of the same shape from the fault on
    CONTROL = "control"  # no fault: the clean continuation from the same boundary


class TrajectoryStatus(StrEnum):
    """Lifecycle of a run. Says nothing about whether the *agent* succeeded - see ``Outcome``."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"  # the agent loop terminated normally
    FAILED = "failed"  # infrastructure / internal error (outcome stays null)
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"  # worker died or provider quota exhausted (outcome stays null)

    @property
    def is_terminal(self) -> bool:
        return self not in {TrajectoryStatus.QUEUED, TrajectoryStatus.RUNNING}


class Outcome(StrEnum):
    """Task-level result, only set for completed runs. Infra failures never count as FAILURE."""

    SUCCESS = "success"
    FAILURE = "failure"


class TerminationReason(StrEnum):
    """Why the loop stopped. Agent-side reasons end a COMPLETED run (outcome is judged); the rest are infra."""

    FINAL_ANSWER = "final_answer"
    MAX_STEPS = "max_steps"
    PARSE_FAILURE_LIMIT = "parse_failure_limit"
    ENVIRONMENT_DONE = "environment_done"  # the environment ended the episode (e.g. ALFWorld win)
    CONTEXT_OVERFLOW = (
        "context_overflow"  # the prompt outgrew the model/tier context: an agent failure
    )
    CANCELLED = "cancelled"
    LLM_ERROR = "llm_error"
    # the provider refused the model: a quota, or a refused key or project
    PROVIDER_QUOTA = "provider_quota"
    ENV_UNAVAILABLE = "env_unavailable"  # a remote environment was unreachable: infra, resumable
    WORKER_LOST = "worker_lost"
    INTERNAL_ERROR = "internal_error"


class TrajectoryRole(StrEnum):
    PRIMARY = "primary"  # a run launched from an experiment
    FAULT_FORK = "fault_fork"  # forked from a clean run with an injected fault (phase 2)
    RECOVERY = "recovery"  # re-execution after a recovery strategy (phase 4)
    PROBE = "probe"  # counterfactual-replay probe (phase 3); hidden from default listings


class ErrorKind(StrEnum):
    UNKNOWN_TOOL = "unknown_tool"
    BAD_ARGS = "bad_args"
    TOOL_ERROR = "tool_error"
    PARSE_ERROR = "parse_error"


class ParseStatus(StrEnum):
    OK = "ok"
    REPAIRED = "repaired"  # JSON had to be extracted from surrounding text / fences
    FAILED = "failed"


class Suite(StrEnum):
    """Which family of tasks a task belongs to (selects presets, analytics scope and UI grouping)."""

    SMOKE = "smoke"  # tiny plumbing/onboarding tasks (Week 1)
    CORE = "core"  # the ~12 custom multi-step tool-use tasks
    ALFWORLD = "alfworld"  # the ALFWorld generalization slice


class EnvKind(StrEnum):
    """How a task's world is simulated (selects the environment factory and availability probe)."""

    DICT_WORLD = "dict_world"  # in-process JSON-dict world (every custom task)
    ALFWORLD = "alfworld"  # remote TextWorld simulator behind the Docker sidecar


class ExperimentKind(StrEnum):
    ADHOC = "adhoc"  # exploratory run
    BASELINE = "baseline"  # clean runs, no fault, no recovery (analysed by the Baselines screen)
    FAULT_FORKS = "fault_forks"  # forks of clean runs: one fault or one control each (phase 2; made by the planner)
    RECOVERY = "recovery"  # re-runs of failed transcripts from chosen boundaries (phase 4; made by the recovery planner)


class WorkerState(StrEnum):
    RUNNING = "running"  # healthy
    DEGRADED = "degraded"  # a slot or the sweeper failed recently and is backing off
    DISABLED = "disabled"  # no worker is embedded in this process (a standalone worker may exist)
    STOPPED = "stopped"  # was started, has stopped


class MutationStage(StrEnum):
    """Where in the step a hook changed a value (see agent/hooks.py)."""

    HISTORY = "history"  # persistent (memory corruption / decontamination)
    MESSAGES = "messages"  # this LLM call only
    DECISION = "decision"  # parsed thought + action
    OBSERVATION = "observation"  # tool output delivered to the agent
