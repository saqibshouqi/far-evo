"""Runs one job with study 1's agent loop and returns what has to be stored.

A clean run starts fresh. A fault run continues a clean parent from step ``k`` with study 1's fault hook; decision
faults answer step ``k`` with the parent's stored reply (no model call), as study 1's forks did. A resume run restarts a
failed run from an earlier boundary. Nothing is written here: the caller stores the record in one transaction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from far.agent.hooks import StepHook
from far.agent.loop import AgentConfig, AgentLoop, ResumePoint
from far.agent.prompts import PROMPT_VERSION
from far.domain.fault import MEMORY_CODES
from far.domain.trajectory import Checkpoint, LlmCallRecord, StepRecord
from far.envs.registry import RegisteredTask, TaskRegistry
from far.faults.hooks import fault_hook
from far.llm.base import LLMProvider
from far.llm.replay import ReplayFirstReply, StoredReply
from far.services.forking import check_prefix

from farevo.config import CampaignConfig, core_registry
from farevo.jobs import CleanSpec, FaultRunSpec, Job, ResumeSpec
from farevo.resume import build_restart
from farevo.store import RunRecord, Store


class StateKeyMismatch(RuntimeError):
    """A resume job's state no longer matches what it was planned from. Never retried: the data would be wrong."""


class Recorder(StepHook):
    """Keeps what the loop emits, in memory, until the run is over."""

    name = "farevo_recorder"

    def __init__(self) -> None:
        self.steps: list[StepRecord] = []
        self.checkpoints: list[Checkpoint] = []
        self.calls: list[LlmCallRecord] = []

    async def on_checkpoint(self, checkpoint: Checkpoint) -> None:
        self.checkpoints.append(checkpoint)

    async def on_llm_call(self, call: LlmCallRecord) -> None:
        self.calls.append(call)

    async def on_step_end(self, step: StepRecord) -> None:
        self.steps.append(step)


@dataclass
class _Start:
    provider: LLMProvider
    resume: ResumePoint | None = None
    hooks: list[StepHook] = field(default_factory=list)
    parent_run_id: str | None = None
    fork_step: int | None = None
    refresh: bool | None = None
    fault_id: str | None = None


class Executor:
    def __init__(
        self,
        store: Store,
        config: CampaignConfig,
        provider: LLMProvider,
        registry: TaskRegistry | None = None,
    ) -> None:
        self._store = store
        self._config = config
        self._provider = provider
        self._registry = registry or core_registry()

    async def execute(self, job: Job) -> RunRecord:
        task = self._registry.get(job.task_id)
        start = self._start(job, task)
        actor = self._config.actor
        recorder = Recorder()
        loop = AgentLoop(
            start.provider,
            AgentConfig(
                model=actor.model,
                prompt_version=PROMPT_VERSION,
                max_steps=task.spec.max_steps,
                temperature=actor.temperature,
                max_tokens=actor.max_tokens,
                json_mode=actor.json_mode,
                parse_failure_limit=actor.parse_failure_limit,
                seed=job.seed,
            ),
            hooks=[*start.hooks, recorder],  # the injector first, the recorder last
        )
        env = task.new_env()
        try:
            result = await loop.run(task.spec, env, trajectory_id=job.id, resume=start.resume)
            verdict = env.check_success(result.final_answer)
            failed_subgoals = tuple(env.failed_subgoals())
        finally:
            await env.aclose()

        applied = None
        if start.fault_id is not None:
            applied = any(m.fault_id == start.fault_id for s in recorder.steps for m in s.mutations)
        # A resume run is never restarted itself, so only its final world state is kept.
        checkpoints = (
            recorder.checkpoints[-1:] if isinstance(job.spec, ResumeSpec) else recorder.checkpoints
        )
        return RunRecord(
            job=job,
            task_version=task.version,
            termination=result.termination_reason.value,
            termination_detail=result.termination_detail,
            success=verdict.success,
            failed_subgoals=failed_subgoals,
            final_answer=result.final_answer,
            n_steps=result.next_step_index,
            steps=tuple(recorder.steps),
            checkpoints=tuple(checkpoints),
            calls=tuple(recorder.calls),
            parent_run_id=start.parent_run_id,
            fork_step=start.fork_step,
            refresh=start.refresh,
            fault_id=start.fault_id,
            applied=applied,
        )

    def _start(self, job: Job, task: RegisteredTask) -> _Start:
        match job.spec:
            case CleanSpec():
                return _Start(self._provider)
            case FaultRunSpec():
                return self._start_fault(job.spec, task)
            case ResumeSpec():
                return self._start_resume(job.spec, task)

    def _start_fault(self, spec: FaultRunSpec, task: RegisteredTask) -> _Start:
        fault = self._store.fault(spec.fault_id)
        k = fault.injected_step
        parent_steps = self._store.steps(spec.parent_run_id)
        call = self._store.call(spec.parent_run_id, k)
        prefix = check_prefix(PROMPT_VERSION, task.spec, parent_steps, call, k)
        checkpoint = self._store.checkpoint(spec.parent_run_id, k)
        provider = self._provider
        if (
            fault.code not in MEMORY_CODES
        ):  # the parent's reply at k, so only the planted change differs
            provider = ReplayFirstReply(provider, StoredReply.from_records(parent_steps[k], call))
        return _Start(
            provider,
            resume=ResumePoint(k, checkpoint.state, prefix),
            hooks=[fault_hook(fault)],
            parent_run_id=spec.parent_run_id,
            fork_step=k,
            fault_id=fault.id,
        )

    def _start_resume(self, spec: ResumeSpec, task: RegisteredTask) -> _Start:
        restart = build_restart(
            self._store,
            task.spec,
            task.version,
            self._config.actor.digest,
            spec.source_run_id,
            spec.boundary,
            refresh=spec.refresh,
        )
        if restart.state_key != spec.state_key:
            msg = f"the state at step {spec.boundary} of run {spec.source_run_id} no longer matches the plan"
            raise StateKeyMismatch(msg)
        return _Start(
            self._provider,
            resume=ResumePoint(spec.boundary, restart.state, restart.history),
            parent_run_id=spec.source_run_id,
            fork_step=spec.boundary,
            refresh=spec.refresh,
        )
