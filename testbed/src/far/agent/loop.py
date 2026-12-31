"""The hand-rolled ReAct loop (Thought -> Action -> Observation), hooked at every step.

Conventions: ``step_index`` is 0-based and global (a resumed run continues the numbering);
``checkpoint[i]`` is the world state *before* step ``i``, so N steps yield N+1 checkpoints.
One step = one LLM call + one tool execution. Parse failures consume a step (an error observation),
so ``max_steps`` bounds the cost of a run no matter how the model misbehaves. Task success is judged
by the caller (the runner service), not here: the loop is reusable for probes and replays.

The loop - never a hook - diffs every transform and records the ``Mutation``. Hooks receive *deep copies*
(so an in-place edit is still detected and can never leak into the caller's objects) and a per-call
context whose rng is seeded from ``(run seed, step, hook, stage)``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from far.agent.hooks import RunContext, RunResult, StepContext, StepHook
from far.agent.parser import PARSE_ERROR_MESSAGE, parse_decision
from far.agent.prompts import render_messages
from far.domain.common import JsonDict, utcnow
from far.domain.enums import (
    ErrorKind,
    MutationStage,
    ParseStatus,
    ReversibilityClass,
    TerminationReason,
)
from far.domain.llm import ChatRequest
from far.domain.trajectory import (
    FINISH_TOOL,
    Checkpoint,
    HistoryEntry,
    LlmCallRecord,
    Mutation,
    StepLlm,
    StepRecord,
    ToolCall,
    ToolResult,
)
from far.envs.base import TaskEnvironment, TaskSpec
from far.llm.base import LLMProvider
from far.llm.errors import ContextOverflowError

CancelCheck = Callable[[], Awaitable[bool]]
Observer = Literal["on_run_start", "on_checkpoint", "on_llm_call", "on_step_end", "on_run_end"]
Transform = Literal[
    "transform_history", "transform_messages", "transform_decision", "transform_observation"
]

_DIFF_ITEMS = 8  # bound on how many changed list entries a Mutation summary carries
_DIFF_CHARS = 300  # bound on the text kept per entry


@dataclass(frozen=True)
class AgentConfig:
    model: str
    prompt_version: str
    max_steps: int
    temperature: float = 0.0
    max_tokens: int = 1024
    json_mode: bool = False
    parse_failure_limit: int = 3
    seed: int | None = None


@dataclass(frozen=True)
class ResumePoint:
    """Continue from ``step_index`` with ``env_state`` restored and ``history`` as the agent's memory.

    Rollback to boundary b = ResumePoint(b, checkpoint[b].state, parent history[:b]). The loop
    itself restores the environment, so the invariant cannot be skipped by a caller.
    """

    step_index: int
    env_state: JsonDict
    history: list[HistoryEntry]


def _dump(value: Any) -> Any:
    return value.model_dump(mode="json")


def _digest(values: Sequence[Any]) -> dict[str, Any]:
    blob = json.dumps([_dump(v) for v in values], sort_keys=True, ensure_ascii=False)
    return {"n": len(values), "hash": hashlib.sha256(blob.encode()).hexdigest()[:16]}


def _clip(value: Any) -> Any:
    text = json.dumps(_dump(value), ensure_ascii=False)
    return text if len(text) <= _DIFF_CHARS else text[:_DIFF_CHARS] + "..."


def _list_diff(before: Sequence[Any], after: Sequence[Any]) -> list[dict[str, Any]]:
    """Which entries differ between two lists (bounded): ``[{index, before, after}]``."""
    changed: list[dict[str, Any]] = []
    for index in range(max(len(before), len(after))):
        old = before[index] if index < len(before) else None
        new = after[index] if index < len(after) else None
        if old != new:
            changed.append(
                {
                    "index": index,
                    "before": None if old is None else _clip(old),
                    "after": None if new is None else _clip(new),
                }
            )
            if len(changed) >= _DIFF_ITEMS:
                break
    return changed


class AgentLoop:
    def __init__(
        self,
        provider: LLMProvider,
        config: AgentConfig,
        hooks: Sequence[StepHook] = (),
    ) -> None:
        self._provider = provider
        self._cfg = config
        self._hooks = list(hooks)  # list order = execution order; put the logger last

    async def run(
        self,
        task: TaskSpec,
        env: TaskEnvironment,
        *,
        trajectory_id: str,
        resume: ResumePoint | None = None,
        cancel: CancelCheck | None = None,
    ) -> RunResult:
        cfg = self._cfg
        if resume is not None:
            await env.restore(resume.env_state)
            history = copy.deepcopy(resume.history)  # never share objects with the parent run
            step_index = start = resume.step_index
        else:
            await env.reset(cfg.seed)
            history, step_index, start = [], 0, 0

        await self._emit("on_run_start", RunContext(trajectory_id, task, start, resume is not None))
        last_checkpoint = -1
        consecutive_parse_failures = 0
        termination = TerminationReason.MAX_STEPS
        termination_detail: str | None = None
        final_answer: str | None = None

        while True:
            if cancel is not None and await cancel():
                termination = TerminationReason.CANCELLED
                break
            if step_index >= cfg.max_steps:
                termination = TerminationReason.MAX_STEPS
                break

            started_at = utcnow()
            hash_before = env.state_hash()
            ctx = StepContext(trajectory_id, task, step_index, hash_before)
            await self._emit_checkpoint(trajectory_id, step_index, env, hash_before)
            last_checkpoint = step_index

            mutations: list[Mutation] = []
            history = await self._transform(
                MutationStage.HISTORY, "transform_history", ctx, history, mutations
            )
            messages = render_messages(cfg.prompt_version, task, history)
            messages = await self._transform(
                MutationStage.MESSAGES, "transform_messages", ctx, messages, mutations
            )

            request = ChatRequest(
                model=cfg.model,
                messages=tuple(messages),
                temperature=cfg.temperature,
                max_tokens=cfg.max_tokens,
                seed=cfg.seed,
                json_mode=cfg.json_mode,
                metadata={
                    "trajectory_id": trajectory_id,
                    "step_index": step_index,
                    "task_id": task.id,
                },
            )
            try:
                response = await self._provider.complete(
                    request
                )  # other LLMErrors go to the runner
            except ContextOverflowError as exc:
                # The prompt outgrew the model/tier: a failure of the *agent's* run (long-horizon context
                # exhaustion). checkpoint[step_index] is already the final state, so no extra one is emitted.
                termination = TerminationReason.CONTEXT_OVERFLOW
                termination_detail = (
                    f"{'tier_limited' if exc.tier_limited else 'model_context'}: {exc}"
                )
                break
            await self._emit(
                "on_llm_call",
                LlmCallRecord(
                    trajectory_id=trajectory_id,
                    step_index=step_index,
                    messages=list(messages),
                    params={
                        "temperature": cfg.temperature,
                        "max_tokens": cfg.max_tokens,
                        "seed": cfg.seed,
                        "json_mode": cfg.json_mode,
                        "prompt_version": cfg.prompt_version,
                        "replayed": response.replayed,
                    },
                    response_text=response.text,
                    reasoning_text=response.reasoning_text,
                ),
            )

            parsed = parse_decision(response.text)
            proposed: ToolCall | None = None
            executed: ToolCall | None = None
            thought = ""
            reversibility: ReversibilityClass | None = None
            is_final = False
            env_done = False
            if parsed.decision is None:
                consecutive_parse_failures += 1
                tool_result = ToolResult(
                    ok=False, output=PARSE_ERROR_MESSAGE, error_kind=ErrorKind.PARSE_ERROR
                )
            else:
                consecutive_parse_failures = 0
                proposed = parsed.decision.action
                decision = await self._transform(
                    MutationStage.DECISION, "transform_decision", ctx, parsed.decision, mutations
                )
                executed, thought = decision.action, decision.thought
                if executed.tool == FINISH_TOOL:
                    is_final = True
                    final_answer = str(executed.args.get("answer", ""))
                    reversibility = ReversibilityClass.REPLAYABLE
                    tool_result = ToolResult(ok=True, output="Task finished.")
                else:
                    tool_result = await env.step(executed)
                    env_done = (
                        tool_result.done
                    )  # env truth: read from the RAW result, before any hook
                    spec = task.tool(executed.tool)
                    reversibility = spec.reversibility if spec else None

            delivered = await self._transform(
                MutationStage.OBSERVATION, "transform_observation", ctx, tool_result, mutations
            )
            history.append(
                HistoryEntry(
                    step_index=step_index,
                    thought=thought,
                    action=executed,
                    raw_text=response.text if executed is None else None,
                    observation=delivered.output,
                    ok=delivered.ok,
                )
            )
            step = StepRecord(
                trajectory_id=trajectory_id,
                step_index=step_index,
                thought=thought,
                raw_text=response.text,
                parse_status=parsed.status if parsed.decision else ParseStatus.FAILED,
                proposed_action=proposed,
                executed_action=executed,
                reversibility=reversibility,
                tool_result=tool_result,
                observation=delivered.output,
                observation_ok=delivered.ok,
                subgoals_met=env.met_subgoals(),
                state_hash_before=hash_before,
                state_hash_after=env.state_hash(),
                mutations=mutations,
                llm=StepLlm(
                    model_requested=cfg.model,
                    model_served=response.model_served,
                    finish_reason=response.finish_reason,
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    latency_ms=response.latency_ms,
                    retry_wait_ms=response.retry_wait_ms,
                    queue_wait_ms=response.queue_wait_ms,
                    attempts=response.attempts,
                    request_hash=request.request_hash,
                    replayed=response.replayed,
                ),
                is_final=is_final,
                started_at=started_at,
                ended_at=utcnow(),
            )
            await self._emit("on_step_end", step)
            step_index += 1

            if is_final:
                termination = TerminationReason.FINAL_ANSWER
                break
            if env_done:
                termination = TerminationReason.ENVIRONMENT_DONE
                break
            if consecutive_parse_failures >= cfg.parse_failure_limit:
                termination = TerminationReason.PARSE_FAILURE_LIMIT
                break

        if last_checkpoint != step_index:  # the final state is checkpoint[N]
            await self._emit_checkpoint(trajectory_id, step_index, env, env.state_hash())
        result = RunResult(
            termination, final_answer, start, step_index, history, termination_detail
        )
        await self._emit("on_run_end", result)
        return result

    # -- helpers -------------------------------------------------------------------------------
    async def _emit(self, method: Observer, payload: Any) -> None:
        for hook in self._hooks:  # a hook failure aborts the run: never swallow it
            await getattr(hook, method)(payload)

    async def _emit_checkpoint(
        self, trajectory_id: str, step_index: int, env: TaskEnvironment, state_hash: str
    ) -> None:
        await self._emit(
            "on_checkpoint",
            Checkpoint(
                trajectory_id=trajectory_id,
                step_index=step_index,
                state=env.snapshot(),
                state_hash=state_hash,
            ),
        )

    async def _transform[T](
        self,
        stage: MutationStage,
        method: Transform,
        ctx: StepContext,
        value: T,
        mutations: list[Mutation],
    ) -> T:
        """Run every hook's transform in order; the loop (not the hook) records what changed.

        Each hook gets a deep copy of ``value`` and its own context (rng + meta), so in-place edits are
        still diffed against the untouched original and cannot leak into the caller's objects.
        """
        for hook in self._hooks:
            hook_ctx = replace(
                ctx,
                rng=random.Random(f"{self._cfg.seed}:{ctx.step_index}:{hook.name}:{stage}"),
                meta={},
            )
            new: T = await getattr(hook, method)(hook_ctx, copy.deepcopy(value))
            if new != value:
                before: Any
                after: Any
                if isinstance(value, list) and isinstance(new, list):
                    before = _digest(value)
                    after = {**_digest(new), "changed": _list_diff(value, new)}
                else:
                    before, after = _dump(value), _dump(new)
                mutations.append(
                    Mutation(
                        order=len(mutations),
                        stage=stage,
                        hook=hook.name,
                        before=before,
                        after=after,
                        fault_id=hook.fault_id,
                        meta=dict(hook_ctx.meta),
                    )
                )
            value = new
        return value
