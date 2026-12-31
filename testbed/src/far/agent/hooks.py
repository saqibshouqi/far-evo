"""Step hooks: the seams for checkpointing/logging now, and fault injection / decontamination later.

Observers receive finished facts. Transforms return a (possibly new) value; **the loop diffs it and
records the ``Mutation``**, so a hook can never forget to record ground truth.

Per-step order (see ``AgentLoop.run``)::

    on_checkpoint -> transform_history -> render -> transform_messages -> LLM -> on_llm_call -> parse
    -> transform_decision -> tool -> transform_observation -> on_step_end

Fault mapping (phase 2+): reasoning/hallucination, tool misuse and planning skip -> transform_decision;
tool-output corruption -> transform_observation; memory corruption and decontamination ->
transform_history (persistent).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from far.domain.enums import TerminationReason
from far.domain.llm import Message
from far.domain.trajectory import (
    Checkpoint,
    Decision,
    HistoryEntry,
    LlmCallRecord,
    StepRecord,
    ToolResult,
)
from far.envs.base import TaskSpec


@dataclass(frozen=True)
class RunContext:
    trajectory_id: str
    task: TaskSpec
    start_step_index: int
    resumed: bool


@dataclass(frozen=True)
class StepContext:
    """View handed to transforms. Hooks never touch the environment.

    The loop builds a fresh context per hook call: ``rng`` is seeded from ``(run seed, step, hook, stage)``
    so a fault draws the same numbers in a replay as in the straight run, and ``meta`` starts empty - whatever
    the hook stores with :meth:`annotate` ends up in the recorded ``Mutation.meta`` (ground truth such as
    "which memory entry was corrupted").
    """

    trajectory_id: str
    task: TaskSpec
    step_index: int
    state_hash: str
    rng: random.Random = field(default_factory=random.Random)
    meta: dict[str, Any] = field(default_factory=dict)

    def annotate(self, **meta: Any) -> None:
        self.meta.update(meta)


@dataclass(frozen=True)
class RunResult:
    termination_reason: TerminationReason
    final_answer: str | None
    start_step_index: int
    next_step_index: int  # == total number of steps in the global numbering
    history: list[HistoryEntry]
    # e.g. the context-overflow message, saying whether the provider tier or the model context caused it
    termination_detail: str | None = None


class StepHook:
    """Base class: every method is a no-op / identity. Override what you need."""

    name: str = "hook"
    fault_id: str | None = None  # a fault-injecting hook sets this; copied onto its Mutations

    # observers
    async def on_run_start(self, run: RunContext) -> None: ...

    async def on_checkpoint(self, checkpoint: Checkpoint) -> None: ...

    async def on_llm_call(self, call: LlmCallRecord) -> None: ...

    async def on_step_end(self, step: StepRecord) -> None: ...

    async def on_run_end(self, result: RunResult) -> None: ...

    # transforms
    async def transform_history(
        self, ctx: StepContext, history: list[HistoryEntry]
    ) -> list[HistoryEntry]:
        return history

    async def transform_messages(self, ctx: StepContext, messages: list[Message]) -> list[Message]:
        return messages

    async def transform_decision(self, ctx: StepContext, decision: Decision) -> Decision:
        return decision

    async def transform_observation(self, ctx: StepContext, result: ToolResult) -> ToolResult:
        return result
