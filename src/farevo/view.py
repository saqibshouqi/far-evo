"""Reading stored runs back: a run's full step list, what its agent remembered at each step, and the live view.

A fault or resume run stores only its own steps; the ones before its fork point belong to its parent. The **live view**
is what a deployed checker could see before a step: the task, the agent's memory and the action it proposes. It never
exposes the fault record, the model's original reply, or anything about timing or tokens that would give a planted step
away. Later modules (checks, risk model) must read runs through it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from far.agent.history import history_entry_from_step, history_from_steps, lineage_steps
from far.domain.enums import MutationStage
from far.domain.fault import HistoryEdit
from far.domain.trajectory import HistoryEntry, StepRecord, ToolCall

from farevo.jobs import JobKind
from farevo.store import Store


def full_steps(store: Store, run_id: str) -> list[StepRecord]:
    """The run's whole step list from step 0, joining inherited parent steps in front of its own."""
    row = store.run(run_id)
    own = store.steps(run_id)
    if row.parent_run_id is None or row.fork_step is None:
        return own
    return lineage_steps(full_steps(store, row.parent_run_id), own, row.fork_step)


def apply_edits(
    history: Iterable[HistoryEntry], edits: Iterable[HistoryEdit]
) -> list[HistoryEntry]:
    """The history with each edited observation replaced."""
    replaced = {e.entry_index: e.replacement for e in edits}
    return [
        entry.model_copy(update={"observation": replaced[entry.step_index]})
        if entry.step_index in replaced
        else entry
        for entry in history
    ]


def _edits_at(step: StepRecord) -> list[HistoryEdit]:
    return [
        HistoryEdit.model_validate(m.meta["edit"])
        for m in step.mutations
        if m.stage is MutationStage.HISTORY and "edit" in m.meta
    ]


def resume_memory(steps: Sequence[StepRecord], boundary: int) -> list[HistoryEntry]:
    """The memory a restart before step ``boundary`` begins with: study 1's rollback rule (steps before it only)."""
    return history_from_steps([s for s in steps if s.step_index < boundary])


def memory_seen(store: Store, run_id: str, step_index: int) -> list[HistoryEntry]:
    """The agent's memory exactly as it was when it decided step ``step_index`` of this run."""
    row = store.run(run_id)
    steps = full_steps(store, run_id)
    refreshed = row.kind is JobKind.RESUME and row.refresh and row.fork_step is not None
    if (
        refreshed
        and row.parent_run_id is not None
        and row.fork_step is not None
        and step_index >= row.fork_step
    ):
        boundary = row.fork_step
        point = store.resume_point(row.parent_run_id, boundary, True)
        history = apply_edits(resume_memory(steps, boundary), point.edits)
        history += [
            history_entry_from_step(s) for s in steps if boundary <= s.step_index < step_index
        ]
    else:
        history = resume_memory(steps, step_index)
    deciding = next((s for s in steps if s.step_index == step_index), None)
    return history if deciding is None else apply_edits(history, _edits_at(deciding))


@dataclass(frozen=True)
class LiveView:
    """What a live system knows before step ``step_index``: nothing about planted faults."""

    task_id: str
    step_index: int
    memory: tuple[HistoryEntry, ...]
    thought: str
    action: ToolCall | None


def live_view(store: Store, run_id: str, step_index: int) -> LiveView:
    row = store.run(run_id)
    step = full_steps(store, run_id)[step_index]
    return LiveView(
        task_id=row.task_id,
        step_index=step_index,
        memory=tuple(memory_seen(store, run_id, step_index)),
        thought=step.thought,
        action=step.executed_action,
    )
