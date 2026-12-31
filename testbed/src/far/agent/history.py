"""Rebuild what the agent *saw* from persisted steps, so a run can be resumed, rolled back, forked or replayed from storage.

``history_from_steps`` reproduces the live loop's history exactly, including persistent history edits that a fault
recorded (memory corruption): each recorded edit is re-applied in step order, and an edit whose original text is not what
the rebuilt history holds is an error, never a silent skip. ``lineage_steps`` joins a fork's own steps to its parent's
prefix, so a fork can be resumed like any other run.
"""

from __future__ import annotations

from collections.abc import Sequence

from far.agent.loop import ResumePoint
from far.domain.common import JsonDict
from far.domain.enums import MutationStage
from far.domain.fault import HistoryEdit
from far.domain.trajectory import HistoryEntry, StepRecord


def history_entry_from_step(step: StepRecord) -> HistoryEntry:
    return HistoryEntry(
        step_index=step.step_index,
        thought=step.thought,
        action=step.executed_action,
        raw_text=step.raw_text if step.executed_action is None else None,
        observation=step.observation,
        ok=step.observation_ok,
    )


def history_from_steps(steps: Sequence[StepRecord]) -> list[HistoryEntry]:
    """History entries for ``steps`` in step order, with the recorded history edits applied in order.

    The steps must be consecutive from the run start.
    """
    ordered = sorted(steps, key=lambda s: s.step_index)
    history = [history_entry_from_step(s) for s in ordered]
    for step in ordered:
        for mutation in step.mutations:
            if mutation.stage is MutationStage.HISTORY and "edit" in mutation.meta:
                edit = HistoryEdit.model_validate(mutation.meta["edit"])
                _apply_history_edit(history, edit, step.step_index)
    return history


def _apply_history_edit(history: list[HistoryEntry], edit: HistoryEdit, at_step: int) -> None:
    if edit.entry_index >= at_step:
        msg = f"step {at_step} edits step {edit.entry_index}, which the agent had not seen yet"
        raise ValueError(msg)
    for index, entry in enumerate(history):
        if entry.step_index == edit.entry_index:
            if entry.observation != edit.original:
                msg = f"step {at_step} edits step {edit.entry_index}, but its observation differs from the recorded original"
                raise ValueError(msg)
            history[index] = entry.model_copy(update={"observation": edit.replacement})
            return
    msg = f"step {at_step} edits step {edit.entry_index}, which is not in the history"
    raise ValueError(msg)


def lineage_steps(
    parent_steps: Sequence[StepRecord], own_steps: Sequence[StepRecord], fork_step_index: int
) -> list[StepRecord]:
    """A fork's full step list: the parent's steps before the fork point, then the fork's own steps.

    Raises ``ValueError`` when the parent does not cover steps ``0 .. fork_step_index - 1``, or when the fork's own steps
    do not run contiguously from ``fork_step_index``.
    """
    prefix = sorted(
        (s for s in parent_steps if s.step_index < fork_step_index), key=lambda s: s.step_index
    )
    if [s.step_index for s in prefix] != list(range(fork_step_index)):
        msg = (
            f"the parent does not hold steps 0 to {fork_step_index - 1}, so the fork has no prefix"
        )
        raise ValueError(msg)
    own = sorted(own_steps, key=lambda s: s.step_index)
    if [s.step_index for s in own] != list(range(fork_step_index, fork_step_index + len(own))):
        msg = f"the fork's own steps do not run contiguously from step {fork_step_index}"
        raise ValueError(msg)
    return [*prefix, *own]


def resume_point_from_steps(
    steps: Sequence[StepRecord], boundary: int, env_state: JsonDict
) -> ResumePoint:
    """Resume at global step ``boundary`` with ``env_state`` (the world state before that step).

    Only steps with index < ``boundary`` form the agent's memory, exactly as for a rollback.
    """
    return ResumePoint(
        step_index=boundary,
        env_state=env_state,
        history=history_from_steps([s for s in steps if s.step_index < boundary]),
    )
