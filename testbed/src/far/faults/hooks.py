"""Injection hooks: make one planned mistake at one step, and let the loop record it like any other hook change.

Both hooks act only at their step ``k`` and only while the original is still there, so a fault can never land on a
different decision or observation; when the original is gone they change nothing and record nothing. Each hook stores the
edit with ``ctx.annotate`` (ground truth), so a memory edit can be re-applied when a fork's history is rebuilt from storage.
"""

from __future__ import annotations

from far.agent.hooks import StepContext, StepHook
from far.domain.fault import DecisionEdit, FaultSpec, HistoryEdit
from far.domain.trajectory import Decision, HistoryEntry


class DecisionFaultHook(StepHook):
    """R1, T1 and P1: replace the parsed action at step ``k`` (and optionally the thought that goes with it)."""

    name = "decision_fault"

    def __init__(self, *, fault_id: str, injected_step: int, edit: DecisionEdit) -> None:
        self.fault_id = fault_id
        self._step = injected_step
        self._edit = edit

    async def transform_decision(self, ctx: StepContext, decision: Decision) -> Decision:
        if ctx.step_index != self._step or decision.action != self._edit.original_action:
            return decision
        ctx.annotate(edit=self._edit.model_dump(mode="json"))
        thought = (
            decision.thought
            if self._edit.thought_replacement is None
            else self._edit.thought_replacement
        )
        return decision.model_copy(
            update={"thought": thought, "action": self._edit.replacement_action}
        )


class HistoryFaultHook(StepHook):
    """M1 and M2: from step ``k`` on, the agent remembers one earlier observation wrongly.

    The loop keeps the edited history for every later step, so the corruption persists without the hook acting again.
    """

    name = "history_fault"

    def __init__(self, *, fault_id: str, injected_step: int, edit: HistoryEdit) -> None:
        self.fault_id = fault_id
        self._step = injected_step
        self._edit = edit

    async def transform_history(
        self, ctx: StepContext, history: list[HistoryEntry]
    ) -> list[HistoryEntry]:
        if ctx.step_index != self._step:
            return history
        for position, entry in enumerate(history):
            if entry.step_index != self._edit.entry_index:
                continue
            if entry.observation != self._edit.original:
                return history  # the remembered text is no longer the original: change nothing
            ctx.annotate(edit=self._edit.model_dump(mode="json"))
            changed = list(history)
            changed[position] = entry.model_copy(update={"observation": self._edit.replacement})
            return changed
        return history


def fault_hook(spec: FaultSpec) -> StepHook:
    """The hook that applies one planned fault."""
    edit = spec.edit
    if isinstance(edit, HistoryEdit):
        return HistoryFaultHook(fault_id=spec.id, injected_step=spec.injected_step, edit=edit)
    return DecisionFaultHook(fault_id=spec.id, injected_step=spec.injected_step, edit=edit)
