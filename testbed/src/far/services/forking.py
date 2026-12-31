"""Everything a fault fork needs from its clean parent, read from storage before the fork takes a step.

A fork is a new run that starts at step ``k`` of a finished parent. Before its first step it proves that the prompt it would
send at ``k`` is the parent's stored prompt (``ForkPrefixDiverged`` otherwise), so a changed prompt builder or a damaged
parent is caught without a model call. Decision forks and controls then answer step ``k`` from the parent's stored reply
(free); memory forks call the model live at ``k``, because a memory edit is only visible to the model from there on.

This is a reduced copy for FAR-Evo: study 1's storage-backed ``load_fork`` (it reads the parent from MongoDB
repositories) and its helper ``_planned_fault`` are left out. FAR-Evo uses ``check_prefix`` and ``fork_steps``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from far.agent.history import history_from_steps, lineage_steps
from far.agent.hooks import StepHook
from far.agent.prompts import render_messages
from far.domain.trajectory import Checkpoint, HistoryEntry, LlmCallRecord, StepRecord
from far.envs.base import TaskSpec
from far.llm.base import LLMProvider
from far.llm.replay import ForkPrefixDiverged, ReplayFirstReply, StoredReply

__all__ = [
    "ForkInvalid",
    "ForkPrefixDiverged",
    "ForkStart",
    "check_prefix",
    "fork_steps",
]


class ForkInvalid(Exception):
    """The stored data does not describe a fork of a clean parent (a missing step, checkpoint or fault). Not retryable."""


@dataclass(frozen=True)
class ForkStart:
    """The parent's side of one fork, ready for the runner."""

    parent_steps: tuple[StepRecord, ...]
    checkpoint: Checkpoint  # the parent's world state before step k
    prefix: list[HistoryEntry]  # what the agent had seen before step k; no fault edit is in it yet
    stored: (
        StoredReply | None
    )  # the parent's reply at k; None for a memory fork, which asks the model at k
    hooks: tuple[StepHook, ...]  # the injector, or nothing for a control

    @property
    def step_index(self) -> int:
        return self.checkpoint.step_index

    def provider(self, inner: LLMProvider) -> LLMProvider:
        """The model the fork talks to: the parent's stored reply at ``k`` first when the fork replays it."""
        return inner if self.stored is None else ReplayFirstReply(inner, self.stored)


def check_prefix(
    prompt_version: str,
    task: TaskSpec,
    parent_steps: Sequence[StepRecord],
    call: LlmCallRecord,
    k: int,
) -> list[HistoryEntry]:
    """What the agent had seen before step ``k``, after proving the prompt built from it is the parent's stored prompt.

    The fork runner and the dry-run audit both use this, so the audit tests exactly what the runner will do.
    """
    prefix = history_from_steps(fork_steps(parent_steps, (), k))
    if render_messages(prompt_version, task, prefix) != call.messages:
        msg = f"step {k}: the prompt this fork would send differs from the parent's stored prompt"
        raise ForkPrefixDiverged(msg)
    return prefix


def fork_steps(
    parent_steps: Sequence[StepRecord], own_steps: Sequence[StepRecord], k: int
) -> list[StepRecord]:
    """The fork's whole step list: the parent's steps before ``k`` followed by the fork's own steps."""
    try:
        return lineage_steps(parent_steps, own_steps, k)
    except ValueError as exc:
        raise ForkInvalid(str(exc)) from exc
