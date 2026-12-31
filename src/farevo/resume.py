"""Restart points: the memory and world before a step, an optional memory refresh, and the key that names that state.

A restart follows study 1's rollback rule: the world as it was before step ``b`` and the memory of the steps before it.
Before using it, the rebuilt prompt must equal the one stored at that step (study 1's ``check_prefix``).

Two restarts with the same model settings, task, prompt and world are the same experiment, so they share one **state
key** and its repeated samples.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from far.agent.parser import PARSER_VERSION
from far.agent.prompts import PROMPT_VERSION, render_messages
from far.domain.common import JsonDict
from far.domain.enums import ReversibilityClass
from far.domain.fault import HistoryEdit
from far.domain.trajectory import HistoryEntry, ToolCall, ToolResult
from far.envs.base import TaskSpec
from far.envs.world import DictWorldEnv
from far.services.forking import check_prefix

from farevo.config import ENGINE_VERSION, canonical_json, digest
from farevo.store import Store
from farevo.view import apply_edits, full_steps


def state_key(
    task: TaskSpec,
    task_version: str,
    actor_digest: str,
    history: Sequence[HistoryEntry],
    state: JsonDict,
) -> str:
    """The name of a state the agent can act from: same key, same distribution of outcomes."""
    messages = render_messages(PROMPT_VERSION, task, history)
    return digest(
        [
            ENGINE_VERSION,
            actor_digest,
            PROMPT_VERSION,
            PARSER_VERSION,
            task.id,
            task_version,
            [m.model_dump(mode="json") for m in messages],
            digest(state),
        ]
    )


def restart_key(task: TaskSpec, task_version: str, actor_digest: str) -> str:
    """The state of a fresh start, which every clean run of the task samples."""
    return state_key(task, task_version, actor_digest, [], task.initial_state)


def _is_read_only(task: TaskSpec, action: ToolCall | None) -> bool:
    tool = None if action is None else task.tool(action.tool)
    return tool is not None and tool.reversibility is ReversibilityClass.REPLAYABLE


def refresh_memory(
    task: TaskSpec, state: JsonDict, history: Sequence[HistoryEntry]
) -> tuple[list[HistoryEdit], int]:
    """Repeat the successful read-only calls against the restored world.

    Returns the remembered observations that no longer match (as edits) and how many distinct calls were repeated. A
    call that now fails keeps the old memory. This is the deployable version of study 1's oracle memory repair: it can
    only fix what reading the world again shows.
    """
    env = DictWorldEnv(replace(task, initial_state=state))  # a private copy of the restored world
    results: dict[str, ToolResult] = {}
    edits: list[HistoryEdit] = []
    for entry in history:
        if not entry.ok or entry.action is None or not _is_read_only(task, entry.action):
            continue
        call = canonical_json(entry.action.model_dump(mode="json"))
        if call not in results:
            results[call] = env.step_sync(entry.action)
        result = results[call]
        if result.ok and result.output != entry.observation:
            edits.append(
                HistoryEdit(
                    entry_index=entry.step_index,
                    original=entry.observation,
                    replacement=result.output,
                )
            )
    return edits, len(results)


@dataclass(frozen=True)
class Restart:
    """Everything a restart needs, and what made it."""

    boundary: int
    state: JsonDict
    history: list[HistoryEntry]
    state_key: str
    edits: tuple[HistoryEdit, ...]
    rereads: int


def holder_run(store: Store, run_id: str, boundary: int) -> str:
    """The run that stored the checkpoint and prompt at ``boundary`` (study 1's rule for forked runs)."""
    row = store.run(run_id)  # a clean run has no parent, so it always holds its own steps
    if row.parent_run_id is not None and row.fork_step is not None and boundary <= row.fork_step:
        return holder_run(store, row.parent_run_id, boundary)
    return run_id


def build_restart(
    store: Store,
    task: TaskSpec,
    task_version: str,
    actor_digest: str,
    run_id: str,
    boundary: int,
    *,
    refresh: bool,
) -> Restart:
    """The restart of ``run_id`` before step ``boundary``, after proving its prompt is the stored one."""
    steps = full_steps(store, run_id)
    if not 0 <= boundary < len(steps):
        msg = f"run {run_id} has {len(steps)} steps, so there is no step {boundary} to restart from"
        raise ValueError(msg)
    holder = holder_run(store, run_id, boundary)
    checkpoint = store.checkpoint(holder, boundary)
    call = store.call(holder, boundary)
    history = check_prefix(PROMPT_VERSION, task, steps, call, boundary)
    edits: list[HistoryEdit] = []
    rereads = 0
    if refresh:
        edits, rereads = refresh_memory(task, checkpoint.state, history)
        history = apply_edits(history, edits)
    return Restart(
        boundary=boundary,
        state=checkpoint.state,
        history=history,
        state_key=state_key(task, task_version, actor_digest, history, checkpoint.state),
        edits=tuple(edits),
        rereads=rereads,
    )
