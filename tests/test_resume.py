"""Restarts: the memory refresh, the shared state keys, and the checks before a run is restarted."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import pytest
from far.domain.trajectory import HistoryEntry, ToolCall
from far.envs.world import DictWorldEnv

from farevo.config import core_registry
from farevo.execute import Executor, StateKeyMismatch
from farevo.jobs import JobKind, ResumeSpec
from farevo.llm import mock_provider
from farevo.resume import holder_run, refresh_memory, restart_key, state_key
from farevo.store import Store
from helpers import mock_config


def remembered(calls: list[ToolCall]) -> list[HistoryEntry]:
    env = DictWorldEnv(core_registry().get("library_fines").spec)
    history: list[HistoryEntry] = []
    for index, call in enumerate(calls):
        result = env.step_sync(call)
        history.append(
            HistoryEntry(
                step_index=index,
                thought="t",
                action=call,
                observation=result.output,
                ok=result.ok,
            )
        )
    return history


def test_refresh_replaces_only_read_observations_that_changed() -> None:
    task = core_registry().get("library_fines").spec
    calls = [*task.reference_plan[:3], task.reference_plan[0], task.reference_plan[7]]
    history = remembered(calls)  # three reads, the first repeated, then a write
    history[0] = history[0].model_copy(
        update={"observation": history[0].observation.replace("age 67", "age 57")}
    )
    history[1] = history[1].model_copy(update={"ok": False, "observation": "error"})

    edits, rereads = refresh_memory(task, task.initial_state, history)

    assert (
        rereads == 2
    )  # get_patron once although read twice, get_policy once; failures and writes not
    assert [e.entry_index for e in edits] == [0]
    assert "age 67" in edits[0].replacement
    assert task.initial_state["fines"] == []  # the refresh never writes to the world it was given


def test_the_state_key_changes_with_memory_and_world() -> None:
    registry = core_registry().get("library_fines")
    task, version = registry.spec, registry.version
    history = remembered(list(task.reference_plan[:2]))
    key = state_key(task, version, "actor", history, task.initial_state)
    assert key == state_key(task, version, "actor", history, task.initial_state)
    assert key != state_key(task, version, "other", history, task.initial_state)
    assert key != state_key(task, version, "actor", history[:1], task.initial_state)
    moved = {**task.initial_state, "today": "2026-04-13"}
    assert key != state_key(task, version, "actor", history, moved)
    assert restart_key(task, version, "actor") != key


def test_identical_restarts_share_their_samples(reference: Store) -> None:
    jobs: dict[str, list[int]] = defaultdict(list)
    seen: set[str] = set()
    for row in reference.runs():
        if row.state_key is not None and row.replicate is not None:
            jobs[row.state_key].append(row.replicate)
        seen.add(row.id)
    assert all(sorted(reps) == list(range(len(reps))) for reps in jobs.values())  # no repeats
    assert all(len(reps) <= 2 for reps in jobs.values())  # the plan asks for two per state

    # every restart point of every failed run has its samples, including those planned by another run
    points = reference.resume_points()
    assert points and all(len(jobs[p.state_key]) == 2 for p in points)
    shared = [p for p in points if sum(q.state_key == p.state_key for q in points) > 1]
    assert shared  # different planted faults share the restarts before the earlier one


def test_a_restart_uses_the_run_that_stored_that_step(reference: Store) -> None:
    fault = next(r for r in reference.runs(JobKind.FAULT) if not r.success and r.fork_step)
    assert fault.parent_run_id is not None and fault.fork_step is not None
    assert holder_run(reference, fault.id, fault.fork_step) == fault.parent_run_id
    assert holder_run(reference, fault.id, fault.fork_step + 1) == fault.id


async def test_a_restart_that_no_longer_matches_its_plan_is_refused(reference: Store) -> None:
    run = reference.runs(JobKind.RESUME)[0]
    job = reference.job(run.id)
    assert job is not None and isinstance(job.spec, ResumeSpec)
    tampered = replace(job, spec=job.spec.model_copy(update={"state_key": "0" * 64}))
    config = mock_config("mock-reference", tasks=("library_fines",), clean_reps=1)
    executor = Executor(reference, config, mock_provider(core_registry()), core_registry())
    with pytest.raises(StateKeyMismatch):
        await executor.execute(tampered)
