"""Planted faults: random sites, the same on every re-plan, and no identifier clue left in the thought."""

from __future__ import annotations

from collections import Counter

from far.domain.enums import FaultCode
from far.domain.fault import DecisionEdit
from far.domain.trajectory import ToolCall
from far.faults.perturb import replace_token
from far.faults.sites import ALL_CODES, ParentRun

from farevo.config import core_registry
from farevo.execute import Executor
from farevo.faults import choose_sites, remove_identifier_clue
from farevo.jobs import CleanSpec, FaultRunSpec, JobKind, make_job
from farevo.planner import Planner
from farevo.store import Store
from farevo.view import live_view
from helpers import mock_config, naming_mock


def parent_of(store: Store) -> ParentRun:
    row = store.runs(JobKind.CLEAN)[0]
    task = core_registry().get(row.task_id).spec
    return ParentRun(row.id, None, task, row.task_version, tuple(store.steps(row.id)))


def sites(parent: ParentRun, per_code: int, seed: int) -> list[tuple[FaultCode, int]]:
    return [(c.code, c.injected_step) for c in choose_sites(parent, ALL_CODES, per_code, seed)]


def test_sites_are_drawn_at_random_but_repeatably(reference: Store) -> None:
    parent = parent_of(reference)
    assert sites(parent, 1, seed=1) == sites(parent, 1, seed=1)
    assert len({code for code, _ in sites(parent, 1, seed=1)}) == len(sites(parent, 1, seed=1))
    assert (
        len({tuple(sites(parent, 1, seed=s)) for s in range(20)}) > 1
    )  # not always the first site
    assert max(Counter(code for code, _ in sites(parent, 2, seed=1)).values()) == 2


def test_the_thought_names_the_wrong_identifier_like_the_call_does() -> None:
    edit = DecisionEdit(
        original_action=ToolCall(tool="add_fine", args={"loan_id": "L1", "amount_cents": 100}),
        replacement_action=ToolCall(tool="add_fine", args={"loan_id": "L2", "amount_cents": 100}),
    )
    changed, notes = remove_identifier_clue(edit, "Record the fine for L1 (100 cents).")
    assert changed.thought_replacement == "Record the fine for L2 (100 cents)."
    assert notes == {"clue_removed": True, "thought_named_both": False}

    unnamed, notes = remove_identifier_clue(edit, "Record the next fine.")
    assert unnamed.thought_replacement is None and not notes["clue_removed"]

    _, notes = remove_identifier_clue(edit, "L1 comes after L2.")
    assert notes["thought_named_both"]


async def test_a_planted_wrong_identifier_leaves_no_trace_of_the_right_one(store: Store) -> None:
    config = mock_config("mock-reference", tasks=("library_fines",), clean_reps=1)
    store.bind(config.fingerprint())
    executor = Executor(store, config, naming_mock(), core_registry())
    clean = make_job(CleanSpec(task_id="library_fines", rep=0), block=0, seed=5)
    store.add_job(clean)
    store.save_run(await executor.execute(clean))
    Planner(store, config, core_registry()).follow_ups(clean.id)

    planted = [
        store.fault(job.spec.fault_id)
        for job in (store.job(j) for j in _pending(store))
        if job is not None and isinstance(job.spec, FaultRunSpec)
    ]
    spec = next(f for f in planted if f.code is FaultCode.T1)
    assert isinstance(spec.edit, DecisionEdit)
    args, new_args = spec.edit.original_action.args, spec.edit.replacement_action.args
    ((key, old),) = [(k, v) for k, v in args.items() if new_args[k] != v]
    new = new_args[key]

    job = next(
        j
        for j in (store.job(i) for i in _pending(store))
        if j is not None and isinstance(j.spec, FaultRunSpec) and j.spec.fault_id == spec.id
    )
    store.save_run(await executor.execute(job))
    assert store.run(job.id).applied

    seen = live_view(store, job.id, spec.injected_step)
    assert seen.action is not None and seen.action.args[key] == new
    assert new in seen.thought
    assert replace_token(seen.thought, str(old), "?") == seen.thought  # the right one is gone


def _pending(store: Store) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    while (job := store.next_job(seen)) is not None:
        out.append(job.id)
        seen.add(job.id)
    return out
