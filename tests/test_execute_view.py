"""What a stored run holds, and that reading it back shows exactly what the model saw, and nothing about faults."""

from __future__ import annotations

from dataclasses import fields

from far.agent.prompts import PROMPT_VERSION, render_messages
from far.domain.fault import MEMORY_CODES

from farevo.config import core_registry
from farevo.jobs import JobKind
from farevo.store import Store
from farevo.view import LiveView, full_steps, live_view, memory_seen


def planted_step(store: Store, run_id: str) -> int:
    fault_id = store.run(run_id).fault_id
    assert fault_id is not None
    return store.fault(fault_id).injected_step


def test_a_clean_run_is_stored_whole(reference: Store) -> None:
    (clean,) = reference.runs(JobKind.CLEAN)
    plan = core_registry().get(clean.task_id).spec.reference_plan
    assert clean.success and clean.n_steps == len(plan)
    assert clean.live_calls == len(plan) and clean.prompt_tokens > 0
    assert [s.step_index for s in reference.steps(clean.id)] == list(range(len(plan)))
    for boundary in range(len(plan) + 1):  # a checkpoint before every step, and the final state
        reference.checkpoint(clean.id, boundary)


def test_planted_runs_replay_the_parent_up_to_the_mistake(reference: Store) -> None:
    for run in reference.runs(JobKind.FAULT):
        assert run.applied and run.fault_id is not None
        code = reference.fault(run.fault_id).code
        k = planted_step(reference, run.id)
        own = reference.steps(run.id)
        assert run.fork_step == k and own[0].step_index == k
        # a changed decision replays the parent's reply at k; a corrupted memory asks the model again
        assert own[0].llm.replayed == (code not in MEMORY_CODES)
        assert run.live_calls == len(own) - int(own[0].llm.replayed)
        assert len(full_steps(reference, run.id)) == run.n_steps
        assert run.success == (code in MEMORY_CODES)  # this mock ignores its memory


def test_restarts_begin_from_the_stored_world(reference: Store) -> None:
    outcomes: dict[bool, set[bool]] = {True: set(), False: set()}
    for run in reference.runs(JobKind.RESUME):
        assert run.parent_run_id is not None and run.fork_step is not None
        first = reference.steps(run.id)[0]
        source = full_steps(reference, run.parent_run_id)
        assert first.step_index == run.fork_step
        assert first.state_hash_before == source[run.fork_step].state_hash_before
        with_final = reference.checkpoint(run.id, run.n_steps)
        assert with_final.state_hash == reference.steps(run.id)[-1].state_hash_after
        parent = reference.run(run.parent_run_id)
        if parent.kind is JobKind.FAULT:
            outcomes[run.fork_step <= planted_step(reference, parent.id)].add(run.success)
    assert outcomes[True] == {True}  # restarting before the mistake always rescues this agent
    assert False in outcomes[False]  # restarting after it keeps the damage


def test_memory_read_back_is_exactly_what_the_model_was_sent(
    finished: Store, reference: Store
) -> None:
    refreshed = 0
    for store in (finished, reference):
        for run in store.runs():
            task = core_registry().get(run.task_id).spec
            refreshed += bool(run.refresh)
            for step in store.steps(run.id):
                memory = memory_seen(store, run.id, step.step_index)
                sent = store.call(run.id, step.step_index).messages
                assert render_messages(PROMPT_VERSION, task, memory) == sent, (
                    run.id,
                    step.step_index,
                )
    assert refreshed > 0


def test_a_corrupted_memory_is_seen_from_the_mistake_on(reference: Store) -> None:
    run = next(
        r
        for r in reference.runs(JobKind.FAULT)
        if r.fault_id and reference.fault(r.fault_id).code in MEMORY_CODES
    )
    spec = reference.fault(run.fault_id or "")
    edit = spec.edit
    assert edit.kind == "history"
    at = memory_seen(reference, run.id, spec.injected_step)[edit.entry_index]
    assert at.observation == edit.replacement
    before = memory_seen(reference, run.id, spec.injected_step - 1)
    if edit.entry_index < len(before):
        assert before[edit.entry_index].observation == edit.original


def test_the_live_view_holds_only_what_a_deployed_checker_sees(reference: Store) -> None:
    assert {f.name for f in fields(LiveView)} == {
        "task_id",
        "step_index",
        "memory",
        "thought",
        "action",
    }
    for run in reference.runs(JobKind.FAULT):
        k = planted_step(reference, run.id)
        view = live_view(reference, run.id, k)
        step = full_steps(reference, run.id)[k]
        assert view.action == step.executed_action and view.thought == step.thought
        assert len(view.memory) == k
        assert all(entry.raw_text is None for entry in view.memory if entry.action is not None)
