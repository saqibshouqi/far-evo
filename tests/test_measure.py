"""The measurement stages (ADR 0029): what the models are shown, how their replies are read, that a stage can be resumed
and stopped by a time budget, and that a note run is paired with the stored restart of the very same state."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from far.agent.history import history_from_steps
from far.domain.fault import DecisionEdit
from far.domain.llm import ChatRequest, ChatResponse, ModelInfo

from farevo.cli import main
from farevo.config import ActorSettings, core_registry
from farevo.jobs import JobKind
from farevo.llm import mock_provider
from farevo.measure import (
    HINT_LIMIT,
    HINT_VERSION,
    JUDGE_VERSION,
    LEVELS,
    VERIFY_VERSION,
    _call,
    _clip,
    changed_lines,
    failed_runs,
    hint,
    hint_items,
    hint_text,
    hinted,
    judge,
    judge_messages,
    parse_step,
    parse_verdict,
    read_records,
    step_items,
    verify,
    verify_messages,
)
from farevo.store import RunRow, Store
from farevo.view import full_steps, live_view
from helpers import mock_config


class FakeReviewer:
    """A model that calls every step with an even number a mistake, and always names step 2 as the judge."""

    id = "fake"

    def __init__(self, fail_every: int = 0) -> None:
        self.requests: list[ChatRequest] = []
        self.fail_every = fail_every
        self.calls = 0

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        self.calls += 1
        if self.fail_every and self.calls % self.fail_every == 0:
            raise RuntimeError("the server dropped the request")
        text = request.messages[-1].content
        if "Which step was the first mistake" in text:
            reply = '{"step": 2, "reason": "guess"}'
        else:
            step = int(text.split("(step ")[1].split(")")[0])
            flag = "true" if step % 2 == 0 else "false"
            reply = f'{{"mistake": {flag}, "p_mistake": 0.7, "reason": "x"}}'
        return ChatResponse(text=reply, model_served="fake")

    async def list_models(self) -> list[ModelInfo]:
        return []

    async def aclose(self) -> None:
        return None


def planted_runs(store: Store) -> list[RunRow]:
    return [r for r in store.runs(JobKind.FAULT) if r.applied]


def quiet(_: str) -> None:
    return None


# -- reading replies -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"mistake": true, "p_mistake": 0.9, "reason": "r"}', (True, 0.9)),
        ('{"mistake": false, "p_mistake": 2, "reason": "r"}', (False, 1.0)),
        ('<think>hmm {"mistake": true}</think>{"mistake": false, "p_mistake": 0.1}', (False, 0.1)),
        ('Sure! {"mistake": "True", "p_mistake": 0.5} done', (True, 0.5)),
        ('{"mistake": true}', (True, None)),
        ('{"mistake": true, "p_mistake": "high"}', (True, None)),
        ('"mistake": false', (False, None)),
        ("I cannot tell", (None, None)),
        ('{"mistake": 3}', (None, None)),
    ],
)
def test_a_verdict_is_read_or_marked_unreadable(
    text: str, expected: tuple[bool | None, float | None]
) -> None:
    assert parse_verdict(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"step": 4, "reason": "r"}', 4),
        ('{"step": "3"}', 3),
        ("step: 5", 5),
        ('{"step": true}', None),
        ("none", None),
    ],
)
def test_a_named_step_is_read_or_marked_unreadable(text: str, expected: int | None) -> None:
    assert parse_step(text) == expected


# -- what the models are shown --------------------------------------------------------------------------------------------
def test_the_review_prompt_holds_no_thought_no_fault_and_no_label(reference: Store) -> None:
    registry = core_registry()
    checked = 0
    for run in planted_runs(reference):
        fault = reference.fault(run.fault_id or "")
        steps = full_steps(reference, run.id)
        task = registry.get(run.task_id).spec
        for item in step_items(reference):
            if item.run_id != run.id:
                continue
            view = live_view(reference, run.id, item.step)
            if view.action is None:
                continue
            text = "\n".join(m.content for m in verify_messages(task, view))
            for secret in (fault.id, fault.code.value, "planted", "fault", "injected"):
                assert secret.lower() not in text.lower(), secret
            for step in steps:
                if step.thought and len(step.thought) > 12:
                    assert (
                        step.thought not in text
                    )  # the agent's reasoning would give a planted action away
            checked += 1
    assert checked


def test_the_prompt_is_a_function_of_the_view_alone(reference: Store) -> None:
    """A planted run's steps before its fork are its parent's: the same view gives the same prompt, whoever asks."""
    registry = core_registry()
    checked = 0
    for run in planted_runs(reference):
        task = registry.get(run.task_id).spec
        for step in range(run.fork_step or 0):
            child = live_view(reference, run.id, step)
            parent = live_view(reference, run.parent_run_id or "", step)
            if child.action is None:
                continue
            assert verify_messages(task, child) == verify_messages(task, parent)
            checked += 1
    assert checked


def test_a_step_without_an_action_cannot_be_reviewed(reference: Store) -> None:
    registry = core_registry()
    run = reference.runs(JobKind.CLEAN)[0]
    view = live_view(reference, run.id, 0)
    object.__setattr__(view, "action", None)
    with pytest.raises(ValueError, match="nothing to review"):
        verify_messages(registry.get(run.task_id).spec, view)


def test_the_judge_prompt_shows_the_run_and_no_fault(reference: Store) -> None:
    registry = core_registry()
    failed = [r for r in planted_runs(reference) if not r.success]
    assert failed
    run = failed[0]
    fault = reference.fault(run.fault_id or "")
    entries = history_from_steps(full_steps(reference, run.id))
    text = "\n".join(
        m.content for m in judge_messages(registry.get(run.task_id).spec, entries, "answer")
    )
    assert "Step 0:" in text and "Which step was the first mistake" in text
    assert fault.id.lower() not in text.lower() and fault.code.value.lower() not in text.lower()


# -- the stages ---------------------------------------------------------------------------------------------------------------
def test_every_step_a_run_stored_itself_is_listed_once(reference: Store) -> None:
    items = step_items(reference)
    keys = [(i.run_id, i.step) for i in items]
    assert len(keys) == len(set(keys))
    for run in planted_runs(reference):
        mine = sorted(i.step for i in items if i.run_id == run.id)
        assert mine == list(
            range(run.fork_step or 0, run.n_steps)
        )  # the parent's steps are not repeated


def test_verify_reviews_each_step_once_and_can_be_resumed(reference: Store, tmp_path: Path) -> None:
    out = tmp_path / "verify.jsonl"
    reviewer = FakeReviewer()
    first = asyncio.run(verify(reference, reviewer, "fake", out, concurrency=4, progress=quiet))
    records = read_records(out)
    assert first == len([r for r in records if "mistake" in r])
    assert all(r["v"] == VERIFY_VERSION for r in records)
    keys = [(r["run_id"], r["step"]) for r in records]
    assert len(keys) == len(set(keys))
    assert {(i.run_id, i.step) for i in step_items(reference)} == set(keys)
    assert all(r["mistake"] == (r["step"] % 2 == 0) for r in records if "mistake" in r)
    assert all(r["p_mistake"] == 0.7 for r in records if "mistake" in r)
    again = asyncio.run(verify(reference, reviewer, "fake", out, progress=quiet))
    assert again == 0 and len(read_records(out)) == len(records)
    assert all(request.temperature == 0.0 and request.json_mode for request in reviewer.requests)


def test_a_failed_request_is_not_recorded_and_is_retried_by_the_next_run(
    reference: Store, tmp_path: Path
) -> None:
    out = tmp_path / "verify.jsonl"
    flaky = FakeReviewer(fail_every=3)
    done = asyncio.run(verify(reference, flaky, "fake", out, concurrency=1, progress=quiet))
    total = len(step_items(reference))
    assert 0 < done < total
    assert len(read_records(out)) == done
    done_again = asyncio.run(verify(reference, FakeReviewer(), "fake", out, progress=quiet))
    assert len(read_records(out)) == total and done + done_again == total


def test_a_time_budget_that_has_run_out_starts_nothing(reference: Store, tmp_path: Path) -> None:
    out = tmp_path / "verify.jsonl"
    reviewer = FakeReviewer()
    assert asyncio.run(verify(reference, reviewer, "fake", out, minutes=-1.0, progress=quiet)) == 0
    assert reviewer.requests == [] and read_records(out) == []


def test_judge_measures_each_failed_run_once(reference: Store, tmp_path: Path) -> None:
    out = tmp_path / "judge.jsonl"
    n = asyncio.run(judge(reference, FakeReviewer(), "fake", out, progress=quiet))
    records = read_records(out)
    assert n == len(records) == len(failed_runs(reference)) > 0
    assert all(
        r["v"] == JUDGE_VERSION and r["pred_step"] == 2 and r["kind"] == "judge" for r in records
    )
    assert asyncio.run(judge(reference, FakeReviewer(), "fake", out, progress=quiet)) == 0


# -- the reviewer's note -------------------------------------------------------------------------------------------------------
def test_a_note_says_where_at_level_one_and_also_what_at_level_two(reference: Store) -> None:
    seen = set()
    for run in planted_runs(reference):
        fault = reference.fault(run.fault_id or "")
        short, long = hint_text(fault, "L1"), hint_text(fault, "L2")
        assert len(long) > len(short)
        if isinstance(fault.edit, DecisionEdit):
            assert str(fault.injected_step) in short
            assert _call(fault.edit.original_action) in long
            assert _call(fault.edit.original_action) not in short
            assert _call(fault.edit.replacement_action) in long
        else:
            assert str(fault.edit.entry_index) in short
            for real, kept in changed_lines(fault.edit.original, fault.edit.replacement):
                assert _clip(real, HINT_LIMIT) in long and _clip(real, HINT_LIMIT) not in short
                assert _clip(kept, HINT_LIMIT) in long and real != kept
        seen.add(type(fault.edit).__name__)
    assert seen == {"DecisionEdit", "HistoryEdit"}  # both kinds of planted mistake are covered
    with pytest.raises(ValueError, match="unknown note level"):
        hint_text(reference.fault(planted_runs(reference)[0].fault_id or ""), "L3")


def test_a_note_points_at_the_lines_that_differ() -> None:
    real = "id | status\nD-301 | active\nD-302 | active\nD-303 | done"
    kept = "id | status\nD-303 | active\nD-302 | active\nD-303 | done"
    assert changed_lines(real, kept) == [("D-301 | active", "D-303 | active")]
    assert changed_lines("a\nb", "a\nb\nc") == [("", "c")]  # something added
    assert changed_lines("same", "same") == [("same", "same")]  # nothing to point at: say it whole
    many = changed_lines(
        "\n".join(str(i) for i in range(20)),
        "\n".join(f"x{i}" if i % 2 else str(i) for i in range(20)),
    )
    assert len(many) == 3  # at most three, so the note stays short


def test_the_note_is_added_to_the_goal_and_changes_nothing_else() -> None:
    task = core_registry().get("library_fines").spec
    changed = hinted(task, "step 3 was wrong")
    assert changed.goal.startswith(task.goal) and "step 3 was wrong" in changed.goal
    assert changed.tools == task.tools and changed.initial_state == task.initial_state
    assert "step 3 was wrong" not in task.goal  # the registered task is untouched


def test_notes_go_to_failures_with_a_stored_restart_just_after_the_planted_step(
    reference: Store,
) -> None:
    items = hint_items(reference, LEVELS, 2)
    assert items
    for item in items:
        run = reference.run(item.run_id)
        assert not run.success and run.applied
        assert item.boundary == (run.fork_step or 0) + 1 < run.n_steps
        reference.resume_point(item.run_id, item.boundary, False)  # the no-note baseline exists
    first_second_level = next(i for i, item in enumerate(items) if item.level == "L1")
    assert all(
        i.level == "L2" for i in items[:first_second_level]
    )  # the first level is finished first
    first_pass = [i.run_id for i in items if i.level == "L2" and i.rep == 0]
    assert len(first_pass) == len(set(first_pass))  # one sample of each failure before any gets two


def test_a_note_restart_is_recorded_once_and_pairs_with_its_stored_state(
    reference: Store, tmp_path: Path
) -> None:
    actor = mock_config("mock-reference", tasks=("library_fines",), clean_reps=1).actor
    provider = mock_provider(core_registry())
    out = tmp_path / "hint.jsonl"
    done = asyncio.run(
        hint(reference, provider, actor, out, levels=("L2",), samples=1, progress=quiet)
    )
    records = read_records(out)
    assert done == len(records) > 0
    assert all(r["v"] == HINT_VERSION and r["level"] == "L2" for r in records)
    assert all(isinstance(r["success"], bool) and r["actor"] == actor.digest for r in records)
    for record in records:
        assert record["step"] == (reference.run(record["run_id"]).fork_step or 0) + 1
    again = asyncio.run(
        hint(reference, provider, actor, out, levels=("L2",), samples=1, progress=quiet)
    )
    assert again == 0


def test_a_note_restart_with_other_actor_settings_is_refused(
    reference: Store, tmp_path: Path
) -> None:
    other = ActorSettings(model="mock-reference", temperature=0.9)
    out = tmp_path / "hint.jsonl"
    done = asyncio.run(
        hint(
            reference,
            mock_provider(core_registry()),
            other,
            out,
            levels=("L2",),
            samples=1,
            progress=quiet,
        )
    )
    assert done == 0 and read_records(out) == []


# -- the command ------------------------------------------------------------------------------------------------------------
def test_the_command_runs_each_stage_and_reads_the_store_only(
    reference: Store, tmp_path: Path
) -> None:
    jobs_before = reference.job_counts()
    for stage in ("verify", "judge", "hint"):
        argv = ["measure", "--stage", stage, "--store", str(reference.path), "--out", str(tmp_path)]
        argv += ["--provider", "mock-reference", "--model", "mock-reference", "--concurrency", "4"]
        argv += ["--limit", "6", "--samples", "1", "--levels", "L2"]
        assert main(argv) == 0
        written = list(tmp_path.glob(f"{stage}-*.jsonl"))
        assert len(written) == 1 and read_records(written[0])
        assert all(r["kind"] == stage for r in read_records(written[0]))
    assert reference.job_counts() == jobs_before  # nothing was planned or written by the command


def test_the_command_refuses_a_store_with_another_checksum(
    reference: Store, tmp_path: Path
) -> None:
    argv = ["measure", "--stage", "verify", "--store", str(reference.path), "--out", str(tmp_path)]
    assert main([*argv, "--provider", "mock-reference", "--expect-sha256", "0" * 64]) == 2
    assert not list(tmp_path.glob("*.jsonl"))
