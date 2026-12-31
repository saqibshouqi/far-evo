"""The step table: every step of every clean and planted run, with inputs read from the live view and labels kept apart."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from farevo.config import core_registry
from farevo.features import FEATURE_NAMES
from farevo.jobs import JobKind
from farevo.steptable import (
    FIXED_COLUMNS,
    StepTable,
    build_step_table,
    read_csv,
    step_inputs,
    write_csv,
)
from farevo.store import RunRow, Store


@pytest.fixture(scope="module")
def table(reference: Store) -> StepTable:
    return build_step_table(reference)


def table_runs(store: Store) -> list[RunRow]:
    """The runs the table covers: clean runs and planted runs whose edit was applied."""
    return [*store.runs(JobKind.CLEAN), *(r for r in store.runs(JobKind.FAULT) if r.applied)]


def test_every_step_of_every_run_has_exactly_one_row(reference: Store, table: StepTable) -> None:
    wanted = {(r.id, step) for r in table_runs(reference) for step in range(r.n_steps)}
    got = [(r.run_id, r.step) for r in table.rows]
    assert len(got) == len(set(got)) == len(wanted) and set(got) == wanted
    assert table.feature_names == FEATURE_NAMES
    assert all(len(r.features) == len(FEATURE_NAMES) for r in table.rows)


def test_resumes_and_unapplied_faults_are_left_out(finished: Store) -> None:
    assert finished.runs(
        JobKind.RESUME
    )  # the campaign has restarts, so leaving them out means something
    covered = {r.run_id for r in build_step_table(finished).rows}
    assert covered == {r.id for r in table_runs(finished)}
    assert {r.kind for r in build_step_table(finished).rows} <= {"clean", "fault"}


def test_a_planted_run_starts_with_its_parents_steps(reference: Store, table: StepTable) -> None:
    rows = {(r.run_id, r.step): r for r in table.rows}
    planted = [r for r in reference.runs(JobKind.FAULT) if r.applied]
    assert planted
    for run in planted:
        assert run.fork_step is not None and run.parent_run_id is not None
        for step in range(run.n_steps):
            row, parent = rows[(run.id, step)], rows[(run.parent_run_id, step)]
            assert row.own == (step >= run.fork_step)
            if not row.own:  # a copy: the same inputs as the parent's step
                assert (row.features, row.rule_alarm, row.reread_alarm, row.has_action) == (
                    parent.features,
                    parent.rule_alarm,
                    parent.reread_alarm,
                    parent.has_action,
                )


def test_the_label_marks_the_planted_step_only(reference: Store, table: StepTable) -> None:
    by_run: dict[str, list[tuple[int, bool, bool]]] = {}
    for r in table.rows:
        by_run.setdefault(r.run_id, []).append((r.step, r.mistake, r.post_mistake))
    for run in reference.runs(JobKind.FAULT):
        assert run.fault_id is not None
        k = reference.fault(run.fault_id).injected_step
        assert [s for s, m, _ in by_run[run.id] if m] == [k]
        assert all(p == (s > k) for s, _, p in by_run[run.id])
    for run in reference.runs(JobKind.CLEAN):
        assert not any(m or p for _, m, p in by_run[run.id])
    codes = {r.fault_code for r in table.rows if r.mistake}
    assert codes == {"R1", "T1", "P1", "M1", "M2"}


def test_clean_runs_have_no_fault_columns_and_planted_runs_know_their_parent(
    table: StepTable,
) -> None:
    for r in table.rows:
        assert (r.kind == "clean") == (r.parent_run_id == "" and r.fault_code == "")


def test_progress_reaches_the_end(reference: Store) -> None:
    seen: list[tuple[int, int]] = []
    build_step_table(reference, progress=lambda done, total: seen.append((done, total)))
    assert seen[-1][0] == seen[-1][1] == len(table_runs(reference))


# -- nothing hidden reaches an input -----------------------------------------------------------------------------
def make_bare_copy(store: Store, target: Path) -> Store:
    """A copy of the store with the whole fault record gone and every stored thought rewritten."""
    source = sqlite3.connect(store.path)
    copy = sqlite3.connect(target)
    source.backup(copy)
    source.close()
    copy.execute("DELETE FROM faults")
    copy.execute("UPDATE steps SET record = json_set(record, '$.thought', 'REWRITTEN')")
    copy.commit()
    copy.close()
    return Store.open(target)


def test_no_input_reads_the_fault_record_or_the_thought(reference: Store, tmp_path: Path) -> None:
    registry = core_registry()
    runs = table_runs(reference)
    with make_bare_copy(reference, tmp_path / "bare.sqlite") as bare:
        planted = next(r for r in runs if r.fault_id)
        assert planted.fault_id is not None
        with pytest.raises(KeyError):  # the record is really gone
            bare.fault(planted.fault_id)
        assert bare.steps(planted.id)[0].thought == "REWRITTEN"
        checked = 0
        for run in runs:
            for step in range(run.n_steps):
                assert step_inputs(bare, registry, run.id, step) == step_inputs(
                    reference, registry, run.id, step
                ), (run.id, step)
                checked += 1
        assert checked > 50
        with pytest.raises(KeyError):  # only the labels need the record
            build_step_table(bare)


# -- the file ---------------------------------------------------------------------------------------------------
def test_the_csv_round_trips_exactly(table: StepTable, tmp_path: Path) -> None:
    path = tmp_path / "out" / "steps.csv"
    write_csv(table, path)
    again = read_csv(path)
    assert again.feature_names == table.feature_names
    assert again.rows == table.rows
    assert path.read_text(encoding="utf-8").splitlines()[0].startswith(",".join(FIXED_COLUMNS[:3]))


def test_a_file_that_is_not_a_step_table_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "other.csv"
    path.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a step table"):
        read_csv(path)
