"""The proposal's model gate and the progress report."""

from __future__ import annotations

from farevo.jobs import JobKind
from farevo.report import Criterion, clean_by_task, format_gate, gate, resume_agreement, status_text
from farevo.store import RunRow, Store


def run(
    kind: JobKind, success: bool, *, task: str = "t", key: str | None = None, n: int = 0
) -> RunRow:
    return RunRow(
        id=f"{kind}-{task}-{key}-{n}",
        kind=kind,
        task_id=task,
        task_version="v",
        seed=0,
        parent_run_id=None,
        fork_step=None,
        refresh=None,
        fault_id=None,
        applied=True if kind is JobKind.FAULT else None,
        state_key=key,
        replicate=n,
        termination="final_answer",
        termination_detail=None,
        success=success,
        failed_subgoals=(),
        final_answer=None,
        n_steps=1,
        live_calls=1,
        prompt_tokens=100,
        completion_tokens=10,
    )


class Runs:
    """The one part of a store that the gate reads."""

    def __init__(self, rows: list[RunRow]) -> None:
        self.rows = rows

    def runs(self) -> list[RunRow]:
        return self.rows


def judged(rows: list[RunRow]) -> list[bool | None]:
    return [c.passed for c in gate(Runs(rows))]  # type: ignore[arg-type]


def test_agreement_counts_pairs_of_repeats_from_the_same_state() -> None:
    rows = [run(JobKind.RESUME, w, key="a", n=i) for i, w in enumerate((True, True, False))]
    rows.append(run(JobKind.RESUME, True, key="b"))
    assert resume_agreement(rows) == (1, 3)


def test_the_gate_waits_for_enough_data_then_judges() -> None:
    assert judged([run(JobKind.CLEAN, True)]) == [None, None, None]
    passing = [run(JobKind.CLEAN, True, task=f"t{t}", n=i) for t in range(8) for i in range(3)]
    passing += [run(JobKind.FAULT, i % 5 > 0, n=i) for i in range(40)]  # 20 % fail
    passing += [
        run(JobKind.RESUME, k % 2 == 0, key=f"k{k}", n=i) for k in range(20) for i in range(2)
    ]
    assert judged(passing) == [True, True, True]
    failing = [run(JobKind.CLEAN, False, task=f"t{t}", n=i) for t in range(8) for i in range(3)]
    failing += [run(JobKind.FAULT, True, n=i) for i in range(40)]
    failing += [run(JobKind.RESUME, bool(i), key=f"k{k}", n=i) for k in range(20) for i in range(2)]
    assert judged(failing) == [False, False, False]
    assert clean_by_task(failing)["t0"] == (0, 3)


def test_the_report_names_what_was_collected(finished: Store) -> None:
    text = status_text(finished)
    for part in (
        "Jobs (done / queued / given up)",
        "library_fines",
        "Planted faults",
        "Restart samples",
        "Session 1",
    ):
        assert part in text
    assert "[NOT ENOUGH DATA]" in format_gate(gate(finished))
    assert Criterion("x", "1", None).verdict == "NOT ENOUGH DATA"


def test_agreement_says_nothing_when_every_restart_ends_the_same_way() -> None:
    rows = [run(JobKind.RESUME, False, key=f"k{k}", n=i) for k in range(20) for i in range(2)]
    agreement = gate(Runs(rows))[2]  # type: ignore[arg-type]
    assert agreement.passed is None
    assert "20/20 pairs = 100%; 0 of 40 restarts succeeded" in agreement.measured
