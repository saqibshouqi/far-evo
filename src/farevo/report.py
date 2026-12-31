"""Progress and the proposal's model gate, computed from the store."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import comb

from farevo.bench import CALL_ESTIMATES
from farevo.jobs import JobKind
from farevo.store import RunRow, Store

# The proposal's 4-December gate.
CLEAN_PASS_RATE = 0.60
CLEAN_PASS_TASKS = 8
FAULT_FAILURE_RATE = 0.10
RESUME_AGREEMENT = 0.80


@dataclass(frozen=True)
class Criterion:
    name: str
    measured: str
    passed: bool | None  # None: not enough data yet

    @property
    def verdict(self) -> str:
        return {True: "PASS", False: "FAIL", None: "NOT ENOUGH DATA"}[self.passed]


def clean_by_task(runs: Sequence[RunRow]) -> dict[str, tuple[int, int]]:
    """(successes, runs) of the clean runs of each task."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for run in runs:
        if run.kind is JobKind.CLEAN:
            counts[run.task_id][0] += run.success
            counts[run.task_id][1] += 1
    return {task: (wins, total) for task, (wins, total) in sorted(counts.items())}


def resume_agreement(runs: Sequence[RunRow]) -> tuple[int, int]:
    """(agreeing pairs, pairs) of repeated resumes from the same state: do they end the same way?"""
    groups: dict[str, list[bool]] = defaultdict(list)
    for run in runs:
        if run.kind is JobKind.RESUME and run.state_key is not None:
            groups[run.state_key].append(run.success)
    agreeing = pairs = 0
    for outcomes in groups.values():
        wins = sum(outcomes)
        agreeing += comb(wins, 2) + comb(len(outcomes) - wins, 2)
        pairs += comb(len(outcomes), 2)
    return agreeing, pairs


def restarts_succeeded(runs: Sequence[RunRow]) -> tuple[int, int]:
    """(successes, runs) of all restarts. With no successes (or no failures) agreement says nothing."""
    outcomes = [r.success for r in runs if r.kind is JobKind.RESUME]
    return sum(outcomes), len(outcomes)


def gate(
    store: Store, *, min_runs_per_task: int = 3, min_faults: int = 30, min_pairs: int = 20
) -> list[Criterion]:
    runs = store.runs()
    tasks = clean_by_task(runs)
    judged = {t: (w, n) for t, (w, n) in tasks.items() if n >= min_runs_per_task}
    passing = sum(1 for wins, total in judged.values() if wins / total >= CLEAN_PASS_RATE)
    first: bool | None = passing >= CLEAN_PASS_TASKS
    if not first and len(judged) < CLEAN_PASS_TASKS:
        first = None

    faults = [r for r in runs if r.kind is JobKind.FAULT and r.applied]
    failures = sum(1 for r in faults if not r.success)
    second = None if len(faults) < min_faults else failures / len(faults) >= FAULT_FAILURE_RATE

    agreeing, pairs = resume_agreement(runs)
    wins, restarts = restarts_succeeded(runs)
    third = None if pairs < min_pairs else agreeing / pairs >= RESUME_AGREEMENT
    if wins in (0, restarts):  # if every restart ends the same way, they cannot help but agree
        third = None

    return [
        Criterion(
            f"actor passes >= {CLEAN_PASS_RATE:.0%} of clean runs on >= {CLEAN_PASS_TASKS} tasks",
            f"{passing} of {len(judged)} judged tasks",
            first,
        ),
        Criterion(
            f">= {FAULT_FAILURE_RATE:.0%} of planted faults cause failure",
            f"{failures}/{len(faults)}" + (f" = {failures / len(faults):.0%}" if faults else ""),
            second,
        ),
        Criterion(
            f"repeated resumes agree >= {RESUME_AGREEMENT:.0%}",
            f"{agreeing}/{pairs} pairs"
            + (f" = {agreeing / pairs:.0%}" if pairs else "")
            + (f"; {wins} of {restarts} restarts succeeded" if restarts else ""),
            third,
        ),
    ]


def format_gate(criteria: Sequence[Criterion]) -> str:
    lines = ["Model gate (proposal, gate G2):"]
    lines += [f"  [{c.verdict}] {c.name}: {c.measured}" for c in criteria]
    return "\n".join(lines)


def status_text(store: Store) -> str:
    runs = store.runs()
    lines: list[str] = []

    counts = store.job_counts()
    lines.append("Jobs (done / queued / given up):")
    for kind in JobKind:
        done, pending, failed = (
            counts.get((kind.value, s), 0) for s in ("done", "pending", "failed")
        )
        lines.append(f"  {kind.value:<7} {done:>6} / {pending:>6} / {failed:>4}")

    tasks = clean_by_task(runs)
    if tasks:
        lines.append("Clean runs passed, by task:")
        lines.append("  " + ", ".join(f"{t} {w}/{n}" for t, (w, n) in tasks.items()))

    faults: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    specs = {
        r.fault_id: store.fault(r.fault_id) for r in runs if r.kind is JobKind.FAULT and r.fault_id
    }
    for run in runs:
        if run.kind is JobKind.FAULT and run.fault_id and run.applied:
            code = specs[run.fault_id].code.value
            faults[code][0] += not run.success
            faults[code][1] += 1
    if faults:
        lines.append(
            "Planted faults that caused failure: "
            + ", ".join(f"{c} {f}/{n}" for c, (f, n) in sorted(faults.items()))
        )

    sources = {p.source_run_id for p in store.resume_points()}
    by_task = Counter(r.task_id for r in runs if r.id in sources)
    if by_task:
        lines.append(
            f"Failed runs with restarts ({sum(by_task.values())}): "
            + ", ".join(f"{t} {n}" for t, n in sorted(by_task.items()))
        )
        samples = Counter(r.state_key for r in runs if r.kind is JobKind.RESUME)
        lines.append(
            f"Restart samples: {sum(samples.values())} runs over {len(samples)} states "
            f"({sum(1 for n in samples.values() if n > 1)} repeated)"
        )
        lines.append(f"Restarts that succeeded: {restarts_succeeded(runs)[0]}")

    live = sum(r.live_calls for r in runs)
    tokens = sum(r.prompt_tokens + r.completion_tokens for r in runs)
    lines.append(
        f"Model calls: {live:,} live, {tokens:,} tokens"
        + (f" ({tokens / live:,.0f} per call)" if live else "")
    )

    for session in store.sessions():
        seconds, session_tokens = session.get("seconds"), session.get("tokens")
        speed = (
            f", {session_tokens / seconds:,.0f} tokens/s"
            if seconds and session_tokens is not None
            else ""
        )
        lines.append(
            f"Session {session['id']}: started {session['started_at'][:19]}, {session.get('completed', '?')} runs"
            f"{speed}, model revision {session.get('model_revision') or 'unrecorded'}"
        )

    errors = store.job_errors()
    if errors:
        lines.append("Latest errors:")
        lines += [f"  {kind}: {error[:200]}" for kind, error in errors]
    return "\n".join(lines)


@dataclass(frozen=True)
class TrialRow:
    """One model setting's clean runs, for the side-by-side table."""

    name: str
    tasks_passing: int
    tasks_judged: int
    passed: int
    runs: int
    calls: int
    tokens: int
    written: int
    seconds: float


def trial_row(name: str, store: Store, *, min_runs_per_task: int = 3) -> TrialRow:
    runs = store.runs()
    judged = [(w, n) for w, n in clean_by_task(runs).values() if n >= min_runs_per_task]
    return TrialRow(
        name=name,
        tasks_passing=sum(1 for wins, total in judged if wins / total >= CLEAN_PASS_RATE),
        tasks_judged=len(judged),
        passed=sum(r.success for r in runs),
        runs=len(runs),
        calls=sum(r.live_calls for r in runs),
        tokens=sum(r.prompt_tokens + r.completion_tokens for r in runs),
        written=sum(r.completion_tokens for r in runs),
        seconds=sum(float(s.get("seconds") or 0) for s in store.sessions()),
    )


def compare_text(rows: Sequence[TrialRow]) -> str:
    """The trial table. The main-run time is rough: its call budget at this setting's tokens and speed."""
    lines = [
        f"Model trial (gate: >= {CLEAN_PASS_RATE:.0%} of clean runs on >= {CLEAN_PASS_TASKS} tasks)",
        f"{'setting':<12} {'tasks passing':>13} {'runs passed':>11} {'written/call':>12} {'minutes':>7} "
        f"{'main run, h':>11}",
    ]
    for row in rows:
        hours = "-"
        if row.calls and row.tokens and row.seconds:
            speed = row.tokens / row.seconds
            hours = f"{CALL_ESTIMATES['main'] * row.tokens / row.calls / speed / 3600:.0f}"
        written = row.written / row.calls if row.calls else 0.0
        lines.append(
            f"{row.name:<12} {f'{row.tasks_passing} of {row.tasks_judged}':>13} "
            f"{f'{row.passed}/{row.runs}':>11} {written:>12,.0f} {row.seconds / 60:>7.0f} {hours:>11}"
        )
    return "\n".join(lines)
