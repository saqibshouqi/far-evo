"""What the simulator replays: recorded runs as padded arrays, and the results of resuming them.

Three files go in: the step table (phase 2, ``farevo steps``), the risk scores (phase 2, ``farevo risk``) and the outcome
table (``farevo outcomes``). They are combined into a :class:`Scenario` for one group of tasks and one **repeat set**.

Repeats. Every restart point was run twice. Repeat set 0 (even repeats) is what a search may learn from; repeat set 1
(odd repeats) is what chosen policies are scored on. The two are exchangeable (see the outcome table's repeat numbers),
so a policy that is lucky on set 0 is not lucky on set 1. Restarts from the beginning are samples of the clean runs of
the task, 8 in each set.

What the policy can see is only ``risk``, ``rule``, ``reread`` and the class of each step. The planted step ``k`` and
whether a run failed belong to the environment: they decide what a check would find and how a resume turns out.

Budgeted thresholds (ADR 0028). A scenario also keeps, for each task and action class, the sorted risk scores of the task's
ordinary actions (every run of the task that has no planted mistake). A policy's risk gene may then mean "check the riskiest
share of this task's actions" instead of "check actions whose risk is at least x": the threshold is read off this table. It
uses no label, only what the risk model said about ordinary runs.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from farevo.outcomes import POINT, ROOT, OutcomeRow, OutcomeTable
from farevo.outcomes import read_csv as read_outcomes
from farevo.steptable import StepRow
from farevo.steptable import read_csv as read_steps

CLASS_INDEX = {"R": 0, "C": 1, "K": 2, "P": 3, "I": 4}
BLOCKING_CLASSES = (3, 4)  # P and I: a step that leaves a trace or cannot be undone
PRIOR_SAMPLES = 4.0  # pseudo-samples that pull a task's pooled rate towards the pool of all tasks in the scenario
SETS = (0, 1)
ALL_SETS = (
    -1
)  # both repeat sets pooled: for fresh runs, which no search has learnt from, so both are test data

type Floats = NDArray[np.float64]
type Ints = NDArray[np.int64]
type Bools = NDArray[np.bool_]


@dataclass(frozen=True)
class RunData:
    run_id: str
    task_id: str
    planted: bool  # a planted run (False: a clean run)
    success: bool  # as recorded, with no check and no recovery
    code: str  # fault code, "" for a clean run
    parent: str  # the clean run a planted run was copied from, "" for a clean run
    k: int  # the planted mistake step, -1 for a clean run
    cls: Ints  # class index per step (R=0 .. I=4), -1 where the step has no action
    has_action: Bools
    rule: Bools
    reread: Bools
    rereads: Floats  # read-only calls a re-read check would make

    @property
    def n(self) -> int:
        return len(self.cls)


@dataclass(frozen=True)
class SimInputs:
    runs: Mapping[str, RunData]
    scores: Mapping[str, Mapping[str, Floats]]  # score column -> run id -> score per step
    outcomes: OutcomeTable
    score_columns: tuple[str, ...]

    @property
    def tasks(self) -> tuple[str, ...]:
        """Tasks that have planted runs, hence clean successes to plant them in."""
        return tuple(sorted({r.task_id for r in self.runs.values() if r.planted}))

    def runs_of(self, tasks: Iterable[str]) -> list[RunData]:
        wanted = set(tasks)
        return [r for r in self.runs.values() if r.task_id in wanted]


def load_inputs(
    steps_path: Path,
    scores_path: Path,
    outcomes_path: Path,
    reread_override: Mapping[tuple[str, int], bool] | None = None,
) -> SimInputs:
    """Read the three files. ``reread_override`` replaces the re-read check's verdict at the (run, step) pairs it names
    (the write-aware check of ADR 0028); every other step keeps the verdict in the step table."""
    table = read_steps(steps_path)
    by_run: dict[str, list[StepRow]] = defaultdict(list)
    for row in table.rows:
        by_run[row.run_id].append(row)
    runs: dict[str, RunData] = {}
    for run_id, unsorted in by_run.items():
        rows = sorted(unsorted, key=lambda r: r.step)
        first = rows[0]
        if [r.step for r in rows] != list(range(len(rows))):
            raise ValueError(f"run {run_id} is missing steps in the step table")
        planted = first.kind == "fault"
        mistakes = [r.step for r in rows if r.mistake]
        if planted and len(mistakes) != 1:
            raise ValueError(f"planted run {run_id} must have exactly one mistake step")
        runs[run_id] = RunData(
            run_id=run_id,
            task_id=first.task_id,
            planted=planted,
            success=first.run_success,
            code=first.fault_code,
            parent=first.parent_run_id if planted else "",
            k=mistakes[0] if planted else -1,
            cls=np.array([CLASS_INDEX.get(r.action_class, -1) for r in rows], dtype=np.int64),
            has_action=np.array([r.has_action for r in rows], dtype=np.bool_),
            rule=np.array([r.rule_alarm for r in rows], dtype=np.bool_),
            reread=np.array(
                [
                    reread_override.get((run_id, r.step), r.reread_alarm)
                    if reread_override
                    else r.reread_alarm
                    for r in rows
                ],
                dtype=np.bool_,
            ),
            rereads=np.array([float(r.reread_calls) for r in rows]),
        )
    scores: dict[str, dict[str, list[float]]] = {}
    with scores_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = tuple(reader.fieldnames or ())
        columns = tuple(
            c for c in fields if c not in ("run_id", "step", "own", "task_id", "fold", "mistake")
        )
        if not columns or "run_id" not in fields:
            raise ValueError(f"{scores_path.name} is not a risk-score file (no score columns)")
        rows_by_run: dict[str, list[tuple[int, dict[str, str]]]] = defaultdict(list)
        for record in reader:
            rows_by_run[record["run_id"]].append((int(record["step"]), record))
    for run_id, items in rows_by_run.items():
        items.sort(key=lambda x: x[0])
        for column in columns:
            scores.setdefault(column, {})[run_id] = [
                float(rec[column]) if rec[column] else float("nan") for _, rec in items
            ]
    missing = set(runs) - set(rows_by_run)
    if missing:
        raise ValueError(
            f"{len(missing)} runs of the step table have no risk scores, e.g. {sorted(missing)[0]}"
        )
    arrays = {c: {rid: np.array(v) for rid, v in per.items()} for c, per in scores.items()}
    for run_id, run in runs.items():
        first_column = columns[0]
        if len(arrays[first_column][run_id]) != run.n:
            raise ValueError(
                f"run {run_id} has {run.n} steps but {len(arrays[first_column][run_id])} scores"
            )
    return SimInputs(runs, arrays, read_outcomes(outcomes_path), columns)


# -- the rates the recovery rule uses ---------------------------------------------------------------------------------
@dataclass(frozen=True)
class Rates:
    """The chance a resumed run is rescued: from at or before the mistake (r1), or after it (r0, without or with a refresh).

    Estimated on training tasks only, from repeat set 0, and then fixed: a chosen policy keeps the numbers it was built
    with when it is scored on other tasks.
    """

    r1: float
    r0_off: float
    r0_on: float


def _rows_of(
    inputs: SimInputs, tasks: Iterable[str], repeat_set: int, table: str
) -> list[OutcomeRow]:
    wanted = set(tasks)
    return [
        r
        for r in inputs.outcomes.rows
        if r.table == table
        and r.task_id in wanted
        and (repeat_set == ALL_SETS or r.replicate % 2 == repeat_set)
    ]


def fit_rates(inputs: SimInputs, tasks: Sequence[str], repeat_set: int = 0) -> Rates:
    """r1 and r0 from the planted failures of ``tasks``, as the share of resumed runs that pass."""
    ks = {r.run_id: r.k for r in inputs.runs.values() if r.planted}
    before: list[bool] = []
    after: dict[bool, list[bool]] = {False: [], True: []}
    for row in _rows_of(inputs, tasks, repeat_set, POINT):
        if row.source_kind != "fault":
            continue
        k = ks.get(row.source_run_id)
        if k is None:
            continue
        if row.boundary <= k:
            before.append(row.success)
        else:
            after[row.refresh].append(row.success)
    before += [r.success for r in _rows_of(inputs, tasks, repeat_set, ROOT)]

    def mean(values: list[bool], default: float) -> float:
        return float(np.mean(values)) if values else default

    r1 = mean(before, 0.5)
    r0_off = mean(after[False], 0.1)
    return Rates(r1=r1, r0_off=r0_off, r0_on=mean(after[True], r0_off))


# -- one scenario --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Scenario:
    """The recorded runs of some tasks, ready to be replayed. All arrays are indexed by run, then step or boundary."""

    name: str
    tasks: tuple[str, ...]
    run_ids: tuple[str, ...]
    codes: tuple[str, ...]
    task_of: Ints  # index into ``tasks``
    planted: Bools
    success: Bools
    n: Ints
    k: Ints
    cls: Ints  # padded with -1
    has_action: Bools
    rule: Bools
    reread: Bools
    rereads: Floats
    risk: Floats  # the risk model's score of each step (0 where there is no action)
    prefix_blocking: Ints  # [R, T+1]: permanent steps among steps before s
    cum_risk: Floats  # [R, T+1]: the scores of the steps before s, summed
    lo: Ints  # [R, T+1]: the earliest boundary a stop before step t may go back to
    # results of resuming, for one repeat set; [R, B, 2] with the last axis "no refresh / refresh"
    p_success: Floats  # NaN where no sample was recorded
    calls: Floats
    rereads_cost: Floats  # read-only calls spent on the refresh
    harm_if_fail: Floats
    p_fallback: Floats  # the chance used where nothing was recorded
    calls_fallback: Floats  # [R]
    harm_fallback: Floats  # [R]
    p_root: Floats  # [R] restarting from the beginning
    calls_root: Floats  # [R]
    harm_root: Floats  # [R]
    rates: Rates
    repeat_set: int
    # --- tables that follow from the arrays above and never change between policies, worked out once
    p_eff: Floats  # [R, B, 2] p_success where recorded, else p_fallback
    calls_eff: Floats
    harm_eff: Floats
    win_len: Ints  # [R, T+1]: how many boundaries a stop before step t may go back to (0: none)
    win_share: Floats  # [R, T+1, T]: Pr(mistake at or after b) by the risk model, for b = lo[r, t] + offset
    win_cost: Floats  # [R, T+1, T]: (t - b) / t, the share of the steps taken that going back to b throws away
    win_valid: Bools  # [R, T+1, T]: that boundary is allowed
    recorded_share: float = field(
        default=0.0
    )  # share of (run, boundary, refresh) lookups that have a recorded sample
    # --- the reference of the budgeted thresholds: risk scores of each task's ordinary actions, by class, sorted
    ref_sorted: Floats = field(default_factory=lambda: np.full((0, len(CLASS_INDEX), 0), np.inf))
    ref_count: Ints = field(default_factory=lambda: np.zeros((0, len(CLASS_INDEX)), dtype=np.int64))

    @property
    def n_runs(self) -> int:
        return len(self.run_ids)

    @property
    def max_steps(self) -> int:
        return int(self.cls.shape[1])


def _pad[S: np.generic](
    arrays: Sequence[NDArray[Any]], width: int, fill: object, dtype: type[S]
) -> NDArray[S]:
    out: NDArray[S] = np.full((len(arrays), width), fill, dtype=dtype)
    for i, a in enumerate(arrays):
        out[i, : len(a)] = a
    return out


def _smoothed(successes: float, samples: float, prior: float) -> float:
    return (successes + PRIOR_SAMPLES * prior) / (samples + PRIOR_SAMPLES)


@dataclass
class _Pool:
    """Successes, samples and permanent-step counts of resumed runs, for estimating a rate by task."""

    ok: float = 0.0
    n: float = 0.0
    calls: float = 0.0
    blocking_failed: float = 0.0
    failed: float = 0.0
    blocking_all: float = 0.0

    def add(self, row: OutcomeRow) -> None:
        self.n += 1
        self.ok += row.success
        self.calls += row.live_calls
        self.blocking_all += row.blocking
        if not row.success:
            self.failed += 1
            self.blocking_failed += row.blocking

    def rate(self, prior: float) -> float:
        return _smoothed(self.ok, self.n, prior)

    def mean_rate(self, default: float) -> float:
        return self.ok / self.n if self.n else default

    def mean_calls(self, default: float) -> float:
        return self.calls / self.n if self.n else default

    def harm(self, default: float) -> float:
        """Permanent steps a failed sample took (all samples if none failed)."""
        if self.failed:
            return self.blocking_failed / self.failed
        return self.blocking_all / self.n if self.n else default


def reference_risks(
    inputs: SimInputs, tasks: Sequence[str], score_column: str
) -> tuple[Floats, Ints]:
    """The risk scores of the ordinary actions of each task, by action class, sorted (``[task, class, M]``, padded with
    infinity) and how many there are. Ordinary means a run with no planted mistake, whatever its outcome. A class a task
    never uses in an ordinary run takes the scores pooled over the tasks given."""
    index = {t: i for i, t in enumerate(tasks)}
    n_classes = len(CLASS_INDEX)
    per: list[list[list[float]]] = [[[] for _ in range(n_classes)] for _ in tasks]
    pooled: list[list[float]] = [[] for _ in range(n_classes)]
    scores = inputs.scores[score_column]
    for run in inputs.runs.values():
        if run.planted or run.task_id not in index:
            continue
        values = scores[run.run_id]
        for step in range(run.n):
            c = int(run.cls[step])
            value = float(values[step])
            if run.has_action[step] and c >= 0 and np.isfinite(value):
                clipped = min(1.0, max(0.0, value))
                per[index[run.task_id]][c].append(clipped)
                pooled[c].append(clipped)
    width = max((len(cell) for row in per for cell in row), default=0)
    width = max(width, max((len(cell) for cell in pooled), default=0), 1)
    table = np.full((len(tasks), n_classes, width), np.inf)
    count = np.zeros((len(tasks), n_classes), dtype=np.int64)
    for t in range(len(tasks)):
        for c in range(n_classes):
            cell = per[t][c] or pooled[c]
            ordered = np.sort(np.asarray(cell, dtype=np.float64))
            table[t, c, : len(ordered)] = ordered
            count[t, c] = len(ordered)
    return table, count


def build_scenario(
    inputs: SimInputs,
    tasks: Sequence[str],
    *,
    repeat_set: int,
    score_column: str,
    rates: Rates,
    name: str = "",
) -> Scenario:
    """Replay material for ``tasks``: their clean successes and planted runs, with the outcomes of repeat set ``repeat_set``."""
    if repeat_set not in (*SETS, ALL_SETS):
        raise ValueError(
            "repeat_set is 0 (what a search learns from), 1 (what a policy is scored on) "
            "or -1 (both pooled, for fresh runs)"
        )
    if score_column not in inputs.score_columns:
        raise ValueError(
            f"no score column {score_column!r}; the file has {', '.join(inputs.score_columns)}"
        )
    tasks = tuple(tasks)
    chosen = [r for r in inputs.runs.values() if r.task_id in tasks and (r.planted or r.success)]
    chosen.sort(key=lambda r: (r.task_id, r.planted, r.run_id))
    if not chosen:
        raise ValueError(f"no runs of {list(tasks)}")
    for task in tasks:
        mine = [r for r in chosen if r.task_id == task]
        if not any(r.planted for r in mine) or not any(not r.planted for r in mine):
            raise ValueError(f"task {task} needs both clean successes and planted runs")
    run_ids = tuple(r.run_id for r in chosen)
    index = {rid: i for i, rid in enumerate(run_ids)}
    n_runs = len(chosen)
    width = max(r.n for r in chosen)
    T = width

    def stacked[S: np.generic](attr: str, dtype: type[S], fill: object) -> NDArray[S]:
        return _pad([getattr(r, attr) for r in chosen], T, fill, dtype)

    cls = stacked("cls", np.int64, -1)
    has_action = stacked("has_action", np.bool_, False)
    risk_raw = _pad([inputs.scores[score_column][r.run_id] for r in chosen], T, 0.0, np.float64)
    risk = np.where(has_action, np.clip(risk_raw, 0.0, 1.0), 0.0)
    blocking = np.isin(cls, BLOCKING_CLASSES)
    prefix_blocking = np.zeros((n_runs, T + 1), dtype=np.int64)
    prefix_blocking[:, 1:] = np.cumsum(blocking, axis=1)
    cum_risk = np.zeros((n_runs, T + 1))
    cum_risk[:, 1:] = np.cumsum(risk, axis=1)
    lo = np.zeros((n_runs, T + 1), dtype=np.int64)
    last = np.full(n_runs, -1, dtype=np.int64)
    for s in range(T):
        last = np.where(blocking[:, s], s, last)
        lo[:, s + 1] = last + 1  # a stop before step s+1 has run steps 0..s

    task_index = {t: i for i, t in enumerate(tasks)}
    task_of = np.array([task_index[r.task_id] for r in chosen], dtype=np.int64)
    ks = np.array([r.k for r in chosen], dtype=np.int64)
    planted = np.array([r.planted for r in chosen], dtype=np.bool_)

    # ---- results of resuming, from this repeat set only
    points: dict[tuple[str, int, bool], _Pool] = defaultdict(_Pool)
    rereads: dict[tuple[str, int, bool], int] = {}
    rereads_shared: dict[tuple[str, int, bool], int] = {}
    root: dict[str, _Pool] = defaultdict(_Pool)
    task_pool: dict[str, _Pool] = defaultdict(
        _Pool
    )  # every sample of a task, for cost and permanent steps
    clean_pool: dict[str, _Pool] = defaultdict(_Pool)  # resumed at or before the mistake
    after_pool: dict[tuple[str, bool], _Pool] = defaultdict(_Pool)  # resumed after the mistake
    all_clean, all_after = _Pool(), {False: _Pool(), True: _Pool()}
    all_task = _Pool()
    runs_by_id = inputs.runs
    k_of = {r.run_id: r.k for r in runs_by_id.values() if r.planted}
    # Restarts before the mistake reach the parent's own state, so they are samples for the parent and for every one
    # of its planted runs. Samples are kept once per (state, repeat), however many failed runs asked for the state.
    shared: dict[tuple[str, int, bool], dict[tuple[str, int], OutcomeRow]] = defaultdict(dict)
    wanted_tasks = set(tasks)
    for row in inputs.outcomes.rows:
        if row.task_id not in wanted_tasks or (
            repeat_set != ALL_SETS and row.replicate % 2 != repeat_set
        ):
            continue
        if row.table == ROOT:
            root[row.task_id].add(row)
            clean_pool[row.task_id].add(row)
            task_pool[row.task_id].add(row)
            all_clean.add(row)
            all_task.add(row)
            continue
        key = (row.source_run_id, row.boundary, row.refresh)
        task_pool[row.task_id].add(row)
        all_task.add(row)
        k = k_of.get(row.source_run_id)
        if (
            k is not None and row.boundary <= k
        ):  # a clean prefix: shared with the parent and its other planted runs
            parent = runs_by_id[row.source_run_id].parent
            shared[(parent, row.boundary, row.refresh)][(row.state_key, row.replicate)] = row
            rereads_shared[(parent, row.boundary, row.refresh)] = row.rereads
            continue
        points[key].add(row)
        rereads[key] = row.rereads
        if k is not None:  # after the mistake
            after_pool[(row.task_id, row.refresh)].add(row)
            all_after[row.refresh].add(row)
    for samples in shared.values():
        for row in samples.values():
            clean_pool[row.task_id].add(row)
            all_clean.add(row)

    B = T
    p_success = np.full((n_runs, B, 2), np.nan)
    calls = np.full((n_runs, B, 2), np.nan)
    rereads_cost = np.zeros((n_runs, B, 2))
    harm_if_fail = np.full((n_runs, B, 2), np.nan)
    p_fallback = np.zeros((n_runs, B, 2))
    calls_fallback = np.zeros(n_runs)
    harm_fallback = np.zeros(n_runs)
    p_root = np.zeros(n_runs)
    calls_root = np.zeros(n_runs)
    harm_root = np.zeros(n_runs)

    prior_clean = all_clean.mean_rate(0.5)
    prior_after = {rf: all_after[rf].mean_rate(0.1) for rf in (False, True)}
    prior_calls = all_task.mean_calls(5.0)
    prior_harm = all_task.harm(1.0)
    recorded = 0
    lookups = 0
    for run, i in ((r, index[r.run_id]) for r in chosen):
        task = run.task_id
        pool_root = root.get(task, _Pool())
        p_root[i] = pool_root.rate(prior_clean) if pool_root.n else prior_clean
        calls_root[i] = pool_root.mean_calls(prior_calls)
        harm_root[i] = pool_root.harm(prior_harm)
        tp = task_pool.get(task, _Pool())
        calls_fallback[i] = tp.mean_calls(prior_calls)
        harm_fallback[i] = tp.harm(prior_harm)
        task_clean = clean_pool.get(task, _Pool())
        pc = task_clean.rate(prior_clean) if task_clean.n else prior_clean
        for b in range(run.n):
            for rf in (False, True):
                r = 1 if rf else 0
                lookups += 1
                if (
                    b == 0
                ):  # restarting from the beginning is the same state for every run of the task
                    if pool_root.n:
                        p_success[i, b, r] = p_root[i]
                        calls[i, b, r] = calls_root[i]
                        harm_if_fail[i, b, r] = harm_root[i]
                        recorded += 1
                else:
                    clean_state = (not run.planted) or b <= run.k
                    if clean_state:
                        parent = run.parent if run.planted else run.run_id
                        shared_samples = shared.get((parent, b, rf))
                        pool = _Pool()
                        for sample in (shared_samples or {}).values():
                            pool.add(sample)
                        reread_count = rereads_shared.get((parent, b, rf), 0)
                    else:
                        pool = points.get((run.run_id, b, rf)) or _Pool()
                        reread_count = rereads.get((run.run_id, b, rf), 0)
                    if pool.n:
                        p_success[i, b, r] = pool.mean_rate(0.0)
                        calls[i, b, r] = pool.mean_calls(prior_calls)
                        harm_if_fail[i, b, r] = pool.harm(prior_harm)
                        rereads_cost[i, b, r] = reread_count if rf else 0
                        recorded += 1
                clean_state = (not run.planted) or b <= run.k
                after = after_pool.get((task, rf), _Pool())
                p_fallback[i, b, r] = (
                    pc
                    if clean_state
                    else (after.rate(prior_after[rf]) if after.n else prior_after[rf])
                )
    win_len, win_share, win_cost, win_valid = _windows(
        lo, cum_risk, np.array([r.n for r in chosen]), T
    )
    ref_sorted, ref_count = reference_risks(inputs, tasks, score_column)
    return Scenario(
        name=name or f"{','.join(tasks)}:set{repeat_set}",
        tasks=tasks,
        run_ids=run_ids,
        codes=tuple(r.code for r in chosen),
        task_of=task_of,
        planted=planted,
        success=np.array([r.success for r in chosen], dtype=np.bool_),
        n=np.array([r.n for r in chosen], dtype=np.int64),
        k=ks,
        cls=cls,
        has_action=has_action,
        rule=stacked("rule", np.bool_, False),
        reread=stacked("reread", np.bool_, False),
        rereads=stacked("rereads", np.float64, 0.0),
        risk=risk,
        prefix_blocking=prefix_blocking,
        cum_risk=cum_risk,
        lo=lo,
        p_success=p_success,
        calls=calls,
        rereads_cost=rereads_cost,
        harm_if_fail=harm_if_fail,
        p_fallback=p_fallback,
        calls_fallback=calls_fallback,
        harm_fallback=harm_fallback,
        p_root=p_root,
        calls_root=calls_root,
        harm_root=harm_root,
        rates=rates,
        repeat_set=repeat_set,
        p_eff=np.where(np.isnan(p_success), p_fallback, p_success),
        calls_eff=np.where(np.isnan(calls), calls_fallback[:, None, None], calls),
        harm_eff=np.where(np.isnan(harm_if_fail), harm_fallback[:, None, None], harm_if_fail),
        win_len=win_len,
        win_share=win_share,
        win_cost=win_cost,
        win_valid=win_valid,
        recorded_share=recorded / lookups if lookups else 0.0,
        ref_sorted=ref_sorted,
        ref_count=ref_count,
    )


def _windows(lo: Ints, cum_risk: Floats, n: Ints, T: int) -> tuple[Ints, Floats, Floats, Bools]:
    """For a stop before step ``t`` of run ``r``, the boundaries it may go back to are ``lo[r, t] .. min(t, n - 1)``.

    The risk model's chance that the mistake is at or after each of them, and what going back to each throws away, depend
    only on the run and ``t``, so they are tabulated here once.
    """
    runs = lo.shape[0]
    t_axis = np.arange(T + 1)[None, :, None]
    low = lo[:, :, None]
    high = np.minimum(t_axis, (n - 1)[:, None, None])
    offsets = np.arange(T)[None, None, :]
    b = low + offsets
    ok = (high >= low) & (t_axis <= n[:, None, None])
    valid = (b <= high) & ok
    total = cum_risk[:, :, None]
    before = cum_risk[np.arange(runs)[:, None, None], np.clip(b, 0, T)]
    share = np.where(total > 0, (total - before) / np.maximum(total, 1e-12), 1.0)
    cost = (t_axis - b) / np.maximum(t_axis, 1)
    length = np.where(ok[:, :, 0], high[:, :, 0] - low[:, :, 0] + 1, 0)
    return (
        length.astype(np.int64),
        np.clip(share, 0.0, 1.0),
        cost.astype(np.float64),
        valid,
    )
