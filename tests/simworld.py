"""Small synthetic worlds for the simulator's tests: recorded runs, scores and resume samples with a known structure.

Each task has clean successes ("parents"), and each parent has planted children: a child copies the parent's steps up to
a mistake step ``k`` and carries on; about half of them fail. Every failed child has restarts at every boundary, twice
(repeat 0 and repeat 1). The classes, verdicts and scores are random but reproducible, and some steps are permanent.
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from farevo.outcomes import OutcomeRow, OutcomeTable
from farevo.outcomes import write_csv as write_outcomes
from farevo.simdata import RunData as Run
from farevo.simdata import SimInputs, build_scenario, fit_rates
from farevo.steptable import StepRow, StepTable
from farevo.steptable import write_csv as write_steps

CLASSES = np.array([0, 0, 0, 1, 1, 2, 3, 4])  # reads are common, permanent steps rarer


def _run(
    rng: np.random.Generator,
    run_id: str,
    task: str,
    n: int,
    *,
    planted: bool,
    parent: str,
    k: int,
    success: bool,
    base: dict[str, np.ndarray] | None,
) -> tuple[Run, np.ndarray]:
    """A run; a planted run copies ``base`` (its parent's arrays) before step ``k``."""
    cls = rng.choice(CLASSES, n)
    cls[-1] = 0  # the last step is the final answer, a read
    has_action = rng.random(n) > 0.05
    rule = rng.random(n) < 0.15
    reread = rng.random(n) < 0.3
    rereads = rng.integers(0, 6, n).astype(float)
    scores = np.clip(rng.random(n) * 0.3, 0, 1)
    if base is not None:
        for name, array in (
            ("cls", cls),
            ("has_action", has_action),
            ("rule", rule),
            ("reread", reread),
            ("rereads", rereads),
            ("scores", scores),
        ):
            m = min(k, len(base[name]), n)
            array[:m] = base[name][:m]
    if planted:
        scores[k] = min(1.0, scores[k] + 0.4)  # the model sees something at the mistake
    run = Run(
        run_id=run_id,
        task_id=task,
        planted=planted,
        success=success,
        code="R1" if planted else "",
        parent=parent,
        k=k if planted else -1,
        cls=cls.astype(np.int64),
        has_action=has_action,
        rule=rule,
        reread=reread,
        rereads=rereads,
    )
    return run, scores


def make_inputs(
    seed: int = 1, tasks: int = 3, parents: int = 4, children: int = 3
) -> tuple[SimInputs, list[str]]:
    rng = np.random.default_rng(seed)
    runs: dict[str, Run] = {}
    scores: dict[str, dict[str, np.ndarray]] = {"gbt_fold1": {}, "position_fold1": {}}
    rows: list[OutcomeRow] = []
    made: set[tuple[str, int]] = (
        set()
    )  # a shared state's samples are recorded once, however many runs asked for it
    names: list[str] = []
    for t in range(tasks):
        task = f"task{t}"
        names.append(task)
        for rep in range(8):  # restarts from the beginning are samples of the clean runs
            rows.append(
                OutcomeRow(
                    "root",
                    task,
                    "",
                    "",
                    0,
                    False,
                    0,
                    f"root-{task}",
                    rep,
                    bool(rng.random() < 0.6),
                    int(rng.integers(6, 12)),
                    int(rng.integers(0, 3)),
                )
            )
        for p in range(parents):
            n = int(rng.integers(7, 12))
            pid = f"{task}-clean{p}"
            parent, parent_scores = _run(
                rng, pid, task, n, planted=False, parent="", k=-1, success=True, base=None
            )
            runs[pid] = parent
            scores["gbt_fold1"][pid] = parent_scores
            scores["position_fold1"][pid] = np.clip(np.linspace(0.05, 0.2, n), 0, 1)
            base = {
                "cls": parent.cls,
                "has_action": parent.has_action,
                "rule": parent.rule,
                "reread": parent.reread,
                "rereads": parent.rereads,
                "scores": parent_scores,
            }
            for c in range(children):
                cid = f"{task}-fault{p}-{c}"
                k = int(rng.integers(1, n - 2))
                failed = bool(rng.random() < 0.55)
                child, child_scores = _run(
                    rng, cid, task, n, planted=True, parent=pid, k=k, success=not failed, base=base
                )
                runs[cid] = child
                scores["gbt_fold1"][cid] = child_scores
                scores["position_fold1"][cid] = scores["position_fold1"][pid]
                if not failed:
                    continue
                for b in range(1, n):
                    for refresh in (False, True):
                        key = f"{cid}-{b}-{int(refresh)}" if b > k else f"{pid}-{b}-{int(refresh)}"
                        for replicate in (0, 1):
                            if (key, replicate) in made:
                                continue
                            made.add((key, replicate))
                            rows.append(
                                OutcomeRow(
                                    "point",
                                    task,
                                    cid,
                                    "fault",
                                    b,
                                    refresh,
                                    int(rng.integers(0, 6)) if refresh else 0,
                                    key,
                                    replicate,
                                    bool(rng.random() < (0.6 if b <= k else 0.2)),
                                    int(rng.integers(3, 9)),
                                    int(rng.integers(0, 3)),
                                )
                            )
    inputs = SimInputs(
        runs=runs,
        scores=scores,
        outcomes=OutcomeTable(tuple(rows)),
        score_columns=("gbt_fold1", "position_fold1"),
    )
    return inputs, names


def make_scenario(seed: int = 1, repeat_set: int = 0, **sizes: int):  # type: ignore[no-untyped-def]
    inputs, names = make_inputs(seed, **sizes)
    rates = fit_rates(inputs, names, 0)
    return (
        inputs,
        names,
        build_scenario(inputs, names, repeat_set=repeat_set, score_column="gbt_fold1", rates=rates),
    )


def two_fold_inputs(seed: int = 3) -> tuple[SimInputs, dict[int, tuple[str, ...]]]:
    """Four tasks in two folds of two held-out tasks each, with the score columns phase 2 would have written."""
    inputs, names = make_inputs(seed, tasks=4, parents=4, children=3)
    scores = dict(inputs.scores)
    scores["gbt_fold2"], scores["position_fold2"] = scores["gbt_fold1"], scores["position_fold1"]
    columns = (*inputs.score_columns, "gbt_fold2", "position_fold2")
    folds: dict[int, tuple[str, ...]] = {1: (names[0], names[1]), 2: (names[2], names[3])}
    return replace(inputs, scores=scores, score_columns=columns), folds


def write_files(
    inputs: SimInputs, folds: dict[int, tuple[str, ...]], directory: Path
) -> tuple[Path, Path, Path]:
    """The three files the simulator reads (steps, risk scores, outcomes), written from an in-memory world."""
    directory.mkdir(parents=True, exist_ok=True)
    fold_of = {task: fold for fold, tasks in folds.items() for task in tasks}
    rows = []
    for run in inputs.runs.values():
        for s in range(run.n):
            rows.append(
                StepRow(
                    run_id=run.run_id,
                    task_id=run.task_id,
                    kind="fault" if run.planted else "clean",
                    parent_run_id=run.parent,
                    fault_code=run.code,
                    step=s,
                    own=True,
                    has_action=bool(run.has_action[s]),
                    action_class="" if run.cls[s] < 0 else "RCKPI"[int(run.cls[s])],
                    mistake=bool(run.planted and s == run.k),
                    post_mistake=bool(run.planted and s > run.k),
                    run_success=run.success,
                    run_steps=run.n,
                    rule_alarm=bool(run.rule[s]),
                    rule_reasons="",
                    reread_alarm=bool(run.reread[s]),
                    reread_calls=int(run.rereads[s]),
                    reread_changed=0,
                    features=(),
                )
            )
    steps = directory / "steps.csv"
    write_steps(StepTable(tuple(rows), feature_names=()), steps)
    scores = directory / "risk-scores.csv"
    columns = list(inputs.score_columns)
    with scores.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["run_id", "step", "own", "task_id", "fold", "mistake", *columns])
        for run in inputs.runs.values():
            for s in range(run.n):
                writer.writerow(
                    [
                        run.run_id,
                        s,
                        1,
                        run.task_id,
                        fold_of.get(run.task_id, ""),
                        int(run.planted and s == run.k),
                        *(f"{inputs.scores[c][run.run_id][s]:.8f}" for c in columns),
                    ]
                )
    outcomes = directory / "outcomes.csv"
    write_outcomes(inputs.outcomes, outcomes)
    return steps, scores, outcomes
