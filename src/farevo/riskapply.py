"""Scoring runs the risk model has never seen: the risk half of the confirmation of ADR 0027.

``farevo risk`` holds whole tasks out, which answers "does the model carry to a task it has not met?". The fresh runs of
ADR 0027 are made of the same ten tasks, later and with another seed, so the question here is the other one: a model fitted
on **all** the recorded data (settings tuned and scores calibrated with whole tasks held out inside it, exactly as in
``farevo risk``) is used on runs it never saw, as it would be in use. The fresh runs never touch the fit, the tuning or the
calibration.

The scores are written in the format the simulator reads, one column per model, so the fresh runs can be replayed against a
policy that was frozen without them. The report is the one of ``farevo risk``, with every fresh task counted as held out.

``cross_fit_within_tasks`` makes the same kind of score for the recorded runs themselves: each run is scored by a model that was
fitted on the other parent families (of every task, its own included), never on the run's own family. A policy that is searched
on these scores meets, in the search, scores of the kind it will meet on the fresh runs (ADR 0028, amendment 1h).
"""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
import platform
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from numpy.typing import NDArray

from farevo.config import farevo_source_hash, file_sha256
from farevo.risk import (
    MODEL_KINDS,
    Dataset,
    FoldFit,
    RiskModel,
    RiskSettings,
    fit_risk_model,
)
from farevo.riskeval import evaluate_checks, evaluate_risk, to_json
from farevo.riskreport import format_report, write_scores
from farevo.steptable import StepTable, read_csv


def fit_all(
    data: Dataset,
    settings: RiskSettings,
    models: Sequence[str] = MODEL_KINDS,
    say: Callable[[str], None] = print,
) -> dict[str, RiskModel]:
    """One model of each kind, fitted on every task of ``data`` that supplies planted mistakes."""
    train = data.pool
    if not (train & data.y).any():
        raise ValueError("the recorded data hold no planted mistake to learn from")
    fitted: dict[str, RiskModel] = {}
    for kind in models:
        say(f"  fitting {kind} on {int(train.sum())} steps of {len(data.fault_tasks)} tasks ...")
        fitted[kind] = fit_risk_model(
            kind, data.X[train], data.y[train], data.task[train], data.columns(kind), settings
        )
    return fitted


MODELS_FILE = "risk-models.pkl"
SEAL_FILE = "risk-model.json"
SEAL_KIND = "farevo-risk-model"


def fit_and_save(
    train_steps: Path,
    out_dir: Path,
    settings: RiskSettings,
    models: Sequence[str] = MODEL_KINDS,
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Fit the risk models on every recorded task and keep them as files, so that the model the fresh runs are scored with
    exists, and has a hash, before the fresh runs are opened (ADR 0027, section 4). Fresh runs never touch this fit.

    Writes ``risk-models.pkl`` (the fitted models) and ``risk-model.json`` (its SHA-256, what it was fitted on, and the
    settings). The pickle is only ever read back after its hash has been checked against the one recorded at the freeze."""
    table: StepTable = read_csv(train_steps)
    data = Dataset.from_table(table)
    fitted = fit_all(data, settings, models, say)
    blob = pickle.dumps(
        {
            "models": fitted,
            "features": list(table.feature_names),
            "trained_tasks": list(data.fault_tasks),
        },
        protocol=4,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / MODELS_FILE).write_bytes(blob)
    seal: dict[str, Any] = {
        "kind": SEAL_KIND,
        "version": 1,
        "models_file": MODELS_FILE,
        "models_sha256": hashlib.sha256(blob).hexdigest(),
        "train_steps_file": train_steps.name,
        "train_steps_sha256": file_sha256(train_steps),
        "farevo_code_hash": farevo_source_hash(),
        "models": list(models),
        "seed": settings.seed,
        "tuned": settings.tune,
        "calibration": settings.calibration,
        "inner_folds": settings.inner_folds,
        "trained_tasks": list(data.fault_tasks),
        "params": {kind: dict(model.params) for kind, model in fitted.items()},
        "features": list(table.feature_names),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
    }
    (out_dir / SEAL_FILE).write_text(
        json.dumps(seal, indent=1, default=str) + "\n", encoding="utf-8"
    )
    return seal


def load_models(
    path: Path, expect_sha256: str
) -> tuple[dict[str, RiskModel], list[str], list[str]]:
    """The fitted models of ``fit_and_save``: refused unless the file's SHA-256 is the one that was written down at the
    freeze (a pickle is never opened before that check). Returns the models, the features and the tasks they were fitted on."""
    blob = path.read_bytes()
    actual = hashlib.sha256(blob).hexdigest()
    if actual != expect_sha256.strip().lower():
        raise ValueError(
            f"{path.name} has the hash {actual}, not the {expect_sha256.strip().lower()} that was written down at the freeze"
        )
    loaded = pickle.loads(blob)  # our own file, and its hash was checked above
    return dict(loaded["models"]), list(loaded["features"]), list(loaded["trained_tasks"])


def score_new(
    models: Mapping[str, RiskModel], new: Dataset, trained_on: Sequence[str]
) -> dict[str, list[FoldFit]]:
    """Every row of ``new`` scored by each model, as one fold that holds out every task of ``new``.

    A planted run's first steps are copies of its parent's, so they carry the parent's score (``canon``), as in ``farevo risk``.
    """
    own = new.canon == np.arange(len(new.canon))
    held_out = tuple(sorted({str(t) for t in new.task[new.pool]}))
    fits: dict[str, list[FoldFit]] = {}
    for kind, model in models.items():
        raw = np.zeros(len(new.y))
        raw[own] = model.predict(new.X[own])
        fits[kind] = [FoldFit(held_out, model, raw[new.canon])]
    unseen = sorted(set(held_out) - set(trained_on))
    if unseen:  # allowed (a new task) but worth saying: the report then reads as a new-task result
        fits_note = ", ".join(unseen)
        print(f"  note: {fits_note} did not appear in the data the models were fitted on")
    return fits


def run_apply(
    train_steps: Path,
    new_steps: Path,
    out_dir: Path,
    settings: RiskSettings,
    *,
    draws: int = 1000,
    models: Sequence[str] = MODEL_KINDS,
    say: Callable[[str], None] = print,
    models_file: Path | None = None,
    models_sha256: str | None = None,
) -> dict[str, Any]:
    """Fit on ``train_steps`` (or load the sealed models of ``farevo risk-fit``), score ``new_steps``, write
    ``risk-scores.csv``, ``risk-results.json`` and ``risk-report.md``."""
    train_table: StepTable = read_csv(train_steps)
    new_table: StepTable = read_csv(new_steps)
    if train_table.feature_names != new_table.feature_names:
        raise ValueError(
            "the two step tables were made with different features; rebuild them with the same code"
        )
    train = Dataset.from_table(train_table)
    new = Dataset.from_table(new_table)
    say(
        f"{len(train_table.rows)} recorded step rows, {len(new_table.rows)} fresh step rows; "
        f"{int((new.pool & new.y).sum())} fresh planted mistakes on {len(new.fault_tasks)} tasks"
    )
    sealed = models_file is not None
    if models_file is not None:
        if models_sha256 is None:
            raise ValueError(
                "loading fitted models needs the hash that was written down at the freeze"
            )
        fitted, features, trained_tasks = load_models(models_file, models_sha256)
        if features != list(new_table.feature_names):
            raise ValueError(
                "the sealed models were fitted with other features than the fresh step table has"
            )
        say(
            f"loaded {len(fitted)} sealed model(s) from {models_file.name} (hash checked); nothing is refitted"
        )
    else:
        fitted = fit_all(train, settings, models, say)
        trained_tasks = list(train.fault_tasks)
    fits = score_new(fitted, new, trained_tasks)
    say(f"evaluating ({draws} bootstrap draws) ...")
    results = evaluate_risk(new, fits, settings, draws)
    results["checks"] = evaluate_checks(new_table)
    results["setup"] = {
        "kind": "sealed models fitted on all recorded tasks, applied to fresh runs"
        if sealed
        else "fitted on all recorded tasks, applied to fresh runs",
        "models_sha256": models_sha256 or "",
        "train_steps_file": train_steps.name,
        "train_steps_sha256": file_sha256(train_steps),
        "new_steps_file": new_steps.name,
        "new_steps_sha256": file_sha256(new_steps),
        "farevo_code_hash": farevo_source_hash(),
        "seed": settings.seed,
        "tuned": settings.tune,
        "calibration": settings.calibration,
        "inner_folds": settings.inner_folds,
        "bootstrap_draws": draws,
        "trained_tasks": trained_tasks,
        "applied_tasks": new.fault_tasks,
        "params": {kind: dict(model.params) for kind, model in fitted.items()},
        "features": list(new_table.feature_names),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "risk-results.json").write_text(to_json(results) + "\n", encoding="utf-8")
    (out_dir / "risk-report.md").write_text(
        _for_fresh_runs(format_report(results)), encoding="utf-8"
    )
    write_scores(new, fits, [tuple(new.fault_tasks)], out_dir / "risk-scores.csv")
    say(f"wrote {out_dir}")
    return results


def _for_fresh_runs(report: str) -> str:
    """The report of ``farevo risk`` says "tasks the model did not see"; here the tasks are the same and the runs are new."""
    report = report.replace(
        "# FAR-Evo risk model and checks", "# FAR-Evo risk model on fresh runs (ADR 0027)", 1
    )
    return report.replace(
        "Every figure below is for tasks the model did not see;",
        "Every figure below is for runs the model did not see (the tasks are the ones it was fitted on);",
        1,
    )


# -- new runs of known tasks, for the recorded runs --------------------------------------------------------------------------
CROSSFIT_FILE = "risk-crossfit.json"


def family_folds(data: Dataset, folds: int, seed: int) -> NDArray[np.intp]:
    """The fold of every row. The parent families of each task (a clean run and the planted runs copied from it) are dealt
    out at random over ``folds`` folds, so a family always falls in one fold and, when a task has at least ``folds`` families,
    every task is in every fold."""
    if folds < 2:
        raise ValueError("cross-fitting needs at least two folds")
    rng = np.random.default_rng(seed)
    fold_of: dict[str, int] = {}
    for task in sorted({str(t) for t in data.task}):
        families = sorted(
            {str(c) for c, t in zip(data.cluster, data.task, strict=True) if str(t) == task}
        )
        rng.shuffle(families)
        for i, family in enumerate(families):
            fold_of[family] = i % folds
    return np.array([fold_of[str(c)] for c in data.cluster], dtype=np.intp)


def cross_fit_within_tasks(
    data: Dataset,
    settings: RiskSettings,
    *,
    folds: int = 5,
    seed: int = 7,
    models: Sequence[str] = MODEL_KINDS,
    say: Callable[[str], None] = print,
) -> dict[str, list[FoldFit]]:
    """Every row scored by a model that never saw the row's parent family: the model of each fold is fitted on the other folds'
    families of **all** tasks, with its settings tuned and its scores calibrated exactly as in ``fit_all`` (whole tasks held
    out inside the training rows). The fit is the one the fresh runs get, on less data (all but 1/``folds`` of the families),
    applied to runs it never saw of tasks it knows.

    Returns, for each model, one ``FoldFit`` that holds every task out (the scores are what matters; its ``model`` is the last
    fold's), the form ``score_new`` returns, so the same report and score file are written."""
    fold = family_folds(data, folds, seed)
    own = data.canon == np.arange(len(data.canon))
    tasks = tuple(data.fault_tasks)
    if not (data.pool & data.y).any():
        raise ValueError("the recorded data hold no planted mistake to learn from")
    fits: dict[str, list[FoldFit]] = {}
    for kind in models:
        raw = np.zeros(len(data.y))
        last = None
        for f in range(folds):
            train = data.pool & (fold != f)
            held = own & (fold == f)
            say(
                f"  {kind}, fold {f + 1} of {folds}: fitting on {int(train.sum())} steps, scoring {int(held.sum())} rows ..."
            )
            last = fit_risk_model(
                kind, data.X[train], data.y[train], data.task[train], data.columns(kind), settings
            )
            raw[held] = last.predict(data.X[held])
        assert last is not None
        # a planted run's copied steps carry its parent's score; the parent's family is in one fold, so this is out-of-fold too
        fits[kind] = [FoldFit(tasks, last, raw[data.canon])]
    return fits


def run_crossfit(
    train_steps: Path,
    out_dir: Path,
    settings: RiskSettings,
    *,
    folds: int = 5,
    seed: int = 7,
    draws: int = 1000,
    models: Sequence[str] = MODEL_KINDS,
    primary_scores: Path | None = None,
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Score the recorded runs as new runs of known tasks (``cross_fit_within_tasks``) and write ``risk-scores.csv`` (the
    simulator's format), ``risk-results.json``, ``risk-report.md`` and ``risk-crossfit.json`` (what it was made from).

    With ``primary_scores`` (the leave-tasks-out score file of ``farevo risk``) it also writes ``risk-scores-search.csv``: that
    file with its model columns replaced by the cross-fitted ones and its fold columns left as they were, which is what a
    search needs when it runs the four fold searches (unseen tasks) and the final search (known tasks) in one folder."""
    table: StepTable = read_csv(train_steps)
    data = Dataset.from_table(table)
    say(
        f"{len(table.rows)} recorded step rows; {int((data.pool & data.y).sum())} planted mistakes on {len(data.fault_tasks)} tasks"
    )
    fits = cross_fit_within_tasks(data, settings, folds=folds, seed=seed, models=models, say=say)
    say(f"evaluating ({draws} bootstrap draws) ...")
    results = evaluate_risk(data, fits, settings, draws)
    results["checks"] = evaluate_checks(table)
    fold = family_folds(data, folds, seed)
    families = {str(c) for c in data.cluster}
    results["setup"] = {
        "kind": "recorded runs scored as new runs of known tasks: each run by models fitted on the other parent families",
        "folds": folds,
        "fold_seed": seed,
        "families": len(families),
        "rows_per_fold": [int((fold == f).sum()) for f in range(folds)],
        "train_steps_file": train_steps.name,
        "train_steps_sha256": file_sha256(train_steps),
        "farevo_code_hash": farevo_source_hash(),
        "seed": settings.seed,
        "tuned": settings.tune,
        "calibration": settings.calibration,
        "inner_folds": settings.inner_folds,
        "bootstrap_draws": draws,
        "tasks": list(data.fault_tasks),
        "features": list(table.feature_names),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "risk-results.json").write_text(to_json(results) + "\n", encoding="utf-8")
    (out_dir / "risk-report.md").write_text(
        _for_known_tasks(format_report(results)), encoding="utf-8"
    )
    write_scores(data, fits, [tuple(data.fault_tasks)], out_dir / "risk-scores.csv")
    made: dict[str, Any] = {
        **results["setup"],
        "scores_sha256": file_sha256(out_dir / "risk-scores.csv"),
    }
    if primary_scores is not None:
        search = out_dir / SEARCH_SCORES_FILE
        splice_scores(primary_scores, out_dir / "risk-scores.csv", search, tuple(fits))
        made |= {
            "primary_scores_file": primary_scores.name,
            "primary_scores_sha256": file_sha256(primary_scores),
            "search_scores_file": search.name,
            "search_scores_sha256": file_sha256(search),
            "replaced_columns": list(fits),
        }
    (out_dir / CROSSFIT_FILE).write_text(
        json.dumps(made, indent=1, default=str) + "\n", encoding="utf-8"
    )
    say(f"wrote {out_dir}")
    return results


SEARCH_SCORES_FILE = "risk-scores-search.csv"


def splice_scores(
    primary: Path, crossfit: Path, out: Path, kinds: Sequence[str] = MODEL_KINDS
) -> None:
    """``primary`` with the columns of ``kinds`` taken from ``crossfit`` (the same rows, in the same order) and every other
    column, the fold columns included, left as they are. Refuses files that do not describe the same steps."""
    with primary.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        header = list(reader.fieldnames or [])
        base = list(reader)
    with crossfit.open(newline="", encoding="utf-8") as file:
        other = list(csv.DictReader(file))
    missing = [k for k in kinds if k not in header]
    if missing:
        raise ValueError(f"{primary.name} has no column {', '.join(missing)} to replace")
    if len(base) != len(other) or any(
        (a["run_id"], a["step"], a["task_id"]) != (b["run_id"], b["step"], b["task_id"])
        for a, b in zip(base, other, strict=True)
    ):
        raise ValueError(f"{primary.name} and {crossfit.name} do not describe the same steps")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        for a, b in zip(base, other, strict=True):
            writer.writerow({**a, **{k: b[k] for k in kinds}})


def _for_known_tasks(report: str) -> str:
    """The report of ``farevo risk`` says "tasks the model did not see"; here the tasks are known and the runs are new."""
    report = report.replace(
        "# FAR-Evo risk model and checks",
        "# FAR-Evo risk model on new runs of known tasks (cross-fitted by parent family)",
        1,
    )
    return report.replace(
        "Every figure below is for tasks the model did not see;",
        "Every figure below is for runs the model did not see (their parent family was held out; the tasks are known to it);",
        1,
    )
