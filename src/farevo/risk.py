"""M3, the risk model: how likely the action an agent proposes is the planted mistake, from what a live system sees.

The label is "this step is the planted mistake" (the step the fault edits, or from which a memory fault starts). One score
per step serves two purposes in the proposal: a step whose risk reaches its class's threshold triggers a check, and a
failed run's scores, normalised over its steps, give the chance that each step was the mistake (the recovery rule's
``Pr(k)``).

Everything is fitted with whole tasks held out, as the proposal's protocol asks. The scores are calibrated on training
tasks only, with out-of-fold predictions, and a model never scores a task it was fitted on.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from farevo.config import DEFAULT_SEED
from farevo.features import POSITION_FEATURES
from farevo.steptable import StepTable

MODEL_KINDS: Final = ("position", "logistic", "gbt")
DEFAULT_FOLD_SIZES: Final = (
    3,
    3,
    2,
    2,
)  # ten tasks supply planted mistakes: leave three out, four times
EPS: Final = 1e-6

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]
Strs = NDArray[np.str_]
Ints = NDArray[np.intp]


@dataclass(frozen=True)
class RiskSettings:
    seed: int = DEFAULT_SEED
    tune: bool = True  # pick each model's settings by cross-validation inside the training tasks
    calibration: str = "sigmoid"  # sigmoid (Platt), isotonic or none
    inner_folds: int = 5
    fold_sizes: tuple[int, ...] = DEFAULT_FOLD_SIZES


# -- the data -----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Dataset:
    """The step table as arrays, with the rows that models learn from and are scored on picked out."""

    table: StepTable
    X: Floats  # one row per table row
    y: Bools  # the planted mistake's step
    task: Strs
    cluster: Strs  # the clean parent run: rows of one parent are not independent
    canon: Ints  # the row that holds a row's features: itself, or the parent's step a planted run copies
    pool: Bools  # own rows with an action, of successful clean runs and of planted runs

    @classmethod
    def from_table(cls, table: StepTable) -> Dataset:
        rows = table.rows
        index = {(r.run_id, r.step): i for i, r in enumerate(rows) if r.own}
        canon = np.array(
            [index[(r.run_id if r.own else r.parent_run_id, r.step)] for r in rows], dtype=np.intp
        )
        return cls(
            table=table,
            X=np.array([r.features for r in rows], dtype=np.float64).reshape(
                len(rows), len(table.feature_names)
            ),
            y=np.array([r.mistake for r in rows], dtype=np.bool_),
            task=np.array([r.task_id for r in rows], dtype=np.str_),
            cluster=np.array(
                [r.parent_run_id if r.kind == "fault" else r.run_id for r in rows], dtype=np.str_
            ),
            canon=canon,
            pool=np.array(
                [r.own and r.has_action and (r.kind == "fault" or r.run_success) for r in rows],
                dtype=np.bool_,
            ),
        )

    @property
    def fault_tasks(self) -> list[str]:
        """The tasks that supply planted mistakes, in a fixed order."""
        return sorted({str(t) for t in self.task[self.pool & self.y]})

    def columns(self, kind: str) -> list[int]:
        names = self.table.feature_names
        wanted = POSITION_FEATURES if kind == "position" else names
        return [names.index(n) for n in wanted]


def make_folds(tasks: Sequence[str], sizes: Sequence[int], seed: int) -> list[tuple[str, ...]]:
    """Split the tasks into held-out groups of the given sizes, shuffled the same way for the same seed."""
    shuffled = sorted(tasks)
    random.Random(seed).shuffle(shuffled)
    if sum(sizes) != len(shuffled):  # not the planned shape: deal the tasks out evenly instead
        groups = [shuffled[i :: len(sizes)] for i in range(len(sizes))]
    else:
        bounds = np.cumsum([0, *sizes])
        groups = [shuffled[bounds[i] : bounds[i + 1]] for i in range(len(sizes))]
    return [tuple(sorted(g)) for g in groups if g]


# -- models -------------------------------------------------------------------------------------------------------
Params = Mapping[str, float]

DEFAULTS: Final[Mapping[str, Params]] = {
    "position": {"max_depth": 3, "learning_rate": 0.1, "max_iter": 60},
    "logistic": {"alpha": 1.0},
    "gbt": {"max_depth": 3, "learning_rate": 0.05, "max_iter": 100},
}
GRIDS: Final[Mapping[str, Sequence[Params]]] = {
    "position": [
        {"max_depth": d, "learning_rate": 0.1, "max_iter": n} for d in (2, 3) for n in (40, 100)
    ],
    "logistic": [{"alpha": a} for a in (0.3, 1.0, 3.0, 10.0, 30.0)],
    "gbt": [
        {"max_depth": d, "learning_rate": lr, "max_iter": n}
        for d in (2, 3, 4)
        for lr in (0.05, 0.1)
        for n in (60, 150)
    ],
}


def make_estimator(kind: str, params: Params, seed: int) -> Any:
    if kind == "logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(alpha=params["alpha"], max_iter=2000, random_state=seed),
        )
    return HistGradientBoostingClassifier(
        max_depth=int(params["max_depth"]),
        learning_rate=params["learning_rate"],
        max_iter=int(params["max_iter"]),
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )


def _logit(p: Floats) -> Floats:
    clipped = np.clip(p, EPS, 1 - EPS)
    return np.asarray(np.log(clipped / (1 - clipped)), dtype=np.float64)


def _expit(z: Floats) -> Floats:
    return np.asarray(1 / (1 + np.exp(-z)), dtype=np.float64)


class Calibrator:
    """Maps a model's raw scores to probabilities, fitted on out-of-fold scores of the training tasks."""

    def __init__(self, method: str, scores: Floats, y: Bools) -> None:
        self.method = method
        self._platt: LogisticRegression | None = None
        self._isotonic: IsotonicRegression | None = None
        if method == "sigmoid" and y.any() and not y.all():
            self._platt = LogisticRegression(alpha=1e-4, max_iter=1000).fit(
                _logit(scores)[:, None], y
            )
        elif method == "isotonic" and y.any() and not y.all():
            self._isotonic = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
                scores, y
            )
        elif method not in {"sigmoid", "isotonic", "none"}:
            msg = f"unknown calibration {method!r}"
            raise ValueError(msg)

    def apply(self, scores: Floats) -> Floats:
        if self._platt is not None:
            out = np.asarray(self._platt.predict_proba(_logit(scores)[:, None])[:, 1])
        elif self._isotonic is not None:
            out = np.asarray(self._isotonic.predict(scores), dtype=np.float64)
        else:
            out = np.asarray(scores, dtype=np.float64)
        return np.clip(out, 1e-4, 1 - 1e-4)


def _fit_predict(
    kind: str, params: Params, X: Floats, y: Bools, X_new: Floats, seed: int
) -> Floats:
    if not y.any() or y.all():  # nothing to learn from: the base rate
        return np.full(len(X_new), float(y.mean()) if len(y) else 0.0)
    model = make_estimator(kind, params, seed).fit(X, y)
    return np.asarray(model.predict_proba(X_new)[:, 1], dtype=np.float64)


def _out_of_fold(
    kind: str,
    params: Params,
    X: Floats,
    y: Bools,
    splits: Sequence[tuple[Ints, Ints]],
    seed: int,
) -> Floats:
    out = np.zeros(len(y))
    for train, test in splits:
        out[test] = _fit_predict(kind, params, X[train], y[train], X[test], seed)
    return out


@dataclass(frozen=True)
class RiskModel:
    """A fitted, calibrated model. ``training_scores`` are its out-of-fold scores on the rows it was fitted on."""

    kind: str
    columns: tuple[int, ...]
    params: Params
    estimator: Any
    calibrator: Calibrator
    training_scores: Floats

    def predict(self, X: Floats) -> Floats:
        """Calibrated probability that each row's action is the mistake."""
        return self.calibrator.apply(self.predict_raw(X))

    def predict_raw(self, X: Floats) -> Floats:
        return np.asarray(self.estimator.predict_proba(X[:, list(self.columns)])[:, 1])


def fit_risk_model(
    kind: str,
    X: Floats,
    y: Bools,
    groups: Strs,
    columns: Sequence[int],
    settings: RiskSettings,
) -> RiskModel:
    """Fit one model on the training rows: choose its settings, calibrate it, fit it on all of them.

    Both the choice and the calibration use predictions made for tasks the model was not fitted on.
    """
    Xc = X[:, list(columns)]
    n_groups = len(set(groups.tolist()))
    splits = list(
        GroupKFold(n_splits=max(2, min(settings.inner_folds, n_groups))).split(Xc, y, groups)
    )
    grid = GRIDS[kind] if settings.tune else [DEFAULTS[kind]]
    best: tuple[float, Params, Floats] | None = None
    for params in grid:
        oof = _out_of_fold(kind, params, Xc, y, splits, settings.seed)
        loss = float(log_loss(y, np.clip(oof, EPS, 1 - EPS), labels=[False, True]))
        if best is None or loss < best[0]:
            best = (loss, params, oof)
    assert best is not None
    _, params, oof = best
    calibrator = Calibrator(settings.calibration, oof, y)
    estimator = make_estimator(kind, params, settings.seed)
    if y.any() and not y.all():
        estimator.fit(Xc, y)
    else:
        raise ValueError("the training rows hold only one class")
    return RiskModel(kind, tuple(columns), params, estimator, calibrator, calibrator.apply(oof))


@dataclass(frozen=True)
class FoldFit:
    """One held-out group of tasks: the model fitted without them, and its score for every row of the table."""

    held_out: tuple[str, ...]
    model: RiskModel
    scores: Floats  # out-of-fold on the fold's training rows, held-out on its test rows, plain for the rest


def cross_fit(
    data: Dataset,
    kind: str,
    folds: Sequence[tuple[str, ...]],
    settings: RiskSettings,
    on_fold: Callable[[int, int], None] | None = None,
) -> list[FoldFit]:
    """Fit ``kind`` once per fold on the other tasks and score every row of the table with it."""
    columns = data.columns(kind)
    fits: list[FoldFit] = []
    for number, held_out in enumerate(folds):
        train = data.pool & ~np.isin(data.task, held_out)
        model = fit_risk_model(
            kind, data.X[train], data.y[train], data.task[train], columns, settings
        )
        own = data.canon == np.arange(len(data.canon))  # the rows that hold features
        raw = np.zeros(len(data.y))
        raw[own] = model.predict(data.X[own])
        raw[np.flatnonzero(train)] = (
            model.training_scores
        )  # honest scores for the rows it learned from
        fits.append(FoldFit(held_out, model, raw[data.canon]))
        if on_fold is not None:
            on_fold(number + 1, len(folds))
    return fits


def held_out_scores(data: Dataset, fits: Sequence[FoldFit]) -> Floats:
    """Each row's score from the fold that held its task out. A task in no fold gets the folds' mean."""
    out = np.mean([f.scores for f in fits], axis=0)
    for fit in fits:
        mask = np.isin(data.task, fit.held_out)
        out[mask] = fit.scores[mask]
    return np.asarray(out, dtype=np.float64)


def rebase_prior(p: Floats, source_rate: float, target_rate: float) -> Floats:
    """Move calibrated probabilities from the mistake rate they were fitted at to another one (Bayes, in log-odds).

    The scores are calibrated at the data's share of mistake steps. A simulated future with a different fault frequency
    needs them moved to its own rate first.
    """
    if not (0 < source_rate < 1 and 0 < target_rate < 1):
        msg = "both rates must be strictly between 0 and 1"
        raise ValueError(msg)
    shift = math.log(target_rate / (1 - target_rate)) - math.log(source_rate / (1 - source_rate))
    return _expit(_logit(p) + shift)
