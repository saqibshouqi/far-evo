"""The risk model: tasks held out whole, calibrated scores, and no credit for what it was shown."""

from __future__ import annotations

from dataclasses import replace

import pytest

pytest.importorskip(
    "sklearn", reason="the risk model needs the analysis extra: uv sync --extra analysis"
)

import numpy as np

from farevo.features import POSITION_FEATURES
from farevo.risk import (
    Calibrator,
    Dataset,
    RiskSettings,
    cross_fit,
    fit_risk_model,
    held_out_scores,
    make_folds,
    rebase_prior,
)
from synthetic import NAMES, synthetic_table

TASKS = [f"task{i}" for i in range(10)]


@pytest.fixture(scope="module")
def data() -> Dataset:
    return Dataset.from_table(synthetic_table())


# -- the folds ----------------------------------------------------------------------------------------------------
def test_folds_hold_out_every_task_exactly_once() -> None:
    folds = make_folds(TASKS, (3, 3, 2, 2), seed=5)
    assert sorted(len(f) for f in folds) == [2, 2, 3, 3]
    assert sorted(t for f in folds for t in f) == TASKS
    assert folds == make_folds(TASKS, (3, 3, 2, 2), seed=5)
    assert folds != make_folds(TASKS, (3, 3, 2, 2), seed=6)
    assert folds == make_folds(
        list(reversed(TASKS)), (3, 3, 2, 2), seed=5
    )  # the order given does not matter


def test_folds_are_dealt_out_evenly_when_the_planned_sizes_do_not_fit() -> None:
    folds = make_folds(TASKS[:5], (3, 3, 2, 2), seed=5)
    assert sorted(len(f) for f in folds) == [1, 1, 1, 2]
    assert sorted(t for f in folds for t in f) == TASKS[:5]
    assert len(make_folds(TASKS[:2], (3, 3, 2, 2), seed=5)) == 2  # no empty groups


# -- the data -----------------------------------------------------------------------------------------------------
def test_the_dataset_learns_from_own_rows_of_successful_and_planted_runs(data: Dataset) -> None:
    rows = data.table.rows
    assert data.pool.sum() == sum(r.own for r in rows)  # the synthetic parents all succeed
    assert not data.pool[[i for i, r in enumerate(rows) if not r.own]].any()
    assert (
        int(data.y.sum()) == 96 == int((data.pool & data.y).sum())
    )  # eight tasks, twelve planted runs each
    assert data.fault_tasks == sorted({r.task_id for r in rows})
    for i, r in enumerate(rows):
        if not r.own:  # a copied step is described by the parent's row
            parent = rows[data.canon[i]]
            assert (parent.run_id, parent.step) == (r.parent_run_id, r.step) and parent.own
            assert parent.features == r.features
        else:
            assert data.canon[i] == i
    assert data.columns("position") == [NAMES.index(n) for n in POSITION_FEATURES]
    assert data.columns("gbt") == list(range(len(NAMES)))


def test_a_failed_clean_run_and_a_step_without_an_action_are_not_learned_from() -> None:
    table = synthetic_table(tasks=2, parents=2)
    rows = list(table.rows)
    rows[0] = replace(
        rows[0], run_success=False
    )  # a natural failure: its mistake step, if any, is unknown
    rows[1] = replace(rows[1], has_action=False)
    data = Dataset.from_table(replace(table, rows=tuple(rows)))
    assert not data.pool[0] and not data.pool[1] and data.pool[2]


# -- calibration --------------------------------------------------------------------------------------------------
def test_rebase_prior_moves_probabilities_to_another_mistake_rate() -> None:
    p = np.array([0.001, 0.05, 0.5, 0.9])
    assert rebase_prior(p, 0.02, 0.02) == pytest.approx(p)
    assert rebase_prior(np.array([0.5]), 0.5, 0.1) == pytest.approx([0.1])
    up = rebase_prior(p, 0.02, 0.2)
    assert np.all(up > p) and np.all(np.diff(up) > 0) and np.all((up > 0) & (up < 1))
    assert rebase_prior(up, 0.2, 0.02) == pytest.approx(p)  # and back again
    for source, target in ((0.0, 0.1), (0.1, 1.0), (-0.1, 0.5)):
        with pytest.raises(ValueError, match="strictly between"):
            rebase_prior(p, source, target)


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_a_calibrator_keeps_the_order_and_stays_inside_zero_and_one(method: str) -> None:
    rng = np.random.default_rng(3)
    scores = rng.uniform(0.01, 0.99, 4000)
    truth = rng.uniform(size=4000) < scores**2  # the scores are over-confident
    calibrated = Calibrator(method, scores, truth).apply(np.linspace(0, 1, 101))
    assert np.all(np.diff(calibrated) >= -1e-12) and np.all((calibrated > 0) & (calibrated < 1))
    assert calibrated[50] == pytest.approx(
        0.25, abs=0.07
    )  # a score of 0.5 meant a quarter of the time


def test_calibration_can_be_switched_off_and_cannot_be_misspelt() -> None:
    scores = np.array([0.2, 0.7])
    assert Calibrator("none", scores, np.array([False, True])).apply(scores) == pytest.approx(
        scores
    )
    with pytest.raises(ValueError, match="unknown calibration"):
        Calibrator("platt", scores, np.array([False, True]))
    assert Calibrator("sigmoid", scores, np.array([False, False])).apply(scores) == pytest.approx(
        scores
    )


def test_a_model_cannot_be_fitted_on_one_class(data: Dataset) -> None:
    rows = data.pool
    with pytest.raises(ValueError, match="one class"):
        fit_risk_model(
            "gbt",
            data.X[rows],
            np.zeros(int(rows.sum()), dtype=bool),
            data.task[rows],
            [0, 1],
            RiskSettings(),
        )


# -- no peeking ---------------------------------------------------------------------------------------------------
def flip(data: Dataset, tasks: tuple[str, ...]) -> Dataset:
    y = data.y.copy()
    mask = np.isin(data.task, tasks)
    y[mask] = ~y[mask]
    return replace(data, y=y)


def test_a_fold_never_sees_the_labels_of_the_tasks_it_holds_out(data: Dataset) -> None:
    settings = RiskSettings(
        tune=True
    )  # tuning and calibration are inside the training tasks as well
    folds = make_folds(data.fault_tasks, (2, 2, 2, 2), settings.seed)
    fits = cross_fit(data, "logistic", folds, settings)
    changed = cross_fit(flip(data, folds[0]), "logistic", folds, settings)
    assert np.array_equal(fits[0].scores, changed[0].scores)  # every row, held out or not
    assert not np.array_equal(
        fits[1].scores, changed[1].scores
    )  # the same labels matter where they are training data
    held = np.isin(data.task, folds[0])
    assert np.array_equal(held_out_scores(data, fits)[held], fits[0].scores[held])


def test_a_training_rows_out_of_fold_score_ignores_its_own_label(data: Dataset) -> None:
    settings = RiskSettings(tune=False, calibration="none")
    folds = make_folds(data.fault_tasks, (2, 2, 2, 2), settings.seed)
    training_task = next(t for t in data.fault_tasks if t not in folds[0])
    fits = cross_fit(data, "gbt", folds, settings)
    changed = cross_fit(flip(data, (training_task,)), "gbt", folds, settings)
    mine = data.task == training_task
    assert np.array_equal(fits[0].scores[mine], changed[0].scores[mine])
    others = data.pool & ~mine & ~np.isin(data.task, folds[0])
    assert not np.array_equal(
        fits[0].scores[others], changed[0].scores[others]
    )  # other tasks' scores do use it


def test_every_row_gets_one_calibrated_score_per_fold(data: Dataset) -> None:
    settings = RiskSettings(tune=False)
    folds = make_folds(data.fault_tasks, (2, 2, 2, 2), settings.seed)
    fits = cross_fit(data, "logistic", folds, settings)
    assert len(fits) == 4
    for fit in fits:
        assert fit.scores.shape == data.y.shape and np.all((fit.scores > 0) & (fit.scores < 1))
        copied = data.canon != np.arange(len(data.canon))
        assert np.array_equal(
            fit.scores[copied], fit.scores[data.canon[copied]]
        )  # a copy scores as its original
    held = held_out_scores(data, fits)
    for fit in fits:
        mask = np.isin(data.task, fit.held_out)
        assert np.array_equal(held[mask], fit.scores[mask])
