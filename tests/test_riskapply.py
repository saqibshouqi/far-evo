"""Scoring fresh runs with a model fitted on the recorded data: nothing of the fresh runs may reach the fit."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip(
    "sklearn", reason="the risk model needs the analysis extra: uv sync --extra analysis"
)

from farevo.cli import main
from farevo.config import file_sha256
from farevo.outcomes import OutcomeTable
from farevo.outcomes import write_csv as write_outcomes
from farevo.risk import Dataset, RiskSettings, fit_risk_model
from farevo.riskapply import (
    cross_fit_within_tasks,
    family_folds,
    fit_all,
    fit_and_save,
    load_models,
    run_apply,
    splice_scores,
)
from farevo.simdata import load_inputs
from farevo.steptable import StepTable, read_csv, write_csv
from synthetic import synthetic_table

SETTINGS = RiskSettings(tune=False)


def tables(work: Path) -> tuple[Path, Path]:
    recorded, fresh = work / "recorded.csv", work / "fresh.csv"
    write_csv(synthetic_table(tasks=5, parents=8, seed=1), recorded)
    write_csv(synthetic_table(tasks=5, parents=6, seed=99), fresh)
    return recorded, fresh


@pytest.fixture(scope="module")
def applied(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path, dict]:  # type: ignore[type-arg]
    work = tmp_path_factory.mktemp("apply")
    recorded, fresh = tables(work)
    messages: list[str] = []
    results = run_apply(
        recorded,
        fresh,
        work / "out",
        SETTINGS,
        draws=40,
        models=("position", "gbt"),
        say=messages.append,
    )
    return recorded, fresh, work / "out", results


def test_three_files_are_written_and_the_scores_line_up_with_the_fresh_step_table(
    applied: tuple[Path, Path, Path, dict],  # type: ignore[type-arg]
) -> None:
    _recorded, fresh, out, _results = applied
    assert sorted(p.name for p in out.iterdir()) == [
        "risk-report.md",
        "risk-results.json",
        "risk-scores.csv",
    ]
    with (out / "risk-scores.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    table = read_csv(fresh)
    assert [(r["run_id"], int(r["step"])) for r in rows] == [(r.run_id, r.step) for r in table.rows]
    assert {"position", "gbt", "position_fold1", "gbt_fold1"} <= set(rows[0])
    assert all(0.0 < float(r["gbt"]) < 1.0 for r in rows)


def test_a_planted_runs_copied_steps_carry_its_parents_scores(
    applied: tuple[Path, Path, Path, dict],  # type: ignore[type-arg]
) -> None:
    _recorded, _fresh, out, _results = applied
    with (out / "risk-scores.csv").open(newline="", encoding="utf-8") as file:
        scores = {(r["run_id"], int(r["step"])): r["gbt"] for r in csv.DictReader(file)}
    checked = 0
    for (run_id, step), value in scores.items():
        if "-fault" in run_id:
            parent = run_id.replace("-fault", "-clean")
            if (
                parent,
                step,
            ) in scores and step < 2:  # before any mistake: a copy of the parent's step
                assert value == scores[(parent, step)]
                checked += 1
    assert checked > 10


def test_the_model_finds_the_planted_step_in_runs_it_never_saw(
    applied: tuple[Path, Path, Path, dict],  # type: ignore[type-arg]
) -> None:
    results = applied[3]
    assert (
        results["models"]["gbt"]["auc"]["value"] > 0.85
    )  # the signal is two and a half standard deviations
    assert results["models"]["gbt"]["auc"]["value"] > results["models"]["position"]["auc"]["value"]
    assert results["counts"]["fault_tasks"] == [f"task{t}" for t in range(5)]


def test_the_results_say_what_was_fitted_on_what(
    applied: tuple[Path, Path, Path, dict],  # type: ignore[type-arg]
) -> None:
    recorded, fresh, out, results = applied
    setup = results["setup"]
    assert setup["train_steps_sha256"] == file_sha256(recorded)
    assert setup["new_steps_sha256"] == file_sha256(fresh)
    assert setup["trained_tasks"] == setup["applied_tasks"]
    stored = json.loads((out / "risk-results.json").read_text(encoding="utf-8"))
    assert stored["setup"]["kind"].startswith("fitted on all recorded tasks")
    report = (out / "risk-report.md").read_text(encoding="utf-8")
    assert report.startswith("# FAR-Evo risk model on fresh runs")
    assert "runs the model did not see" in report


def test_the_fresh_runs_never_reach_the_fit(tmp_path: Path) -> None:
    """The same recorded data must give the same model whatever the fresh runs are: change them, nothing may move."""
    recorded, fresh = tables(tmp_path)
    other = tmp_path / "other.csv"
    write_csv(synthetic_table(tasks=5, parents=6, seed=7, signal=0.0), other)
    first = fit_all(Dataset.from_table(read_csv(recorded)), SETTINGS, ("gbt",), say=lambda _m: None)
    second = fit_all(
        Dataset.from_table(read_csv(recorded)), SETTINGS, ("gbt",), say=lambda _m: None
    )
    probe = Dataset.from_table(read_csv(fresh))
    assert (
        first["gbt"].predict(probe.X[:50]).tolist() == second["gbt"].predict(probe.X[:50]).tolist()
    )
    with_other = run_apply(
        recorded, other, tmp_path / "o2", SETTINGS, draws=20, models=("gbt",), say=lambda _m: None
    )
    without = run_apply(
        recorded, fresh, tmp_path / "o1", SETTINGS, draws=20, models=("gbt",), say=lambda _m: None
    )
    assert with_other["setup"]["params"] == without["setup"]["params"]


def test_step_tables_made_with_different_features_are_refused(tmp_path: Path) -> None:
    recorded, fresh = tables(tmp_path)
    table = read_csv(fresh)
    changed = StepTable(table.rows, (*table.feature_names[:-1], "renamed"))
    odd = tmp_path / "odd.csv"
    write_csv(changed, odd)
    with pytest.raises(ValueError, match="different features"):
        run_apply(recorded, odd, tmp_path / "x", SETTINGS, draws=10, say=lambda _m: None)


def test_the_command_runs_end_to_end_and_refuses_a_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    recorded, fresh = tables(tmp_path)
    code = main(
        [
            "risk-apply",
            "--train-steps",
            str(recorded),
            "--steps",
            str(fresh),
            "--out",
            str(tmp_path / "cli"),
            "--no-tune",
            "--bootstrap",
            "20",
            "--models",
            "position",
            "gbt",
        ]
    )
    assert code == 0
    assert (tmp_path / "cli" / "risk-scores.csv").is_file()
    code = main(
        ["risk-apply", "--steps", str(tmp_path / "missing.csv"), "--out", str(tmp_path / "z")]
    )
    assert code == 2
    assert "REFUSED" in capsys.readouterr().out


def test_scores_for_fresh_runs_can_be_loaded_by_the_simulator(tmp_path: Path) -> None:
    """The scores file has the shape the simulator reads (columns, one row per step, a score per run)."""
    recorded, fresh = tables(tmp_path)
    run_apply(
        recorded, fresh, tmp_path / "out", SETTINGS, draws=10, models=("gbt",), say=lambda _m: None
    )
    outcomes = tmp_path / "outcomes.csv"
    write_outcomes(OutcomeTable(()), outcomes)
    inputs = load_inputs(fresh, tmp_path / "out" / "risk-scores.csv", outcomes)
    assert "gbt" in inputs.score_columns
    assert len(inputs.runs) == 5 * 6 * 2  # the clean and the planted runs of the fresh table


# -- sealed models: fitted once on the recorded data, hashed, and applied later without a refit -----------------------------------
def test_fitted_models_are_kept_as_a_hashed_file_and_applying_them_refits_nothing(
    tmp_path: Path,
) -> None:
    recorded, fresh = tables(tmp_path)
    seal = fit_and_save(
        recorded, tmp_path / "sealed", SETTINGS, models=("position", "gbt"), say=lambda _m: None
    )
    pickled = tmp_path / "sealed" / "risk-models.pkl"
    assert seal["models_sha256"] == hashlib.sha256(pickled.read_bytes()).hexdigest()
    assert (
        seal["train_steps_sha256"] == file_sha256(recorded) and seal["kind"] == "farevo-risk-model"
    )
    assert json.loads((tmp_path / "sealed" / "risk-model.json").read_text(encoding="utf-8")) == seal
    kept: list[str] = []
    sealed = run_apply(
        recorded,
        fresh,
        tmp_path / "sealed-out",
        SETTINGS,
        draws=20,
        models=("position", "gbt"),
        say=kept.append,
        models_file=pickled,
        models_sha256=seal["models_sha256"],
    )
    assert any("nothing is refitted" in line for line in kept) and not any(
        "fitting" in line for line in kept
    )
    refit = run_apply(
        recorded,
        fresh,
        tmp_path / "refit-out",
        SETTINGS,
        draws=20,
        models=("position", "gbt"),
        say=lambda _m: None,
    )
    # the sealed models give the scores a fresh fit gives (the fit is deterministic), and say that they were sealed
    assert (tmp_path / "sealed-out" / "risk-scores.csv").read_text(encoding="utf-8") == (
        tmp_path / "refit-out" / "risk-scores.csv"
    ).read_text(encoding="utf-8")
    assert sealed["setup"]["models_sha256"] == seal["models_sha256"] and sealed["setup"][
        "kind"
    ].startswith("sealed")
    assert (
        refit["setup"]["models_sha256"] == ""
        and sealed["setup"]["trained_tasks"] == seal["trained_tasks"]
    )


def test_sealed_models_with_the_wrong_hash_or_the_wrong_features_are_refused(
    tmp_path: Path,
) -> None:
    recorded, fresh = tables(tmp_path)
    seal = fit_and_save(
        recorded, tmp_path / "sealed", SETTINGS, models=("gbt",), say=lambda _m: None
    )
    pickled = tmp_path / "sealed" / "risk-models.pkl"
    with pytest.raises(ValueError, match="written down at the freeze"):
        load_models(pickled, "0" * 64)
    models, features, tasks = load_models(pickled, seal["models_sha256"].upper())
    assert (
        set(models) == {"gbt"} and features == seal["features"] and tasks == seal["trained_tasks"]
    )
    with pytest.raises(ValueError, match="needs the hash"):
        run_apply(
            recorded,
            fresh,
            tmp_path / "o",
            SETTINGS,
            models=("gbt",),
            say=lambda _m: None,
            models_file=pickled,
        )
    table = read_csv(fresh)
    other = StepTable(table.rows, feature_names=(*table.feature_names[:-1], "other_feature"))
    changed = tmp_path / "other-features.csv"
    write_csv(other, changed)
    with pytest.raises(ValueError, match="different features"):
        run_apply(
            recorded,
            changed,
            tmp_path / "o2",
            SETTINGS,
            models=("gbt",),
            say=lambda _m: None,
            models_file=pickled,
            models_sha256=seal["models_sha256"],
        )


def test_the_command_line_fits_seals_and_applies_the_models(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    recorded, fresh = tables(tmp_path)
    fit = [
        "risk-fit",
        "--train-steps",
        str(recorded),
        "--out",
        str(tmp_path / "sealed"),
        "--no-tune",
        "--models",
        "gbt",
    ]
    assert main(fit) == 0
    printed = capsys.readouterr().out
    digest = json.loads((tmp_path / "sealed" / "risk-model.json").read_text(encoding="utf-8"))[
        "models_sha256"
    ]
    assert digest in printed
    assert main(fit) == 2 and "already holds fitted models" in capsys.readouterr().out
    apply = [
        "risk-apply",
        "--train-steps",
        str(recorded),
        "--steps",
        str(fresh),
        "--out",
        str(tmp_path / "applied"),
    ]
    apply += [
        "--no-tune",
        "--bootstrap",
        "20",
        "--models",
        "gbt",
        "--models-file",
        str(tmp_path / "sealed" / "risk-models.pkl"),
    ]
    assert main(apply) == 2 and "go together" in capsys.readouterr().out
    assert main([*apply, "--models-sha256", "f" * 64]) == 2
    assert "written down at the freeze" in capsys.readouterr().out
    assert main([*apply, "--models-sha256", digest]) == 0
    assert (tmp_path / "applied" / "risk-scores.csv").is_file()
    assert (
        main(
            ["risk-fit", "--train-steps", str(tmp_path / "none.csv"), "--out", str(tmp_path / "x")]
        )
        == 2
    )


# -- the recorded runs scored as new runs of known tasks (amendment 1h) ------------------------------------------------------
def crossfit_data() -> Dataset:
    return Dataset.from_table(synthetic_table(tasks=5, parents=8, seed=1))


def test_a_family_stays_in_one_fold_and_every_task_is_in_every_fold() -> None:
    data = crossfit_data()
    fold = family_folds(data, 5, seed=7)
    for family in {str(c) for c in data.cluster}:
        assert (
            len(set(fold[data.cluster == family])) == 1
        )  # a clean run and its planted copies go together
    for task in {str(t) for t in data.task}:
        assert set(fold[data.task == task]) == set(range(5))  # 8 families per task, 5 folds
    assert np.array_equal(fold, family_folds(data, 5, seed=7))  # the seed fixes it
    assert not np.array_equal(fold, family_folds(data, 5, seed=8))
    with pytest.raises(ValueError, match="two folds"):
        family_folds(data, 1, seed=7)


def test_a_rows_score_comes_from_a_model_fitted_without_its_family() -> None:
    data = crossfit_data()
    fits = cross_fit_within_tasks(
        data, SETTINGS, folds=4, seed=3, models=("position",), say=lambda _m: None
    )
    scores = fits["position"][0].scores
    fold = family_folds(data, 4, seed=3)
    own = data.canon == np.arange(len(data.canon))
    train = data.pool & (fold != 0)
    model = fit_risk_model(
        "position",
        data.X[train],
        data.y[train],
        data.task[train],
        data.columns("position"),
        SETTINGS,
    )
    held = own & (fold == 0)
    assert np.array_equal(
        scores[held], model.predict(data.X[held])
    )  # fold 0's rows: the model without fold 0
    assert np.array_equal(scores, scores[data.canon])  # copied steps carry the parent's score


def test_a_familys_score_does_not_depend_on_its_own_labels() -> None:
    data = crossfit_data()
    fold = family_folds(data, 4, seed=3)
    before = cross_fit_within_tasks(
        data, SETTINGS, folds=4, seed=3, models=("gbt",), say=lambda _m: None
    )["gbt"][0].scores
    flipped = np.where(fold == 0, ~data.y, data.y)  # every label of fold 0's families reversed
    after = cross_fit_within_tasks(
        replace(data, y=flipped), SETTINGS, folds=4, seed=3, models=("gbt",), say=lambda _m: None
    )["gbt"][0].scores
    in_zero = (fold == 0) & (data.canon == np.arange(len(data.canon)))
    assert np.array_equal(
        before[in_zero], after[in_zero]
    )  # nothing of a family reaches the model that scores it
    assert not np.array_equal(
        before[fold != 0], after[fold != 0]
    )  # but its labels do train the other folds' models


def test_the_command_writes_the_scores_the_report_and_what_they_were_made_from(
    tmp_path: Path,
) -> None:
    steps = tmp_path / "recorded.csv"
    write_csv(synthetic_table(tasks=5, parents=8, seed=1), steps)
    out = tmp_path / "crossfit"
    argv = [
        "risk-crossfit",
        "--train-steps",
        str(steps),
        "--out",
        str(out),
        "--no-tune",
        "--bootstrap",
        "20",
    ]
    argv += ["--folds", "4", "--models", "position", "gbt"]
    assert main(argv) == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "risk-crossfit.json",
        "risk-report.md",
        "risk-results.json",
        "risk-scores.csv",
    ]
    with (out / "risk-scores.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    table = read_csv(steps)
    assert [(r["run_id"], int(r["step"])) for r in rows] == [(r.run_id, r.step) for r in table.rows]
    assert {"position", "gbt", "position_fold1", "gbt_fold1"} <= set(rows[0])
    assert all(0.0 < float(r["gbt"]) < 1.0 for r in rows)
    made = json.loads((out / "risk-crossfit.json").read_text(encoding="utf-8"))
    assert made["folds"] == 4 and made["scores_sha256"] == file_sha256(out / "risk-scores.csv")
    assert made["train_steps_sha256"] == file_sha256(steps) and sum(made["rows_per_fold"]) == len(
        rows
    )
    assert "new runs of known tasks" in (out / "risk-report.md").read_text(encoding="utf-8")
    # it will not silently replace scores a search may have used, and the same seed gives the same file
    assert main(argv) == 2
    before = file_sha256(out / "risk-scores.csv")
    assert main([*argv, "--overwrite"]) == 0 and file_sha256(out / "risk-scores.csv") == before


def score_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_the_search_scores_replace_the_model_columns_and_keep_the_fold_columns(
    tmp_path: Path,
) -> None:
    steps = tmp_path / "recorded.csv"
    write_csv(synthetic_table(tasks=5, parents=8, seed=1), steps)
    # a stand-in for the leave-tasks-out file of `farevo risk`: the same rows, the same layout, fold columns included
    run_apply(
        steps,
        steps,
        tmp_path / "primary",
        SETTINGS,
        draws=20,
        models=("position", "gbt"),
        say=lambda _m: None,
    )
    primary = tmp_path / "primary" / "risk-scores.csv"
    out = tmp_path / "crossfit"
    argv = ["risk-crossfit", "--train-steps", str(steps), "--out", str(out), "--no-tune"]
    argv += ["--bootstrap", "20", "--folds", "4", "--models", "position", "gbt"]
    assert main([*argv, "--primary-scores", str(primary)]) == 0
    base = score_rows(primary)
    cross = score_rows(out / "risk-scores.csv")
    search = score_rows(out / "risk-scores-search.csv")
    assert len(search) == len(base) == len(cross)
    for a, b, s in zip(base, cross, search, strict=True):
        assert (
            s["position"] == b["position"] and s["gbt"] == b["gbt"]
        )  # the model columns are replaced
        assert (
            s["position_fold1"] == a["position_fold1"] and s["gbt_fold1"] == a["gbt_fold1"]
        )  # the rest is not
        assert (s["run_id"], s["step"], s["fold"], s["mistake"]) == (
            a["run_id"],
            a["step"],
            a["fold"],
            a["mistake"],
        )
    made = json.loads((out / "risk-crossfit.json").read_text(encoding="utf-8"))
    assert made["search_scores_sha256"] == file_sha256(out / "risk-scores-search.csv")
    assert made["primary_scores_sha256"] == file_sha256(primary)
    assert made["replaced_columns"] == ["position", "gbt"]
    assert main([*argv, "--primary-scores", str(tmp_path / "gone.csv"), "--overwrite"]) == 2


def test_scores_of_other_steps_cannot_be_spliced(tmp_path: Path) -> None:
    steps, other = tmp_path / "a.csv", tmp_path / "b.csv"
    write_csv(synthetic_table(tasks=5, parents=8, seed=1), steps)
    write_csv(synthetic_table(tasks=5, parents=6, seed=99), other)
    quiet = {"draws": 20, "models": ("gbt",), "say": lambda _m: None}
    run_apply(steps, steps, tmp_path / "x", SETTINGS, **quiet)  # type: ignore[arg-type]
    run_apply(steps, other, tmp_path / "y", SETTINGS, **quiet)  # type: ignore[arg-type]
    x, y = tmp_path / "x" / "risk-scores.csv", tmp_path / "y" / "risk-scores.csv"
    with pytest.raises(ValueError, match="do not describe the same steps"):
        splice_scores(x, y, tmp_path / "out.csv", ("gbt",))
    with pytest.raises(ValueError, match="no column"):
        splice_scores(x, x, tmp_path / "out.csv", ("logistic",))
    assert not (tmp_path / "out.csv").exists()
