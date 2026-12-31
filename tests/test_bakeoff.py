"""The bake-off analysis of ADR 0028 (H2, prediction 5) and the campaign report with its registered predictions, on a small
campaign over the synthetic world."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from farevo.bakeoff import REFERENCE, fold_indicators, held_out_table, prediction_five
from farevo.campaign2 import load_campaign, load_runs
from farevo.cli import main
from farevo.indicators import front_union, holm, normalise
from farevo.v2report import predictions, report
from simworld import two_fold_inputs, write_files

pytest.importorskip("pymoo")
pytest.importorskip("optuna")
pytest.importorskip("sklearn")
pytest.importorskip("scipy")

CELL = "qua-aware-v2"
ALGORITHMS = ("nsga2", "nsga2rk", "hill", "random")
RUNS = 3


@pytest.fixture(scope="module")
def campaign(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("bakeoff")
    inputs, folds = two_fold_inputs()
    steps, scores, outcomes = write_files(inputs, folds, root / "data")
    aware = root / "data" / "aware.csv"
    with aware.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["run_id", "step", "plain_alarm", "aware_alarm", "changed", "unexplained"])
        for run in inputs.runs.values():
            for s in range(run.n):
                keep = bool(run.reread[s]) and s % 2 == 0
                writer.writerow(
                    [run.run_id, s, int(run.reread[s]), int(keep), int(run.reread[s]), int(keep)]
                )
    out = root / "search2"
    argv = ["search2", "--steps", str(steps), "--scores", str(scores), "--outcomes", str(outcomes)]
    argv += ["--aware", str(aware), "--tuning", str(root / "no-tuning"), "--out", str(out)]
    argv += ["--cells", CELL, "--algorithms", *ALGORITHMS, "--evaluations", "300"]
    argv += ["--runs", str(RUNS), "--workers", "2"]
    assert main(argv) == 0
    return out


def test_every_algorithm_is_measured_on_the_same_footing(campaign: Path) -> None:
    paths, _ = load_campaign(campaign)
    runs = load_runs(paths)
    info = fold_indicators({a: runs[(1, CELL, a)] for a in ALGORITHMS})
    union = front_union([r.objectives for a in ALGORITHMS for r in runs[(1, CELL, a)]])
    assert info["reference_front_size"] == len(union)
    assert np.allclose(info["ideal"], union.min(axis=0)) and np.allclose(
        info["nadir"], union.max(axis=0)
    )
    for a in ALGORITHMS:
        values = info["hypervolume"][a]["values"]
        assert len(values) == RUNS and all(
            0.0 <= v <= REFERENCE ** len(info["ideal"]) for v in values
        )
        assert all(v >= 0.0 for v in info["igd_plus"][a]["values"])
        assert (
            info["hypervolume"][a]["q25"]
            <= info["hypervolume"][a]["median"]
            <= info["hypervolume"][a]["q75"]
        )
    # the pooled reference front, rescaled, spans exactly 0 to 1 in every objective that varies
    scaled = normalise(union, np.asarray(info["ideal"]), np.asarray(info["nadir"]))
    assert np.allclose(scaled.min(axis=0), 0.0) and set(np.round(scaled.max(axis=0), 9)) <= {
        0.0,
        1.0,
    }


def test_the_bakeoff_command_writes_tests_that_are_corrected_and_prediction_five(
    campaign: Path, tmp_path: Path
) -> None:
    out = tmp_path / "bakeoff"
    assert main(["bakeoff", "--campaign", str(campaign), "--cell", CELL, "--out", str(out)]) == 0
    data = json.loads((out / "bakeoff.json").read_text(encoding="utf-8"))
    pairs = data["tests"]["pairs"]
    assert (
        len(pairs) == 2 * (len(ALGORITHMS) * (len(ALGORITHMS) - 1)) // 2
    )  # every pair on both folds
    for row in pairs:
        assert (
            0.0 <= row["hv_p"] <= row["hv_p_holm"] <= 1.0
            and 0.0 <= row["igd_p"] <= row["igd_p_holm"] <= 1.0
        )
        assert 0.0 <= row["hv_a12"] <= 1.0 and 0.0 <= row["igd_a12"] <= 1.0
    p5 = data["prediction_5"]
    assert set(p5["folds"]) == {"1", "2"} and p5["within"] == sum(
        f["within"] for f in p5["folds"].values()
    )
    assert sum(data["best_median_hypervolume_in_folds"].values()) == 2
    text = (out / "bakeoff-report.md").read_text(encoding="utf-8")
    assert "Prediction 5" in text and "| nsga2rk |" in text and "development" in text
    for info in data["folds"].values():  # the convergence curve of a run never goes down
        for curve in info["convergence"].values():
            assert all(
                b >= a - 1e-9 for a, b in zip(curve["median"], curve["median"][1:], strict=False)
            )


def test_prediction_five_counts_the_folds_where_random_keys_keep_up() -> None:
    def folds(*ratios: float) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
        return {
            str(i): {"hypervolume": {"nsga2rk": {"median": r}, "nsga2": {"median": 1.0}}}
            for i, r in enumerate(ratios, 1)
        }

    assert (
        prediction_five(folds(0.96, 1.0, 0.95, 0.5))["holds"] is True
    )  # 0.95 exactly is within 5%
    assert prediction_five(folds(0.96, 1.0, 0.94, 0.5))["holds"] is False
    assert prediction_five(folds(1.2, 1.1, 1.0, 0.1))["within"] == 3


def test_a_cell_or_algorithm_that_was_not_finished_is_refused(
    campaign: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(
            [
                "bakeoff",
                "--campaign",
                str(campaign),
                "--cell",
                "abs-plain-v1",
                "--out",
                str(tmp_path / "x"),
            ]
        )
        == 2
    )
    assert "lack runs" in capsys.readouterr().out
    assert (
        main(["bakeoff", "--campaign", str(tmp_path), "--cell", CELL, "--out", str(tmp_path / "y")])
        == 2
    )


def test_the_held_out_table_lays_the_algorithms_side_by_side() -> None:
    def cells(evolved: float) -> dict[str, object]:
        rule = {
            "pooled": {
                "evolved": {"worst-case failure": evolved},
                "simple": {"worst-case failure": 0.2},
            },
            "difference": {
                "worst-case failure": {"estimate": evolved - 0.2, "low": -0.1, "high": 0.1}
            },
            "damaged_tasks": [],
        }
        return {"cells": {CELL: {"rules": {"A": rule, "B": rule}}}}

    table = held_out_table({"nsga2": cells(0.15), "random": cells(0.18)}, CELL)
    assert table["nsga2"]["A"]["evolved"] == 0.15 and table["random"]["B"]["difference"][
        "estimate"
    ] == pytest.approx(-0.02)


def test_holm_never_lowers_a_p_value_and_keeps_their_order() -> None:
    p = [0.001, 0.04, 0.03, 0.5]
    adjusted = holm(p)
    assert all(a >= b for a, b in zip(adjusted, p, strict=True)) and max(adjusted) <= 1.0
    assert adjusted[0] == pytest.approx(0.004) and adjusted[2] >= adjusted[0]


# -- the campaign report and its predictions ----------------------------------------------------------------------------------
def fake_results(
    qua_worst: float = 0.10,
    abs_worst: float = 0.16,
    v2_checks: int = 2,
    v1_checks: int = 4,
    qua_task: float = 0.2,
    abs_task: float = 0.3,
) -> dict[str, object]:
    """A cells.json with the four matched pairs, each rule and fold filled in, with numbers that make every prediction hold."""

    def rule(wcf: float, worst_task: float, checks: int, simple: float) -> dict[str, object]:
        return {
            "pooled": {
                "evolved": {"worst-case failure": wcf, "worst-task failure": worst_task},
                "simple": {"worst-case failure": simple, "worst-task failure": simple},
            },
            "difference": {
                "worst-case failure": {"estimate": wcf - simple, "low": -0.05, "high": 0.03}
            },
            "damaged_tasks": [],
            "by_fold": {
                str(f): {
                    "evolved": {"worst-task failure": worst_task},
                    "n_checks": checks,
                    "chosen": {"label": "-----"},
                }
                for f in (1, 2, 3, 4)
            },
        }

    cells: dict[str, object] = {}
    for threshold in ("abs", "qua"):
        for reread in ("plain", "aware"):
            for suite in ("v1", "v2"):
                name = f"{threshold}-{reread}-{suite}"
                good = threshold == "qua"
                cells[name] = {
                    "suite": suite,
                    "rules": {
                        r: rule(
                            qua_worst if good else abs_worst,
                            qua_task if good else abs_task,
                            v2_checks if suite == "v2" else v1_checks,
                            0.11,
                        )
                        for r in ("A", "B")
                    },
                }
    return {"cells": cells}


def test_the_registered_predictions_are_scored_by_their_written_rules() -> None:
    scored = predictions(fake_results())
    assert scored["P1"]["holds"] and scored["P1"]["held_count"] == scored["P1"]["total"] == 8
    assert scored["P2"]["holds"] and scored["P2"]["rules"]["A"] == {
        "median_v2": 2,
        "median_v1": 4,
        "holds": True,
    }
    assert scored["P3"]["holds"] and scored["P3"]["rules"]["A"]["gain"] == pytest.approx(0.06)
    assert scored["P4"]["holds"] and scored["P4"]["rules"]["B"]["best_cell"].startswith("qua-")
    # the same results with the budgeted cells no better: P1 and P3 fail, the others are untouched
    worse = predictions(fake_results(qua_worst=0.16, abs_worst=0.16, qua_task=0.3))
    assert not worse["P1"]["holds"] and not worse["P3"]["holds"] and worse["P2"]["holds"]
    # P2 fails when the v2 cells keep four checks
    assert not predictions(fake_results(v2_checks=4))["P2"]["holds"]
    # P4 fails when the best cell beats its simple strategy by more than two points
    assert not predictions(fake_results(qua_worst=0.05))["P4"]["holds"]


def test_the_campaign_report_says_it_is_development_and_shows_every_cell() -> None:
    text = report(fake_results())
    assert "development" in text and "not a confirmation" in text.replace(
        "Nothing here is a confirmation", "not a confirmation"
    )
    for name in ("abs-plain-v1", "qua-aware-v2"):
        assert text.count(f"| {name} |") >= 2  # once per rule
    assert "**P1**" in text and "**P4**" in text and "Prediction 5" in text
