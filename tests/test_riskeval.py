"""Evaluating the risk model and the checks: the metrics, the two-level bootstrap, and a planted signal found or not."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

pytest.importorskip(
    "sklearn", reason="the evaluation needs the analysis extra: uv sync --extra analysis"
)

import numpy as np

from farevo.risk import MODEL_KINDS, Dataset, RiskSettings, cross_fit, make_folds
from farevo.riskeval import (
    Resampler,
    auc,
    average_precision,
    brier,
    calibration_error,
    evaluate_checks,
    evaluate_risk,
    locate_scores,
    to_json,
    wilson,
)
from farevo.steptable import StepTable
from synthetic import CODES, synthetic_row, synthetic_table


# -- metrics ------------------------------------------------------------------------------------------------------
def test_auc_and_average_precision() -> None:
    y = np.array([False, False, True, True])
    assert auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert auc(y, np.full(4, 0.5)) == 0.5
    assert math.isnan(auc(np.zeros(4, dtype=bool), np.arange(4.0)))
    assert math.isnan(auc(np.ones(4, dtype=bool), np.arange(4.0)))
    assert average_precision(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert math.isnan(average_precision(np.zeros(4, dtype=bool), np.arange(4.0)))


def test_brier_score_and_calibration_error() -> None:
    y = np.array([True, False, False, False])
    assert brier(y, np.array([1.0, 0.0, 0.0, 0.0])) == 0.0
    assert brier(y, np.full(4, 0.5)) == 0.25
    exact = np.zeros(1000, dtype=bool)
    exact[:200] = True
    assert calibration_error(exact, np.full(1000, 0.2)) == pytest.approx(0.0, abs=1e-9)
    half = np.arange(1000) % 2 == 0
    assert calibration_error(half, np.full(1000, 0.9)) == pytest.approx(
        0.4
    )  # says 90%, is right half the time
    assert math.isnan(calibration_error(np.array([], dtype=bool), np.array([])))


def test_wilson_interval() -> None:
    low, high = wilson(5, 10)
    assert low < 0.5 < high and low > 0 and high < 1
    assert wilson(0, 10)[0] == pytest.approx(0.0, abs=1e-12) and 0.2 < wilson(0, 10)[1] < 0.35
    assert wilson(10, 10)[1] == pytest.approx(1.0) and wilson(10, 10)[0] > 0.65
    assert all(math.isnan(x) for x in wilson(0, 0))
    assert wilson(50, 100)[1] - wilson(50, 100)[0] < wilson(5, 10)[1] - wilson(5, 10)[0]


# -- locating the mistake -----------------------------------------------------------------------------------------
def test_locating_a_mistake_from_scores() -> None:
    steps = np.array([2, 3, 4])
    top1, early, mass = locate_scores(np.array([0.1, 0.6, 0.3]), steps, mistake=3)
    assert (top1, early) == (1.0, 1.0) and mass == pytest.approx(0.6)
    top1, early, mass = locate_scores(np.array([0.1, 0.2, 0.7]), steps, mistake=3)
    assert (top1, early) == (0.0, 0.0) and mass == pytest.approx(0.2)
    top1, early, _ = locate_scores(np.array([0.7, 0.2, 0.1]), steps, mistake=3)
    assert (top1, early) == (0.0, 1.0)  # the top step came before the mistake


def test_a_tie_for_the_top_step_shares_the_credit() -> None:
    steps = np.array([2, 3, 4])
    top1, early, mass = locate_scores(np.ones(3), steps, mistake=3)
    assert (
        top1 == pytest.approx(1 / 3)
        and early == pytest.approx(2 / 3)
        and mass == pytest.approx(1 / 3)
    )
    top1, early, _ = locate_scores(np.array([0.5, 0.5, 0.0]), steps, mistake=3)
    assert (top1, early) == (0.5, 1.0)
    assert math.isnan(locate_scores(np.zeros(3), steps, mistake=3)[2])  # no mass to share


# -- the bootstrap ------------------------------------------------------------------------------------------------
def make_resampler(seed: int = 4) -> tuple[Resampler, np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    task = np.array(["a"] * 6 + ["b"] * 4, dtype=np.str_)
    cluster = np.array(["a1", "a1", "a1", "a2", "a2", "a2", "b1", "b1", "b2", "b2"], dtype=np.str_)
    return Resampler(task, cluster, seed), task, cluster


def test_a_draw_takes_whole_parent_runs() -> None:
    resampler, _, cluster = make_resampler()
    sizes = {c: int((cluster == c).sum()) for c in set(cluster.tolist())}
    for _ in range(200):
        picked = resampler.draw()
        counts = {c: int((cluster[picked] == c).sum()) for c in sizes}
        assert all(
            counts[c] % sizes[c] == 0 for c in sizes
        )  # a parent run is in or out, with all its rows


def test_a_draw_is_made_of_tasks_drawn_with_replacement() -> None:
    resampler, task, _ = make_resampler()
    seen = {tuple(sorted(set(task[resampler.draw()].tolist()))) for _ in range(300)}
    assert {("a",), ("b",), ("a", "b")} <= seen


def test_intervals_bracket_the_point_estimate_and_repeat_with_the_seed() -> None:
    task = np.array([f"t{t}" for t in range(6) for _ in range(15)], dtype=np.str_)
    cluster = np.array(
        [f"t{t}c{c}" for t in range(6) for c in range(5) for _ in range(3)], dtype=np.str_
    )
    values = np.random.default_rng(0).normal(size=len(task))

    def mean_of(idx: np.ndarray[Any, Any]) -> float:
        return float(values[idx].mean())

    first = Resampler(task, cluster, 7).intervals({"mean": mean_of}, 400)["mean"]
    again = Resampler(task, cluster, 7).intervals({"mean": mean_of}, 400)["mean"]
    other = Resampler(task, cluster, 8).intervals({"mean": mean_of}, 400)["mean"]
    assert first == again and first != other
    assert first.value == pytest.approx(values.mean())
    assert first.low < first.value < first.high
    assert other.low < other.value < other.high


def test_an_interval_needs_enough_draws_to_be_reported() -> None:
    interval = make_resampler()[0].intervals({"x": lambda idx: float(len(idx))}, 5)["x"]
    assert interval.value == 10.0 and math.isnan(interval.low) and math.isnan(interval.high)


# -- a planted signal is found, and its absence is not mistaken for one --------------------------------------------
def evaluated(signal: float) -> dict[str, Any]:
    data = Dataset.from_table(synthetic_table(signal=signal))
    settings = RiskSettings(tune=False)
    folds = make_folds(data.fault_tasks, (2, 2, 2, 2), settings.seed)
    fits = {kind: cross_fit(data, kind, folds, settings) for kind in MODEL_KINDS}
    return evaluate_risk(data, fits, settings, draws=100)


@pytest.fixture(scope="module")
def with_signal() -> dict[str, Any]:
    return evaluated(2.5)


@pytest.fixture(scope="module")
def without_signal() -> dict[str, Any]:
    return evaluated(0.0)


def test_the_models_find_the_signal_and_the_position_baseline_does_not(
    with_signal: dict[str, Any],
) -> None:
    models = with_signal["models"]
    for kind in ("logistic", "gbt"):
        assert models[kind]["auc"]["low"] > 0.85
        assert models[kind]["paired"]["value"] > 0.85
        assert models[kind]["locate"]["top1"]["value"] > 0.5
    assert models["position"]["auc"]["high"] < 0.8
    assert (
        models["position"]["paired"]["value"] == 0.5
    )  # same step, same position: a tie by construction
    for name in ("logistic minus position", "gbt minus position"):
        assert with_signal["differences"][name]["auc"]["low"] > 0.1
        assert with_signal["differences"][name]["average_precision"]["low"] > 0.2


def test_the_baselines_for_locating_a_mistake(with_signal: dict[str, Any]) -> None:
    baselines = with_signal["baselines"]
    first, last, uniform = baselines["first_step"], baselines["last_step"], baselines["uniform"]
    assert (
        last["top1"]["value"] == 0.0 and "mass" not in last
    )  # the last step is never the mistake here
    assert (
        first["top1"]["value"] == 0.0 and "mass" not in first
    )  # nor is the first (the mistake is after step 1)
    assert (
        first["at_or_before"]["value"] == 1.0
    )  # naming an early step is always "at or before": trivially safe
    assert uniform["top1"]["value"] == pytest.approx(0.07, abs=0.02)  # 1 in about 12 steps
    assert uniform["mass"]["value"] == pytest.approx(uniform["top1"]["value"], abs=0.02)


def test_reliability_compares_what_a_score_said_with_what_happened(
    with_signal: dict[str, Any],
) -> None:
    for kind, m in with_signal["models"].items():
        rel = m["reliability"]
        assert sum(b["steps"] for b in rel["bins"]) == with_signal["counts"]["held_out_rows"], kind
        assert rel["observed"] == pytest.approx(with_signal["base_rate"])
        assert set(rel["task_gaps"]) == set(with_signal["counts"]["fault_tasks"])
        worst = rel["largest_task_gap"]
        assert abs(worst["gap"]) == max(abs(g) for g in rel["task_gaps"].values())
        weighted = sum(b["steps"] * b["predicted"] for b in rel["bins"] if b["steps"])
        assert weighted / with_signal["counts"]["held_out_rows"] == pytest.approx(
            rel["mean_predicted"]
        )
    gbt = with_signal["models"]["gbt"]["reliability"]["bins"]
    filled = [b for b in gbt if b["steps"] >= 30]
    assert [b["observed"] for b in filled] == sorted(
        b["observed"] for b in filled
    )  # higher scores, more mistakes


def test_every_reported_interval_brackets_its_value(with_signal: dict[str, Any]) -> None:
    def walk(node: Any) -> int:
        if isinstance(node, dict) and {"value", "low", "high"} <= node.keys():
            assert node["low"] <= node["value"] + 1e-9 and node["value"] <= node["high"] + 1e-9, (
                node
            )
            return 1
        if isinstance(node, dict):
            return sum(walk(v) for v in node.values())
        return 0

    assert walk(with_signal) > 30


def test_the_trees_rely_on_the_informative_feature(with_signal: dict[str, Any]) -> None:
    importance = with_signal["importance"]
    assert max(importance, key=lambda name: importance[name]) == "x"
    assert importance["x"] > 0.2


def test_the_counts_and_the_breakdowns(with_signal: dict[str, Any]) -> None:
    counts = with_signal["counts"]
    assert (counts["pairs"], counts["failed_runs"], counts["parents"]) == (96, 96, 96)
    assert len(counts["fault_tasks"]) == 8
    folds = with_signal["models"]["gbt"]["per_fold"]
    assert sorted(t for f in folds for t in f["held_out"]) == counts["fault_tasks"]
    assert sum(f["mistakes"] for f in folds) == 96
    per_code = with_signal["models"]["gbt"]["per_code"]
    assert set(per_code) <= set(CODES) and sum(c["mistakes"] for c in per_code.values()) == 96
    assert all(c["auc"] > 0.8 for c in per_code.values())
    assert with_signal["models"]["gbt"]["calibration_error"]["value"] < 0.03


def test_no_signal_means_no_gain_over_position(without_signal: dict[str, Any]) -> None:
    for name in ("logistic minus position", "gbt minus position"):
        assert without_signal["differences"][name]["auc"]["high"] < 0.1
    assert without_signal["models"]["gbt"]["paired"]["value"] < 0.65
    assert without_signal["models"]["gbt"]["locate"]["top1"]["value"] < 0.3


def test_the_models_can_be_evaluated_without_the_baseline() -> None:
    data = Dataset.from_table(synthetic_table(tasks=4, parents=8))
    settings = RiskSettings(tune=False)
    folds = make_folds(data.fault_tasks, (2, 2), settings.seed)
    results = evaluate_risk(
        data, {"gbt": cross_fit(data, "gbt", folds, settings)}, settings, draws=30
    )
    assert list(results["models"]) == ["gbt"] and results["differences"] == {}


# -- the checks ---------------------------------------------------------------------------------------------------
def checks_table() -> StepTable:
    """Four mistakes (R1, R1, M1, M1), ten clean steps, two steps after a mistake; every alarm placed by hand."""
    rows = []
    for i, (code, rule, reread) in enumerate(
        [("R1", True, False), ("R1", False, False), ("M1", False, True), ("M1", False, True)]
    ):
        rows.append(
            synthetic_row(
                f"f{i}",
                "t",
                "fault",
                parent="c0",
                code=code,
                step=3,
                length=9,
                x=0.0,
                mistake=True,
                success=False,
                rule=rule,
                reread=reread,
                features=(0.0,),
            )
        )
    clean = [  # class, rule alarm, re-read alarm, writes before
        ("R", True, False, 0),
        ("R", False, False, 0),
        ("R", False, False, 0),
        ("R", False, True, 1),
        ("C", False, False, 0),
        ("C", False, True, 1),
        ("C", False, True, 1),
        ("C", False, False, 1),
        ("C", False, False, 2),
        ("C", False, False, 2),
    ]
    for i, (cls, rule, reread, writes) in enumerate(clean):
        rows.append(
            synthetic_row(
                "c0",
                "t",
                "clean",
                step=i,
                length=10,
                x=0.0,
                cls=cls,
                rule=rule,
                reread=reread,
                features=(float(writes),),
            )
        )
    for i in range(2):
        rows.append(
            synthetic_row(
                "f0",
                "t",
                "fault",
                parent="c0",
                code="R1",
                step=4 + i,
                length=9,
                x=0.0,
                post=True,
                success=False,
                rule=True,
                reread=False,
                features=(1.0,),
            )
        )
    rows.append(
        synthetic_row(
            "f9",
            "t",
            "fault",
            parent="c0",
            code="R1",
            step=1,
            length=9,
            x=0.0,
            own=False,
            success=False,
            rule=True,
            reread=True,
            features=(0.0,),
        )
    )  # a copy: ignored
    rows.append(
        synthetic_row(
            "c1",
            "t",
            "clean",
            step=0,
            length=3,
            x=0.0,
            success=False,
            rule=True,
            reread=True,
            features=(0.0,),
        )
    )  # a natural failure: ignored
    return StepTable(tuple(rows), ("prev_writes",))


def test_check_hit_and_false_alarm_rates() -> None:
    checks = evaluate_checks(checks_table())
    rule, reread = checks["rule"], checks["re-read"]
    assert (rule["hit"]["alarms"], rule["hit"]["steps"]) == (1, 4)
    assert (reread["hit"]["alarms"], reread["hit"]["steps"]) == (2, 4)
    assert (rule["false_alarm_clean"]["alarms"], rule["false_alarm_clean"]["steps"]) == (1, 10)
    assert (reread["false_alarm_clean"]["alarms"], reread["false_alarm_clean"]["steps"]) == (3, 10)
    assert (rule["after_mistake"]["alarms"], rule["after_mistake"]["steps"]) == (2, 2)
    assert reread["after_mistake"]["alarms"] == 0
    assert rule["hit"]["low"] < rule["hit"]["rate"] < rule["hit"]["high"]


def test_check_rates_by_fault_type_and_action_class() -> None:
    checks = evaluate_checks(checks_table())
    assert (
        checks["rule"]["hit_by_code"]["R1"]["alarms"] == 1
        and checks["rule"]["hit_by_code"]["M1"]["alarms"] == 0
    )
    assert checks["re-read"]["hit_by_code"]["M1"]["alarms"] == 2
    by_class = checks["re-read"]["false_alarm_clean_by_class"]
    assert (by_class["R"]["alarms"], by_class["R"]["steps"]) == (1, 4)
    assert (by_class["C"]["alarms"], by_class["C"]["steps"]) == (2, 6)
    assert by_class["I"]["steps"] == 0 and math.isnan(by_class["I"]["rate"])


def test_re_read_false_alarms_are_split_by_whether_a_write_came_first() -> None:
    reread = evaluate_checks(checks_table())["re-read"]
    before = reread["false_alarm_clean_before_first_write"]
    after = reread["false_alarm_clean_after_first_write"]
    # four clean steps come before any write, and nothing can have gone stale there
    assert (before["alarms"], before["steps"]) == (0, 4)
    assert (after["alarms"], after["steps"]) == (3, 6)


def test_the_rule_check_reports_why_it_alarmed() -> None:
    assert evaluate_checks(checks_table())["rule"]["reasons"] == {
        "unsupported_id": 4
    }  # 1 hit, 1 false, 2 after
    assert reread_cost(checks_table()) == 3.0


def reread_cost(table: StepTable) -> float:
    return float(evaluate_checks(table)["re-read"]["tool_calls_per_check"])


def test_a_table_without_the_write_count_still_evaluates() -> None:
    table = checks_table()
    bare = StepTable(table.rows, ("something_else",))
    checks = evaluate_checks(bare)
    assert checks["re-read"]["false_alarm_clean_before_first_write"]["steps"] == 0


# -- the file -----------------------------------------------------------------------------------------------------
def test_results_are_written_as_plain_json() -> None:
    text = to_json(
        {"a": np.float64(0.5), "b": float("nan"), "c": (1, np.int64(2)), "d": {"e": np.bool_(True)}}
    )
    assert json.loads(text) == {"a": 0.5, "b": None, "c": [1, 2], "d": {"e": True}}
    assert "NaN" not in text
