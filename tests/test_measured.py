"""The report on what was measured (ADR 0029): intervals over parent runs, hit and false-alarm rates, the judge, the
reviewer's note, and the rule that turns them into the simulator's ranges."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from farevo.cli import main
from farevo.futures import FutureRanges
from farevo.jobs import JobKind
from farevo.measured import (
    Row,
    auc,
    cluster_auc,
    cluster_mean,
    hint_report,
    judge_report,
    measured_ranges,
    read_rows,
    report,
    slug,
    verifier_report,
    write_report,
)
from farevo.steptable import build_step_table, write_csv
from farevo.store import Store

DRAWS = 200


@pytest.fixture(scope="module")
def rows(reference: Store, tmp_path_factory: pytest.TempPathFactory) -> list[Row]:
    path = tmp_path_factory.mktemp("steps") / "steps.csv"
    write_csv(build_step_table(reference), path)
    return read_rows(path)


def verify_records(rows: list[Row], alarm: Any, p: Any = None) -> list[dict[str, Any]]:
    return [
        {
            "kind": "verify",
            "run_id": r.run_id,
            "step": r.step,
            "mistake": alarm(r),
            "p_mistake": p(r) if p else None,
        }
        for r in rows
        if r.has_action
    ]


# -- intervals ---------------------------------------------------------------------------------------------------------
def test_a_mean_is_resampled_by_whole_clusters() -> None:
    rate = cluster_mean(["a", "a", "b"], [1.0, 1.0, 0.0], draws=DRAWS)
    assert rate.n == 3 and rate.clusters == 2 and rate.estimate == pytest.approx(2 / 3)
    assert 0.0 <= rate.lo <= rate.estimate <= rate.hi <= 1.0
    # two clusters give only the draws {0, 1/3...}: a cluster is never split, so the interval cannot be narrower
    same = cluster_mean(["a", "b"], [1.0, 1.0], draws=DRAWS)
    assert (same.lo, same.hi) == (1.0, 1.0)
    empty = cluster_mean([], [], draws=DRAWS)
    assert empty.n == 0 and math.isnan(empty.estimate)


def test_the_same_seed_gives_the_same_interval() -> None:
    clusters = [str(i % 7) for i in range(40)]
    values = [float(i % 3 == 0) for i in range(40)]
    assert cluster_mean(clusters, values, DRAWS, 5) == cluster_mean(clusters, values, DRAWS, 5)
    assert cluster_mean(clusters, values, DRAWS, 5) != cluster_mean(clusters, values, DRAWS, 6)


def test_an_auc_counts_ties_half() -> None:
    assert auc(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == 1.0
    assert auc(np.array([0.1]), np.array([0.9])) == 0.0
    assert auc(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == 0.5
    assert auc(np.array([0.7, 0.3]), np.array([0.5])) == 0.5
    assert math.isnan(auc(np.array([]), np.array([0.5])))
    perfect = cluster_auc([("a", 0.9), ("b", 0.8)], [("a", 0.1), ("c", 0.2), ("c", 0.3)], draws=50)
    assert perfect.estimate == 1.0 and perfect.lo == 1.0


# -- the second model ------------------------------------------------------------------------------------------------------
def test_a_perfect_reviewer_finds_every_planted_mistake_and_raises_no_false_alarm(
    rows: list[Row],
) -> None:
    assert any(r.group == "harmful" for r in rows) and any(r.group == "ordinary" for r in rows)
    result = verifier_report(
        rows, verify_records(rows, lambda r: r.mistake, lambda r: 0.9 if r.mistake else 0.1), DRAWS
    )
    assert result["hit_harmful"]["estimate"] == 1.0
    assert result["false_alarm_ordinary"]["estimate"] == 0.0
    assert result["auc_harmful_vs_ordinary"]["estimate"] == 1.0
    assert result["unreadable"] == 0


def test_a_reviewer_who_always_alarms_hits_everything_and_is_always_wrong_on_fine_steps(
    rows: list[Row],
) -> None:
    result = verifier_report(rows, verify_records(rows, lambda r: True), DRAWS)
    assert (
        result["hit_harmful"]["estimate"] == 1.0
        and result["false_alarm_ordinary"]["estimate"] == 1.0
    )
    assert result["false_alarm_ordinary_in_successful_runs"]["estimate"] == 1.0
    assert set(result["false_alarm_by_class"]) == {"R", "C", "K", "P", "I"}


def test_an_unreadable_reply_raises_no_alarm_and_is_counted(rows: list[Row]) -> None:
    records = verify_records(rows, lambda r: True)
    for record in records[::4]:
        record["mistake"] = None
    result = verifier_report(rows, records, DRAWS)
    assert result["unreadable"] == len(records[::4])
    assert result["unreadable_share"] == pytest.approx(len(records[::4]) / len(records))
    assert (
        result["false_alarm_ordinary"]["estimate"] < 1.0
    )  # the unreadable ones stay in the count, unflagged


def test_steps_without_a_record_are_not_counted(rows: list[Row]) -> None:
    only_clean = [
        r
        for r in verify_records(rows, lambda r: r.mistake)
        if r["run_id"] in {x.run_id for x in rows if x.kind == "clean"}
    ]
    result = verifier_report(rows, only_clean, DRAWS)
    assert result["hit_harmful"]["n"] == 0 and result["false_alarm_ordinary"]["n"] > 0


# -- the judge ------------------------------------------------------------------------------------------------------------------
def judge_records(rows: list[Row], shift: int | None) -> list[dict[str, Any]]:
    return [
        {
            "kind": "judge",
            "run_id": r.run_id,
            "step": -1,
            "pred_step": None if shift is None else r.step + shift,
        }
        for r in rows
        if r.group == "harmful"
    ]


def test_a_judge_that_names_the_planted_step_is_exact(rows: list[Row]) -> None:
    result = judge_report(rows, judge_records(rows, 0), DRAWS)
    assert result["exact"]["estimate"] == 1.0 and result["within_one"]["estimate"] == 1.0
    assert result["planted_failures_scored"] == sum(r.group == "harmful" for r in rows)


def test_a_judge_one_step_late_is_not_exact_but_is_within_one(rows: list[Row]) -> None:
    result = judge_report(rows, judge_records(rows, 1), DRAWS)
    assert result["exact"]["estimate"] == 0.0 and result["within_one"]["estimate"] == 1.0


def test_a_judge_with_no_readable_answer_is_never_right(rows: list[Row]) -> None:
    result = judge_report(rows, judge_records(rows, None), DRAWS)
    assert (
        result["exact"]["estimate"] == 0.0
        and result["unreadable"] == result["planted_failures_scored"]
    )


# -- the reviewer's note ------------------------------------------------------------------------------------------------------------
def note_records(
    reference: Store, rows: list[Row], level: str, success: bool, reps: int = 2
) -> list[dict[str, Any]]:
    planted = {r.run_id: r for r in rows if r.group == "harmful"}
    out = []
    for run in reference.runs(JobKind.FAULT):
        if run.id in planted:
            for rep in range(reps):
                out.append(
                    {
                        "kind": "hint",
                        "run_id": run.id,
                        "step": planted[run.id].step + 1,
                        "level": level,
                        "rep": rep,
                        "success": success,
                    }
                )
    return out


def test_the_note_is_compared_with_the_stored_restarts_of_the_same_failures(
    reference: Store, rows: list[Row]
) -> None:
    result = hint_report(reference, rows, note_records(reference, rows, "L2", True), DRAWS)
    block = result["L2"]
    assert block["failures"] > 0 and block["with_note"]["estimate"] == 1.0
    gain = block["difference"]["estimate"]
    assert gain == pytest.approx(
        1.0 - block["without_note"]["estimate"]
    )  # the same failures on both sides
    assert "L1" not in result


def test_a_note_that_never_helps_shows_no_gain_over_a_restart_that_always_works(
    reference: Store, rows: list[Row]
) -> None:
    result = hint_report(reference, rows, note_records(reference, rows, "L1", False), DRAWS)
    assert result["L1"]["with_note"]["estimate"] == 0.0
    assert result["L1"]["difference"]["estimate"] <= 0.0


# -- the measured world --------------------------------------------------------------------------------------------------------
def rate(estimate: float, lo: float, hi: float) -> dict[str, float]:
    return {"n": 10, "clusters": 5, "estimate": estimate, "lo": lo, "hi": hi}


def test_the_measured_ranges_follow_the_rule_and_keep_what_could_not_be_measured() -> None:
    result = {
        "second": {
            "hit_harmful": rate(0.6, 0.5, 0.7),
            "false_alarm_ordinary": rate(0.1, 0.05, 0.2),
        },
        "judge": {"a": {"exact": rate(0.4, 0.3, 0.5)}, "b": {"exact": rate(0.6, 0.45, 0.8)}},
        "hint": {"L2": {"with_note": rate(0.8, 0.65, 0.9)}},
    }
    assumed = FutureRanges()
    ranges = measured_ranges(result, assumed)
    assert ranges.second_hit == (0.5, 0.7) and ranges.second_false_alarm == (0.05, 0.2)
    assert ranges.judge_exact == (0.3, 0.8)  # both judges' intervals are covered
    assert ranges.human_resolves == (0.65, 1.0)  # a person can only do better than a note
    assert (
        ranges.fault_frequency == assumed.fault_frequency
        and ranges.task_check_miss == assumed.task_check_miss
    )


def test_a_range_stays_inside_zero_and_one() -> None:
    result = {
        "second": {
            "hit_harmful": rate(0.99, 0.95, 1.2),
            "false_alarm_ordinary": rate(0.0, -0.1, 0.02),
        },
        "judge": {"a": {"exact": rate(0.5, 0.4, 0.6)}},
        "hint": {"L2": {"with_note": rate(0.5, 0.4, 0.6)}},
    }
    ranges = measured_ranges(result)
    assert ranges.second_hit == (0.95, 1.0) and ranges.second_false_alarm == (0.0, 0.02)


# -- the whole report ---------------------------------------------------------------------------------------------------------------
def test_the_report_reads_the_files_a_measurement_wrote_and_is_saved_as_json(
    reference: Store, rows: list[Row], tmp_path: Path
) -> None:
    model = "ibm-granite/granite-3.3-8b-instruct"
    folder = tmp_path / "measured"
    folder.mkdir()

    def save(name: str, records: list[dict[str, Any]]) -> None:
        (folder / name).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    save(f"verify-{slug(model)}.jsonl", verify_records(rows, lambda r: r.mistake))
    save(f"judge-{slug(model)}.jsonl", judge_records(rows, 0))
    save("judge-Qwen_Qwen3-8B.jsonl", judge_records(rows, 1))
    save("hint-Qwen_Qwen3-8B.jsonl", note_records(reference, rows, "L2", True))
    result = report(reference, rows, folder, second=model, draws=DRAWS)
    assert result["second"] is result["verify"][slug(model)]
    assert set(result["judge"]) == {slug(model), "Qwen_Qwen3-8B"}
    assert result["judge"][slug(model)]["exact"]["estimate"] == 1.0
    assert result["judge"]["Qwen_Qwen3-8B"]["exact"]["estimate"] == 0.0
    write_report(result, tmp_path / "out")
    saved = json.loads((tmp_path / "out" / "measured-rates.json").read_text(encoding="utf-8"))
    assert saved["hint"]["L2"]["with_note"]["estimate"] == 1.0


def test_the_report_command_reads_what_the_measure_command_wrote(
    reference: Store, rows: list[Row], tmp_path: Path
) -> None:
    steps = tmp_path / "steps.csv"
    write_csv(build_step_table(reference), steps)
    folder = tmp_path / "measured"
    for stage in ("verify", "judge", "hint"):
        argv = ["measure", "--stage", stage, "--store", str(reference.path), "--out", str(folder)]
        argv += ["--provider", "mock-reference", "--model", "mock-reference", "--concurrency", "4"]
        argv += ["--samples", "1", "--levels", "L2"]
        assert main(argv) == 0
    out = tmp_path / "report"
    argv = [
        "measure-report",
        "--store",
        str(reference.path),
        "--steps",
        str(steps),
        "--measured",
        str(folder),
    ]
    assert main([*argv, "--out", str(out), "--draws", "50", "--second", "mock-reference"]) == 0
    saved = json.loads((out / "measured-rates.json").read_text(encoding="utf-8"))
    assert saved["second_model"] == "mock-reference" and saved["hint"]["L2"]["failures"] > 0
    assert "Restart with a L2 note" in (out / "measured-rates.md").read_text(encoding="utf-8")
    assert (
        out / "measured-world.json"
    ).exists()  # every part was measured, so the ranges are written
