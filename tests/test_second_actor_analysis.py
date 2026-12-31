"""The two scripts that make the second actor's single analysis (ADR 0030): X6's natural-failure check and the X1 to X6 report.

They live in ``scripts/``, so the tests load them by path. Everything here uses made-up tables, a made-up database and made-up
result dictionaries: no recorded or collected run is read."""

from __future__ import annotations

import csv
import importlib.util
import json
import sqlite3
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def natural() -> ModuleType:
    return _load("natural_failure_check")


@pytest.fixture(scope="module")
def report() -> ModuleType:
    return _load("second_actor_report")


# -- X6: the natural-failure check ---------------------------------------------------------------------------------
def _write_clean_runs(
    directory: Path, runs: list[tuple[str, str, bool, int, float]]
) -> tuple[Path, Path]:
    """Step and score tables for made-up clean runs: (run id, task, failed, length, score of its one scored step).

    Each run also gets a step that does not hold an action and one that the run did not store itself, with scores that would
    change the answer if they were used; a planted-mistake run is included too and must be ignored."""
    steps = directory / "steps.csv"
    scores = directory / "scores.csv"
    columns = ["run_id", "step", "kind", "task_id", "run_success", "run_steps", "own", "has_action"]
    with (
        steps.open("w", encoding="utf-8", newline="") as sf,
        scores.open("w", encoding="utf-8", newline="") as cf,
    ):
        steps_out = csv.DictWriter(sf, fieldnames=columns)
        scores_out = csv.DictWriter(
            cf, fieldnames=["run_id", "step", "gbt", "logistic", "position"]
        )
        steps_out.writeheader()
        scores_out.writeheader()
        for run_id, task, failed, length, score in runs:
            base = {
                "run_id": run_id,
                "kind": "clean",
                "task_id": task,
                "run_success": "0" if failed else "1",
                "run_steps": str(length),
            }
            for step, own, has_action, value in (
                (0, "1", "1", score),
                (1, "1", "0", 0.99),  # no action: not scored
                (2, "0", "1", 0.99),  # not stored by this run: not scored
            ):
                steps_out.writerow({**base, "step": step, "own": own, "has_action": has_action})
                scores_out.writerow(
                    {"run_id": run_id, "step": step, "gbt": value, "logistic": 0.0, "position": 0.0}
                )
        steps_out.writerow(
            {
                "run_id": "planted-1",
                "step": 0,
                "kind": "fault",
                "task_id": "t1",
                "run_success": "0",
                "run_steps": "9",
                "own": "1",
                "has_action": "1",
            }
        )
        scores_out.writerow(
            {"run_id": "planted-1", "step": 0, "gbt": 0.99, "logistic": 0.0, "position": 0.0}
        )
    return steps, scores


def test_a_run_is_scored_by_its_highest_own_action_step_and_planted_runs_are_ignored(
    natural: ModuleType, tmp_path: Path
) -> None:
    steps, scores = _write_clean_runs(
        tmp_path, [("a", "t1", True, 8, 0.8), ("b", "t1", False, 8, 0.2)]
    )
    runs = natural.clean_runs(steps, scores, "gbt")
    assert [r["run_id"] for r in runs] == ["a", "b"]  # no planted run
    by_id = {r["run_id"]: r for r in runs}
    assert by_id["a"]["top"] == pytest.approx(0.8)  # not the 0.99 of the steps that do not count
    assert by_id["b"]["top"] == pytest.approx(0.2)
    assert by_id["a"]["failed"] is True and by_id["b"]["failed"] is False
    assert by_id["a"]["length"] == 8


def test_a_score_that_orders_failures_beats_chance_and_a_tied_length_does_not(
    natural: ModuleType, tmp_path: Path
) -> None:
    rows = [
        (f"r{i}", "t1" if i % 2 else "t2", i % 2 == 0, 8, 0.7 + 0.01 * i if i % 2 == 0 else 0.1)
        for i in range(40)
    ]
    steps, scores = _write_clean_runs(tmp_path, rows)
    result = natural.analyse(natural.clean_runs(steps, scores, "gbt"), draws=200, seed=1)
    assert result["clean_runs"] == 40 and result["failed"] == 20
    assert result["auc_of_highest_score"]["value"] == pytest.approx(1.0)
    assert result["auc_of_run_length"]["value"] == pytest.approx(0.5)  # every length is the same
    assert result["score_minus_length"]["value"] == pytest.approx(0.5)
    assert result["tasks"] == ["t1", "t2"]


def test_the_check_is_repeatable_and_says_too_few_when_every_run_passes(
    natural: ModuleType, tmp_path: Path
) -> None:
    rows = [(f"r{i}", "t1", i % 3 == 0, 5 + i % 4, 0.1 * (i % 7)) for i in range(30)]
    steps, scores = _write_clean_runs(tmp_path, rows)
    runs = natural.clean_runs(steps, scores, "gbt")
    assert natural.analyse(runs, 100, 7) == natural.analyse(runs, 100, 7)
    passing = [{**r, "failed": False} for r in runs]
    assert "too few" in natural.analyse(passing, 100, 7)["note"]


# -- X1, X2: planted mistakes that were applied ---------------------------------------------------------------------
def test_only_applied_planted_mistake_runs_are_read_from_the_store(
    report: ModuleType, tmp_path: Path
) -> None:
    store = tmp_path / "farevo.sqlite"
    db = sqlite3.connect(store)
    db.executescript(
        """
        create table faults (id text primary key, code text);
        create table runs (id text, parent_run_id text, task_id text, fault_id text,
                           kind text, applied integer, success integer);
        insert into faults values ('f1', 'M1'), ('f2', 'R1');
        insert into runs values ('x1', 'p1', 'tA', 'f1', 'fault', 1, 0);
        insert into runs values ('x2', 'p1', 'tA', 'f2', 'fault', 1, 1);
        insert into runs values ('x3', 'p2', 'tB', 'f1', 'fault', 0, 1);   -- not applied
        insert into runs values ('x4', 'p3', 'tB', null, 'clean', 1, 1);   -- a clean run
        insert into runs values ('x5', 'p1', 'tA', 'f1', 'resume', 1, 1);  -- a restart
        """
    )
    db.commit()
    db.close()
    found = report.applied_faults(store)
    assert sorted((r["parent"], r["code"], r["failed"]) for r in found) == [
        ("p1", "M1", True),
        ("p1", "R1", False),
    ]


def test_the_failure_share_resamples_parents_and_is_repeatable(report: ModuleType) -> None:
    rows = [
        {"parent": f"p{i % 5}", "code": "M1", "failed": i % 2 == 0, "task": "t"} for i in range(40)
    ]
    first = report.share_by_parent(rows, 300, 11)
    assert first == report.share_by_parent(rows, 300, 11)
    assert first["applied"] == 40 and first["failed"] == 20 and first["parents"] == 5
    assert first["share"] == pytest.approx(0.5)
    assert first["low"] <= first["share"] <= first["high"]
    empty = report.share_by_parent([], 300, 11)
    assert empty["applied"] == 0 and empty["share"] is None and empty["parents"] == 0


def test_the_type_table_covers_every_code_and_flags_small_groups(report: ModuleType) -> None:
    rows = [{"parent": "p", "code": "M1", "failed": k < 3} for k in range(6)] + [
        {"parent": "p", "code": "T1", "failed": True},
    ]
    table = report.by_type(rows)
    assert list(table) == list(report.CODES)
    assert table["M1"]["applied"] == 6 and table["M1"]["failed"] == 3
    assert table["M1"]["too_few"] is False and table["T1"]["too_few"] is True
    assert table["R1"]["applied"] == 0 and table["R1"]["share"] is None


# -- X4: the two re-read checks -----------------------------------------------------------------------------------
def _row(
    run_id: str,
    step: int,
    kind: str,
    *,
    mistake: bool,
    code: str,
    plain: int,
    writes: int,
    ok: bool,
) -> SimpleNamespace:
    return SimpleNamespace(
        run_id=run_id,
        step=step,
        kind=kind,
        own=True,
        has_action=True,
        run_success=ok,
        mistake=mistake,
        fault_code=code,
        reread_alarm=plain,
        features=[writes],
    )


def _table(memory: int, hits_plain: int, hits_aware: int) -> tuple[Any, dict[tuple[str, int], int]]:
    rows: list[SimpleNamespace] = []
    aware: dict[tuple[str, int], int] = {}
    for i in range(memory):
        rows.append(
            _row(
                f"f{i}",
                0,
                "fault",
                mistake=True,
                code="M1",
                plain=int(i < hits_plain),
                writes=1,
                ok=False,
            )
        )
        aware[(f"f{i}", 0)] = int(i < hits_aware)
    for i in range(
        10
    ):  # clean successful steps: 5 before the first write, 5 after (the check false-alarms on two)
        before = i < 5
        rows.append(
            _row(
                f"c{i}",
                0,
                "clean",
                mistake=False,
                code="",
                plain=int(not before and i < 7),
                writes=0 if before else 2,
                ok=True,
            )
        )
        aware[(f"c{i}", 0)] = 0
    return SimpleNamespace(rows=rows, feature_names=["prev_writes"]), aware


def test_the_memory_check_counts_found_mistakes_and_alarms_before_and_after_a_write(
    report: ModuleType,
) -> None:
    table, aware = _table(memory=20, hits_plain=19, hits_aware=15)
    found = report.x4(table, aware)
    memory = found["memory_corruption_mistakes"]
    assert memory["steps"] == 20 and memory["plain_alarms"] == 19 and memory["aware_alarms"] == 15
    assert found["clean_before_first_write"] == {
        "steps": 5,
        "plain_alarms": 0,
        "aware_alarms": 0,
        "plain_rate": 0.0,
        "aware_rate": 0.0,
    }
    assert found["clean_after_first_write"]["plain_alarms"] == 2
    assert found["too_few"] is False
    assert found["x4a_plain_holds"] is True  # 95% found, none before the first write
    assert (
        found["x4b_aware_holds"] is True
    )  # 75% found, none of the clean steps after a write alarmed


def test_the_memory_check_says_too_few_below_ten_mistakes_and_fails_a_weak_check(
    report: ModuleType,
) -> None:
    few = report.x4(*_table(memory=6, hits_plain=6, hits_aware=6))
    assert few["too_few"] is True and "x4a_plain_holds" not in few
    weak = report.x4(*_table(memory=20, hits_plain=10, hits_aware=5))
    assert weak["x4a_plain_holds"] is False and weak["x4b_aware_holds"] is False


# -- X5 and the rendered report ------------------------------------------------------------------------------------
def test_the_confirmation_numbers_are_read_without_a_verdict_word(
    report: ModuleType, tmp_path: Path
) -> None:
    assert report.x5(None)["computed"] is False
    assert report.x5(tmp_path / "missing.json")["computed"] is False
    path = tmp_path / "confirm-results.json"
    path.write_text(
        json.dumps(
            {
                "tasks": ["tA"],
                "left_out": ["tB"],
                "counts": {"parent_runs": 7, "total": {"planted": 12}},
                "fresh": {
                    "frozen policy": {"worst-case failure": 0.05},
                    "strongest simple": {"worst-case failure": 0.07},
                    "judge rollback": {"worst-case failure": 0.11},
                },
                "h1": {
                    "verdict": "consistent with",
                    "difference": {
                        "worst-case failure": {"estimate": -0.02, "low": -0.05, "high": 0.01}
                    },
                    "evolved_vs_judge": {
                        "worst-case failure": {"estimate": -0.06, "low": -0.09, "high": -0.03}
                    },
                    "detectable_effect": 0.04,
                },
            }
        ),
        encoding="utf-8",
    )
    found = report.x5(path)
    assert found["computed"] is True and found["parent_runs"] == 7
    assert found["worst_case_failure"]["frozen policy"] == 0.05
    assert found["detectable_effect"] == 0.04
    assert "verdict" not in json.dumps(found)  # the report quotes numbers only


def _interval(value: float) -> dict[str, float]:
    return {"value": value, "low": value - 0.1, "high": value + 0.1}


def _fake_result(*, x3_note: bool, x4_few: bool, x5_computed: bool) -> dict[str, Any]:
    group = {"applied": 12, "failed": 5, "share": 5 / 12, "low": 0.2, "high": 0.7, "too_few": False}
    types = {code: dict(group) for code in ("R1", "T1", "P1", "M1", "M2")}
    plain = {
        "steps": 20,
        "plain_alarms": 19,
        "aware_alarms": 15,
        "plain_rate": 0.95,
        "aware_rate": 0.75,
    }
    before = {
        "steps": 5,
        "plain_alarms": 0,
        "aware_alarms": 0,
        "plain_rate": 0.0,
        "aware_rate": 0.0,
    }
    after = {"steps": 5, "plain_alarms": 2, "aware_alarms": 0, "plain_rate": 0.4, "aware_rate": 0.0}
    x4: dict[str, Any] = {
        "memory_corruption_mistakes": plain,
        "clean_before_first_write": before,
        "clean_after_first_write": after,
        "too_few": x4_few,
    }
    if not x4_few:
        x4.update({"x4a_plain_holds": True, "x4b_aware_holds": False})
    x3: dict[str, Any] = (
        {
            "steps_in_pool": 100,
            "planted_steps": 0,
            "parents_with_a_planted_step": 0,
            "tasks_with_a_planted_step": [],
            "note": "too few planted steps to say",
        }
        if x3_note
        else {
            "steps_in_pool": 100,
            "planted_steps": 30,
            "parents_with_a_planted_step": 6,
            "tasks_with_a_planted_step": ["tA", "tB"],
            "gbt": _interval(0.7),
            "position": _interval(0.6),
            "difference": _interval(0.1),
            "carries_over": True,
            "beyond_position": False,
            "reference": "Qwen: made-up reference",
        }
    )
    x5: dict[str, Any] = (
        {
            "computed": True,
            "tasks": ["tA"],
            "left_out": [],
            "parent_runs": 6,
            "totals": {},
            "worst_case_failure": {
                "frozen policy": 0.05,
                "strongest simple": 0.07,
                "judge rollback": 0.1,
            },
            "frozen_minus_strongest_simple": _interval(-0.02),
            "frozen_minus_judge_rollback": _interval(-0.05),
            "detectable_effect": 0.04,
        }
        if x5_computed
        else {
            "computed": False,
            "note": "the confirmation did not produce a result file for these runs",
        }
    )
    return {
        "setup": {
            "model": "some/model",
            "mode": "thinking",
            "seed": 6000017,
            "tasks": ["tA", "tB"],
            "runs": "10 clean runs, 12 fault runs",
            "store_sha256": "ab" * 32,
            "draws": 2000,
            "bootstrap_seed": 6000017,
        },
        "x1": {
            "second": {
                "applied": 12,
                "failed": 5,
                "share": 5 / 12,
                "low": 0.2,
                "high": 0.7,
                "parents": 4,
            },
            "qwen": {
                "applied": 30,
                "failed": 14,
                "share": 14 / 30,
                "low": 0.3,
                "high": 0.6,
                "parents": 9,
            },
            "holds": True,
        },
        "x2": {"second": types, "qwen": types},
        "x3": x3,
        "x4": x4,
        "x4_qwen": {
            "memory_corruption_mistakes": plain,
            "clean_before_first_write": before,
            "clean_after_first_write": after,
        },
        "x5": x5,
        "x6a": {
            "clean_runs": 30,
            "failed": 12,
            "auc_of_highest_score": _interval(0.55),
            "auc_of_run_length": _interval(0.6),
            "score_minus_length": _interval(-0.05),
        },
        "x6b": {"clean_runs": 40, "failed": 0, "note": "too few runs of both kinds to say"},
    }


@pytest.mark.parametrize("x3_note", [False, True])
@pytest.mark.parametrize("x4_few", [False, True])
@pytest.mark.parametrize("x5_computed", [False, True])
def test_the_report_renders_every_branch_and_keeps_to_the_registered_words(
    report: ModuleType, x3_note: bool, x4_few: bool, x5_computed: bool
) -> None:
    text = report.render(_fake_result(x3_note=x3_note, x4_few=x4_few, x5_computed=x5_computed))
    for heading in (
        "## X1",
        "## X2",
        "## X3 (primary)",
        "## X4",
        "## X5 (exploratory)",
        "## X6 (exploratory)",
    ):
        assert heading in text
    assert "A descriptive replication, not a second confirmation" in text
    assert ("too few to say" in text) is x4_few
    assert ("**Carries over**" in text) is (not x3_note)
    assert ("Exploratory: no hypothesis" in text) is x5_computed
    assert "words supported and confirmed are not used" in text or not x5_computed
