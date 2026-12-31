"""The second-actor scripts (ADR 0030 and its amendment 2).

They live in ``scripts/`` (not in the package), so the tests load them by path. Everything here uses made-up databases and
made-up rows: no recorded or fresh run is read."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
from pathlib import Path
from types import ModuleType
from typing import Any

import make_second_actor_notebook as builder
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def counts() -> ModuleType:
    return _load("second_actor_counts")


def _candidates(target: Path) -> list[tuple[str, str, bool, Any]]:
    """The CANDIDATES a notebook's settings cell defines (the cell is plain constants)."""
    notebook = json.loads(target.read_text(encoding="utf-8"))
    names: dict[str, Any] = {}
    exec(compile("".join(notebook["cells"][1]["source"]), "settings", "exec"), names)
    found: list[tuple[str, str, bool, Any]] = names["CANDIDATES"]
    return found


def test_the_scripts_settings_are_the_notebooks_settings(counts: ModuleType) -> None:
    expected: dict[str, tuple[str, bool, str, list[list[str]]]] = {}
    for name, model, thinking, extra in _candidates(
        builder.TARGET
    ):  # round 1: one set of arguments
        expected[name] = (model, thinking, "other", [extra])
    for name, model, thinking, alternatives in _candidates(builder.TARGET_ROUND2):
        expected[name] = (model, thinking, "qwen" if "Qwen" in model else "other", alternatives)
    assert expected == counts.CANDIDATES
    assert set(counts.ROUND_ONE) <= set(counts.CANDIDATES) and counts.FALLBACK in counts.CANDIDATES
    assert counts.RERUN_OF == {"r1-llama-8b-raw": "r1-llama-8b"}
    assert counts.CANDIDATES[counts.FALLBACK][2] == "qwen"


def _row(
    name: str,
    passing: int,
    passed: int = 0,
    runs: int = 36,
    unreadable: int = 0,
    seconds_per_call: float = 1.0,
) -> dict[str, Any]:
    """A trial row with the fields the rule reads; the passing tasks are made up (t1, t2, ...)."""
    failed = runs - passed
    return {
        "name": name,
        "runs": runs,
        "passed": passed,
        "tasks_passing": passing,
        "passing_tasks": [f"t{i}" for i in range(1, passing + 1)],
        "failed_runs": failed,
        "failed_by_unreadable_replies": unreadable,
        "unreadable_share_of_runs": unreadable / runs if runs else 0.0,
        "seconds_per_call": seconds_per_call,
    }


def test_another_family_that_reaches_four_tasks_beats_a_stronger_fallback(
    counts: ModuleType,
) -> None:
    rows = [_row("glm4-9b", 4, passed=15), _row("qwen3-14b-awq", 7, passed=26)]
    rule = counts.apply_rule(rows, [])
    assert rule["choice"]["name"] == "glm4-9b"
    assert rule["choice"]["tasks"] == ["t1", "t2", "t3", "t4"]
    assert rule["ranking"] == ["qwen3-14b-awq", "glm4-9b"]  # the plain ranking is not the choice
    assert rule["ranking_other_family"] == ["glm4-9b"]
    assert "another family" in rule["verdict"]


def test_the_fallback_is_chosen_only_when_no_other_family_reaches_four(counts: ModuleType) -> None:
    rows = [
        _row("glm4-9b", 3, passed=9),
        _row("granite-8b", 0),
        _row("qwen3-14b-awq", 5, passed=20),
    ]
    rule = counts.apply_rule(rows, ["olmo3-7b-think-r2"])
    assert rule["choice"]["name"] == "qwen3-14b-awq"
    assert rule["choice"]["model"] == "Qwen/Qwen3-14B-AWQ" and rule["choice"]["thinking"] is True
    assert rule["choice"]["tasks"] == ["t1", "t2", "t3", "t4", "t5"]
    assert "second size, not a second family" in rule["verdict"]


def test_there_is_no_second_actor_when_even_the_fallback_misses_four_tasks(
    counts: ModuleType,
) -> None:
    rows = [_row("glm4-9b", 1, passed=3), _row("qwen3-14b-awq", 3, passed=12)]
    rule = counts.apply_rule(rows, [])
    assert rule["choice"] is None
    assert "no second actor" in rule["verdict"] and "evidence" in rule["verdict"]


def test_before_round_two_the_verdict_still_points_to_the_next_steps(counts: ModuleType) -> None:
    rows = [_row("granite-8b", 0, passed=1, unreadable=0), _row("r1-llama-8b", 0, unreadable=36)]
    rule = counts.apply_rule(rows, ["olmo3-7b-think"])
    assert rule["choice"] is None and "format re-run test, then the fallback" in rule["verdict"]
    rerun = rule["format_rerun"]
    assert rerun["allowed"] and rerun["setting"] == "r1-llama-8b" and rerun["used_by"] == []
    assert (rerun["lost_to_unreadable_replies"], rerun["unsuccessful_runs"]) == (36, 71)
    held = {text.split(" ")[0]: value for text, value in rule["predictions"].items()}
    assert held == {
        "T1": False,
        "T2": True,
        "T3": True,
    }  # none passes 4, none passes 7, one never started


def test_a_rerun_row_is_recorded_as_the_use_of_the_one_allowed_rerun(counts: ModuleType) -> None:
    rows = [_row("granite-8b", 0, passed=1), _row("r1-llama-8b", 0, unreadable=36)]
    rows.append(_row("r1-llama-8b-raw", 2, passed=8, unreadable=4))
    rule = counts.apply_rule(rows, [])
    assert rule["format_rerun"]["used_by"] == ["r1-llama-8b-raw"]
    # the re-run row, not the first, stands in the ranking when it passes more tasks
    assert rule["ranking_other_family"][0] == "r1-llama-8b-raw"
    held = {text.split(" ")[0]: value for text, value in rule["predictions"].items()}
    assert held["T6"] is True  # 4 of 36 runs unreadable: fewer than half


def test_the_round_two_predictions(counts: ModuleType) -> None:
    rows = [
        _row("glm4-9b", 2, passed=7),
        _row("r1-llama-8b-raw", 0, passed=0, unreadable=30),
        _row("olmo3-7b-think-r2", 5, passed=18, runs=36),
        _row("qwen3-14b-awq", 6, passed=22),
    ]
    held = {t.split(" ")[0]: v for t, v in counts.apply_rule(rows, [])["predictions"].items()}
    assert held == {
        "T4": True,  # the fallback passes 4 or more tasks
        "T5": False,  # Olmo passes 5: an other-family setting reaches 4
        "T6": False,  # 30 of 36 unreadable
        "T7": True,  # Olmo ran its 36 runs
    }
    held = {
        t.split(" ")[0]: v
        for t, v in counts.apply_rule([_row("olmo3-7b-think-r2", 0, runs=0)], [])[
            "predictions"
        ].items()
    }
    assert held == {"T5": True, "T7": False}


def test_the_serve_arguments_the_notebook_saved_are_the_ones_reported(counts: ModuleType) -> None:
    rows = [_row("olmo3-7b-think-r2", 4, passed=16)]
    saved = {"olmo3-7b-think-r2": ["--enable-log-requests", "--enable-log-outputs"]}
    chosen = counts.apply_rule(rows, [], saved)["choice"]
    assert chosen["serve_args"] == saved["olmo3-7b-think-r2"]
    first = counts.apply_rule(rows, [])["choice"]  # nothing saved: the first set the notebook tries
    assert first["serve_args"][:2] == ["--reasoning-parser", "olmo3"]


def _store(path: Path, model: str, passes: list[tuple[str, int, str]]) -> None:
    """A made-up trial store: (task, success, ending) per clean run, and one session of 10 minutes."""
    db = sqlite3.connect(path)
    db.executescript(
        "create table meta (key text, value text);"
        "create table runs (task_id text, success int, termination text, live_calls int, kind text);"
        "create table sessions (started_at text, ended_at text);"
    )
    db.execute(
        "insert into meta values ('fingerprint', ?)", (json.dumps({"actor": {"model": model}}),)
    )
    db.executemany(
        "insert into runs values (?, ?, ?, 10, 'clean')",
        [(task, success, ending) for task, success, ending in passes],
    )
    db.execute("insert into sessions values ('2026-12-28T00:00:00', '2026-12-28T00:10:00')")
    db.commit()
    db.close()


def test_a_folder_lists_only_the_settings_it_holds(counts: ModuleType, tmp_path: Path) -> None:
    runs = [(f"task{i}", int(i % 3 != 0), "final_answer") for i in range(1, 13) for _ in range(3)]
    _store(tmp_path / "trial-glm4-9b.sqlite", "zai-org/GLM-4-9B-0414", runs)
    (tmp_path / "vllm-olmo3-7b-think-r2-1.log").write_text("it did not start\n", encoding="utf-8")
    # round 2's R1 setting has a numbered log and must not be taken for round 1's `r1-llama-8b`
    (tmp_path / "vllm-r1-llama-8b-raw-1.log").write_text("no store\n", encoding="utf-8")
    (tmp_path / "serve-glm4-9b.json").write_text(
        json.dumps({"name": "glm4-9b", "serve_args": []}), encoding="utf-8"
    )
    found = counts.trial(tmp_path)
    assert [r["name"] for r in found["rows"]] == ["glm4-9b"]
    assert found["rows"][0]["runs"] == 36 and found["rows"][0]["tasks_judged"] == 12
    # tasks 3, 6, 9 and 12 never pass; the other eight always do
    assert found["rows"][0]["tasks_passing"] == 8
    assert sorted(found["rule"]["did_not_run"]) == ["olmo3-7b-think-r2", "r1-llama-8b-raw"]
    assert found["rule"]["choice"]["name"] == "glm4-9b"


def test_the_trial_of_round_one_is_read_as_before(counts: ModuleType, tmp_path: Path) -> None:
    """Round 1's folder: two stores and Olmo's log. Round 2's settings are not reported as missing."""
    wrong = [(f"task{i}", 0, "final_answer") for i in range(1, 13) for _ in range(3)]
    unreadable = [(f"task{i}", 0, "parse_failure_limit") for i in range(1, 13) for _ in range(3)]
    _store(tmp_path / "trial-granite-8b.sqlite", "ibm-granite/granite-3.3-8b-instruct", wrong)
    _store(
        tmp_path / "trial-r1-llama-8b.sqlite",
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        unreadable,
    )
    (tmp_path / "vllm-olmo3-7b-think.log").write_text("the server exited\n", encoding="utf-8")
    rule = counts.trial(tmp_path)["rule"]
    assert rule["did_not_run"] == ["olmo3-7b-think"]
    assert rule["choice"] is None
    assert (
        rule["format_rerun"]["allowed"] is False
    )  # 36 of 72 is exactly half: the rule says more than half
