"""The demonstration (``farevo demo``): the whole method on a small scale, on the synthetic world."""

from __future__ import annotations

import csv
import hashlib
import html
import json
from pathlib import Path
from typing import Any

import pytest

from farevo.cli import main
from farevo.demo import FILES, DemoSettings, data_files, render_html, run_demo
from simworld import two_fold_inputs, write_files

pytest.importorskip("pymoo")
pytest.importorskip("optuna")
pytest.importorskip("sklearn")
pytest.importorskip("scipy")


def small(**changes: Any) -> DemoSettings:
    """A search small enough for a test: 240 evaluations in generations of 20."""
    return DemoSettings(**{"evaluations": 240, "population": 20, **changes})


def make_data(folder: Path) -> Path:
    """The four files the demo reads, written from the synthetic world (two folds of two held-out tasks)."""
    inputs, folds = two_fold_inputs()
    steps, scores, outcomes = write_files(inputs, folds, folder)
    assert (steps.name, scores.name, outcomes.name) == (
        FILES["steps"],
        FILES["scores"],
        FILES["outcomes"],
    )
    with (folder / FILES["aware"]).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["run_id", "step", "plain_alarm", "aware_alarm", "changed", "unexplained"])
        for run in inputs.runs.values():
            for s in range(run.n):
                keep = bool(run.reread[s]) and s % 2 == 0
                writer.writerow(
                    [run.run_id, s, int(run.reread[s]), int(keep), int(run.reread[s]), int(keep)]
                )
    return folder


def tree(folder: Path) -> dict[str, str]:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.iterdir())
        if p.is_file()
    }


def timeless(results: dict[str, Any]) -> dict[str, Any]:
    """The results without the wall-clock times, which differ from run to run."""
    copy: dict[str, Any] = json.loads(json.dumps(results))
    copy.pop("seconds")
    copy["search"].pop("seconds")
    copy["search"].pop("simple_seconds")
    return copy


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, dict[str, Any]]:
    data = make_data(tmp_path_factory.mktemp("demo-data"))
    out = tmp_path_factory.mktemp("demo-out")
    results = run_demo(data, out, small(), say=lambda _: None)
    return data, out, results


def test_the_demo_runs_the_method_end_to_end_and_writes_both_files(
    made: tuple[Path, Path, dict[str, Any]],
) -> None:
    _, out, results = made
    assert (out / "demo-results.json").is_file() and (out / "demo-report.html").is_file()
    assert json.loads((out / "demo-results.json").read_text(encoding="utf-8")) == results
    assert results["kind"] == "farevo-demo"
    assert set(results["data"]["held_out"]) == {"task0", "task1"}  # fold 1 holds out two tasks
    assert set(results["data"]["train"]).isdisjoint(results["data"]["held_out"])
    assert results["search"]["front"] >= 1
    assert len(results["chosen"]["words"]) >= 7  # five classes, recovery, people, fallback
    assert set(results["held_out_scores"]) == {"evolved", "simple", "judge_rollback"}
    for name in ("evolved", "simple", "judge_rollback"):
        scored = results["held_out_scores"][name]
        assert 0.0 <= scored["cvar_fail"] <= 1.0 and scored["mean_cost"] > 0.0
        assert set(results["per_task"][name]) == {"task0", "task1"}
    # judge-guided rollback never asks and never checks
    assert results["held_out_scores"]["judge_rollback"]["mean_ask"] == 0.0
    assert results["held_out_scores"]["judge_rollback"]["n_checks"] == 0.0
    # what was chosen is feasible: it kept to the people limit on the training tasks
    assert results["rescored"]["evolved"]["mean_ask"] <= 0.02 + 1e-9


def test_the_page_shows_the_numbers_of_the_results_file(
    made: tuple[Path, Path, dict[str, Any]],
) -> None:
    _, out, results = made
    page = (out / "demo-report.html").read_text(encoding="utf-8")
    assert page == render_html(results)
    assert page.startswith("<!DOCTYPE html>") and "<svg" in page and "FAR-Evo demonstration" in page
    for task in results["data"]["held_out"]:
        assert task in page
    for name in ("evolved", "simple", "judge_rollback"):
        assert f"{100.0 * results['held_out_scores'][name]['cvar_fail']:.1f}%" in page
    for line in results["chosen"]["words"]:
        assert html.escape(line) in page
    assert "Do not quote these numbers" in page  # the demonstration says what it is


def test_the_demo_is_reproducible_and_leaves_its_inputs_alone(
    made: tuple[Path, Path, dict[str, Any]], tmp_path: Path
) -> None:
    data, _, results = made
    before = tree(data)
    again = run_demo(data, tmp_path / "again", small(), say=lambda _: None)
    assert timeless(again) == timeless(results)
    assert tree(data) == before
    other = run_demo(data, tmp_path / "other", small(seed=8), say=lambda _: None)
    assert other["settings"]["seed"] == 8 and other["settings"]["fold"] == 1


def test_both_rules_and_the_other_fold_work(
    made: tuple[Path, Path, dict[str, Any]], tmp_path: Path
) -> None:
    data, _, _ = made
    a = run_demo(data, tmp_path / "a", small(rule="A", fold=2), say=lambda _: None)
    assert set(a["data"]["held_out"]) == {"task2", "task3"} and a["settings"]["rule"] == "A"
    plain = run_demo(data, tmp_path / "plain", small(cell="qua-plain-v2"), say=lambda _: None)
    assert plain["settings"]["cell"] == "qua-plain-v2"


def test_bad_settings_and_missing_files_are_refused(
    made: tuple[Path, Path, dict[str, Any]], tmp_path: Path
) -> None:
    data, _, _ = made
    with pytest.raises(ValueError, match="rule"):
        DemoSettings(rule="C")
    with pytest.raises(ValueError, match="cell"):
        DemoSettings(cell="nope")
    with pytest.raises(ValueError, match="generation"):
        DemoSettings(evaluations=10, population=60)
    with pytest.raises(ValueError, match="fold 9"):
        run_demo(data, tmp_path / "x", small(fold=9), say=lambda _: None)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match=r"steps\.csv"):
        data_files(empty, need_aware=True)
    # the plain cells do not need the write-aware file
    assert "aware" in data_files(data, need_aware=True)


def test_the_command_line_runs_it_and_refuses_what_is_wrong(
    made: tuple[Path, Path, dict[str, Any]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data, _, _ = made
    out = tmp_path / "cli"
    argv = [
        "demo",
        "--data",
        str(data),
        "--out",
        str(out),
        "--evaluations",
        "240",
        "--population",
        "20",
    ]
    assert main(argv) == 0
    text = capsys.readouterr().out
    assert "Done in" in text and (out / "demo-report.html").is_file()
    assert main([*argv[:-4], "--fold", "7", "--evaluations", "240", "--population", "20"]) == 2
    assert "REFUSED" in capsys.readouterr().out
    assert main(["demo", "--data", str(tmp_path / "missing"), "--out", str(out)]) == 2
    assert "REFUSED" in capsys.readouterr().out
