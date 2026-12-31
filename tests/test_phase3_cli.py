"""The phase-3 commands, end to end, on a small synthetic world written to the same three files the real data uses."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from farevo.campaign import KINDS, Job, Plan, make_jobs, write_json
from farevo.cli import main
from simworld import two_fold_inputs, write_files

pytest.importorskip("pymoo")
pytest.importorskip("optuna")
pytest.importorskip("sklearn")

SMALL = {
    "--evaluations": "300",
    "--runs": "2",
    "--ablation-runs": "1",
    "--tune-trials": "2",
    "--tune-evaluations": "200",
    "--workers": "2",
}


def argv(files: tuple[Path, Path, Path], out: Path, **changes: str) -> list[str]:
    options = {**SMALL, **changes}
    steps, scores, outcomes = files
    command = [
        "search",
        "--steps",
        str(steps),
        "--scores",
        str(scores),
        "--outcomes",
        str(outcomes),
        "--out",
        str(out),
    ]
    for name, value in options.items():
        command += [name, value]
    return command


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> tuple[tuple[Path, Path, Path], Path]:
    """A small campaign that has been run once, shared by the tests that only read it."""
    root = tmp_path_factory.mktemp("phase3")
    inputs, folds = two_fold_inputs()
    files = write_files(inputs, folds, root / "data")
    out = root / "search"
    assert main(argv(files, out)) == 0
    return files, out


def test_the_job_list_covers_every_fold_kind_and_run_once() -> None:
    plan = Plan(runs=3, ablation_runs=2)
    jobs = make_jobs(plan, [1, 2, 3, 4])
    assert len(jobs) == 4 * (4 * 3 + 1 + 4 * 2)
    assert len({j.name for j in jobs}) == len(jobs)
    assert len({j.seed for j in jobs}) == len(jobs), "every job has its own seed"
    assert {j.kind for j in jobs} == set(KINDS)
    assert Job(2, "nsga2", 5).name == "nsga2-f2-r05"


def test_a_campaign_runs_every_job_leaves_no_litter_and_is_resumable(
    finished: tuple[tuple[Path, Path, Path], Path],
) -> None:
    _, out = finished
    jobs = make_jobs(Plan(runs=2, ablation_runs=1), [1, 2])
    assert len(list((out / "runs").glob("*.json"))) == len(jobs)
    assert (
        not list(out.rglob("*.lock"))
        and not list(out.rglob("*.error"))
        and not list(out.rglob("*.part"))
    )
    assert {p.name for p in (out / "tuning").glob("*.json")} == {"tuning-f1.json", "tuning-f2.json"}
    result = json.loads((out / "runs" / "nsga2-f1-r00.json").read_text(encoding="utf-8"))
    assert result["evaluations"] == 300 and result["fold"] == 1 and result["kind"] == "nsga2"
    assert (
        len(result["genes"]) == len(result["objectives"]) > 0 and result["settings"]["pop_size"] > 0
    )
    grid = json.loads((out / "runs" / "grid-f1-r00.json").read_text(encoding="utf-8"))
    assert grid["evaluations"] == 1024


def test_running_again_does_nothing_and_a_missing_result_is_made_again(
    finished: tuple[tuple[Path, Path, Path], Path],
) -> None:
    files, out = finished
    runs = out / "runs"
    before = {p.name: p.stat().st_mtime_ns for p in runs.glob("*.json")}
    assert main(argv(files, out)) == 0
    assert {p.name: p.stat().st_mtime_ns for p in runs.glob("*.json")} == before

    def content(name: str) -> dict[str, object]:
        data: dict[str, object] = json.loads((runs / name).read_text(encoding="utf-8"))
        data.pop("seconds")  # how long it took is the one thing that differs
        return data

    kept = content("random-f2-r01.json")
    (runs / "random-f2-r01.json").unlink()
    (runs / "hill-f1-r00.lock").write_text(
        "", encoding="utf-8"
    )  # a worker that died, with no result for this job
    (runs / "hill-f1-r00.json").unlink()
    assert main(argv(files, out)) == 0
    assert content("random-f2-r01.json") == kept, "the same seed gives the same run"
    assert (runs / "hill-f1-r00.json").exists() and not (runs / "hill-f1-r00.lock").exists()


def test_a_folder_is_not_reused_for_a_different_budget_or_different_data(
    finished: tuple[tuple[Path, Path, Path], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    files, out = finished
    assert main(argv(files, out, **{"--evaluations": "400"})) == 2
    assert "different evaluations" in capsys.readouterr().out
    other = files[1].with_name("other-scores.csv")
    other.write_text(files[1].read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert main(argv((files[0], other, files[2]), out)) == 2
    assert "scores_sha256" in capsys.readouterr().out


def test_the_policies_command_writes_results_a_report_fronts_and_chosen_policies(
    finished: tuple[tuple[Path, Path, Path], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _, out = finished
    elsewhere = out.parent / "results"
    assert (
        main(["policies", "--out", str(out), "--results", str(elsewhere), "--bootstrap", "40"]) == 0
    )
    assert sorted(f.name for f in elsewhere.iterdir()) == [
        "chosen-policies.json",
        "fronts.csv",
        "policy-report.md",
        "policy-results.json",
    ]
    assert not (out / "policy-results.json").exists(), "the runs' folder is left as it was"
    assert main(["policies", "--out", str(out), "--bootstrap", "40"]) == 0
    printed = capsys.readouterr().out
    assert "pre-registered test" in printed
    results = json.loads((out / "policy-results.json").read_text(encoding="utf-8"))
    assert set(results) >= {
        "provenance",
        "search_comparison",
        "selection",
        "held_out",
        "break_even",
        "predictions",
    }
    assert [p["number"] for p in results["predictions"]] == [1, 2, 3, 4, 5, 6]
    verdicts = {"held", "partly held", "did not hold", "cannot be judged"}
    assert {p["verdict"] for p in results["predictions"]} <= verdicts
    assert all(p["held"] == (p["verdict"] == "held") for p in results["predictions"])
    for other in (
        "random search policy",
        "hill-climbing policy",
        "greedy policy",
        "best of the 1,024 check assignments",
    ):
        assert f"{other} vs strongest simple strategy" in results["held_out"]["differences"]
        assert set(results["held_out"]["by_fold"]["1"][other]) >= {"worst-case failure", "cost"}
    for crossed in (
        "strongest simple strategy plus the evolved checks",
        "evolved without its checks",
    ):
        assert f"{crossed} vs strongest simple strategy" in results["held_out"]["differences"]
        assert crossed in results["held_out"]["pooled"]
    assert isinstance(results["held_out"]["check_removal"], list)
    report = (elsewhere / "policy-report.md").read_text(encoding="utf-8")
    assert "## Do better fronts give better policies on unseen tasks?" in report
    assert (
        "## Where does the gain come from: the checks or the recovery rule? (exploratory)" in report
    )
    assert "### Which checks matter on which held-out task?" in report
    assert "| strongest simple strategy |" in report and "fold 1: training -> held out" in report
    main_test = results["held_out"]["main_test"]
    assert set(main_test["differences"]) == {"worst-case failure", "mean failure", "cost", "harm"}
    interval = main_test["differences"]["worst-case failure"]
    assert interval["low"] <= interval["estimate"] + 1e-9 and interval["low"] <= interval["high"]
    assert results["break_even"]["rows"][0]["level"] == "blend100"
    assert results["provenance"]["plan"]["evaluations"] == 300
    campaign = json.loads((out / "campaign.json").read_text(encoding="utf-8"))
    assert results["provenance"]["search_code_hash"] == campaign["fingerprint"]["farevo_code_hash"]
    assert "the searches ran on" in (elsewhere / "policy-report.md").read_text(encoding="utf-8")
    thirds = results["held_out"]["by_assumption"]["second_hit"]["thirds"]
    assert [t["futures"] for t in thirds.values()] == [67, 67, 66]
    ranges = [t["range"] for t in thirds.values()]
    assert ranges[0][1] <= ranges[1][0] + 1e-12 and ranges[1][1] <= ranges[2][0] + 1e-12, (
        "the thirds are ordered"
    )
    assert set(results["held_out"]["by_assumption"]) == {
        "second_hit",
        "second_false_alarm",
        "judge_exact",
        "human_resolves",
        "fault_frequency",
    }
    report = (out / "policy-report.md").read_text(encoding="utf-8")
    assert report.startswith("# FAR-Evo phase 3") and "The answer" in report
    with (out / "fronts.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and {r["kind"] for r in rows} >= {"nsga2", "grid", "A4"}
    chosen = json.loads((out / "chosen-policies.json").read_text(encoding="utf-8"))
    assert set(chosen) == {"1", "2"} and chosen["1"]["evolved"]["policy"]["words"]


def test_the_policies_command_is_repeatable(finished: tuple[tuple[Path, Path, Path], Path]) -> None:
    _, out = finished
    assert main(["policies", "--out", str(out), "--bootstrap", "40"]) == 0
    first = json.loads((out / "policy-results.json").read_text(encoding="utf-8"))
    assert main(["policies", "--out", str(out), "--bootstrap", "40"]) == 0
    second = json.loads((out / "policy-results.json").read_text(encoding="utf-8"))
    first["provenance"].pop("analysis_seconds")
    second["provenance"].pop("analysis_seconds")
    assert first == second


def test_bad_arguments_and_missing_files_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs, folds = two_fold_inputs()
    files = write_files(inputs, folds, tmp_path / "data")
    assert main(argv(files, tmp_path / "o", **{"--runs": "0"})) == 2
    assert "--runs" in capsys.readouterr().out
    assert main(argv((files[0], tmp_path / "missing.csv", files[2]), tmp_path / "o")) == 2
    assert "does not exist" in capsys.readouterr().out
    assert main(["policies", "--out", str(tmp_path / "nothing")]) == 2
    assert "holds no campaign" in capsys.readouterr().out
    assert not (tmp_path / "o").exists(), "a refused command writes nothing"


def test_the_policies_command_says_when_the_searches_are_unfinished(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs, folds = two_fold_inputs()
    files = write_files(inputs, folds, tmp_path / "data")
    out = tmp_path / "half"
    out.mkdir()
    write_json(
        out / "campaign.json",
        {
            "plan": {
                "evaluations": 300,
                "runs": 2,
                "ablation_runs": 1,
                "tune_trials": 0,
                "tune_evaluations": 100,
                "bootstrap_draws": 40,
                "workers": 1,
            },
            "steps": str(files[0]),
            "scores": str(files[1]),
            "outcomes": str(files[2]),
        },
    )
    assert main(["policies", "--out", str(out)]) == 2
    assert "no results yet" in capsys.readouterr().out


def test_the_runner_still_imports_none_of_the_analysis_libraries() -> None:
    code = (
        "import sys, farevo.cli\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in {'pymoo', 'optuna', 'sklearn', 'scipy'})\n"
        "assert not bad, bad\n"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env=os.environ,
    )
    assert done.returncode == 0, done.stderr
