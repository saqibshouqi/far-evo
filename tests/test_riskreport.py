"""Running the risk protocol from a file: what it writes, that the scores line up with their folds, and that it repeats."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip(
    "sklearn", reason="the risk model needs the analysis extra: uv sync --extra analysis"
)

from farevo.config import farevo_source_hash, file_sha256
from farevo.risk import MODEL_KINDS, RiskSettings
from farevo.riskeval import to_json
from farevo.riskreport import run_risk
from farevo.steptable import read_csv, write_csv
from synthetic import synthetic_table

FOLDS = (2, 2, 2)


@dataclass(frozen=True)
class Outputs:
    steps: Path
    out: Path
    results: dict[str, Any]
    messages: list[str]


def run(work: Path, name: str = "out", **kwargs: Any) -> Outputs:
    steps = work / "steps.csv"
    if not steps.exists():
        write_csv(synthetic_table(tasks=6, parents=8), steps)
    messages: list[str] = []
    settings = RiskSettings(tune=False, fold_sizes=FOLDS)
    results = run_risk(steps, work / name, settings, draws=40, say=messages.append, **kwargs)
    return Outputs(steps, work / name, results, messages)


@pytest.fixture(scope="module")
def outputs(tmp_path_factory: pytest.TempPathFactory) -> Outputs:
    return run(tmp_path_factory.mktemp("risk"))


def test_three_files_are_written(outputs: Outputs) -> None:
    assert sorted(p.name for p in outputs.out.iterdir()) == [
        "risk-report.md",
        "risk-results.json",
        "risk-scores.csv",
    ]
    stored = json.loads((outputs.out / "risk-results.json").read_text(encoding="utf-8"))
    assert stored == json.loads(to_json(outputs.results))


def test_the_results_record_what_produced_them(outputs: Outputs) -> None:
    setup = outputs.results["setup"]
    assert setup["steps_sha256"] == file_sha256(outputs.steps)
    assert setup["farevo_code_hash"] == farevo_source_hash()
    assert (setup["seed"], setup["tuned"], setup["calibration"]) == (
        RiskSettings().seed,
        False,
        "sigmoid",
    )
    assert setup["features"] == list(read_csv(outputs.steps).feature_names)
    assert {"scikit_learn", "numpy", "python", "bootstrap_draws", "folds"} <= setup.keys()
    assert sorted(t for f in setup["folds"] for t in f) == outputs.results["counts"]["fault_tasks"]


def test_progress_is_reported(outputs: Outputs) -> None:
    text = "\n".join(outputs.messages)
    for kind in MODEL_KINDS:
        assert f"fitting {kind}" in text and f"{kind}: fold 3 of 3" in text
    assert "wrote" in outputs.messages[-1]


def test_the_report_has_every_section_and_no_raw_nan(outputs: Outputs) -> None:
    report = (outputs.out / "risk-report.md").read_text(encoding="utf-8")
    for heading in (
        "# FAR-Evo risk model and checks",
        "## 1. Does a score rank",
        "## 2. Does the model learn more than where mistakes are planted?",
        "## 3. The planted step against",
        "## 4. Finding the mistake in a failed run",
        "## 5. By fault type",
        "## 6. By held-out group of tasks",
        "## 7. What the trees rely on",
        "## 8. Mistake rate by action class",
        "## 9. The checks",
        "## Notes",
    ):
        assert heading in report, heading
    for label in (
        "Position only",
        "Logistic regression",
        "Gradient-boosted trees",
        "gbt minus position",
    ):
        assert label in report, label
    assert (
        not re.search(r"\bnan\b", report.lower()) and "None" not in report
    )  # missing values read n/a
    for baseline in ("Always the first step", "Always the last step", "Every step equally likely"):
        assert baseline in report
    assert (
        "Calibration on held-out tasks (Gradient-boosted trees)" in report
        and "| Score between |" in report
    )
    assert "before the first write" in report


def read_scores(outputs: Outputs) -> list[dict[str, str]]:
    with (outputs.out / "risk-scores.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_every_step_has_a_score_from_every_fold(outputs: Outputs) -> None:
    rows = read_scores(outputs)
    table = read_csv(outputs.steps)
    assert len(rows) == len(table.rows)
    assert [(r["run_id"], int(r["step"])) for r in rows] == [(r.run_id, r.step) for r in table.rows]
    assert list(rows[0]) == [
        "run_id",
        "step",
        "own",
        "task_id",
        "fold",
        "mistake",
        *MODEL_KINDS,
        *(f"{kind}_fold{n}" for kind in MODEL_KINDS for n in (1, 2, 3)),
    ]
    assert sum(int(r["mistake"]) for r in rows) == 48
    for r in rows:
        for column in list(r)[6:]:
            assert 0.0 < float(r[column]) < 1.0


def test_a_steps_held_out_score_is_the_one_from_the_fold_that_held_its_task_out(
    outputs: Outputs,
) -> None:
    rows = read_scores(outputs)
    held_out_tasks: dict[str, set[str]] = {}
    for r in rows:
        held_out_tasks.setdefault(r["fold"], set()).add(r["task_id"])
    assert sorted(held_out_tasks) == ["1", "2", "3"] and all(
        len(t) == 2 for t in held_out_tasks.values()
    )
    for r in rows:
        for kind in MODEL_KINDS:
            assert r[kind] == r[f"{kind}_fold{r['fold']}"]
    other_fold = [r for r in rows if r["fold"] == "1"]
    assert any(
        r["gbt"] != r["gbt_fold2"] for r in other_fold
    )  # a different model, so a different score


def test_a_copied_step_scores_as_its_original(outputs: Outputs) -> None:
    rows = read_scores(outputs)
    table = read_csv(outputs.steps)
    by_key = {(r["run_id"], int(r["step"])): r for r in rows}
    copies = 0
    for row, scored in zip(table.rows, rows, strict=True):
        if not row.own:
            original = by_key[(row.parent_run_id, row.step)]
            assert all(scored[c] == original[c] for c in list(scored)[6:])
            copies += 1
    assert copies > 100


def test_the_same_seed_gives_the_same_files(outputs: Outputs, tmp_path: Path) -> None:
    again = run(outputs.steps.parent, "again")
    for name in ("risk-results.json", "risk-scores.csv", "risk-report.md"):
        assert (again.out / name).read_bytes() == (outputs.out / name).read_bytes(), name


def test_the_models_can_be_chosen(tmp_path: Path) -> None:
    only = run(tmp_path, "gbt-only", models=("gbt",))
    assert list(only.results["models"]) == ["gbt"]
    report = (only.out / "risk-report.md").read_text(encoding="utf-8")
    assert "no position-only model was fitted" in report and "Position only" not in report
    header = (only.out / "risk-scores.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header[6:] == ["gbt", "gbt_fold1", "gbt_fold2", "gbt_fold3"]
