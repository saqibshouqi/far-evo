"""X6 of ADR 0030: natural failures. Does the highest risk score of a clean run separate the runs that go on to fail from the ones that
pass, beyond the run's length? Planted mistakes are synthetic; this is the check against failures nobody planted.

    python -I scripts/natural_failure_check.py --steps STEPS.csv --scores SCORES.csv --label NAME --out OUT.json
        [--model gbt] [--draws 2000] [--seed 6000017]

STEPS.csv    the step table (`farevo steps`) of the runs
SCORES.csv   the risk scores of the same steps (`farevo risk-apply` for fresh runs; `data/final/primary/risk-scores.csv` for the
             recorded runs, where every task's rows are scored by a model fitted without that task)

A clean run's score is the highest score over the steps it stored itself that hold an action. "Fails" means the clean run did not
succeed. The yardstick is the run's number of steps. Intervals resample runs with replacement within each task (tasks fixed), and
the score and the yardstick are judged on the same draws, so their difference is paired. Nothing here reads a planted run.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]


def auc(y: np.ndarray[Any, Any], s: np.ndarray[Any, Any]) -> float:
    return float("nan") if y.all() or not y.any() else float(roc_auc_score(y, s))


def clean_runs(steps: Path, scores: Path, model: str) -> list[dict[str, Any]]:
    """One record per clean run: its task, whether it failed, its length and its highest score."""
    score_of: dict[tuple[str, int], float] = {}
    with scores.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            score_of[(row["run_id"], int(row["step"]))] = float(row[model])
    runs: dict[str, dict[str, Any]] = {}
    with steps.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["kind"] != "clean":
                continue
            record = runs.setdefault(
                row["run_id"],
                {
                    "run_id": row["run_id"],
                    "task": row["task_id"],
                    "failed": row["run_success"] != "1",
                    "length": int(row["run_steps"]),
                    "top": float("-inf"),
                },
            )
            if row["own"] == "1" and row["has_action"] == "1":
                record["top"] = max(record["top"], score_of[(row["run_id"], int(row["step"]))])
    return sorted(runs.values(), key=lambda r: r["run_id"])


def interval(values: list[float], point: float) -> dict[str, float]:
    finite = np.array([v for v in values if np.isfinite(v)])
    if len(finite) < 20:
        return {"value": point, "low": float("nan"), "high": float("nan")}
    return {
        "value": point,
        "low": float(np.percentile(finite, 2.5)),
        "high": float(np.percentile(finite, 97.5)),
    }


def analyse(runs: list[dict[str, Any]], draws: int, seed: int) -> dict[str, Any]:
    scored = [r for r in runs if np.isfinite(r["top"])]
    out: dict[str, Any] = {
        "clean_runs": len(runs),
        "without_a_scored_step": len(runs) - len(scored),
        "failed": sum(r["failed"] for r in scored),
        "tasks": sorted({r["task"] for r in scored}),
    }
    y = np.array([r["failed"] for r in scored], dtype=np.bool_)
    top = np.array([r["top"] for r in scored], dtype=np.float64)
    length = np.array([r["length"] for r in scored], dtype=np.float64)
    task = np.array([r["task"] for r in scored])
    if len(scored) == 0 or y.all() or not y.any():
        out["note"] = "too few runs of both kinds to say"
        return out
    groups = [np.flatnonzero(task == t) for t in sorted(set(task.tolist()))]
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {"score": [], "length": [], "difference": []}
    for _ in range(draws):
        picked = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        a, b = auc(y[picked], top[picked]), auc(y[picked], length[picked])
        samples["score"].append(a)
        samples["length"].append(b)
        samples["difference"].append(a - b)
    point = {"score": auc(y, top), "length": auc(y, length)}
    point["difference"] = point["score"] - point["length"]
    out["auc_of_highest_score"] = interval(samples["score"], point["score"])
    out["auc_of_run_length"] = interval(samples["length"], point["length"])
    out["score_minus_length"] = interval(samples["difference"], point["difference"])
    out["draws"] = draws
    out["seed"] = seed
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--steps", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--label", required=True, help="what these runs are, for the report")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="gbt", choices=("gbt", "logistic", "position"))
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=6_000_017)
    args = parser.parse_args()
    result = analyse(clean_runs(args.steps, args.scores, args.model), args.draws, args.seed)
    result["label"] = args.label
    result["model"] = args.model
    result["steps_file"] = args.steps.name
    result["scores_file"] = args.scores.name
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{args.label}: {result['clean_runs']} clean runs, {result['failed']} failed")
    for key in ("auc_of_highest_score", "auc_of_run_length", "score_minus_length"):
        if key in result:
            v = result[key]
            print(f"  {key}: {v['value']:.3f} ({v['low']:.3f} to {v['high']:.3f})")
    if "note" in result:
        print("  " + result["note"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
