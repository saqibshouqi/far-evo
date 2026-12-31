"""Running the risk-model protocol from a step table and writing what it finds.

Three files come out: ``risk-results.json`` (every number), ``risk-report.md`` (the same in tables) and
``risk-scores.csv`` (every step's score from every fold's model, for the simulator that replays policies).
"""

from __future__ import annotations

import csv
import math
import platform
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import sklearn

from farevo.config import farevo_source_hash, file_sha256
from farevo.risk import (
    MODEL_KINDS,
    Dataset,
    FoldFit,
    RiskSettings,
    cross_fit,
    held_out_scores,
    make_folds,
)
from farevo.riskeval import evaluate_checks, evaluate_risk, to_json
from farevo.steptable import read_csv

MODEL_LABELS = {
    "position": "Position only",
    "logistic": "Logistic regression",
    "gbt": "Gradient-boosted trees",
}
CODE_NAMES = {
    "R1": "R1 wrong number",
    "T1": "T1 wrong identifier",
    "P1": "P1 skipped step",
    "M1": "M1 corrupted memory",
    "M2": "M2 corrupted memory",
}


def _fold_reporter(kind: str, say: Callable[[str], None]) -> Callable[[int, int], None]:
    def report(number: int, total: int) -> None:
        say(f"  {kind}: fold {number} of {total}")

    return report


def run_risk(
    steps_path: Path,
    out_dir: Path,
    settings: RiskSettings,
    *,
    draws: int = 1000,
    models: Sequence[str] = MODEL_KINDS,
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Fit, evaluate and write everything. Returns the results that went into ``risk-results.json``."""
    table = read_csv(steps_path)
    data = Dataset.from_table(table)
    folds = make_folds(data.fault_tasks, settings.fold_sizes, settings.seed)
    say(
        f"{len(table.rows)} step rows; {int(data.pool.sum())} to learn from, {int((data.pool & data.y).sum())} planted "
        f"mistakes on {len(data.fault_tasks)} tasks; folds {[list(f) for f in folds]}"
    )
    fits: dict[str, list[FoldFit]] = {}
    for kind in models:
        say(f"fitting {kind} ...")
        fits[kind] = cross_fit(data, kind, folds, settings, on_fold=_fold_reporter(kind, say))
    say(f"evaluating ({draws} bootstrap draws) ...")
    results = evaluate_risk(data, fits, settings, draws)
    results["checks"] = evaluate_checks(table)
    results["setup"] = {
        "steps_file": steps_path.name,
        "steps_sha256": file_sha256(steps_path),
        "farevo_code_hash": farevo_source_hash(),
        "seed": settings.seed,
        "tuned": settings.tune,
        "calibration": settings.calibration,
        "inner_folds": settings.inner_folds,
        "bootstrap_draws": draws,
        "folds": [list(f) for f in folds],
        "features": list(table.feature_names),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "risk-results.json").write_text(to_json(results) + "\n", encoding="utf-8")
    (out_dir / "risk-report.md").write_text(format_report(results), encoding="utf-8")
    write_scores(data, fits, folds, out_dir / "risk-scores.csv")
    say(f"wrote {out_dir}")
    return results


# -- the scores the simulator reads --------------------------------------------------------------------------------
def write_scores(
    data: Dataset,
    fits: Mapping[str, Sequence[FoldFit]],
    folds: Sequence[tuple[str, ...]],
    path: Path,
) -> None:
    """Every row's calibrated score: from the fold that held its task out, and from each fold's model.

    Within one fold's column, the rows of that fold's training tasks carry out-of-fold scores, so a policy fitted on
    them is never judged on scores a model made for rows it had learned from.
    """
    held = {kind: held_out_scores(data, f) for kind, f in fits.items()}
    fold_of = {t: number + 1 for number, group in enumerate(folds) for t in group}
    header = ["run_id", "step", "own", "task_id", "fold", "mistake"]
    header += list(fits)
    header += [f"{kind}_fold{n + 1}" for kind in fits for n in range(len(folds))]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        for i, row in enumerate(data.table.rows):
            writer.writerow(
                [
                    row.run_id,
                    row.step,
                    int(row.own),
                    row.task_id,
                    fold_of.get(row.task_id, ""),
                    int(row.mistake),
                    *(f"{held[kind][i]:.8g}" for kind in fits),
                    *(f"{fit.scores[i]:.8g}" for kind in fits for fit in fits[kind]),
                ]
            )


# -- the report ----------------------------------------------------------------------------------------------------
def _pct(x: float | None) -> str:
    return "n/a" if x is None or math.isnan(x) else f"{100 * x:.1f}%"


def _num(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None or math.isnan(x) else f"{x:.{digits}f}"


def _ci(value: Mapping[str, float], digits: int = 3, percent: bool = False) -> str:
    fmt = _pct if percent else (lambda x: _num(x, digits))
    return f"{fmt(value['value'])} ({fmt(value['low'])} to {fmt(value['high'])})"


def format_report(results: Mapping[str, Any]) -> str:
    models: Mapping[str, Any] = results["models"]
    counts = results["counts"]
    setup = results["setup"]
    lines = [
        "# FAR-Evo risk model and checks",
        "",
        f"Mistake steps in the held-out data: {counts['pool_mistakes']} planted mistakes from {counts['parents']} "
        f"parent runs on {len(counts['fault_tasks'])} tasks. A step is a mistake when it is the step a fault planted "
        f"(base rate {_pct(results['base_rate'])} of held-out steps). Every figure below is for tasks the model did not "
        f"see; intervals are 95% and resample tasks first, then parent runs inside them "
        f"({setup['bootstrap_draws']} draws). Seed {setup['seed']}, calibration {setup['calibration']}, settings "
        f"{'tuned inside the training tasks' if setup['tuned'] else 'fixed'}.",
        "",
        "## 1. Does a score rank the mistake step above the other steps?",
        "",
        "| Model | AUC | Average precision | Brier score | Calibration error before, after |",
        "|---|---|---|---|---|",
    ]
    for kind, m in models.items():
        lines.append(
            f"| {MODEL_LABELS.get(kind, kind)} | {_ci(m['auc'])} | {_ci(m['average_precision'])} | "
            f"{_ci(m['brier'], 4)} | {_num(m['calibration_error_before'], 4)}, {_num(m['calibration_error']['value'], 4)} |"
        )
    lines += [
        "",
        f"A random ranking has AUC 0.5 and average precision equal to the base rate ({_pct(results['base_rate'])}).",
        "",
        *_reliability_lines(models),
        "## 2. Does the model learn more than where mistakes are planted?",
        "",
        "The position-only model sees the step number and how much of the step budget is used, nothing else.",
        "",
        "| Comparison | AUC difference | Average-precision difference |",
        "|---|---|---|",
    ]
    for name, d in results["differences"].items():
        lines.append(f"| {name} | {_ci(d['auc'])} | {_ci(d['average_precision'])} |")
    if not results["differences"]:
        lines.append("| (no position-only model was fitted) | | |")
    lines += [
        "",
        "## 3. The planted step against the same step of its clean parent",
        "",
        f"{counts['pairs']} pairs. Both steps have the same position and the same earlier history; only the planted "
        "step carries the mistake. A score of 50% is chance, and the position-only model scores exactly 50% by "
        "construction.",
        "",
        "| Model | Share of pairs where the planted step scores higher |",
        "|---|---|",
    ]
    for kind, m in models.items():
        lines.append(f"| {MODEL_LABELS.get(kind, kind)} | {_ci(m['paired'], percent=True)} |")
    lines += [
        "",
        "## 4. Finding the mistake in a failed run",
        "",
        f"{counts['failed_runs']} planted runs that failed. A run's scores, divided by their sum over its steps, give "
        "the chance that each step was the mistake. Ties for the top step share the credit.",
        "",
        "| Method | Top step is the mistake | Top step is at or before it | Probability on the mistake |",
        "|---|---|---|---|",
    ]
    for kind, m in models.items():
        loc = m["locate"]
        lines.append(
            f"| {MODEL_LABELS.get(kind, kind)} | {_ci(loc['top1'], percent=True)} | "
            f"{_ci(loc['at_or_before'], percent=True)} | {_ci(loc['mass'], percent=True)} |"
        )
    for name, label in (
        ("first_step", "Always the first step"),
        ("last_step", "Always the last step"),
        ("uniform", "Every step equally likely"),
    ):
        loc = results["baselines"][name]
        mass = _ci(loc["mass"], percent=True) if "mass" in loc else "n/a"
        lines.append(
            f"| {label} | {_ci(loc['top1'], percent=True)} | {_ci(loc['at_or_before'], percent=True)} | {mass} |"
        )
    lines += [
        "",
        "## 5. By fault type (AUC of the mistake steps of that type against all non-mistake steps)",
        "",
    ]
    codes = sorted({c for m in models.values() for c in m["per_code"]})
    lines += [
        "| Model | " + " | ".join(CODE_NAMES.get(c, c) for c in codes) + " |",
        "|---|" + "---|" * len(codes),
    ]
    for kind, m in models.items():
        cells = [
            f"{_num(m['per_code'][c]['auc'], 2)} (n={m['per_code'][c]['mistakes']})"
            if c in m["per_code"]
            else "n/a"
            for c in codes
        ]
        lines.append(f"| {MODEL_LABELS.get(kind, kind)} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 6. By held-out group of tasks (AUC)",
        "",
        "| Held-out tasks | Mistakes | "
        + " | ".join(MODEL_LABELS.get(k, k) for k in models)
        + " |",
        "|---|---|" + "---|" * len(models),
    ]
    first = next(iter(models.values()))["per_fold"]
    for number, fold in enumerate(first):
        cells = [_num(m["per_fold"][number]["auc"], 3) for m in models.values()]
        lines.append(
            f"| {', '.join(fold['held_out'])} | {fold['mistakes']} | " + " | ".join(cells) + " |"
        )
    importance = results.get("importance") or {}
    if importance:
        top = sorted(importance.items(), key=lambda kv: -kv[1])[:10]
        lines += [
            "",
            "## 7. What the trees rely on",
            "",
            "Drop in held-out AUC when one feature's values are shuffled (average over folds).",
            "",
            "| Feature | AUC drop |",
            "|---|---|",
            *(f"| {name} | {_num(drop, 4)} |" for name, drop in top),
        ]
    lines += [
        "",
        "## 8. Mistake rate by action class (held-out steps)",
        "",
        "| Class | Steps | Mistakes | Rate |",
        "|---|---|---|---|",
    ]
    for cls, r in results["rate_by_class"].items():
        lines.append(f"| {cls} | {r['steps']} | {r['mistakes']} | {_pct(r['rate'])} |")
    lines += ["", "## 9. The checks", "", _checks_table(results["checks"])]
    lines += ["", "## Notes", "", *_notes(results), ""]
    return "\n".join(lines)


def _reliability_lines(models: Mapping[str, Any]) -> list[str]:
    """What a score of each size meant on held-out tasks, for the gradient-boosted trees (else the last model)."""
    kind = "gbt" if "gbt" in models else list(models)[-1]
    rel = models[kind]["reliability"]
    gap = rel["largest_task_gap"]
    lines = [
        f"Calibration on held-out tasks ({MODEL_LABELS.get(kind, kind)}): the model says {_pct(rel['mean_predicted'])} "
        f"of steps are mistakes and {_pct(rel['observed'])} are. By task the largest gap is "
        f"{100 * abs(gap['gap']):.1f} points ({gap['task']}).",
        "",
        "| Score between | Steps | Predicted | Observed |",
        "|---|---|---|---|",
    ]
    for b in rel["bins"]:
        if b["steps"]:
            lines.append(
                f"| {b['low']:.2f} and {b['high']:.2f} | {b['steps']} | {_pct(b['predicted'])} | {_pct(b['observed'])} |"
            )
    return [*lines, ""]


def _checks_table(checks: Mapping[str, Any]) -> str:
    def cell(r: Mapping[str, Any]) -> str:
        return f"{_pct(r['rate'])} ({r['alarms']} of {r['steps']})"

    lines = [
        "A hit is an alarm at the planted mistake's step. A false alarm is an alarm at a step of a clean, successful run.",
        "",
        "| Check | Hit rate | False-alarm rate | Alarm rate after the mistake | Read-only calls per check |",
        "|---|---|---|---|---|",
    ]
    for name in ("rule", "re-read"):
        c = checks[name]
        lines.append(
            f"| {name} | {cell(c['hit'])} | {cell(c['false_alarm_clean'])} | {cell(c['after_mistake'])} | "
            f"{_num(c['tool_calls_per_check'], 2)} |"
        )
    codes = sorted({code for name in ("rule", "re-read") for code in checks[name]["hit_by_code"]})
    lines += [
        "",
        "Hit rate by fault type:",
        "",
        "| Check | " + " | ".join(CODE_NAMES.get(c, c) for c in codes) + " |",
        "|---|" + "---|" * len(codes),
    ]
    for name in ("rule", "re-read"):
        cells = [
            cell(checks[name]["hit_by_code"][c]) if c in checks[name]["hit_by_code"] else "n/a"
            for c in codes
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "False-alarm rate before and after the agent's first write (a re-read can only disagree with memory once "
        "the agent has changed something):",
        "",
        "| Check | Clean steps before the first write | Clean steps after it |",
        "|---|---|---|",
    ]
    for name in ("rule", "re-read"):
        before = checks[name]["false_alarm_clean_before_first_write"]
        after = checks[name]["false_alarm_clean_after_first_write"]
        lines.append(f"| {name} | {cell(before)} | {cell(after)} |")
    lines += [
        "",
        "False-alarm rate by action class:",
        "",
        "| Check | R | C | K | P | I |",
        "|---|---|---|---|---|---|",
    ]
    for name in ("rule", "re-read"):
        by_class = checks[name]["false_alarm_clean_by_class"]
        lines.append(f"| {name} | " + " | ".join(cell(by_class[c]) for c in "RCKPI") + " |")
    reasons = checks["rule"].get("reasons") or {}
    if reasons:
        lines += [
            "",
            "Why the rule check alarmed (steps): "
            + ", ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])),
        ]
    return "\n".join(lines)


def _notes(results: Mapping[str, Any]) -> list[str]:
    c = results["counts"]
    return [
        f"- The {c['pool_mistakes']} mistakes come from {c['parents']} clean parent runs, so mistakes of one parent are "
        "not independent. The intervals resample whole parents for that reason.",
        "- The model sees only what a live system sees: the tool and its class, the position in the run, whether each "
        "argument appears in the task or in earlier results, errors and repeated calls. Fault records, task-checker "
        "messages and the agent's thought text are never inputs.",
        "- Wrong numbers (R1) and wrong identifiers (T1) are taken from earlier text by construction, so a grounding "
        "feature cannot tell them from a right value. A weak score for those types is expected, not a defect.",
        "- A corrupted memory (M1, M2) starts at its planted step, but the action there need not be wrong. The re-read "
        "check can see it, because it compares the memory with the world; the model, which sees only the action, "
        "mostly cannot.",
        "- Probabilities are calibrated at the data's own mistake rate. The simulator moves them to another fault "
        "frequency (`rebase_prior`) before using them.",
        "- Not measured here: a language-model judge and a second-model check (no GPU time was left for their "
        "verdicts). The simulator draws their hit and false-alarm rates instead.",
    ]
