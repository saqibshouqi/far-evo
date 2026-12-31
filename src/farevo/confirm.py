"""The confirmation of ADR 0028, section 6: the frozen policy, judged on the fresh runs of ADR 0027.

``farevo confirm`` reads the freeze record (and checks its hash against the one written in ADR 0027 at the time of the
freeze), builds the world of the fresh runs, and answers the registered questions:

* **H1** the frozen policy against the frozen strongest simple strategy that may ask a person: the difference in pooled
  worst-case failure with a two-level bootstrap interval, and the registered verdict (supported, consistent with, not supported);
  **H1b**, secondary, the same against judge-guided rollback (study 1's method), with the same rule (ADR 0028, amendment 1f);
* **H5** whether the failure rates the recorded data predicted for a panel of policies rank them as the fresh runs do;
* what makes the fresh runs a fair test: the counts, the smallest effect they could detect, whether a budget of checks still
  holds on new runs of a task, and whether the rescue rates and the risk model's behaviour on them match the recorded data's.

Nothing here chooses anything: the policy, the baseline, the rates and the futures all come from the record, and the fresh
runs are scored on the same 200 futures the folds were judged on. Both repeat sets are used, because no search learnt from
either.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from farevo.config import file_sha256
from farevo.freeze import panel_policies, predicted_scores, read_record
from farevo.futures import ranges_from_json
from farevo.outcomes import POINT
from farevo.policy import CLASSES, Policy
from farevo.protocol import (
    Interval,
    bootstrap_differences,
    build_fresh_world,
    by_fault_code,
    by_task,
    parent_clusters,
    pool,
    pooled_score,
    widen,
)
from farevo.rereadaware import read_override
from farevo.sim import SimSettings, replay
from farevo.simdata import ALL_SETS, Rates, SimInputs, fit_rates, load_inputs
from farevo.v2eval import DAMAGE, score_row

TOLERANCE = 1e-9
COST_MARGIN = (
    0.01  # H1 and H1b: the mean cost may exceed the comparator's by this share (amendment 1j)
)
HARM_MARGIN = 0.10  # ... and the mean harm by this share
Say = Callable[[str], None]
H5_METRICS = ("worst-case failure", "mean failure", "cost")
VERDICTS = ("supported", "consistent with", "not supported")
Z95 = 1.959964


def _as_json(intervals: Mapping[str, Interval]) -> dict[str, dict[str, float]]:
    return {m: {"estimate": v.estimate, "low": v.low, "high": v.high} for m, v in intervals.items()}


# -- the registered verdict -------------------------------------------------------------------------------------------------
def verdict(
    difference: Mapping[str, Interval], *, cost_margin: float = 0.0, harm_margin: float = 0.0
) -> tuple[str, str]:
    """ADR 0028, section 6, H1. The v2 policy's worst-case failure minus the simple strategy's, with its interval.

    **Supported** if the upper end is below 0 and the mean cost and harm are no higher (by more than the margins, amendment 1j:
    ``COST_MARGIN`` of the comparator's cost and ``HARM_MARGIN`` of its harm, given here in the units of the measure; zero
    means literally no higher); **consistent with** if the estimate is below 0 and the interval includes 0; **not supported**
    otherwise. The second item is the reason, in words."""
    failure = difference["worst-case failure"]
    cost, harm = difference["cost"].estimate, difference["harm"].estimate
    no_dearer = cost <= cost_margin + TOLERANCE and harm <= harm_margin + TOLERANCE
    if failure.high < 0.0 and no_dearer:
        return (
            "supported",
            "the interval is below zero and neither cost nor harm is higher beyond the margin",
        )
    if failure.estimate < 0.0 and failure.low <= 0.0 <= failure.high:
        return "consistent with", "the estimate is below zero but the interval includes zero"
    if failure.estimate >= 0.0:
        return "not supported", "the estimate is not below zero"
    if failure.high < 0.0:
        return (
            "not supported",
            f"the interval is below zero but cost is {cost:+.3f} calls (margin {cost_margin:.3f}) and harm {harm:+.3f} "
            f"(margin {harm_margin:.3f}) higher than the comparator's",
        )
    return "not supported", "the interval is not below zero and does not include it"


def margins_for(row: Mapping[str, float]) -> dict[str, float]:
    """The cost and harm margins against a comparator whose pooled scores on the fresh runs are ``row``."""
    return {"cost_margin": COST_MARGIN * row["cost"], "harm_margin": HARM_MARGIN * row["harm"]}


def detectable_effect(difference: Interval) -> float:
    """The smallest true difference that a test as noisy as this one detects 80% of the time at the 5% level: 2.8 standard
    errors, the standard error read off the width of the 95% interval. A rough, honest guide to what the fresh runs can show."""
    return 2.8 * (difference.high - difference.low) / (2.0 * Z95)


# -- fresh tasks and counts -------------------------------------------------------------------------------------------------
def usable_tasks(inputs: SimInputs) -> tuple[list[str], dict[str, str]]:
    """The fresh tasks that have both clean successes and planted runs (the scenario needs both), and why the rest are out."""
    usable: list[str] = []
    left_out: dict[str, str] = {}
    for task in sorted({r.task_id for r in inputs.runs.values()}):
        mine = [r for r in inputs.runs.values() if r.task_id == task]
        planted = [r for r in mine if r.planted]
        clean_ok = [r for r in mine if not r.planted and r.success]
        if planted and clean_ok:
            usable.append(task)
        elif not planted:
            left_out[task] = "no planted runs"
        else:
            left_out[task] = "no clean successes to plant them in"
    return usable, left_out


def counts_of(inputs: SimInputs, tasks: Sequence[str]) -> dict[str, Any]:
    """How much fresh evidence there is: per task and in all."""
    wanted = set(tasks)
    restarted = {
        r.source_run_id
        for r in inputs.outcomes.rows
        if r.table == POINT and r.source_kind == "fault" and r.task_id in wanted
    }
    per_task: dict[str, dict[str, int]] = {}
    totals = {
        "clean": 0,
        "clean_successes": 0,
        "planted": 0,
        "planted_failures": 0,
        "with_restarts": 0,
    }
    parents: set[str] = set()
    for task in tasks:
        mine = [r for r in inputs.runs.values() if r.task_id == task]
        clean = [r for r in mine if not r.planted]
        planted = [r for r in mine if r.planted]
        failures = [r for r in planted if not r.success]
        with_restarts = [r for r in failures if r.run_id in restarted]
        parents |= {r.parent for r in with_restarts}
        per_task[task] = {
            "clean": len(clean),
            "clean_successes": sum(r.success for r in clean),
            "planted": len(planted),
            "planted_failures": len(failures),
            "with_restarts": len(with_restarts),
        }
        for key, value in per_task[task].items():
            totals[key] += value
    return {"per_task": per_task, "total": totals, "parent_runs": len(parents)}


# -- does a budget of checks hold on new runs? ------------------------------------------------------------------------------
def budget_fidelity(
    inputs: SimInputs,
    tasks: Sequence[str],
    column: str,
    policy: Policy,
    *,
    repeats: int = 20,
    seed: int = 5,
) -> list[dict[str, Any]]:
    """For each checked class with a budget: the share of a task's ordinary actions that a threshold learnt on half of its
    clean runs would flag on the other half, against the share the level promised.

    A level ``u`` promises to check about the riskiest ``1 - u`` of a task's ordinary actions of that class, whatever the risk
    model's scores look like there. That is only worth anything if a threshold taken from some runs holds on others, which
    this measures directly (the threshold is the ``floor(u * m)``-th smallest of the ``m`` actions of the first half)."""
    rng = np.random.default_rng(seed)
    scores = inputs.scores[column]
    rows: list[dict[str, Any]] = []
    for index, name in enumerate(CLASSES):
        level = policy.risks[index]
        if policy.checks[index].value == "none" or level <= 0.0:
            continue  # no check, or every action is checked: there is no budget to hold
        per_task: list[float] = []
        for task in tasks:
            runs = [r for r in inputs.runs.values() if r.task_id == task and not r.planted]
            actions = []
            for run in runs:
                values = np.clip(np.asarray(scores[run.run_id], dtype=np.float64), 0.0, 1.0)
                mask = run.has_action & (run.cls == index) & np.isfinite(values)
                actions.append(values[mask])
            if len(runs) < 4:
                continue
            shares: list[float] = []
            for _ in range(repeats):
                order = rng.permutation(len(runs))
                half = len(runs) // 2
                first = np.sort(np.concatenate([actions[i] for i in order[:half]]))
                second = np.concatenate([actions[i] for i in order[half:]])
                if len(first) == 0 or len(second) == 0:
                    continue
                cut = first[min(math.floor(level * len(first)), len(first) - 1)]
                shares.append(float((second >= cut).mean()))
            if shares:
                per_task.append(float(np.mean(shares)))
        if per_task:
            rows.append(
                {
                    "class": name,
                    "level": float(level),
                    "promised": 1.0 - float(level),
                    "realised": float(np.mean(per_task)),
                    "task_min": float(min(per_task)),
                    "task_max": float(max(per_task)),
                    "tasks": len(per_task),
                }
            )
    return rows


# -- the rates the recovery rule depends on ---------------------------------------------------------------------------------
def rates_fidelity(inputs: SimInputs, tasks: Sequence[str], frozen: Rates) -> dict[str, Any]:
    """The rescue rates in the fresh runs next to the ones the policy was built with (report only: the policy keeps its own)."""
    fresh = fit_rates(inputs, tasks, ALL_SETS)
    return {
        "frozen": {"r1": frozen.r1, "r0_off": frozen.r0_off, "r0_on": frozen.r0_on},
        "fresh": {"r1": fresh.r1, "r0_off": fresh.r0_off, "r0_on": fresh.r0_on},
    }


# -- H5 ------------------------------------------------------------------------------------------------------------------------
def rank_agreement(
    predicted: Mapping[str, Mapping[str, float]], fresh: Mapping[str, Mapping[str, float]]
) -> dict[str, Any]:
    """Spearman correlation, across the panel, between what the recorded data predicted and what the fresh runs gave."""
    names = [n for n in predicted if n in fresh]
    out: dict[str, Any] = {"policies": names, "metrics": {}}
    for metric in H5_METRICS:
        a = np.array([predicted[n][metric] for n in names])
        b = np.array([fresh[n][metric] for n in names])
        if len(names) < 3 or np.ptp(a) == 0.0 or np.ptp(b) == 0.0:
            rho = None
        else:
            rho = float(spearmanr(a, b).statistic)
        out["metrics"][metric] = {
            "spearman": rho,
            "mean_difference": float(np.mean(b - a)),  # fresh minus predicted
            "predicted": {n: float(x) for n, x in zip(names, a, strict=True)},
            "fresh": {n: float(x) for n, x in zip(names, b, strict=True)},
        }
    return out


# -- the whole confirmation ---------------------------------------------------------------------------------------------------
def load_fresh(
    steps: Path, scores: Path, outcomes: Path, aware: Path | None, reread: str
) -> SimInputs:
    override = read_override(aware) if reread == "aware" and aware is not None else None
    if reread == "aware" and aware is None:
        raise ValueError(
            "the frozen cell uses the write-aware re-read check: give the fresh runs' verdicts with --aware"
        )
    return load_inputs(steps, scores, outcomes, override)


def run_confirm(
    record: Mapping[str, Any],
    inputs: SimInputs,
    *,
    draws: int = 1000,
    seed: int = 17,
    say: Say = print,
) -> dict[str, Any]:
    """The results of the confirmation (everything the report prints)."""
    settings = SimSettings(**record["settings"])
    ranges = ranges_from_json(record["world"]["ranges"])
    frozen_rates = Rates(**record["rates"])
    tasks, left_out = usable_tasks(inputs)
    if not tasks:
        raise ValueError("no fresh task has both clean successes and planted runs")
    if "gbt" not in inputs.score_columns:
        raise ValueError("the fresh risk scores have no 'gbt' column; run 'farevo risk-apply'")
    counts = counts_of(inputs, tasks)
    say(
        f"{len(tasks)} fresh tasks, {counts['total']['planted_failures']} planted failures "
        f"({counts['total']['with_restarts']} with restarts, from {counts['parent_runs']} parent runs)"
    )
    world = build_fresh_world(inputs, tasks, frozen_rates, column="gbt", ranges=ranges)
    pooled = pool({0: world})
    panel = panel_policies(record)
    replays = {name: replay(policy, world, settings) for name, policy in panel.items()}
    fresh = {name: score_row(pooled_score(pooled, r, settings)) for name, r in replays.items()}

    evolved, simple, judge = "frozen policy", "strongest simple", "judge rollback"
    comparisons = [(evolved, simple), (evolved, judge), (simple, judge)]
    # Runs copied from one parent run are not independent evidence. The registered bootstrap draws runs one by one; the other
    # draws whole families of planted runs. The interval that is used covers both (ADR 0028, amendment 1e).
    cluster = parent_clusters(
        pooled, {r.run_id: r.parent for r in inputs.runs.values() if r.planted}
    )
    say(f"bootstrapping {draws} draws, runs one by one and then in whole parent families")
    plain = bootstrap_differences(
        pooled, replays, comparisons, draws=draws, seed=seed, settings=settings
    )
    by_parent = bootstrap_differences(
        pooled, replays, comparisons, draws=draws, seed=seed, settings=settings,
        planted_cluster=cluster,
    )  # fmt: skip
    diffs = {pair: widen(plain[pair], by_parent[pair]) for pair in comparisons}
    primary = diffs[(evolved, simple)]
    label, why = verdict(primary, **margins_for(fresh[simple]))
    label_b, why_b = verdict(
        diffs[(evolved, judge)], **margins_for(fresh[judge])
    )  # H1b, the secondary comparison (amendment 1f)

    per_task = {name: by_task(pooled, replays[name], settings) for name in (evolved, simple)}
    damaged = [
        t
        for t in pooled.tasks
        if per_task[evolved][t]["worst-case failure"] - per_task[simple][t]["worst-case failure"]
        > DAMAGE
    ]
    policy = panel[evolved]
    return {
        "freeze": {
            "sha256": record["sha256"],
            "frozen_at": record["frozen_at"],
            "cell": record["cell"],
            "rule": record["rule"],
            "algorithm": record["algorithm"],
            "world": record["world"]["source"],
        },
        "tasks": tasks,
        "left_out": left_out,
        "counts": counts,
        "h1": {
            "verdict": label,
            "reason": why,
            "secondary": {"comparator": judge, "verdict": label_b, "reason": why_b},
            "margins": {
                "relative": {"cost": COST_MARGIN, "harm": HARM_MARGIN},
                "against_simple": margins_for(fresh[simple]),
                "against_judge": margins_for(fresh[judge]),
            },
            "difference": _as_json(
                primary
            ),  # the registered interval widened to cover the clustered one
            "difference_registered": _as_json(plain[(evolved, simple)]),
            "difference_by_parent": _as_json(by_parent[(evolved, simple)]),
            "families": {
                "planted_runs": int(pooled.planted.sum()),
                "families": len(set(cluster[pooled.planted].tolist())),
            },
            "detectable_effect": detectable_effect(primary["worst-case failure"]),
            "evolved_vs_judge": _as_json(diffs[(evolved, judge)]),
            "simple_vs_judge": _as_json(diffs[(simple, judge)]),
        },
        "fresh": fresh,
        "per_task": per_task,
        "damaged_tasks": damaged,
        "per_fault_code": {
            name: by_fault_code(pooled, replays[name], settings) for name in (evolved, simple)
        },
        "h5": rank_agreement(predicted_scores(record), fresh),
        "budget_fidelity": (
            budget_fidelity(inputs, tasks, "gbt", policy)
            if settings.threshold_mode == "quantile"
            else None
        ),
        "rates": rates_fidelity(inputs, tasks, frozen_rates),
        "settings": dict(record["settings"]),
        "draws": draws,
        "seed": seed,
    }


def check_risk_results(
    record: Mapping[str, Any], results_path: Path | None, steps_path: Path
) -> str:
    """When the freeze sealed a risk model, the fresh scores must have been made by exactly that model from exactly this step
    table: ``risk-results.json`` (written by ``farevo risk-apply --models-file``) names the hash of both. Returns a note."""
    sealed = record.get("risk_model")
    if sealed is None:
        return "the freeze did not seal a risk model"
    if results_path is None:
        raise ValueError(
            "the freeze sealed a risk model: give the risk-results.json that 'farevo risk-apply --models-file' wrote"
        )
    setup = json.loads(results_path.read_text(encoding="utf-8")).get("setup", {})
    if setup.get("models_sha256") != sealed["models_sha256"]:
        raise ValueError(
            f"the fresh scores were not made by the sealed risk model (its hash is {sealed['models_sha256'][:16]}, "
            f"the scores' is {str(setup.get('models_sha256'))[:16]})"
        )
    if setup.get("new_steps_sha256") != file_sha256(steps_path):
        raise ValueError(
            "the fresh scores were made from a different step table than the one given"
        )
    return f"sealed risk model {sealed['models_sha256'][:16]} applied to this step table"


def inputs_note(paths: Mapping[str, Path | None]) -> dict[str, str]:
    return {name: file_sha256(path) for name, path in paths.items() if path is not None}


# -- the report ---------------------------------------------------------------------------------------------------------------
def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def report(results: Mapping[str, Any], record: Mapping[str, Any]) -> str:
    """The confirmation as a short markdown report, headline first."""
    h1 = results["h1"]
    diff = h1["difference"]["worst-case failure"]
    fresh = results["fresh"]
    total = results["counts"]["total"]
    lines = [
        "# FAR-Evo confirmation on fresh runs (ADR 0027, ADR 0028 section 6)",
        "",
        f"**H1: {h1['verdict']}.** On the fresh runs the frozen policy's pooled worst-case failure is "
        f"{_pct(fresh['frozen policy']['worst-case failure'])}, the strongest simple strategy that may ask a person's is "
        f"{_pct(fresh['strongest simple']['worst-case failure'])}: a difference of {100 * diff['estimate']:+.2f} points "
        f"(95% interval {100 * diff['low']:+.2f} to {100 * diff['high']:+.2f}, covering both the registered interval and "
        f"the one that draws whole parent families); {h1['reason']}.",
        "",
        "The verdict rule (ADR 0028, section 6, with amendment 1j): supported if the upper end of the interval is below zero and "
        f"neither cost nor harm is higher than the comparator's by more than {100 * COST_MARGIN:g}% (cost) and "
        f"{100 * HARM_MARGIN:g}% (harm); consistent with if the estimate is below zero and the interval includes zero; "
        "not supported otherwise.",
        "",
        f"The freeze (SHA-256 `{results['freeze']['sha256'][:16]}...`, {results['freeze']['frozen_at']}) was made before the "
        f"fresh runs were opened: cell {results['freeze']['cell']}, rule {results['freeze']['rule']}, "
        f"{results['freeze']['algorithm']}, {results['freeze']['world']} world.",
        "",
        "## What the fresh runs hold",
        "",
        f"{len(results['tasks'])} tasks, {total['clean']} clean runs ({total['clean_successes']} successes), "
        f"{total['planted']} planted runs, {total['planted_failures']} planted failures, {total['with_restarts']} of them with "
        f"restarts, from {results['counts']['parent_runs']} parent runs. The smallest true difference this test could detect "
        f"(80% power) is about {100 * h1['detectable_effect']:.1f} points of worst-case failure."
        + (
            f" Left out: {', '.join(f'{t} ({why})' for t, why in results['left_out'].items())}."
            if results["left_out"]
            else ""
        ),
        "",
        "## The comparison",
        "",
        "| strategy | worst-case failure | mean failure | cost (calls) | harm | people asked per task | worst task |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in ("frozen policy", "strongest simple", "judge rollback"):
        s = fresh[name]
        lines.append(
            f"| {name} | {_pct(s['worst-case failure'])} | {_pct(s['mean failure'])} | {s['cost']:.2f} | "
            f"{s['harm']:.3f} | {s['human requests']:.3f} | {_pct(s['worst-task failure'])} |"
        )
    lines += [
        "",
        "Differences (frozen policy minus strongest simple strategy), 95% intervals:",
        "",
        "| measure | estimate | interval |",
        "|---|---|---|",
    ]
    for metric, d in h1["difference"].items():
        lines.append(f"| {metric} | {d['estimate']:+.4f} | {d['low']:+.4f} to {d['high']:+.4f} |")
    registered, by_parent = (
        h1["difference_registered"]["worst-case failure"],
        h1["difference_by_parent"]["worst-case failure"],
    )
    families = h1["families"]
    lines += [
        "",
        f"The interval in the headline covers two: the registered one (tasks, then runs) at {100 * registered['low']:+.2f} to "
        f"{100 * registered['high']:+.2f} points, and one that draws whole parent families of planted runs at "
        f"{100 * by_parent['low']:+.2f} to {100 * by_parent['high']:+.2f} points ({families['families']} families, "
        f"{families['planted_runs']} planted runs). Runs copied from one parent are not independent.",
    ]
    vs = h1["evolved_vs_judge"]["worst-case failure"]
    lines += [
        "",
        f"Against judge-guided rollback (study 1's method): {100 * vs['estimate']:+.2f} points "
        f"({100 * vs['low']:+.2f} to {100 * vs['high']:+.2f}). **Secondary hypothesis H1b: "
        f"{h1['secondary']['verdict']}** ({h1['secondary']['reason']}).",
        "",
        f"Tasks where the frozen policy is more than {int(100 * DAMAGE)} points worse than the simple strategy: "
        f"{', '.join(results['damaged_tasks']) or 'none'}.",
        "",
        "## Per task (worst-case failure)",
        "",
        "| task | frozen policy | simple strategy | planted failures |",
        "|---|---|---|---|",
    ]
    for task in results["tasks"]:
        e = results["per_task"]["frozen policy"][task]["worst-case failure"]
        s = results["per_task"]["strongest simple"][task]["worst-case failure"]
        n = results["counts"]["per_task"][task]["planted_failures"]
        lines.append(f"| {task} | {_pct(e)} | {_pct(s)} | {n} |")
    h5 = results["h5"]
    lines += ["", "## H5: does the simulator rank the policies as the fresh runs do?", ""]
    lines += [
        f"Panel of {len(h5['policies'])} policies, Spearman correlation of predicted and fresh:",
        "",
    ]
    for metric, m in h5["metrics"].items():
        rho = "n/a" if m["spearman"] is None else f"{m['spearman']:+.2f}"
        lines.append(
            f"* {metric}: {rho} (fresh minus predicted, on average {100 * m['mean_difference']:+.2f} points)"
            if metric != "cost"
            else f"* {metric}: {rho} (fresh minus predicted, on average {m['mean_difference']:+.3f} calls)"
        )
    lines += ["", "| policy | predicted worst-case | fresh worst-case |", "|---|---|---|"]
    wcf = h5["metrics"]["worst-case failure"]
    for name in h5["policies"]:
        lines.append(f"| {name} | {_pct(wcf['predicted'][name])} | {_pct(wcf['fresh'][name])} |")
    lines += ["", "## Do the assumptions of the policy hold on new runs?", ""]
    rates = results["rates"]
    lines += [
        "Rescue rates (share of resumed runs that pass): "
        f"from or before the mistake {_pct(rates['frozen']['r1'])} when the policy was built, {_pct(rates['fresh']['r1'])} now; "
        f"after it, without a refresh {_pct(rates['frozen']['r0_off'])} then, {_pct(rates['fresh']['r0_off'])} now; "
        f"with a refresh {_pct(rates['frozen']['r0_on'])} then, {_pct(rates['fresh']['r0_on'])} now.",
        "",
    ]
    if results["budget_fidelity"] is None:
        lines.append("Budget fidelity: not applicable (absolute thresholds).")
    elif not results["budget_fidelity"]:
        lines.append("Budget fidelity: the frozen policy has no budgeted check.")
    else:
        lines += [
            "Budget fidelity (a threshold learnt on half of a task's clean runs, applied to the other half):",
            "",
            "| class | promised share checked | realised | lowest task | highest task |",
            "|---|---|---|---|---|",
        ]
        for r in results["budget_fidelity"]:
            lines.append(
                f"| {r['class']} | {_pct(r['promised'])} | {_pct(r['realised'])} | {_pct(r['task_min'])} | {_pct(r['task_max'])} |"
            )
    lines += [
        "",
        "## The policy that was frozen",
        "",
        *(f"* {line}" for line in record["policy"]["words"]),
        "",
        "The fresh runs are new runs of the same tasks, so this confirms the policy on new runs, not on new tasks.",
    ]
    return "\n".join(lines) + "\n"


def write_outputs(
    results: Mapping[str, Any], record: Mapping[str, Any], out: Path, setup: Mapping[str, Any]
) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "confirm-results.json"
    json_path.write_text(
        json.dumps({**results, "setup": dict(setup)}, indent=1, default=float) + "\n",
        encoding="utf-8",
    )
    report_path = out / "confirm-report.md"
    report_path.write_text(report(results, record), encoding="utf-8")
    return [json_path, report_path]


__all__ = [
    "budget_fidelity",
    "check_risk_results",
    "counts_of",
    "detectable_effect",
    "load_fresh",
    "rank_agreement",
    "read_record",
    "report",
    "run_confirm",
    "usable_tasks",
    "verdict",
    "write_outputs",
]
