"""What the dashboard shows, read from the result files.

Nothing is typed in by hand: every number comes from a file under ``results/`` or ``data/``, the same files that
``scripts/make_results_summary.py`` turns into ``docs/results.md``. This module only reads and arranges them; the wording
around the numbers is in ``page.py``. Standard library only.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

Json = dict[str, Any]


# --------------------------------------------------------------------------------------------------------------------
# number formatting (the same rules as docs/results.md, so the two pages print the same strings)
# --------------------------------------------------------------------------------------------------------------------


def pc(x: float, digits: int = 1) -> str:
    """A share as a percentage: 0.0751 -> '7.5%'."""
    return f"{100 * x:.{digits}f}%"


def pts(x: float, digits: int = 2) -> str:
    """A difference of shares in points, with its sign: -0.01353 -> '-1.35'."""
    return f"{100 * x:+.{digits}f}"


def num(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


_NEGATIVE = re.compile(r"(?<![\w.])-(?=\d)")


def shown(s: str) -> str:
    """For display: a typographic minus in place of the hyphen that starts a negative number (not 'worst-case')."""
    return _NEGATIVE.sub("\u2212", s)


# --------------------------------------------------------------------------------------------------------------------
# plain names
# --------------------------------------------------------------------------------------------------------------------

MISTAKE_TYPES = {
    "P1": "Skipped step",
    "M1": "Corrupted memory (a figure)",
    "M2": "Corrupted memory (an id or label)",
    "R1": "Wrong number",
    "T1": "Wrong identifier",
}

MODEL_NAMES = {
    "gbt": "Decision trees (gradient boosting)",
    "logistic": "Simple formula (logistic regression)",
    "position": "Position in the run only",
}

SEARCH_NAMES = {
    "nsga2": "NSGA-II",
    "random": "Random search",
    "hill": "Hill climbing",
    "greedy": "Greedy, one setting at a time",
}

SHORT_SEARCH = {
    "nsga2": "NSGA-II",
    "random": "random search",
    "hill": "hill climbing",
    "greedy": "greedy search",
}

SHORT_MODELS = {
    "ibm-granite/granite-3.3-8b-instruct": "Granite-3.3-8B",
    "ibm-granite_granite-3.3-8b-instruct": "Granite-3.3-8B",
    "Qwen/Qwen3-8B": "Qwen3-8B",
    "Qwen_Qwen3-8B": "Qwen3-8B",
    "Qwen/Qwen3-14B-AWQ": "Qwen3-14B-AWQ",
}


def short_model(name: str) -> str:
    return SHORT_MODELS.get(name, name)


CLASS_NAMES = {
    "R": "a read",
    "C": "a write that a snapshot can undo",
    "K": "a write that a counter-action can undo",
    "P": "an action that leaves a trace",
    "I": "an action that cannot be undone",
}

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def when(stamp: str) -> str:
    """'2026-12-25T13:52:30+00:00' -> '25 Dec 2026, 13:52 UTC'."""
    date, _, clock = stamp.partition("T")
    year, month, day = (int(p) for p in date.split("-"))
    return f"{day} {MONTHS[month - 1]} {year}, {clock[:5]} UTC"


# --------------------------------------------------------------------------------------------------------------------
# the facts
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Est:
    """An estimate with its 95% interval."""

    value: float
    low: float
    high: float


@dataclass(frozen=True)
class ModelRow:
    key: str
    auc: Est
    average_precision: Est


@dataclass(frozen=True)
class TypeRow:
    code: str
    mistakes: int
    trees: float
    position: float

    @property
    def gap(self) -> float:
        return self.trees - self.position


@dataclass(frozen=True)
class StepView:
    step: int
    scored: bool  # an action the model scores (taken in the run itself)
    copied: bool  # copied from the clean parent run, before the mistake
    action_class: str
    score: float
    mistake: bool


@dataclass(frozen=True)
class RunView:
    run_id: str
    task: str
    code: str
    steps: tuple[StepView, ...]
    mistake_step: int
    top_step: int
    rank: int  # 1 = the mistake has the highest score
    scored: int  # how many steps were scored


@dataclass(frozen=True)
class Risk:
    models: tuple[ModelRow, ...]  # trees, logistic, position only
    gap: Est  # trees minus position, AUC
    types: tuple[TypeRow, ...]  # largest gap first
    pool_mistakes: int
    parents: int
    tasks: int
    base_rate: float
    failed_runs: int
    top1_trees: Est
    top1_position: float
    top1_chance: float
    paired: Est
    pairs: int
    runs: tuple[RunView, ...]


@dataclass(frozen=True)
class Spread:
    median: float
    q25: float
    q75: float


@dataclass(frozen=True)
class FoldSearch:
    fold: str
    tasks: tuple[str, ...]
    nsga2: Spread
    best_other_name: str
    best_other: Spread
    everyone: tuple[tuple[str, Spread], ...]


@dataclass(frozen=True)
class TaskGap:
    task: str
    evolved: float
    simple: float

    @property
    def gap(self) -> float:
        return self.evolved - self.simple


@dataclass(frozen=True)
class Prediction:
    number: int
    claim: str
    outcome: str
    verdict: str  # held, partly held, did not hold


@dataclass(frozen=True)
class Search:
    folds: tuple[FoldSearch, ...]
    nsga2_best_everywhere: bool
    front_fold: str
    front_runs: int
    front: tuple[
        tuple[float, float], ...
    ]  # (cost, worst-case failure), the best failure reachable at each cost
    evolved: dict[str, float]
    simple: dict[str, float]
    worst: Est  # evolved minus strongest simple strategy, worst-case failure
    mean: Est
    cost: Est
    harm: Est
    confirmed: bool
    tasks: tuple[TaskGap, ...]
    predictions: tuple[Prediction, ...]


@dataclass(frozen=True)
class Rate:
    name: str
    estimate: Est
    counted: str


@dataclass(frozen=True)
class Measured:
    model: str
    rates: tuple[Rate, ...]
    l2_gain: Est
    l1_gain: Est
    predictions: tuple[Prediction, ...]


@dataclass(frozen=True)
class Strategy:
    key: str
    worst: float
    mean: float
    cost: float
    harm: float
    people: float
    worst_task: float


@dataclass(frozen=True)
class PolicyPoint:
    names: tuple[str, ...]
    predicted: float
    fresh: float


@dataclass(frozen=True)
class Fresh:
    strategies: tuple[
        Strategy, ...
    ]  # frozen policy, strongest simple strategy, judge-guided rollback
    vs_simple: Est
    vs_simple_by_parent: Est
    vs_judge: Est
    h1_verdict: str
    h1b_verdict: str
    spearman: float
    mean_gap: float
    panel: int
    points: tuple[PolicyPoint, ...]
    tasks: int
    clean: int
    planted: int
    planted_failures: int
    parent_runs: int
    detectable: float
    freeze_sha: str
    frozen_at: str
    cell: str
    rule: str
    predictions: tuple[Prediction, ...]
    policy_lines: tuple[str, ...]
    simple_lines: tuple[str, ...]
    code_hash: str


@dataclass(frozen=True)
class Second:
    model: str
    seed: int
    x1_holds: bool
    x1_failed: int
    x1_applied: int
    x1_share: Est
    x1_first_actor: tuple[int, int, float]  # failed, applied, share
    x3_carries: bool
    x3_beyond: bool
    x3_trees: Est
    x3_position: Est
    x3_difference: Est
    x3_steps: int
    x3_parents: int
    x4a_holds: bool
    x4a_found: tuple[int, int]
    x4a_alarms_before: tuple[int, int]
    x4b_holds: bool
    x4b_found: tuple[int, int, float]
    x4b_alarms_after: tuple[int, int, float]
    x5_parents: int
    x5_worst: tuple[float, float, float]  # frozen, simple, judge
    x5_vs_simple: Est
    x5_vs_judge: Est


@dataclass(frozen=True)
class Facts:
    risk: Risk
    search: Search
    measured: Measured
    fresh: Fresh
    second: Second


# --------------------------------------------------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------------------------------------------------


def _load(root: Path, rel: str) -> Any:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def _est(d: Json) -> Est:
    return Est(d["value"], d["low"], d["high"])


def _est_lohi(d: Json) -> Est:
    return Est(d["estimate"], d["lo"], d["hi"])


def _est_diff(d: Json) -> Est:
    return Est(d["estimate"], d["low"], d["high"])


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _runs(root: Path) -> tuple[RunView, ...]:
    """One failed planted run per task: the one whose id sorts first, so the choice does not depend on the outcome."""
    scores = {
        (r["run_id"], int(r["step"])): float(r["gbt"])
        for r in _csv_rows(root / "data/final/primary/risk-scores.csv")
    }
    by_run: dict[str, list[dict[str, str]]] = {}
    for r in _csv_rows(root / "data/final/steps.csv"):
        if r["kind"] == "fault" and r["run_success"] == "0":
            by_run.setdefault(r["run_id"], []).append(r)
    chosen: dict[str, str] = {}
    for run_id in sorted(by_run):
        rows = by_run[run_id]
        planted = [r for r in rows if r["mistake"] == "1"]
        if len(planted) != 1 or planted[0]["own"] != "1" or planted[0]["has_action"] != "1":
            continue  # not one of the runs the risk model is scored on
        chosen.setdefault(rows[0]["task_id"], run_id)
    out: list[RunView] = []
    for task in sorted(chosen):
        run_id = chosen[task]
        rows = sorted(by_run[run_id], key=lambda r: int(r["step"]))
        steps = tuple(
            StepView(
                step=int(r["step"]),
                scored=r["own"] == "1" and r["has_action"] == "1",
                copied=r["own"] != "1",
                action_class=r["action_class"],
                score=scores[(run_id, int(r["step"]))],
                mistake=r["mistake"] == "1",
            )
            for r in rows
        )
        scored = [s for s in steps if s.scored]
        mistake = next(s for s in steps if s.mistake)
        best = max(s.score for s in scored)
        top = next(s for s in scored if s.score == best)
        rank = 1 + sum(1 for s in scored if s.score > mistake.score + 1e-12)
        out.append(
            RunView(
                run_id,
                task,
                rows[0]["fault_code"],
                steps,
                mistake.step,
                top.step,
                rank,
                len(scored),
            )
        )
    return tuple(out)


def _risk(root: Path) -> Risk:
    r: Json = _load(root, "results/phase2/primary/risk-results.json")
    models = r["models"]
    pos_codes = models["position"]["per_code"]
    types = sorted(
        (
            TypeRow(c, v["mistakes"], v["auc"], pos_codes[c]["auc"])
            for c, v in models["gbt"]["per_code"].items()
        ),
        key=lambda t: -t.gap,
    )
    counts = r["counts"]
    return Risk(
        models=tuple(
            ModelRow(k, _est(models[k]["auc"]), _est(models[k]["average_precision"]))
            for k in ("gbt", "logistic", "position")
        ),
        gap=_est(r["differences"]["gbt minus position"]["auc"]),
        types=tuple(types),
        pool_mistakes=counts["pool_mistakes"],
        parents=counts["parents"],
        tasks=len(counts["fault_tasks"]),
        base_rate=r["base_rate"],
        failed_runs=counts["failed_runs"],
        top1_trees=_est(models["gbt"]["locate"]["top1"]),
        top1_position=models["position"]["locate"]["top1"]["value"],
        top1_chance=r["baselines"]["uniform"]["top1"]["value"],
        paired=_est(models["gbt"]["paired"]),
        pairs=counts["pairs"],
        runs=_runs(root),
    )


def _staircase(root: Path, fold: str) -> tuple[int, tuple[tuple[float, float], ...]]:
    """The best worst-case failure reachable at each cost, over all NSGA-II runs of one fold (harm is left out)."""
    pts_: set[tuple[float, float]] = set()
    runs: set[str] = set()
    for r in _csv_rows(root / "results/phase3/fronts.csv"):
        if r["fold"] == fold and r["kind"] == "nsga2":
            pts_.add((float(r["cost"]), float(r["worst_case_failure"])))
            runs.add(r["run"])
    front: list[tuple[float, float]] = []
    best = float("inf")
    for cost, failure in sorted(pts_):
        if failure < best - 1e-12:
            front.append((cost, failure))
            best = failure
    return len(runs), tuple(front)


def _search(root: Path) -> Search:
    p: Json = _load(root, "results/phase3/policy-results.json")
    held = p["held_out"]
    sc = p["search_comparison"]
    folds: list[FoldSearch] = []
    for fold, info in sc["folds"].items():
        hv = {k: Spread(v["median"], v["q25"], v["q75"]) for k, v in info["hypervolume"].items()}
        others = {k: v for k, v in hv.items() if k != "nsga2"}
        name = max(others, key=lambda k: others[k].median)
        folds.append(
            FoldSearch(
                fold=fold,
                tasks=tuple(p["folds"][fold]),
                nsga2=hv["nsga2"],
                best_other_name=name,
                best_other=others[name],
                everyone=tuple((k, hv[k]) for k in SEARCH_NAMES if k in hv),
            )
        )
    by_task = held["by_task"]
    tasks = sorted(
        (
            TaskGap(
                t,
                v["worst-case failure"],
                by_task["strongest simple strategy"][t]["worst-case failure"],
            )
            for t, v in by_task["evolved"].items()
        ),
        key=lambda g: g.gap,
    )
    diff = held["main_test"]["differences"]
    front_fold = "1"
    runs, front = _staircase(root, front_fold)
    return Search(
        folds=tuple(folds),
        nsga2_best_everywhere=all(sc["nsga2_best_median_hv"].values()),
        front_fold=front_fold,
        front_runs=runs,
        front=front,
        evolved=held["pooled"]["evolved"],
        simple=held["pooled"]["strongest simple strategy"],
        worst=_est_diff(diff["worst-case failure"]),
        mean=_est_diff(diff["mean failure"]),
        cost=_est_diff(diff["cost"]),
        harm=_est_diff(diff["harm"]),
        confirmed=held["main_test"]["confirmed"],
        tasks=tuple(tasks),
        predictions=tuple(
            Prediction(q["number"], q["claim"], q["outcome"], q["verdict"])
            for q in p["predictions"]
        ),
    )


def _model_names(text: str) -> str:
    for raw, short in SHORT_MODELS.items():
        text = text.replace(raw, short)
    return text


def _measured(root: Path) -> Measured:
    m: Json = _load(root, "results/v2/measured/measured-rates.json")
    preds: list[Json] = _load(root, "results/v2/measured/predictions.json")
    second, judges, hint = m["second"], m["judge"], m["hint"]
    rates = [
        Rate(
            "hit", _est_lohi(second["hit_harmful"]), f"{second['hit_harmful']['n']} harmful steps"
        ),
        Rate(
            "false alarm",
            _est_lohi(second["false_alarm_ordinary"]),
            f"{second['false_alarm_ordinary']['n']} ordinary steps",
        ),
    ]
    rates += [
        Rate(f"judge {name}", _est_lohi(j["exact"]), f"{j['planted_failures_scored']} failures")
        for name, j in judges.items()
    ]
    rates += [
        Rate(
            "with L2 note", _est_lohi(hint["L2"]["with_note"]), f"{hint['L2']['failures']} failures"
        ),
        Rate(
            "without note",
            _est_lohi(hint["L2"]["without_note"]),
            f"{hint['L2']['failures']} failures",
        ),
    ]
    return Measured(
        model=m["second_model"],
        rates=tuple(rates),
        l2_gain=_est_lohi(hint["L2"]["difference"]),
        l1_gain=_est_lohi(hint["L1"]["difference"]),
        predictions=tuple(
            Prediction(
                q["number"],
                q["wording"],
                _model_names(q["measured"]),
                "held" if q["held"] else "did not hold",
            )
            for q in preds
        ),
    )


def _fresh(root: Path) -> Fresh:
    c: Json = _load(root, "results/v2/confirm-snapshot1/confirm-results.json")
    freeze: Json = _load(root, "data/v2/freeze/freeze.json")
    h1, fresh, tot = c["h1"], c["fresh"], c["counts"]["total"]
    h5 = c["h5"]["metrics"]["worst-case failure"]

    def strategy(key: str, source: str) -> Strategy:
        d = fresh[source]
        return Strategy(
            key,
            d["worst-case failure"],
            d["mean failure"],
            d["cost"],
            d["harm"],
            d["human requests"],
            d["worst-task failure"],
        )

    frozen = fresh["frozen policy"]
    wcf = _est_diff(h1["difference"]["worst-case failure"])
    judge = _est_diff(h1["evolved_vs_judge"]["worst-case failure"])
    # The four registered predictions of ADR 0028, amendment 2, recomputed from the numbers (as docs/results.md does).
    pred1 = -0.03 <= wcf.value <= 0 <= wcf.high and wcf.low <= 0
    pred2 = judge.value <= -0.02 and judge.high < 0 and h1["secondary"]["verdict"] == "supported"
    pred3 = h5["spearman"] >= 0.5 and abs(h5["mean_difference"]) <= 0.03
    pred4 = frozen["human requests"] <= 0.025

    def word(ok: bool) -> str:
        return "held" if ok else "did not hold"

    predictions = (
        Prediction(
            1,
            'H1 difference between -3 and 0 points, interval includes 0 ("consistent with")',
            f'{pts(wcf.value)} ({pts(wcf.low)} to {pts(wcf.high)}), "{h1["verdict"]}"',
            word(pred1),
        ),
        Prediction(
            2,
            'H1b at most -2 points, upper end below 0, margins hold ("supported")',
            f'{pts(judge.value)} ({pts(judge.low)} to {pts(judge.high)}), "{h1["secondary"]["verdict"]}"',
            word(pred2),
        ),
        Prediction(
            3,
            "H5 Spearman at least 0.5 and mean fresh minus predicted within 3 points",
            f"{h5['spearman']:+.2f} and {pts(h5['mean_difference'])} points",
            word(pred3),
        ),
        Prediction(
            4,
            "The frozen policy asks at most 0.025 people per run",
            f"{frozen['human requests']:.4f}",
            word(pred4),
        ),
    )
    grouped: dict[tuple[float, float], list[str]] = {}
    for name in c["h5"]["policies"]:
        grouped.setdefault((h5["predicted"][name], h5["fresh"][name]), []).append(name)
    return Fresh(
        strategies=(
            strategy("frozen", "frozen policy"),
            strategy("simple", "strongest simple"),
            strategy("judge", "judge rollback"),
        ),
        vs_simple=wcf,
        vs_simple_by_parent=_est_diff(h1["difference_by_parent"]["worst-case failure"]),
        vs_judge=judge,
        h1_verdict=h1["verdict"],
        h1b_verdict=h1["secondary"]["verdict"],
        spearman=h5["spearman"],
        mean_gap=h5["mean_difference"],
        panel=len(c["h5"]["policies"]),
        points=tuple(
            PolicyPoint(tuple(names), pred, obs) for (pred, obs), names in grouped.items()
        ),
        tasks=len(c["tasks"]),
        clean=tot["clean"],
        planted=tot["planted"],
        planted_failures=tot["planted_failures"],
        parent_runs=c["counts"]["parent_runs"],
        detectable=h1["detectable_effect"],
        freeze_sha=c["freeze"]["sha256"],
        frozen_at=c["freeze"]["frozen_at"],
        cell=c["freeze"]["cell"],
        rule=c["freeze"]["rule"],
        predictions=predictions,
        policy_lines=tuple(freeze["policy"]["words"]),
        simple_lines=tuple(freeze["simple"]["words"]),
        code_hash=freeze["code"]["farevo_hash"],
    )


def _second(root: Path) -> Second:
    s: Json = _load(root, "results/v2/second-actor/second-actor-results.json")
    x1, x3, x4, x5 = s["x1"], s["x3"], s["x4"], s["x5"]
    mem = x4["memory_corruption_mistakes"]
    before, after = x4["clean_before_first_write"], x4["clean_after_first_write"]
    two, first = x1["second"], x1["qwen"]
    worst = x5["worst_case_failure"]
    return Second(
        model=s["setup"]["model"],
        seed=s["setup"]["seed"],
        x1_holds=x1["holds"],
        x1_failed=two["failed"],
        x1_applied=two["applied"],
        x1_share=Est(two["share"], two["low"], two["high"]),
        x1_first_actor=(first["failed"], first["applied"], first["share"]),
        x3_carries=x3["carries_over"],
        x3_beyond=x3["beyond_position"],
        x3_trees=_est(x3["gbt"]),
        x3_position=_est(x3["position"]),
        x3_difference=_est(x3["difference"]),
        x3_steps=x3["planted_steps"],
        x3_parents=x3["parents_with_a_planted_step"],
        x4a_holds=x4["x4a_plain_holds"],
        x4a_found=(mem["plain_alarms"], mem["steps"]),
        x4a_alarms_before=(before["plain_alarms"], before["steps"]),
        x4b_holds=x4["x4b_aware_holds"],
        x4b_found=(mem["aware_alarms"], mem["steps"], mem["aware_rate"]),
        x4b_alarms_after=(after["aware_alarms"], after["steps"], after["aware_rate"]),
        x5_parents=x5["parent_runs"],
        x5_worst=(worst["frozen policy"], worst["strongest simple"], worst["judge rollback"]),
        x5_vs_simple=_est_diff(x5["frozen_minus_strongest_simple"]),
        x5_vs_judge=_est_diff(x5["frozen_minus_judge_rollback"]),
    )


def load(root: Path = ROOT) -> Facts:
    return Facts(
        risk=_risk(root),
        search=_search(root),
        measured=_measured(root),
        fresh=_fresh(root),
        second=_second(root),
    )
