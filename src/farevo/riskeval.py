"""Evaluating the risk model and the checks, on tasks the models never saw.

Four questions, each with an interval that resamples whole tasks first and then parent runs inside them (rows of one
parent run share their steps, so they are not independent):

1. **Does a score rank the mistake step above other steps?** AUC and average precision over all held-out steps.
2. **Is it a probability?** Brier score and the calibration error, before and after calibrating.
3. **Does it see the mistake or only where mistakes are planted?** Each planted step is compared with the same step of
   its clean parent (same position, same tool class, no mistake), and the position-only model is the yardstick.
4. **Does it find the mistake in a failed run?** The run's scores, normalised over its steps, give the chance that each
   step was the mistake; the top step is compared with the last-step rule of study 1.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from farevo.risk import Dataset, FoldFit, Ints, RiskSettings, Strs, held_out_scores
from farevo.steptable import StepRow, StepTable

Floats = np.ndarray[Any, np.dtype[np.float64]]
CHECK_NAMES = ("rule", "re-read")


# -- metrics ------------------------------------------------------------------------------------------------------
def auc(y: np.ndarray[Any, Any], s: Floats) -> float:
    return float("nan") if y.all() or not y.any() else float(roc_auc_score(y, s))


def average_precision(y: np.ndarray[Any, Any], s: Floats) -> float:
    return float("nan") if not y.any() else float(average_precision_score(y, s))


def brier(y: np.ndarray[Any, Any], p: Floats) -> float:
    return float(np.mean((p - y) ** 2)) if len(y) else float("nan")


def calibration_error(y: np.ndarray[Any, Any], p: Floats, bins: int = 10) -> float:
    """Expected calibration error: the gap between predicted and observed rates, over ten equal-width bins."""
    if not len(y):
        return float("nan")
    edges = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(
        sum(
            (edges == b).sum() / len(y) * abs(p[edges == b].mean() - y[edges == b].mean())
            for b in range(bins)
            if (edges == b).any()
        )
    )


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson interval for a rate."""
    if not total:
        return float("nan"), float("nan")
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return float(centre - half), float(centre + half)


# -- intervals ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Interval:
    value: float
    low: float
    high: float

    def as_json(self) -> dict[str, float]:
        return {"value": self.value, "low": self.low, "high": self.high}


class Resampler:
    """Two-level bootstrap: draw tasks with replacement, then parent runs with replacement inside each drawn task."""

    def __init__(self, task: Strs, cluster: Strs, seed: int) -> None:
        self._tasks: list[list[Ints]] = []
        for name in sorted(set(task.tolist())):
            members = np.flatnonzero(task == name)
            clusters = cluster[members]
            self._tasks.append([members[clusters == c] for c in sorted(set(clusters.tolist()))])
        self._all = np.arange(len(task), dtype=np.intp)
        self._rng = np.random.default_rng(seed)

    def draw(self) -> Ints:
        if not self._tasks:
            return self._all[:0]
        parts: list[Ints] = []
        for t in self._rng.integers(0, len(self._tasks), len(self._tasks)):
            groups = self._tasks[int(t)]
            parts.extend(groups[int(c)] for c in self._rng.integers(0, len(groups), len(groups)))
        return np.concatenate(parts) if parts else self._all[:0]

    def intervals(
        self, stats: Mapping[str, Callable[[Ints], float]], draws: int
    ) -> dict[str, Interval]:
        """Every statistic on the same resamples, so differences between them are paired."""
        point = {name: stat(self._all) for name, stat in stats.items()}
        samples: dict[str, list[float]] = {name: [] for name in stats}
        for _ in range(draws):
            picked = self.draw()
            for name, stat in stats.items():
                samples[name].append(stat(picked))
        out: dict[str, Interval] = {}
        for name, values in samples.items():
            finite = np.array([v for v in values if np.isfinite(v)])
            low, high = (
                (float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5)))
                if len(finite) >= 20
                else (float("nan"), float("nan"))
            )
            out[name] = Interval(point[name], low, high)
        return out


# -- units that are not single steps ---------------------------------------------------------------------------------
@dataclass(frozen=True)
class Pairs:
    """Each planted step with the same step of its clean parent."""

    fault: Ints  # row of the planted mistake
    clean: Ints  # row of the parent's step at the same position
    task: Strs
    cluster: Strs


@dataclass(frozen=True)
class FailedRuns:
    """Planted runs that failed: the cases where recovery has to find the mistake."""

    rows: list[Ints]  # each run's rows with an action, in step order
    mistake: Ints  # the planted step
    task: Strs
    cluster: Strs


def _units(data: Dataset) -> tuple[Pairs, FailedRuns]:
    rows = data.table.rows
    by_run = data.table.by_run()
    index = {(r.run_id, r.step): i for i, r in enumerate(rows)}
    fault_rows, clean_rows, p_task, p_cluster = [], [], [], []
    failed_rows: list[Ints] = []
    failed_k, f_task, f_cluster = [], [], []
    for i, r in enumerate(rows):
        if not (r.mistake and r.own and r.has_action):
            continue
        twin = index.get((r.parent_run_id, r.step))
        if twin is not None and rows[twin].has_action:
            fault_rows.append(i)
            clean_rows.append(twin)
            p_task.append(r.task_id)
            p_cluster.append(r.parent_run_id)
        if not r.run_success:
            steps = [j for j in by_run[r.run_id] if rows[j].has_action]
            failed_rows.append(np.array(steps, dtype=np.intp))
            failed_k.append(r.step)
            f_task.append(r.task_id)
            f_cluster.append(r.parent_run_id)
    return (
        Pairs(
            np.array(fault_rows, dtype=np.intp),
            np.array(clean_rows, dtype=np.intp),
            np.array(p_task, dtype=np.str_),
            np.array(p_cluster, dtype=np.str_),
        ),
        FailedRuns(
            failed_rows,
            np.array(failed_k, dtype=np.intp),
            np.array(f_task, dtype=np.str_),
            np.array(f_cluster, dtype=np.str_),
        ),
    )


def locate_scores(scores: Floats, steps: Ints, mistake: int) -> tuple[float, float, float]:
    """For one failed run: the share of the top step that is the mistake, that is at or before it, and its Pr(k).

    A tie for the top counts in proportion, so equal scores neither help nor hurt.
    """
    top = scores.max()
    tied = np.flatnonzero(np.isclose(scores, top, rtol=0.0, atol=1e-12))
    total = scores.sum()
    mass = float(scores[steps == mistake].sum() / total) if total > 0 else float("nan")
    return (
        float((steps[tied] == mistake).mean()),
        float((steps[tied] <= mistake).mean()),
        mass,
    )


# -- the evaluation -----------------------------------------------------------------------------------------------
def _per_fold(data: Dataset, fits: Sequence[FoldFit], scores: Floats) -> list[dict[str, Any]]:
    out = []
    for fit in fits:
        mask = data.pool & np.isin(data.task, fit.held_out)
        out.append(
            {
                "held_out": list(fit.held_out),
                "steps": int(mask.sum()),
                "mistakes": int(data.y[mask].sum()),
                "auc": auc(data.y[mask], scores[mask]),
                "average_precision": average_precision(data.y[mask], scores[mask]),
                "params": dict(fit.model.params),
            }
        )
    return out


def _importance(
    data: Dataset, fits: Sequence[FoldFit], seed: int, repeats: int = 5
) -> dict[str, float]:
    """How much held-out AUC falls when one feature's values are shuffled (average over folds and shuffles)."""
    rng = np.random.default_rng(seed)
    names = data.table.feature_names
    drops = np.zeros(len(names))
    used = 0
    for fit in fits:
        mask = data.pool & np.isin(data.task, fit.held_out)
        X, y = data.X[mask], data.y[mask]
        if not y.any() or y.all():
            continue
        base = auc(y, fit.model.predict(X))
        for j in range(len(names)):
            for _ in range(repeats):
                shuffled = X.copy()
                shuffled[:, j] = rng.permutation(shuffled[:, j])
                drops[j] += (base - auc(y, fit.model.predict(shuffled))) / repeats
        used += 1
    return {n: float(d / max(used, 1)) for n, d in zip(names, drops, strict=True)}


RELIABILITY_EDGES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)


def reliability(y: np.ndarray[Any, Any], p: Floats, task: np.ndarray[Any, Any]) -> dict[str, Any]:
    """What a score of a given size turned out to mean: predicted against observed rate, by score bin and by task."""
    bins = []
    for low, high in pairwise(RELIABILITY_EDGES):
        picked = (p >= low) & (p < high)
        bins.append(
            {
                "low": low,
                "high": high,
                "steps": int(picked.sum()),
                "predicted": float(p[picked].mean()) if picked.any() else float("nan"),
                "observed": float(y[picked].mean()) if picked.any() else float("nan"),
            }
        )
    gaps = {
        str(name): float(p[task == name].mean() - y[task == name].mean())
        for name in sorted(set(task.tolist()))
    }
    worst = max(gaps, key=lambda name: abs(gaps[name])) if gaps else ""
    return {
        "bins": bins,
        "mean_predicted": float(p.mean()) if len(p) else float("nan"),
        "observed": float(y.mean()) if len(y) else float("nan"),
        "task_gaps": gaps,
        "largest_task_gap": {"task": worst, "gap": gaps.get(worst, float("nan"))},
    }


Stat = Callable[[Ints], float]
LABELS = ("top1", "at_or_before", "mass")


def _metric(fn: Callable[[Any, Floats], float], y: np.ndarray[Any, Any], s: Floats) -> Stat:
    """A statistic of the rows an index picks, for the bootstrap."""

    def stat(idx: Ints) -> float:
        return fn(y[idx], s[idx])

    return stat


def _gap(first: Stat, second: Stat) -> Stat:
    def stat(idx: Ints) -> float:
        return first(idx) - second(idx)

    return stat


def _mean_over(values: Floats) -> Stat:
    def stat(idx: Ints) -> float:
        picked = values[idx]
        picked = picked[np.isfinite(picked)]
        return float(picked.mean()) if len(picked) else float("nan")

    return stat


def _locate_table(
    failed: FailedRuns, steps_of: Sequence[Ints], per_run: Sequence[Floats]
) -> Floats:
    """One row per failed run: top step is the mistake, top step is at or before it, probability on the mistake."""
    table = np.array(
        [
            locate_scores(per_run[n], steps_of[n], int(failed.mistake[n]))
            for n in range(len(failed.rows))
        ],
        dtype=np.float64,
    )
    return table.reshape(len(failed.rows), 3)


def evaluate_risk(
    data: Dataset,
    fits: Mapping[str, Sequence[FoldFit]],
    settings: RiskSettings,
    draws: int = 1000,
) -> dict[str, Any]:
    """All the numbers of the risk-model report for the fitted models, as plain data."""
    pool = data.pool
    held = {kind: held_out_scores(data, f) for kind, f in fits.items()}
    tested = sorted({t for f in next(iter(fits.values())) for t in f.held_out})
    test = pool & np.isin(data.task, tested)
    test_index = np.flatnonzero(test)
    y_t = data.y[test]
    codes = np.array([r.fault_code for r in data.table.rows], dtype=np.str_)
    classes = np.array([r.action_class for r in data.table.rows], dtype=np.str_)

    # 1 and 2: step-level discrimination and calibration, with paired differences from the position-only model
    stats: dict[str, Stat] = {}
    for kind, s in held.items():
        s_t = s[test_index]
        stats[f"{kind}:auc"] = _metric(auc, y_t, s_t)
        stats[f"{kind}:ap"] = _metric(average_precision, y_t, s_t)
        stats[f"{kind}:brier"] = _metric(brier, y_t, s_t)
        stats[f"{kind}:ece"] = _metric(calibration_error, y_t, s_t)
    if "position" in held:
        for kind in held:
            if kind != "position":
                for metric in ("auc", "ap"):
                    stats[f"{kind}-position:{metric}"] = _gap(
                        stats[f"{kind}:{metric}"], stats[f"position:{metric}"]
                    )
    intervals = Resampler(data.task[test], data.cluster[test], settings.seed).intervals(
        stats, draws
    )

    # 3: the planted step against the same step of its clean parent
    pairs, failed = _units(data)
    paired: dict[str, Stat] = {}
    for kind, s in held.items():
        fault, clean = s[pairs.fault], s[pairs.clean]
        paired[kind] = _mean_over((fault > clean) + 0.5 * (fault == clean))
    pair_intervals = Resampler(pairs.task, pairs.cluster, settings.seed + 1).intervals(
        paired, draws
    )

    # 4: finding the mistake in a failed run
    steps_of = [np.array([data.table.rows[i].step for i in rows]) for rows in failed.rows]
    run_scores: dict[str, list[Floats]] = {
        kind: [np.asarray(s[rows], dtype=np.float64) for rows in failed.rows]
        for kind, s in held.items()
    }
    run_scores["uniform"] = [np.ones(len(st)) for st in steps_of]
    run_scores["last_step"] = [np.arange(len(st), dtype=np.float64) for st in steps_of]
    run_scores["first_step"] = [-np.arange(len(st), dtype=np.float64) for st in steps_of]
    locate_stats: dict[str, Stat] = {}
    for name, per_run in run_scores.items():
        table = _locate_table(failed, steps_of, per_run)
        for column, label in enumerate(LABELS):
            if name in {"first_step", "last_step"} and label == "mass":
                continue  # a rule that names one step gives the others no probability
            locate_stats[f"{name}:{label}"] = _mean_over(table[:, column])
    locate_intervals = Resampler(failed.task, failed.cluster, settings.seed + 2).intervals(
        locate_stats, draws
    )

    results: dict[str, Any] = {"models": {}, "differences": {}}
    for kind, fit_list in fits.items():
        s = held[kind]
        per_code = {}
        for code in sorted({str(c) for c in codes[test & data.y]}):
            mask = test & ((data.y & (codes == code)) | ~data.y)
            per_code[code] = {
                "mistakes": int((mask & data.y).sum()),
                "auc": auc(data.y[mask], s[mask]),
            }
        results["models"][kind] = {
            "auc": intervals[f"{kind}:auc"].as_json(),
            "average_precision": intervals[f"{kind}:ap"].as_json(),
            "brier": intervals[f"{kind}:brier"].as_json(),
            "calibration_error": intervals[f"{kind}:ece"].as_json(),
            "calibration_error_before": calibration_error(y_t, _raw_scores(data, fit_list, test)),
            "reliability": reliability(y_t, s[test_index], data.task[test]),
            "per_fold": _per_fold(data, fit_list, s),
            "per_code": per_code,
            "paired": pair_intervals[kind].as_json(),
            "locate": {label: locate_intervals[f"{kind}:{label}"].as_json() for label in LABELS},
        }
        if f"{kind}-position:auc" in intervals:
            results["differences"][f"{kind} minus position"] = {
                "auc": intervals[f"{kind}-position:auc"].as_json(),
                "average_precision": intervals[f"{kind}-position:ap"].as_json(),
            }
    results["baselines"] = {
        name: {
            label: locate_intervals[f"{name}:{label}"].as_json()
            for label in LABELS
            if f"{name}:{label}" in locate_intervals
        }
        for name in ("first_step", "last_step", "uniform")
    }
    results["base_rate"] = float(y_t.mean()) if len(y_t) else float("nan")
    results["importance"] = _importance(data, fits["gbt"], settings.seed) if "gbt" in fits else {}
    results["rate_by_class"] = _rate_by_class(data, test, classes)
    results["counts"] = {
        "rows": len(data.y),
        "pool_rows": int(pool.sum()),
        "pool_mistakes": int((pool & data.y).sum()),
        "held_out_rows": int(test.sum()),
        "pairs": len(pairs.fault),
        "failed_runs": len(failed.rows),
        "parents": len(set(data.cluster[pool & data.y].tolist())),
        "fault_tasks": data.fault_tasks,
    }
    return results


def _raw_scores(data: Dataset, fits: Sequence[FoldFit], test: np.ndarray[Any, Any]) -> Floats:
    """The held-out rows' scores before calibration, for the calibration error before calibrating."""
    out = np.zeros(int(test.sum()))
    positions = {int(i): n for n, i in enumerate(np.flatnonzero(test))}
    for fit in fits:
        rows = np.flatnonzero(test & np.isin(data.task, fit.held_out))
        if len(rows):
            raw = fit.model.predict_raw(data.X[rows])
            for i, value in zip(rows, raw, strict=True):
                out[positions[int(i)]] = value
    return out


def _rate_by_class(
    data: Dataset, test: np.ndarray[Any, Any], classes: np.ndarray[Any, Any]
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for cls in ("R", "C", "K", "P", "I"):
        mask = test & (classes == cls)
        n = int(mask.sum())
        out[cls] = {
            "steps": n,
            "mistakes": int((mask & data.y).sum()),
            "rate": float((mask & data.y).sum() / n) if n else float("nan"),
        }
    return out


# -- the checks ---------------------------------------------------------------------------------------------------
def evaluate_checks(table: StepTable) -> dict[str, Any]:
    """How often each check alarms at the mistake step (hit) and at other steps (false alarm), and what it costs."""
    rows = [
        r for r in table.rows if r.own and r.has_action and (r.kind == "fault" or r.run_success)
    ]

    def alarm(check: str, r: StepRow) -> bool:
        return r.rule_alarm if check == "rule" else r.reread_alarm

    column = (
        table.feature_names.index("prev_writes") if "prev_writes" in table.feature_names else None
    )

    def writes_before(r: StepRow) -> float:
        """How many writes came before this step: a re-read can only mismatch after one."""
        return float("nan") if column is None else r.features[column]

    out: dict[str, Any] = {}
    for check in CHECK_NAMES:
        hits = [r for r in rows if r.mistake]
        clean = [r for r in rows if r.kind == "clean"]
        after = [r for r in rows if r.post_mistake]

        def rate(group: Sequence[StepRow], check: str = check) -> dict[str, Any]:
            k = sum(alarm(check, r) for r in group)
            low, high = wilson(k, len(group))
            return {
                "alarms": k,
                "steps": len(group),
                "rate": k / len(group) if group else float("nan"),
                "low": low,
                "high": high,
            }

        by_code = {
            code: rate([r for r in hits if r.fault_code == code])
            for code in sorted({r.fault_code for r in hits})
        }
        by_class = {
            cls: rate([r for r in clean if r.action_class == cls])
            for cls in ("R", "C", "K", "P", "I")
        }
        out[check] = {
            "hit": rate(hits),
            "hit_by_code": by_code,
            "false_alarm_clean": rate(clean),
            "false_alarm_clean_by_class": by_class,
            "false_alarm_clean_before_first_write": rate(
                [r for r in clean if writes_before(r) == 0]
            ),
            "false_alarm_clean_after_first_write": rate([r for r in clean if writes_before(r) > 0]),
            "after_mistake": rate(after),
            "tool_calls_per_check": float(np.mean([r.reread_calls for r in rows]))
            if check == "re-read"
            else 0.0,
        }
    reasons = Counter(
        reason for r in rows if r.rule_alarm for reason in r.rule_reasons.split("|") if reason
    )
    out["rule"]["reasons"] = dict(reasons)
    return out


def to_json(results: Mapping[str, Any]) -> str:
    def clean(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(k): clean(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [clean(v) for v in value]
        if isinstance(value, np.generic):
            return clean(value.item())
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    return json.dumps(clean(results), indent=2, sort_keys=False)
