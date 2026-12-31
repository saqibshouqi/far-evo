"""What the measurement stages found (ADR 0029): the second model's hit and false-alarm rates, the judge's exact-step
accuracy and what a reviewer's note does for a restart, each with a 95% bootstrap interval that resamples whole parent
runs (the planted failures of one parent are not independent).

Everything is read from the measurement files (``farevo measure``), the step table (which says which step is the planted
mistake, as in ADR 0025) and the data store (the restarts without a note, and the failed runs). Nothing here changes
them. The ranges the simulator will use as its measured world are derived by one fixed rule (ADR 0029, written before any
measurement was read) and saved with the report.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from farevo.futures import FutureRanges
from farevo.jobs import JobKind
from farevo.measure import LEVELS, read_records
from farevo.store import Store

DECISION: Final = frozenset({"P1", "R1", "T1"})  # the mistake is the action itself
MEMORY: Final = frozenset({"M1", "M2"})  # the mistake is in what the agent remembers
CLASSES: Final = (
    "R",
    "C",
    "K",
    "P",
    "I",
)  # read-only, checkpointed, compensatable, partly reversible, irreversible
DRAWS: Final = 2000


@dataclass(frozen=True)
class Row:
    """One step of the step table that its run stored itself."""

    run_id: str
    task_id: str
    kind: str
    cluster: str  # the parent run for a planted run, the run itself for a clean one
    code: str
    step: int
    has_action: bool
    action_class: str
    mistake: bool
    post_mistake: bool
    success: bool

    @property
    def group(self) -> str:
        if self.kind == "clean":
            return "ordinary"
        if self.mistake:
            return "benign" if self.success else "harmful"
        return "downstream" if self.post_mistake else "other"


def read_rows(path: Path) -> list[Row]:
    """The own rows of the step table (a planted run's copies of its parent's steps are the parent's)."""
    with path.open(encoding="utf-8", newline="") as file:
        return [
            Row(
                run_id=r["run_id"],
                task_id=r["task_id"],
                kind=r["kind"],
                cluster=r["parent_run_id"] or r["run_id"],
                code=r["fault_code"],
                step=int(r["step"]),
                has_action=r["has_action"] == "1",
                action_class=r["action_class"],
                mistake=r["mistake"] == "1",
                post_mistake=r["post_mistake"] == "1",
                success=r["run_success"] == "1",
            )
            for r in csv.DictReader(file)
            if r["own"] == "1"
        ]


# -- intervals ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Rate:
    """A mean or a rate with a 95% interval over clusters (parent runs)."""

    n: int
    clusters: int
    estimate: float
    lo: float
    hi: float

    def as_json(self) -> dict[str, Any]:
        return {
            k: (None if isinstance(v, float) and math.isnan(v) else v)
            for k, v in asdict(self).items()
        }


def _cluster_codes(clusters: Sequence[str]) -> tuple[NDArray[np.int64], int]:
    ids = {c: i for i, c in enumerate(dict.fromkeys(clusters))}
    return np.array([ids[c] for c in clusters], dtype=np.int64), len(ids)


def cluster_mean(
    clusters: Sequence[str], values: Sequence[float], draws: int = DRAWS, seed: int = 0
) -> Rate:
    """The mean of ``values``, with a bootstrap interval that resamples whole clusters."""
    if not values:
        return Rate(0, 0, math.nan, math.nan, math.nan)
    index, n_clusters = _cluster_codes(clusters)
    total = np.bincount(index, weights=np.asarray(values, dtype=float), minlength=n_clusters)
    count = np.bincount(index, minlength=n_clusters).astype(float)
    estimate = float(total.sum() / count.sum())
    pick = np.random.default_rng(seed).integers(0, n_clusters, size=(draws, n_clusters))
    size, mass = count[pick].sum(axis=1), total[pick].sum(axis=1)
    means = np.where(size > 0, mass / np.where(size > 0, size, 1.0), np.nan)
    lo, hi = np.nanpercentile(means, [2.5, 97.5])
    return Rate(len(values), n_clusters, estimate, float(lo), float(hi))


def auc(positive: NDArray[np.float64], negative: NDArray[np.float64]) -> float:
    """The chance that a random positive scores above a random negative (ties count half)."""
    if len(positive) == 0 or len(negative) == 0:
        return math.nan
    from scipy.stats import rankdata  # noqa: PLC0415

    ranks = rankdata(np.concatenate([positive, negative]))
    u = ranks[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2
    return float(u / (len(positive) * len(negative)))


def cluster_auc(
    positive: Sequence[tuple[str, float]],
    negative: Sequence[tuple[str, float]],
    draws: int = 500,
    seed: int = 0,
) -> Rate:
    """The AUC of a score for ``positive`` against ``negative`` (cluster, score) pairs, resampling whole clusters."""
    if not positive or not negative:
        return Rate(len(positive) + len(negative), 0, math.nan, math.nan, math.nan)
    names = list(dict.fromkeys([c for c, _ in positive] + [c for c, _ in negative]))
    where = {c: i for i, c in enumerate(names)}
    pos: list[list[float]] = [[] for _ in names]
    neg: list[list[float]] = [[] for _ in names]
    for c, s in positive:
        pos[where[c]].append(s)
    for c, s in negative:
        neg[where[c]].append(s)
    point = auc(np.array([s for _, s in positive]), np.array([s for _, s in negative]))
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(draws):
        chosen = rng.integers(0, len(names), size=len(names))
        p = np.array([s for i in chosen for s in pos[i]])
        q = np.array([s for i in chosen for s in neg[i]])
        values.append(auc(p, q))
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return Rate(len(positive) + len(negative), len(names), point, float(lo), float(hi))


def _share(
    rows: Sequence[Row], flag: Mapping[tuple[str, int], bool], draws: int, seed: int
) -> Rate:
    """The share of ``rows`` whose step is flagged, over clusters."""
    return cluster_mean(
        [r.cluster for r in rows], [float(flag[(r.run_id, r.step)]) for r in rows], draws, seed
    )


# -- the second model ----------------------------------------------------------------------------------------------------------
def verifier_report(
    rows: Sequence[Row], records: Sequence[Mapping[str, Any]], draws: int = DRAWS, seed: int = 0
) -> dict[str, Any]:
    """Hit and false-alarm rates of a reviewing model, from its verdict on every recorded step."""
    asked: set[tuple[str, int]] = set()
    verdict: dict[tuple[str, int], bool] = {}
    score: dict[tuple[str, int], float] = {}
    for record in records:
        if record.get("skipped"):
            continue
        key = (record["run_id"], int(record["step"]))
        asked.add(key)
        if record.get("mistake") is None:
            continue  # an unreadable reply raises no alarm, as it would not in use; its share is reported
        verdict[key] = bool(record["mistake"])
        if record.get("p_mistake") is not None:
            score[key] = float(record["p_mistake"])
    covered = [r for r in rows if r.has_action and (r.run_id, r.step) in asked]
    flag = {(r.run_id, r.step): verdict.get((r.run_id, r.step), False) for r in covered}
    by_group: dict[str, list[Row]] = defaultdict(list)
    for r in covered:
        by_group[r.group].append(r)

    def rate(subset: Sequence[Row], offset: int = 0) -> dict[str, Any]:
        return _share(subset, flag, draws, seed + offset).as_json()

    out: dict[str, Any] = {
        "steps_asked": len(asked),
        "steps_covered": len(covered),
        "unreadable": len(asked) - len(verdict),
        "unreadable_share": (len(asked) - len(verdict)) / len(asked) if asked else None,
    }
    out["hit_harmful"] = rate(by_group["harmful"], 1)
    out["hit_benign"] = rate(by_group["benign"], 2)
    out["alarm_downstream"] = rate(by_group["downstream"], 3)
    out["false_alarm_ordinary"] = rate(by_group["ordinary"], 4)
    clean_ok = [r for r in by_group["ordinary"] if r.success]
    out["false_alarm_ordinary_in_successful_runs"] = rate(clean_ok, 5)
    for family, codes in (("decision", DECISION), ("memory", MEMORY)):
        out[f"hit_harmful_{family}"] = rate([r for r in by_group["harmful"] if r.code in codes], 6)
    out["hit_harmful_by_code"] = {
        code: rate([r for r in by_group["harmful"] if r.code == code], 7)
        for code in sorted(DECISION | MEMORY)
    }
    out["false_alarm_by_class"] = {
        cls: rate([r for r in by_group["ordinary"] if r.action_class == cls], 8) for cls in CLASSES
    }
    out["hit_harmful_by_class"] = {
        cls: rate([r for r in by_group["harmful"] if r.action_class == cls], 9) for cls in CLASSES
    }
    positive = [
        (r.cluster, score[(r.run_id, r.step)])
        for r in by_group["harmful"]
        if (r.run_id, r.step) in score
    ]
    negative = [
        (r.cluster, score[(r.run_id, r.step)])
        for r in by_group["ordinary"]
        if (r.run_id, r.step) in score
    ]
    out["auc_harmful_vs_ordinary"] = cluster_auc(
        positive, negative, min(draws, 500), seed + 10
    ).as_json()
    return out


# -- the judge -----------------------------------------------------------------------------------------------------------------
def judge_report(
    rows: Sequence[Row], records: Sequence[Mapping[str, Any]], draws: int = DRAWS, seed: int = 0
) -> dict[str, Any]:
    """How often a judge names the planted step (or one next to it) on the planted failures."""
    planted = {r.run_id: r for r in rows if r.group == "harmful"}
    predicted: dict[str, int | None] = {r["run_id"]: r.get("pred_step") for r in records}
    natural = sum(1 for r in records if r["run_id"] not in planted)
    scored = [(planted[i], p) for i, p in predicted.items() if i in planted]

    def share(
        subset: Sequence[tuple[Row, int | None]], tolerance: int, offset: int
    ) -> dict[str, Any]:
        hits = [float(p is not None and abs(p - r.step) <= tolerance) for r, p in subset]
        return cluster_mean([r.cluster for r, _ in subset], hits, draws, seed + offset).as_json()

    out: dict[str, Any] = {
        "failures_judged": len(predicted),
        "planted_failures_scored": len(scored),
        "other_failures_judged": natural,
        "unreadable": sum(1 for _, p in scored if p is None),
        "exact": share(scored, 0, 1),
        "within_one": share(scored, 1, 2),
    }
    for family, codes in (("decision", DECISION), ("memory", MEMORY)):
        out[f"exact_{family}"] = share([(r, p) for r, p in scored if r.code in codes], 0, 3)
    out["exact_by_code"] = {
        code: share([(r, p) for r, p in scored if r.code == code], 0, 4)
        for code in sorted(DECISION | MEMORY)
    }
    return out


# -- the reviewer's note ---------------------------------------------------------------------------------------------------------
def hint_report(
    store: Store,
    rows: Sequence[Row],
    records: Sequence[Mapping[str, Any]],
    draws: int = DRAWS,
    seed: int = 0,
) -> dict[str, Any]:
    """What a note does for a restart just after the planted step, against the stored restarts of the same state."""
    planted = {r.run_id: r for r in rows if r.group == "harmful"}
    base: dict[tuple[str, bool], list[float]] = defaultdict(list)
    for run in store.runs(JobKind.RESUME):
        failure = run.parent_run_id
        if failure in planted and run.fork_step == planted[failure].step + 1:
            base[(failure, bool(run.refresh))].append(float(run.success))
    noted: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in records:
        if r["run_id"] in planted and r["step"] == planted[r["run_id"]].step + 1:
            noted[(r["run_id"], r["level"])].append(float(r["success"]))

    def mean(values: list[float]) -> float:
        return sum(values) / len(values)

    out: dict[str, Any] = {"restarts_run": len(records)}
    for offset, level in enumerate(LEVELS):
        ids = sorted(i for (i, lv) in noted if lv == level and (i, False) in base)
        if not ids:
            continue
        rows_of = [planted[i] for i in ids]
        clusters = [r.cluster for r in rows_of]
        with_note = [mean(noted[(i, level)]) for i in ids]
        without = [mean(base[(i, False)]) for i in ids]
        refreshed = [mean(base[(i, True)]) if (i, True) in base else math.nan for i in ids]
        block: dict[str, Any] = {
            "failures": len(ids),
            "with_note": cluster_mean(clusters, with_note, draws, seed + 10 * offset).as_json(),
            "without_note": cluster_mean(
                clusters, without, draws, seed + 10 * offset + 1
            ).as_json(),
            "difference": cluster_mean(
                clusters,
                [a - b for a, b in zip(with_note, without, strict=True)],
                draws,
                seed + 10 * offset + 2,
            ).as_json(),
        }
        have = [(c, x) for c, x in zip(clusters, refreshed, strict=True) if not math.isnan(x)]
        if have:
            block["with_memory_refresh_only"] = cluster_mean(
                [c for c, _ in have], [a for _, a in have], draws, seed + 10 * offset + 3
            ).as_json()
        for family, codes in (("decision", DECISION), ("memory", MEMORY)):
            keep = [k for k, r in enumerate(rows_of) if r.code in codes]
            if keep:
                block[f"difference_{family}"] = cluster_mean(
                    [clusters[k] for k in keep],
                    [with_note[k] - without[k] for k in keep],
                    draws,
                    seed + 10 * offset + 4,
                ).as_json()
                block[f"with_note_{family}"] = cluster_mean(
                    [clusters[k] for k in keep],
                    [with_note[k] for k in keep],
                    draws,
                    seed + 10 * offset + 5,
                ).as_json()
        out[level] = block
    return out


# -- the measured world --------------------------------------------------------------------------------------------------------
def _clip(lo: float, hi: float) -> tuple[float, float]:
    return (max(0.0, min(lo, hi)), min(1.0, max(lo, hi)))


def measured_ranges(report: Mapping[str, Any], assumed: FutureRanges | None = None) -> FutureRanges:
    """The simulator's ranges where the rule of ADR 0029 replaces the assumed ones by what was measured.

    ``second_hit`` and ``second_false_alarm`` are the 95% intervals of the second model's hit rate on harmful planted
    steps and its alarm rate on ordinary steps. ``judge_exact`` spans the intervals of the judges measured. The
    ``human_resolves`` range runs from the lower bound of the success rate with a full note (a proxy that a person can
    only beat) up to 1.0. Fault frequency and the task check's misses cannot be measured here and keep their ranges.
    """
    second = report["second"]
    judges = [j["exact"] for j in report["judge"].values()]
    note = report["hint"]["L2"]["with_note"]
    assumed = assumed or FutureRanges()
    return FutureRanges(
        fault_frequency=assumed.fault_frequency,
        second_hit=_clip(second["hit_harmful"]["lo"], second["hit_harmful"]["hi"]),
        second_false_alarm=_clip(
            second["false_alarm_ordinary"]["lo"], second["false_alarm_ordinary"]["hi"]
        ),
        judge_exact=_clip(min(j["lo"] for j in judges), max(j["hi"] for j in judges)),
        task_check_miss=assumed.task_check_miss,
        human_resolves=_clip(note["lo"], 1.0),
    )


def ranges_json(ranges: FutureRanges) -> dict[str, list[float]]:
    return {k: [float(v[0]), float(v[1])] for k, v in asdict(ranges).items()}


# -- the whole report -------------------------------------------------------------------------------------------------------------
def files_of(folder: Path, stage: str) -> dict[str, list[dict[str, Any]]]:
    """Each model's records of a stage: ``<stage>-<model>.jsonl`` (a slash in the model name became an underscore)."""
    return {
        path.stem.removeprefix(f"{stage}-"): read_records(path)
        for path in sorted(folder.glob(f"{stage}-*.jsonl"))
    }


def slug(model: str) -> str:
    """How a model's name appears in a measurement file name."""
    return model.replace("/", "_")


def report(
    store: Store,
    rows: Sequence[Row],
    folder: Path,
    *,
    second: str,
    draws: int = DRAWS,
    seed: int = 0,
) -> dict[str, Any]:
    """Everything measured. ``second`` names the model whose verdicts are the second-model check (the others are shown
    for comparison)."""
    verifiers = files_of(folder, "verify")
    judges = files_of(folder, "judge")
    notes = [r for rs in files_of(folder, "hint").values() for r in rs]
    out: dict[str, Any] = {
        "second_model": second,
        "verify": {name: verifier_report(rows, rs, draws, seed) for name, rs in verifiers.items()},
        "judge": {name: judge_report(rows, rs, draws, seed) for name, rs in judges.items()},
        "hint": hint_report(store, rows, notes, draws, seed),
        "draws": draws,
        "seed": seed,
    }
    out["second"] = out["verify"].get(slug(second))
    return out


def table(rates: Iterable[tuple[str, Mapping[str, Any] | None]]) -> str:
    """Rows of ``name  estimate [lo, hi]  (n, parents)`` for a text report."""
    lines = []
    for name, r in rates:
        if not r or r.get("estimate") is None:
            lines.append(f"  {name:<46} n/a")
            continue
        lines.append(
            f"  {name:<46} {100 * r['estimate']:5.1f}%  [{100 * r['lo']:5.1f}, {100 * r['hi']:5.1f}]  "
            f"(n={r['n']}, parents={r['clusters']})"
        )
    return "\n".join(lines)


def text_report(result: Mapping[str, Any]) -> str:
    """The measured rates as a short text report: what each number is, with its interval."""
    lines = [
        "# What was measured (ADR 0029)",
        "",
        "Intervals are 95% bootstrap intervals over parent runs.",
        "",
    ]
    for name, v in result["verify"].items():
        mark = "  <- the second-model check" if name == slug(result["second_model"]) else ""
        lines += [f"## Second model: {name}{mark}", ""]
        lines.append(
            f"  replies not readable: {v['unreadable']} of {v['steps_asked']} "
            f"({100 * (v['unreadable_share'] or 0):.1f}%), counted as no alarm"
        )
        lines.append(
            table(
                [
                    ("alarm on a mistake that caused failure", v["hit_harmful"]),
                    ("  ... decision mistakes (wrong action)", v["hit_harmful_decision"]),
                    ("  ... memory mistakes (wrong memory)", v["hit_harmful_memory"]),
                    ("alarm on a mistake the agent survived", v["hit_benign"]),
                    ("alarm on later steps of a failed run", v["alarm_downstream"]),
                    ("alarm on an ordinary step (clean runs)", v["false_alarm_ordinary"]),
                    (
                        "  ... in successful clean runs only",
                        v["false_alarm_ordinary_in_successful_runs"],
                    ),
                    ("AUC, harmful mistake vs ordinary step", v["auc_harmful_vs_ordinary"]),
                ]
            )
        )
        lines += ["  by fault type, alarm on the planted step:"]
        lines.append(table([(f"    {c}", r) for c, r in v["hit_harmful_by_code"].items()]))
        lines += ["  by action class, alarm on an ordinary step:"]
        lines.append(table([(f"    {c}", r) for c, r in v["false_alarm_by_class"].items()]))
        lines.append("")
    for name, v in result["judge"].items():
        lines += [f"## Judge: {name}", ""]
        lines.append(
            f"  {v['planted_failures_scored']} planted failures scored, {v['unreadable']} unreadable"
        )
        lines.append(
            table(
                [
                    ("names the planted step exactly", v["exact"]),
                    ("  ... within one step", v["within_one"]),
                    ("  ... decision mistakes", v["exact_decision"]),
                    ("  ... memory mistakes", v["exact_memory"]),
                ]
            )
        )
        lines.append("")
    for level in LEVELS:
        v = result["hint"].get(level)
        if not v:
            continue
        lines += [f"## Restart with a {level} note ({v['failures']} failures)", ""]
        lines.append(
            table(
                [
                    ("success with the note", v["with_note"]),
                    ("success without a note (stored restarts)", v["without_note"]),
                    ("success with memory refresh only", v.get("with_memory_refresh_only")),
                    ("gain from the note", v["difference"]),
                    ("  ... decision mistakes", v.get("difference_decision")),
                    ("  ... memory mistakes", v.get("difference_memory")),
                ]
            )
        )
        lines.append("")
    return "\n".join(lines)


def write_report(result: Mapping[str, Any], out: Path) -> None:
    """Save the report as JSON and text, and the measured ranges when every part was measured."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "measured-rates.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "measured-rates.md").write_text(text_report(result), encoding="utf-8")
    if result.get("second") and result["judge"] and result["hint"].get("L2"):
        ranges = measured_ranges(result)
        (out / "measured-world.json").write_text(
            json.dumps(ranges_json(ranges), indent=2), encoding="utf-8"
        )
