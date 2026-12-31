"""H2 and prediction 5 of ADR 0028: the algorithm bake-off.

In the cell fixed by Amendment 1, every algorithm has the same runs and the same budget on every fold. Their fronts are
compared on a common footing:

* objectives are rescaled by the ideal and the nadir of the fold's **pooled reference front** (the non-dominated set of every
  run of every algorithm in the fold), so that no objective's units dominate the hypervolume;
* the **hypervolume** is taken in the rescaled space against the reference point 1.1 in every objective (larger is better);
* **IGD+** is measured against the pooled reference front (smaller is better);
* the runs of two algorithms are compared with a two-sided rank-sum test, **Holm-corrected** over every pair of algorithms and
  every fold, separately for each indicator, and with Vargha and Delaney's A12 as the effect size;
* prediction 5 asks whether NSGA-II on random keys reaches a median hypervolume within 5% of mixed NSGA-II's in at least 3 of
  the 4 folds.

The policy each algorithm yields on held-out tasks is scored by ``farevo evaluate2 --algorithm``; ``held_out_table`` lays the
results side by side.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from farevo.campaign2 import StoredRun
from farevo.indicators import (
    front_union,
    holm,
    hypervolume,
    igd_plus,
    normalise,
    rank_sum_p,
    vargha_delaney_a12,
)
from farevo.simdata import Floats

REFERENCE = 1.1  # the hypervolume's reference point, in rescaled objectives
P5_ALGORITHMS = ("nsga2rk", "nsga2")
P5_SHARE = 0.95
P5_FOLDS = 3  # "at least 3 of the 4 folds"


def _spread(values: Sequence[float]) -> dict[str, Any]:
    v = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(v)),
        "q25": float(np.quantile(v, 0.25)),
        "q75": float(np.quantile(v, 0.75)),
        "values": [float(x) for x in v],
    }


def fold_indicators(
    runs: Mapping[str, Sequence[StoredRun]],
) -> dict[str, Any]:
    """Hypervolume and IGD+ of every run of every algorithm on one fold, and the common footing they were measured on."""
    ordered = {a: sorted(rs, key=lambda r: r.job.run) for a, rs in runs.items()}
    everything = [r.objectives for rs in ordered.values() for r in rs]
    union = front_union(everything)
    ideal, nadir = union.min(axis=0), union.max(axis=0)
    reference = np.full(union.shape[1], REFERENCE)
    scaled_union = normalise(union, ideal, nadir)
    hv: dict[str, list[float]] = {}
    igd: dict[str, list[float]] = {}
    for algorithm, stored in ordered.items():
        fronts = [normalise(r.objectives, ideal, nadir) for r in stored]
        hv[algorithm] = [hypervolume(f, reference) for f in fronts]
        igd[algorithm] = [igd_plus(f, scaled_union) for f in fronts]
    return {
        "ideal": ideal.tolist(),
        "nadir": nadir.tolist(),
        "reference_front_size": len(union),
        "hypervolume": {a: _spread(v) for a, v in hv.items()},
        "igd_plus": {a: _spread(v) for a, v in igd.items()},
        "front_size": {
            a: float(np.median([len(r.objectives) for r in rs])) for a, rs in ordered.items()
        },
        "seconds_per_run": {
            a: float(np.median([r.seconds for r in rs])) for a, rs in ordered.items()
        },
        "convergence": convergence(ordered, ideal, nadir, reference),
    }


def convergence(
    runs: Mapping[str, Sequence[StoredRun]], ideal: Floats, nadir: Floats, reference: Floats
) -> dict[str, Any]:
    """The median hypervolume of each algorithm at every mark where all its runs recorded their front."""
    out: dict[str, Any] = {}
    for algorithm, stored in runs.items():
        marks = sorted(set.intersection(*({spent for spent, _ in r.trace} for r in stored)))
        lookups = [dict(r.trace) for r in stored]
        series = np.array(
            [
                [hypervolume(normalise(lookup[m], ideal, nadir), reference) for m in marks]
                for lookup in lookups
            ]
        )
        out[algorithm] = {
            "evaluations": marks,
            "median": np.median(series, axis=0).tolist(),
            "q25": np.quantile(series, 0.25, axis=0).tolist(),
            "q75": np.quantile(series, 0.75, axis=0).tolist(),
        }
    return out


def pairwise_tests(
    per_fold: Mapping[str, Mapping[str, Any]], algorithms: Sequence[str]
) -> dict[str, Any]:
    """Rank-sum tests of every pair of algorithms on every fold, Holm-corrected together for each indicator."""
    rows: list[dict[str, Any]] = []
    for fold, info in per_fold.items():
        for a, b in itertools.combinations(algorithms, 2):
            hv_a, hv_b = info["hypervolume"][a]["values"], info["hypervolume"][b]["values"]
            igd_a, igd_b = info["igd_plus"][a]["values"], info["igd_plus"][b]["values"]
            rows.append(
                {
                    "fold": fold,
                    "a": a,
                    "b": b,
                    "hv_p": rank_sum_p(hv_a, hv_b),
                    "hv_a12": vargha_delaney_a12(
                        hv_a, hv_b
                    ),  # the chance a's hypervolume is the larger
                    "igd_p": rank_sum_p(igd_a, igd_b),
                    "igd_a12": vargha_delaney_a12(
                        igd_b, igd_a
                    ),  # the chance a's IGD+ is the smaller
                }
            )
    for key, adjusted in (
        ("hv_p_holm", holm([r["hv_p"] for r in rows])),
        ("igd_p_holm", holm([r["igd_p"] for r in rows])),
    ):
        for row, value in zip(rows, adjusted, strict=True):
            row[key] = value
    return {"pairs": rows, "tests": len(rows)}


def prediction_five(per_fold: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """NSGA-II on random keys within 5% of mixed NSGA-II's median hypervolume in at least 3 of the 4 folds."""
    rk, mixed = P5_ALGORITHMS
    folds: dict[str, Any] = {}
    for fold, info in per_fold.items():
        a, b = info["hypervolume"][rk]["median"], info["hypervolume"][mixed]["median"]
        folds[fold] = {
            rk: a,
            mixed: b,
            "ratio": a / b if b > 0 else float("nan"),
            "within": b > 0 and a >= P5_SHARE * b,
        }
    count = sum(f["within"] for f in folds.values())
    return {"folds": folds, "within": count, "holds": count >= P5_FOLDS}


def compare_algorithms(
    runs: Mapping[tuple[int, str, str], Sequence[StoredRun]],
    folds: Sequence[int],
    cell: str,
    algorithms: Sequence[str],
) -> dict[str, Any]:
    """The whole of H2's search-quality half for one cell."""
    per_fold: dict[str, Any] = {}
    for fold in folds:
        per_fold[str(fold)] = fold_indicators({a: runs[(fold, cell, a)] for a in algorithms})
    wins = {
        a: sum(
            1
            for info in per_fold.values()
            if max(info["hypervolume"], key=lambda k: info["hypervolume"][k]["median"]) == a
        )
        for a in algorithms
    }
    return {
        "cell": cell,
        "algorithms": list(algorithms),
        "folds": per_fold,
        "tests": pairwise_tests(per_fold, algorithms),
        "best_median_hypervolume_in_folds": wins,
        "prediction_5": prediction_five(per_fold)
        if set(P5_ALGORITHMS) <= set(algorithms)
        else None,
    }


def held_out_table(results: Mapping[str, Mapping[str, Any]], cell: str) -> dict[str, Any]:
    """The pooled held-out worst-case failure of the policy each algorithm yielded (``farevo evaluate2 --algorithm``), by rule."""
    table: dict[str, Any] = {}
    for algorithm, data in results.items():
        rules = data["cells"][cell]["rules"]
        table[algorithm] = {
            rule: {
                "evolved": r["pooled"]["evolved"]["worst-case failure"],
                "simple": r["pooled"]["simple"]["worst-case failure"],
                "difference": r["difference"]["worst-case failure"],
                "damaged_tasks": r["damaged_tasks"],
            }
            for rule, r in rules.items()
        }
    return table


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def report(
    comparison: Mapping[str, Any],
    held_out: Mapping[str, Any] | None = None,
    name: str = "campaign 2",
) -> str:
    """The bake-off as markdown; ``name`` says which campaign it is about."""
    algorithms = comparison["algorithms"]
    folds = comparison["folds"]
    lines = [
        f"# FAR-Evo v2, {name}: the algorithm bake-off in cell {comparison['cell']} (development)",
        "",
        "Every algorithm has the same runs and the same budget on every fold. Hypervolume is measured on objectives rescaled by "
        "each fold's pooled reference front (larger is better); IGD+ against that front (smaller is better). Values are the "
        "median over the runs, then the median over the folds.",
        "",
        "| algorithm | hypervolume | IGD+ | folds with the best hypervolume | front size | seconds per run |",
        "|---|---|---|---|---|---|",
    ]
    for a in algorithms:
        hv = float(np.median([info["hypervolume"][a]["median"] for info in folds.values()]))
        igd = float(np.median([info["igd_plus"][a]["median"] for info in folds.values()]))
        size = float(np.median([info["front_size"][a] for info in folds.values()]))
        seconds = float(np.median([info["seconds_per_run"][a] for info in folds.values()]))
        wins = comparison["best_median_hypervolume_in_folds"][a]
        lines.append(
            f"| {a} | {hv:.3f} | {igd:.3f} | {wins} of {len(folds)} | {size:.0f} | {seconds:.0f} |"
        )
    lines += [
        "",
        f"Pairs that differ after Holm's correction ({comparison['tests']['tests']} tests per indicator, 5% level), hypervolume:",
        "",
    ]
    significant = [r for r in comparison["tests"]["pairs"] if r["hv_p_holm"] < 0.05]
    if significant:
        lines += [
            "| fold | pair | A12 (chance the first is larger) | adjusted p |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {r['fold']} | {r['a']} vs {r['b']} | {r['hv_a12']:.2f} | {r['hv_p_holm']:.4f} |"
            for r in significant
        ]
    else:
        lines.append("none.")
    p5 = comparison.get("prediction_5")
    if p5:
        lines += [
            "",
            f"**Prediction 5** (NSGA-II on random keys within 5% of mixed NSGA-II's hypervolume in at least 3 of the 4 folds): "
            f"**{'held' if p5['holds'] else 'did not hold'}** ({p5['within']} of {len(p5['folds'])}).",
            "",
            *(
                f"* fold {fold}: random keys {f['nsga2rk']:.3f}, mixed {f['nsga2']:.3f} (ratio {f['ratio']:.3f})"
                for fold, f in p5["folds"].items()
            ),
        ]
    if held_out:
        lines += [
            "",
            "## The policy each algorithm yielded, on held-out tasks",
            "",
            "Pooled worst-case failure of the policy chosen from the algorithm's candidates, against the strongest simple "
            "strategy that may ask a person (95% interval of the difference).",
            "",
        ]
        for rule in ("A", "B"):
            lines += [
                f"Rule {rule}:",
                "",
                "| algorithm | evolved | simple | difference | damaged tasks |",
                "|---|---|---|---|---|",
            ]
            for a in algorithms:
                if a not in held_out:
                    continue
                r = held_out[a][rule]
                d = r["difference"]
                lines.append(
                    f"| {a} | {_pct(r['evolved'])} | {_pct(r['simple'])} | {100 * d['estimate']:+.2f} pts "
                    f"({100 * d['low']:+.2f} to {100 * d['high']:+.2f}) | {', '.join(r['damaged_tasks']) or 'none'} |"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


__all__ = [
    "compare_algorithms",
    "fold_indicators",
    "held_out_table",
    "pairwise_tests",
    "prediction_five",
    "report",
]
