"""The report of ADR 0028's campaign 1 and the scoring of its registered predictions (section 7).

The predictions are scored by the rules below, which were written before ``cells.json`` was first opened (the scoring code is
in this file, and the file is dated before the results). Every cell is shown, including the ones that do not help, and every
number here is a **development** number: campaign 1 chose a policy in each cell using the same ten tasks that H1 later
re-tests on fresh runs of those tasks, so nothing in this report is a confirmation.

Scoring rules
  * P1  qua beats abs on the held-out worst task: for each matched pair of cells (same re-read check and objectives) and each
        selection rule, the number of folds in which the quasi-budgeted cell's chosen policy has the lower worst-task failure.
        A pair holds if that is at least 3 of the 4 folds; the prediction holds if at least 6 of the 8 pair-and-rule
        combinations hold (three quarters, as for the folds).
  * P2  v2 cells choose fewer checks: for each rule, the median number of active classes over the policies chosen in the four
        ``v2`` cells (16 policies) is at most 3 and the median over the four ``v1`` cells is at least 4.
  * P3  ``qua-aware-v2`` beats ``abs-plain-v1`` by at least one point of pooled held-out worst-case failure, for each rule.
  * P4  the strongest simple strategy that may ask is within two points of the best cell's policy: for each rule, the
        absolute difference in pooled held-out worst-case failure between the best cell's policy and that cell's own simple
        strategy is at most 0.02.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping
from typing import Any

from farevo.v2eval import DAMAGE

PAIRS = (
    ("abs-plain-v1", "qua-plain-v1"),
    ("abs-aware-v1", "qua-aware-v1"),
    ("abs-plain-v2", "qua-plain-v2"),
    ("abs-aware-v2", "qua-aware-v2"),
)


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _rule(results: Mapping[str, Any], cell: str, rule: str) -> Mapping[str, Any]:
    out: Mapping[str, Any] = results["cells"][cell]["rules"][rule]
    return out


def _folds(results: Mapping[str, Any]) -> list[str]:
    return sorted(next(iter(results["cells"].values()))["rules"]["A"]["by_fold"])


def predictions(results: Mapping[str, Any]) -> dict[str, Any]:
    """Score predictions 1 to 4 (5 needs the bake-off). Returns the numbers behind each verdict."""
    cells = results["cells"]
    folds = _folds(results)
    out: dict[str, Any] = {}
    # P1
    p1: dict[str, Any] = {"pairs": {}}
    held = 0
    for rule in ("A", "B"):
        for abs_cell, qua_cell in PAIRS:
            if abs_cell not in cells or qua_cell not in cells:
                continue
            wins = [
                _rule(results, qua_cell, rule)["by_fold"][f]["evolved"]["worst-task failure"]
                < _rule(results, abs_cell, rule)["by_fold"][f]["evolved"]["worst-task failure"]
                for f in folds
            ]
            holds = sum(wins) >= 3
            held += holds
            p1["pairs"][f"{rule}: {qua_cell} vs {abs_cell}"] = {
                "folds_won": sum(wins),
                "holds": holds,
            }
    p1["held_count"], p1["total"] = held, len(p1["pairs"])
    p1["holds"] = bool(p1["total"]) and held >= 0.75 * p1["total"]
    out["P1"] = p1
    # P2
    p2: dict[str, Any] = {"rules": {}}
    for rule in ("A", "B"):
        counts: dict[str, list[int]] = {"v1": [], "v2": []}
        for cell in cells.values():
            counts[cell["suite"]].extend(
                f["n_checks"] for f in cell["rules"][rule]["by_fold"].values()
            )
        med = {s: (statistics.median(v) if v else None) for s, v in counts.items()}
        p2["rules"][rule] = {
            "median_v2": med["v2"],
            "median_v1": med["v1"],
            "holds": med["v2"] is not None
            and med["v1"] is not None
            and med["v2"] <= 3
            and med["v1"] >= 4,
        }
    p2["holds"] = all(r["holds"] for r in p2["rules"].values())
    out["P2"] = p2
    # P3
    p3: dict[str, Any] = {"rules": {}}
    if "qua-aware-v2" in cells and "abs-plain-v1" in cells:
        for rule in ("A", "B"):
            new = _rule(results, "qua-aware-v2", rule)["pooled"]["evolved"]["worst-case failure"]
            old = _rule(results, "abs-plain-v1", rule)["pooled"]["evolved"]["worst-case failure"]
            p3["rules"][rule] = {
                "abs-plain-v1": old,
                "qua-aware-v2": new,
                "gain": old - new,
                "holds": old - new >= 0.01,
            }
    p3["holds"] = bool(p3["rules"]) and all(r["holds"] for r in p3["rules"].values())
    out["P3"] = p3
    # P4
    p4: dict[str, Any] = {"rules": {}}
    for rule in ("A", "B"):
        best = min(
            cells, key=lambda c: _rule(results, c, rule)["pooled"]["evolved"]["worst-case failure"]
        )
        pooled = _rule(results, best, rule)["pooled"]
        gap = pooled["simple"]["worst-case failure"] - pooled["evolved"]["worst-case failure"]
        p4["rules"][rule] = {
            "best_cell": best,
            "evolved": pooled["evolved"]["worst-case failure"],
            "simple": pooled["simple"]["worst-case failure"],
            "gap": gap,
            "holds": abs(gap) <= 0.02,
        }
    p4["holds"] = all(r["holds"] for r in p4["rules"].values())
    out["P4"] = p4
    return out


def report(results: Mapping[str, Any]) -> str:
    """Campaign 1 as markdown: every cell and rule, then the predictions."""
    scored = predictions(results)
    lines = [
        "# FAR-Evo v2, campaign 1: the eight cells on held-out tasks (development)",
        "",
        "Every number below is **development**: a policy was chosen in each cell on the training tasks of each fold and scored on "
        "the tasks that fold held out, with the assumed ranges for what cannot be measured. Nothing here is a confirmation "
        "(ADR 0028, section 3). The strongest simple strategy that may ask a person is chosen in each cell's own world.",
        "",
    ]
    for rule, title in (
        ("A", "Rule A (lowest worst-case failure)"),
        ("B", "Rule B (lowest worst-task failure)"),
    ):
        lines += [
            f"## {title}",
            "",
            "| cell | evolved | simple | difference (95% interval) | worst task, evolved | damaged tasks | checks per fold |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, cell in results["cells"].items():
            r = cell["rules"][rule]
            e, s, d = (
                r["pooled"]["evolved"],
                r["pooled"]["simple"],
                r["difference"]["worst-case failure"],
            )
            checks = [f["n_checks"] for f in r["by_fold"].values()]
            damaged = ", ".join(r["damaged_tasks"]) or "none"
            lines.append(
                f"| {name} | {_pct(e['worst-case failure'])} | {_pct(s['worst-case failure'])} | "
                f"{100 * d['estimate']:+.2f} pts ({100 * d['low']:+.2f} to {100 * d['high']:+.2f}) | "
                f"{_pct(e['worst-task failure'])} | {damaged} | {checks} |"
            )
        lines.append("")
    lines += [
        f"A task is **damaged** when the evolved policy's worst-case failure exceeds the simple strategy's by more than "
        f"{int(100 * DAMAGE)} points. ADR 0026's policy damaged 2 tasks of 10.",
        "",
        "## The registered predictions (ADR 0028, section 7)",
        "",
    ]
    p1 = scored["P1"]
    lines += [
        f"**P1** (qua beats abs on the held-out worst task, at least 3 of 4 folds, in at least three quarters of the pair-and-rule "
        f"combinations): **{'held' if p1['holds'] else 'did not hold'}** ({p1['held_count']} of {p1['total']}).",
        "",
        "| pair | folds won by qua |",
        "|---|---|",
        *(f"| {k} | {v['folds_won']} of {len(_folds(results))} |" for k, v in p1["pairs"].items()),
        "",
    ]
    p2 = scored["P2"]
    lines += [
        f"**P2** (v2 cells choose at most 3 checks at the median, v1 cells at least 4): **{'held' if p2['holds'] else 'did not hold'}**.",
        "",
        *(
            f"* rule {rule}: median {r['median_v2']} active classes in the v2 cells, {r['median_v1']} in the v1 cells"
            for rule, r in p2["rules"].items()
        ),
        "",
    ]
    p3 = scored["P3"]
    lines += [
        f"**P3** (qua-aware-v2 beats abs-plain-v1 by at least one point of pooled worst-case failure): **{'held' if p3['holds'] else 'did not hold'}**.",
        "",
        *(
            f"* rule {rule}: abs-plain-v1 {_pct(r['abs-plain-v1'])}, qua-aware-v2 {_pct(r['qua-aware-v2'])} "
            f"(gain {100 * r['gain']:+.2f} points)"
            for rule, r in p3["rules"].items()
        ),
        "",
    ]
    p4 = scored["P4"]
    lines += [
        f"**P4** (the strongest simple strategy that may ask is within two points of the best cell's policy): "
        f"**{'held' if p4['holds'] else 'did not hold'}**.",
        "",
        *(
            f"* rule {rule}: best cell {r['best_cell']}, evolved {_pct(r['evolved'])}, simple {_pct(r['simple'])} "
            f"(simple minus evolved {100 * r['gap']:+.2f} points)"
            for rule, r in p4["rules"].items()
        ),
        "",
        "Prediction 5 (NSGA-II on random keys against mixed NSGA-II) needs the bake-off of campaign 2.",
        "",
        "## The policies chosen in each cell",
        "",
    ]
    for name, cell in results["cells"].items():
        for rule in ("A", "B"):
            by_fold = cell["rules"][rule]["by_fold"]
            lines.append(f"* {name}, rule {rule}:")
            for fold, f in by_fold.items():
                lines.append(f"  * fold {fold}: `{f['chosen']['label']}`")
    return "\n".join(lines) + "\n"


__all__ = ["PAIRS", "predictions", "report"]
