"""H4 of ADR 0028: how much of the result rests on what was assumed rather than measured.

``farevo sensitivity`` reads the freeze record (its hash is checked) and the recorded data's tables, and scores the record's
panel (the frozen policy, the policies chosen in the four folds, the best simple strategy of each family, judge-guided
rollback) in other worlds. Two questions, asked of the development data, so the fresh runs are not used and this can be run
before they are opened:

* does the **ranking** of the panel change when the futures use another set of ranges, for example the measured ones
  instead of the assumed ones? Kendall's tau between the rankings, for each metric, and whether "frozen policy minus
  strongest simple strategy" keeps its sign;
* where does the frozen policy **stop beating the strongest simple strategy** as the rate at which a person who is asked puts
  things right is moved from 0 to 1 (the break-even table), in each world?

Nothing is chosen here: every policy comes from the record.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau

from farevo.freeze import panel_policies
from farevo.futures import ASSUMED_RANGES, FutureRanges, read_ranges
from farevo.protocol import build_final_test_world
from farevo.sim import SimSettings, score
from farevo.simdata import Rates, SimInputs
from farevo.v2eval import score_row

Say = Callable[[str], None]
METRICS = ("worst-case failure", "mean failure", "cost", "harm")
LEVELS = tuple(round(0.1 * i, 1) for i in range(11))
EVOLVED, SIMPLE, JUDGE = "frozen policy", "strongest simple", "judge rollback"
PRIMARY = "worst-case failure"


def parse_worlds(specs: Sequence[str], *, minimum: int = 2) -> dict[str, FutureRanges]:
    """``assumed`` (the ranges fixed in ADR 0026) or ``name=path`` (a ``measured-world.json``), in the order given.
    At least ``minimum`` worlds are needed: two for a comparison (H4), one for an analysis of a single box."""
    worlds: dict[str, FutureRanges] = {}
    for spec in specs:
        if spec == "assumed":
            name, ranges = "assumed", ASSUMED_RANGES
        elif "=" in spec:
            name, _, path = spec.partition("=")
            if not name or name == "assumed":
                raise ValueError(
                    f"{spec!r}: give the world a name other than 'assumed' (name=path)"
                )
            if not Path(path).is_file():
                raise ValueError(f"{path} does not exist")
            ranges = read_ranges(Path(path))
        else:
            raise ValueError(f"{spec!r} is neither 'assumed' nor name=path")
        if name in worlds:
            raise ValueError(f"the world {name!r} is listed twice")
        worlds[name] = ranges
    if len(worlds) < minimum:
        raise ValueError(
            "give at least two worlds to compare, for example: assumed measured=FILE"
            if minimum == 2
            else f"give at least {minimum} world(s), for example: assumed"
        )
    return worlds


def score_panel(
    inputs: SimInputs,
    record: Mapping[str, Any],
    ranges: FutureRanges,
    settings: SimSettings,
    rates: Rates,
) -> dict[str, dict[str, float]]:
    """The panel's scores on every recorded task in the futures drawn from ``ranges``."""
    world = build_final_test_world(inputs, rates, "gbt", ranges)
    return {
        name: score_row(score(policy, world, settings))
        for name, policy in panel_policies(record).items()
    }


def kendall(a: Mapping[str, float], b: Mapping[str, float]) -> float | None:
    """Kendall's tau between two scorings of the same panel; ``None`` when it is not defined (fewer than three, or a tie in all)."""
    names = [n for n in a if n in b]
    x = np.array([a[n] for n in names])
    y = np.array([b[n] for n in names])
    if len(names) < 3 or np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
        return None
    tau = float(kendalltau(x, y).statistic)
    return None if np.isnan(tau) else tau


def crossing(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Where the difference in worst-case failure (frozen policy minus strongest simple) changes sign along the people's rate.

    The level is interpolated linearly between the two levels that bracket the change. ``None`` means no change: the frozen
    policy is better (or worse) at every level tried."""
    diffs = [float(r["difference"][PRIMARY]) for r in rows]
    levels = [float(r["human_resolves"]) for r in rows]
    if all(d < 0 for d in diffs):
        return {"level": None, "note": "the frozen policy is better at every level tried"}
    if all(d >= 0 for d in diffs):
        return {"level": None, "note": "the frozen policy is no better at any level tried"}
    for i in range(1, len(diffs)):
        if (diffs[i - 1] < 0) != (diffs[i] < 0):
            span = diffs[i] - diffs[i - 1]
            level = levels[i - 1] + (levels[i] - levels[i - 1]) * (0.0 - diffs[i - 1]) / span
            toward = "better" if diffs[i] < 0 else "worse"
            return {
                "level": round(level, 3),
                "note": f"the frozen policy turns {toward} against the strongest simple strategy near {level:.2f}",
            }
    return {"level": None, "note": "no single crossing"}


def break_even(
    inputs: SimInputs,
    record: Mapping[str, Any],
    ranges: FutureRanges,
    settings: SimSettings,
    rates: Rates,
    levels: Sequence[float] = LEVELS,
) -> dict[str, Any]:
    """The frozen policy against the strongest simple strategy and judge rollback when a person who is asked always puts
    things right with probability ``level`` (every other uncertain quantity still ranges as in ``ranges``)."""
    panel = panel_policies(record)
    rows: list[dict[str, Any]] = []
    for level in levels:
        world = build_final_test_world(
            inputs, rates, "gbt", replace(ranges, human_resolves=(level, level))
        )
        rows_of = {
            name: score_row(score(panel[name], world, settings))
            for name in (EVOLVED, SIMPLE, JUDGE)
        }
        rows.append(
            {
                "human_resolves": level,
                "evolved": rows_of[EVOLVED],
                "simple": rows_of[SIMPLE],
                "judge": rows_of[JUDGE],
                "difference": {m: rows_of[EVOLVED][m] - rows_of[SIMPLE][m] for m in METRICS},
            }
        )
    return {"rows": rows, "crossing": crossing(rows)}


def run_sensitivity(
    record: Mapping[str, Any],
    inputs: SimInputs,
    worlds: Mapping[str, FutureRanges],
    *,
    levels: Sequence[float] = LEVELS,
    say: Say = print,
) -> dict[str, Any]:
    """Everything H4 reports. The first world is the reference the others are compared with."""
    settings = SimSettings(**record["settings"])
    rates = Rates(**record["rates"])
    names = list(worlds)
    panel: dict[str, dict[str, dict[str, float]]] = {}
    for name in names:
        say(f"scoring the panel in the {name} world")
        panel[name] = score_panel(inputs, record, worlds[name], settings, rates)
    reference = names[0]

    def sign(world: str) -> float:
        row = panel[world]
        return row[EVOLVED][PRIMARY] - row[SIMPLE][PRIMARY]

    agreement: dict[str, Any] = {}
    for other in names[1:]:
        agreement[other] = {
            "tau": {
                m: kendall(
                    {n: s[m] for n, s in panel[reference].items()},
                    {n: s[m] for n, s in panel[other].items()},
                )
                for m in METRICS
            },
            "frozen_minus_simple": {reference: sign(reference), other: sign(other)},
            "same_verdict": (sign(reference) < 0) == (sign(other) < 0),
        }
    tables: dict[str, Any] = {}
    for name in names:
        say(f"break-even in the {name} world")
        tables[name] = break_even(inputs, record, worlds[name], settings, rates, levels)
    return {
        "reference": reference,
        "worlds": {name: {k: list(v) for k, v in asdict(r).items()} for name, r in worlds.items()},
        "record_world": record["world"]["source"],
        "panel": panel,
        "agreement": agreement,
        "break_even": tables,
        "levels": list(levels),
    }


# -- the report --------------------------------------------------------------------------------------------------------------
def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def report(results: Mapping[str, Any]) -> str:
    names = list(results["worlds"])
    lines = [
        "# H4: how much the result rests on what was assumed",
        "",
        f"The record was searched in the **{results['record_world']}** world. Worlds compared: {', '.join(names)}; "
        f"`{results['reference']}` is the reference. Development data only; no fresh run was used.",
        "",
        "## The worlds",
        "",
        "| Quantity | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    quantities = list(next(iter(results["worlds"].values())))
    for q in quantities:
        cells = [
            f"{results['worlds'][n][q][0]:.2f} to {results['worlds'][n][q][1]:.2f}" for n in names
        ]
        lines.append(f"| {q.replace('_', ' ')} | " + " | ".join(cells) + " |")
    lines += ["", "## Does the ranking of the panel change?", ""]
    for other, a in results["agreement"].items():
        taus = ", ".join(f"{m}: {'n/a' if t is None else f'{t:+.2f}'}" for m, t in a["tau"].items())
        d = a["frozen_minus_simple"]
        same = "keeps" if a["same_verdict"] else "changes"
        lines += [
            f"* **{results['reference']} against {other}.** Kendall's tau over the panel: {taus}. "
            f"Frozen policy minus strongest simple strategy, worst-case failure: "
            f"{100 * d[results['reference']]:+.1f} points against {100 * d[other]:+.1f} points; the verdict {same} its sign.",
        ]
    lines += ["", "## Worst-case failure of the panel, by world", ""]
    lines += ["| Policy | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for policy in results["panel"][names[0]]:
        cells = [_pct(results["panel"][n][policy][PRIMARY]) for n in names]
        lines.append(f"| {policy} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Break-even: how often a person who is asked must put things right",
        "",
        "Frozen policy minus strongest simple strategy, in points of worst-case failure (negative: the frozen policy is better).",
        "",
        "| People resolve | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for i, level in enumerate(results["levels"]):
        cells = [
            f"{100 * results['break_even'][n]['rows'][i]['difference'][PRIMARY]:+.1f}"
            for n in names
        ]
        lines.append(f"| {level:.1f} | " + " | ".join(cells) + " |")
    lines.append("")
    for n in names:
        lines.append(f"* {n}: {results['break_even'][n]['crossing']['note']}.")
    lines += [
        "",
        "Reading it: if the verdict keeps its sign and the break-even level lies outside the range a person could plausibly reach, "
        "the result does not hinge on that assumption. If it does hinge, the report says so beside the result.",
    ]
    return "\n".join(lines) + "\n"


def write_outputs(results: Mapping[str, Any], out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    files = [out / "sensitivity.json", out / "sensitivity.md"]
    files[0].write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    files[1].write_text(report(results), encoding="utf-8")
    return files
