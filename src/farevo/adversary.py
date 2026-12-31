"""Adversarial worlds (ADR 0028, amendment 1g; exploratory): where the frozen policy does worst.

The frozen policy was searched and judged in futures whose uncertain quantities (how often a run contains a mistake, how well a
second-model check or an LLM judge would do, how often the task check misses a failure, how often a person who is asked puts
things right) lie in intervals that were assumed or measured. ``farevo adversary`` asks where inside the **box** those
intervals span the frozen policy loses to the strongest simple strategy that may ask, and by how much:

* a **tornado**: each quantity moved alone from one end of its interval to the other, the rest at the middle of theirs;
* a **cloud**: points spread evenly over the box (a Latin hypercube), and the share of them in which the frozen policy has the
  lower failure rate;
* an **adversary**: an evolution strategy that searches the box for the point where the frozen policy does worst against the
  strongest simple strategy, and the same search for the point where it does best.

A point fixes every quantity. Its futures differ only in the random draws, and every point uses the same draws (common random
numbers), so two points differ in their scores because their quantities differ. The metric is the failure rate averaged over
the futures of the point (``mean failure``). Development data only: no fresh run is read, and nothing is chosen here; every
policy comes from the record.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from farevo.freeze import panel_policies
from farevo.futures import FutureRanges, World, build_world, draw_params
from farevo.policy import Policy
from farevo.protocol import FINAL_FOLD, SEEDS
from farevo.sim import SimSettings, score
from farevo.simdata import Rates, SimInputs, build_scenario
from farevo.v2eval import score_row

Say = Callable[[str], None]
EVOLVED, SIMPLE, JUDGE = "frozen policy", "strongest simple", "judge rollback"
METRIC = "mean failure"
QUANTITIES = tuple(f.name for f in fields(FutureRanges))
PEOPLE = "human_resolves"
Unit = NDArray[np.float64]
Point = Sequence[float] | Unit  # a point of the unit cube: one number in [0, 1] per quantity


def box_of(worlds: Mapping[str, FutureRanges]) -> FutureRanges:
    """The smallest box that holds every world: the lowest low and the highest high of each quantity."""
    if not worlds:
        raise ValueError("give at least one world")
    spans = {
        name: (
            min(getattr(r, name)[0] for r in worlds.values()),
            max(getattr(r, name)[1] for r in worlds.values()),
        )
        for name in QUANTITIES
    }
    return FutureRanges(**spans)


def values_at(box: FutureRanges, unit: Point) -> dict[str, float]:
    """The quantities at ``unit``, one number in [0, 1] for each quantity in ``QUANTITIES`` order. The fault frequency is
    placed on a log scale (as it is drawn), the others linearly."""
    if len(unit) != len(QUANTITIES):
        raise ValueError(f"a point has {len(QUANTITIES)} numbers, not {len(unit)}")
    values: dict[str, float] = {}
    for name, u in zip(QUANTITIES, unit, strict=True):
        low, high = getattr(box, name)
        if name == "fault_frequency":
            values[name] = math.exp(math.log(low) + u * (math.log(high) - math.log(low)))
        else:
            values[name] = low + u * (high - low)
    return values


class Probe:
    """Scores the panel's policies at any point of the box, always over the same random draws."""

    def __init__(
        self,
        inputs: SimInputs,
        rates: Rates,
        settings: SimSettings,
        policies: Mapping[str, Policy],
        box: FutureRanges,
        *,
        futures: int,
    ) -> None:
        if futures < 1:
            raise ValueError("use at least one future per point")
        self.scenario = build_scenario(
            inputs,
            tuple(inputs.tasks),
            repeat_set=1,
            score_column="gbt",
            rates=rates,
            name="adversary",
        )
        self.settings, self.policies, self.box, self.futures = (
            settings,
            dict(policies),
            box,
            futures,
        )
        self.evaluations = 0

    def world(self, unit: Point) -> World:
        values = values_at(self.box, unit)
        point = FutureRanges(**{name: (v, v) for name, v in values.items()})
        params = draw_params(self.futures, SEEDS["test"], point)
        return build_world(self.scenario, params, SEEDS["test_world"] + FINAL_FOLD)

    def rows(self, unit: Point, names: Sequence[str] | None = None) -> dict[str, dict[str, float]]:
        world = self.world(unit)
        self.evaluations += 1
        chosen = list(self.policies) if names is None else list(names)
        return {n: score_row(score(self.policies[n], world, self.settings)) for n in chosen}

    def difference(self, unit: Point) -> float:
        """Frozen policy minus strongest simple strategy, in failure rate at the point (negative: the frozen policy is better)."""
        rows = self.rows(unit, (EVOLVED, SIMPLE))
        return rows[EVOLVED][METRIC] - rows[SIMPLE][METRIC]


def latin_unit(n: int, dim: int, seed: int) -> Unit:
    """``n`` points in the unit cube, one in each of ``n`` equal bins along every axis."""
    rng = np.random.default_rng(seed)
    return np.column_stack([(rng.permutation(n) + rng.random(n)) / n for _ in range(dim)])


def evolve(
    objective: Callable[[Unit], float],
    dim: int,
    *,
    seed: int,
    maximise: bool,
    mu: int = 8,
    lam: int = 24,
    generations: int = 25,
    sigma: float = 0.20,
) -> dict[str, Any]:
    """A (mu + lambda) evolution strategy on the unit cube. Each generation draws ``lam`` children, each a Gaussian step from a
    random parent (the step shrinks from ``sigma`` to a floor), and keeps the best ``mu`` of parents and children. It makes
    ``mu + lam * generations`` evaluations. Returns the best point, its value and the best value after each generation."""
    if mu < 1 or lam < 1 or generations < 0:
        raise ValueError("mu and lam must be at least 1 and generations at least 0")
    rng = np.random.default_rng(seed)
    sign = 1.0 if maximise else -1.0
    parents = rng.random((mu, dim))
    values = np.array([sign * objective(p) for p in parents])
    order = np.argsort(
        -values, kind="stable"
    )  # best first, so the best is parents[0] even with no generation
    parents, values = parents[order], values[order]
    trace = [float(sign * values[0])]
    for g in range(generations):
        step = 0.02 + sigma * (1.0 - g / max(generations, 1))
        picks = rng.integers(0, mu, lam)
        children = np.clip(parents[picks] + rng.normal(0.0, step, (lam, dim)), 0.0, 1.0)
        child_values = np.array([sign * objective(c) for c in children])
        pool = np.vstack([parents, children])
        pool_values = np.concatenate([values, child_values])
        keep = np.argsort(-pool_values, kind="stable")[:mu]
        parents, values = pool[keep], pool_values[keep]
        trace.append(float(sign * values[0]))
    return {
        "unit": [float(x) for x in parents[0]],
        "value": float(sign * values[0]),
        "trace": trace,
        "evaluations": mu + lam * generations,
    }


def quantiles(values: Sequence[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=np.float64)
    return {
        "min": float(a.min()),
        "p05": float(np.quantile(a, 0.05)),
        "median": float(np.median(a)),
        "p95": float(np.quantile(a, 0.95)),
        "max": float(a.max()),
    }


def run_adversary(
    record: Mapping[str, Any],
    inputs: SimInputs,
    worlds: Mapping[str, FutureRanges],
    *,
    futures: int = 60,
    cloud: int = 400,
    generations: int = 25,
    seed: int = 29,
    say: Say = print,
) -> dict[str, Any]:
    """Everything the adversarial analysis reports (see the module text)."""
    settings = SimSettings(**record["settings"])
    rates = Rates(**record["rates"])
    panel = panel_policies(record)
    policies = {name: panel[name] for name in (EVOLVED, SIMPLE, JUDGE)}
    box = box_of(worlds)
    probe = Probe(inputs, rates, settings, policies, box, futures=futures)
    dim = len(QUANTITIES)

    say("the middle of the box")
    middle = [0.5] * dim
    centre = probe.rows(middle)

    say("tornado: each quantity alone, from one end to the other")
    swings: list[dict[str, Any]] = []
    for i, name in enumerate(QUANTITIES):
        ends: dict[str, float] = {}
        for label, end in (("low", 0.0), ("high", 1.0)):
            unit = list(middle)
            unit[i] = end
            ends[label] = probe.difference(unit)
        swings.append(
            {
                "quantity": name,
                "range": list(getattr(box, name)),
                "difference_at_low": ends["low"],
                "difference_at_high": ends["high"],
                "swing": abs(ends["high"] - ends["low"]),
            }
        )
    swings.sort(key=lambda row: -row["swing"])

    say(f"cloud: {cloud} worlds spread over the box")
    units = latin_unit(cloud, dim, seed)
    diffs = [probe.difference(u) for u in units]
    cloud_result = {
        "worlds": cloud,
        "frozen_better": int(sum(d < 0 for d in diffs)),
        "difference": quantiles(diffs),
        "points": [
            {"unit": [float(x) for x in u], "difference": float(d)}
            for u, d in zip(units, diffs, strict=True)
        ],
    }

    extremes: dict[str, Any] = {}
    for label, maximise, offset in (("worst", True, 1), ("best", False, 2)):
        say(
            f"adversary: the world where the frozen policy does {label} against the simple strategy"
        )
        found = evolve(
            probe.difference, dim, seed=seed + offset, maximise=maximise, generations=generations
        )
        extremes[label] = {
            **found,
            "world": values_at(box, found["unit"]),
            "rows": probe.rows(found["unit"]),
        }
    return {
        "futures_per_world": futures,
        "metric": METRIC,
        "seed": seed,
        "record_world": record["world"]["source"],
        "worlds": {
            name: {q: list(getattr(r, q)) for q in QUANTITIES} for name, r in worlds.items()
        },
        "box": {q: list(getattr(box, q)) for q in QUANTITIES},
        "centre": {"rows": centre, "difference": centre[EVOLVED][METRIC] - centre[SIMPLE][METRIC]},
        "tornado": swings,
        "cloud": cloud_result,
        "extremes": extremes,
        "evaluations": probe.evaluations,
        "prediction_8": prediction_8(swings),
    }


def prediction_8(swings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Registered in amendment 1g before any run: the quantity that moves the frozen policy's advantage most is the rate at
    which a person who is asked puts things right."""
    top = swings[0]["quantity"]
    return {
        "text": "the largest swing of the difference is the people's rate (human_resolves)",
        "largest_swing": top,
        "held": top == PEOPLE,
    }


# -- the report --------------------------------------------------------------------------------------------------------------
def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def _points(x: float) -> str:
    return f"{100.0 * x:+.2f}"


def _world_line(world: Mapping[str, float]) -> str:
    return ", ".join(f"{q.replace('_', ' ')} {v:.2f}" for q, v in world.items())


def report(results: Mapping[str, Any]) -> str:
    names = list(results["worlds"])
    box = results["box"]
    lines = [
        "# Where the frozen policy loses: adversarial worlds (exploratory)",
        "",
        f"The record was searched in the **{results['record_world']}** world. The box holds the worlds: {', '.join(names)}. "
        f"A point of the box fixes every uncertain quantity; each point is replayed over {results['futures_per_world']} random "
        f"futures, the same draws at every point. The metric is the failure rate ({results['metric']}). "
        "Development data only; no fresh run was used. Differences are the frozen policy minus the strongest simple strategy "
        "that may ask, in points of failure rate (negative: the frozen policy is better).",
        "",
        "## The box",
        "",
        "| Quantity | " + " | ".join(names) + " | box |",
        "|---|" + "---|" * (len(names) + 1),
    ]
    for q in box:
        cells = [
            f"{results['worlds'][n][q][0]:.2f} to {results['worlds'][n][q][1]:.2f}" for n in names
        ]
        lines.append(
            f"| {q.replace('_', ' ')} | "
            + " | ".join(cells)
            + f" | {box[q][0]:.2f} to {box[q][1]:.2f} |"
        )
    centre = results["centre"]
    lines += [
        "",
        f"At the middle of the box the frozen policy fails {_pct(centre['rows'][EVOLVED][METRIC])} of the time, the strongest "
        f"simple strategy {_pct(centre['rows'][SIMPLE][METRIC])} and judge-guided rollback {_pct(centre['rows'][JUDGE][METRIC])} "
        f"(difference {_points(centre['difference'])} points).",
        "",
        "## Tornado: one quantity at a time",
        "",
        "| Quantity | from | to | difference at the low end | at the high end | swing |",
        "|---|---|---|---|---|---|",
    ]
    for row in results["tornado"]:
        lines.append(
            f"| {row['quantity'].replace('_', ' ')} | {row['range'][0]:.2f} | {row['range'][1]:.2f} | "
            f"{_points(row['difference_at_low'])} | {_points(row['difference_at_high'])} | {100 * row['swing']:.2f} |"
        )
    cloud = results["cloud"]
    d = cloud["difference"]
    lines += [
        "",
        "## A cloud of worlds",
        "",
        f"In **{cloud['frozen_better']} of {cloud['worlds']}** worlds spread evenly over the box the frozen policy has the lower "
        f"failure rate. The difference has median {_points(d['median'])} points; 90% of the worlds lie between "
        f"{_points(d['p05'])} and {_points(d['p95'])} (extremes {_points(d['min'])} and {_points(d['max'])}).",
        "",
        "## The adversary",
        "",
    ]
    for label, title in (
        ("worst", "The world where the frozen policy does worst"),
        ("best", "The world where it does best"),
    ):
        e = results["extremes"][label]
        r = e["rows"]
        lines += [
            f"**{title}** (found in {e['evaluations']} evaluations): {_world_line(e['world'])}. There the frozen policy fails "
            f"{_pct(r[EVOLVED][METRIC])}, the strongest simple strategy {_pct(r[SIMPLE][METRIC])} and judge-guided rollback "
            f"{_pct(r[JUDGE][METRIC])}; the difference is {_points(e['value'])} points.",
            "",
        ]
    p8 = results["prediction_8"]
    lines += [
        "## Prediction 8 (registered in ADR 0028, amendment 1g)",
        "",
        f"The prediction was: {p8['text']}. The largest swing is **{p8['largest_swing'].replace('_', ' ')}**, so it "
        f"**{'held' if p8['held'] else 'did not hold'}**.",
        "",
        "Reading it: these are worlds of a simulator built from the recorded runs. They show which assumptions the comparison is "
        "most sensitive to and how far they would have to move to reverse it; they do not say how likely any of those worlds is.",
    ]
    return "\n".join(lines) + "\n"


def write_outputs(results: Mapping[str, Any], out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    files = [out / "adversary.json", out / "adversary.md"]
    files[0].write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    files[1].write_text(report(results), encoding="utf-8")
    return files


__all__ = [
    "EVOLVED",
    "JUDGE",
    "METRIC",
    "PEOPLE",
    "QUANTITIES",
    "SIMPLE",
    "Probe",
    "box_of",
    "evolve",
    "latin_unit",
    "prediction_8",
    "quantiles",
    "report",
    "run_adversary",
    "values_at",
    "write_outputs",
]
