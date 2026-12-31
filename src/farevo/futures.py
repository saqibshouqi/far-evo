"""The uncertain futures a policy is judged over.

A future ``w`` fixes the things the recorded runs cannot tell us: how often a run contains a mistake, how well a check
that was not run would have done, how good an LLM judge is, how often the task check misses a failure, and how often a
person who is asked can put things right. Every policy faces the same futures, with the same random numbers, so two
policies differ in their scores only because they differ.

The parameters are drawn with a Latin hypercube, so a few dozen futures cover each range evenly. The ranges are fixed in
ADR 0026 before any policy is scored. Checks that were really run (the rule check and the re-read check) are not drawn:
their verdicts are on every recorded step.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from farevo.simdata import Bools, Floats, Ints, Scenario


@dataclass(frozen=True)
class FutureRanges:
    """Where each uncertain quantity may lie. Fault frequency is log-uniform, the others uniform."""

    fault_frequency: tuple[float, float] = (
        0.01,
        0.30,
    )  # share of runs that contain a planted-style mistake
    second_hit: tuple[float, float] = (
        0.50,
        0.95,
    )  # a second-model check raises an alarm on a harmful mistake
    second_false_alarm: tuple[float, float] = (0.01, 0.10)  # ... and on a step that is fine
    judge_exact: tuple[float, float] = (
        0.35,
        0.65,
    )  # an LLM judge names the mistake step (study 1: 51 %)
    task_check_miss: tuple[float, float] = (0.0, 0.10)  # the task check lets a failed run through
    human_resolves: tuple[float, float] = (0.70, 1.0)  # a person who is asked puts things right


ASSUMED_RANGES = FutureRanges()  # ADR 0026: what the searches assumed before anything was measured


def ranges_from_json(data: Mapping[str, Sequence[float]]) -> FutureRanges:
    """Ranges from the form ``farevo measure-report`` writes to ``measured-world.json``: a name and ``[low, high]`` each.
    A name that is left out keeps its assumed range."""
    known = {f.name for f in fields(FutureRanges)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"unknown future parameter(s): {', '.join(unknown)}")
    pairs: dict[str, tuple[float, float]] = {}
    for name, bounds in data.items():
        if len(bounds) != 2:
            raise ValueError(f"{name} needs a low and a high bound")
        low, high = float(bounds[0]), float(bounds[1])
        if not (0.0 <= low <= high <= 1.0) or (name == "fault_frequency" and low <= 0.0):
            raise ValueError(
                f"{name} must satisfy 0 <= low <= high <= 1 (and low > 0 for the fault frequency)"
            )
        pairs[name] = (low, high)
    return replace(FutureRanges(), **pairs)


def read_ranges(path: Path) -> FutureRanges:
    return ranges_from_json(json.loads(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class FutureParams:
    fault_frequency: Floats
    second_hit: Floats
    second_false_alarm: Floats
    judge_exact: Floats
    task_check_miss: Floats
    human_resolves: Floats

    @property
    def size(self) -> int:
        return len(self.fault_frequency)


def _latin(rng: np.random.Generator, n: int) -> Floats:
    """n points in [0, 1), one in each of n equal bins, in random order."""
    return (rng.permutation(n) + rng.random(n)) / n


def draw_params(n: int, seed: int, ranges: FutureRanges = FutureRanges()) -> FutureParams:
    if n < 1:
        raise ValueError("draw at least one future")
    rng = np.random.default_rng(seed)
    lo, hi = ranges.fault_frequency
    fault = np.exp(math.log(lo) + _latin(rng, n) * (math.log(hi) - math.log(lo)))

    def uniform(bounds: tuple[float, float]) -> Floats:
        return bounds[0] + _latin(rng, n) * (bounds[1] - bounds[0])

    return FutureParams(
        fault_frequency=fault,
        second_hit=uniform(ranges.second_hit),
        second_false_alarm=uniform(ranges.second_false_alarm),
        judge_exact=uniform(ranges.judge_exact),
        task_check_miss=uniform(ranges.task_check_miss),
        human_resolves=uniform(ranges.human_resolves),
    )


@dataclass(frozen=True)
class World:
    """A scenario together with the futures it is replayed in, and every random number those futures need."""

    scenario: Scenario
    params: FutureParams
    hit_w: Ints  # the second-model checks that would raise an alarm, as (future, run, step), in that order
    hit_r: Ints
    hit_s: Ints
    judge_hit: Bools  # [W, R]: the judge names the mistake, if it has happened
    judge_pick: Floats  # [W, R]: where its guess falls otherwise (a share of the steps taken)
    miss_first: Bools  # [W, R]: the task check lets this run's first failure through
    miss_second: Bools  # [W, R]: ... and a failed resume
    human_ok: Bools  # [W, R]: a person who is asked puts things right
    draws: NDArray[np.float64]  # [W, R, 2]: how a resume turns out where no sample was recorded
    weights: Floats  # [W, R]: each run's share of the failure rate, cost and harm in that future

    @property
    def size(self) -> int:
        return self.params.size


def build_world(scenario: Scenario, params: FutureParams, seed: int) -> World:
    W, R, T = params.size, scenario.n_runs, scenario.max_steps
    rng = np.random.default_rng(seed)
    steps = np.arange(T)[None, :]
    # a step is "bad" for a second-model check when the mistake has happened and the run goes on to fail
    bad = scenario.planted[:, None] & (steps >= scenario.k[:, None]) & ~scenario.success[:, None]
    p_alarm = np.where(
        bad[None], params.second_hit[:, None, None], params.second_false_alarm[:, None, None]
    )
    hit_w, hit_r, hit_s = np.nonzero(rng.random((W, R, T)) < p_alarm)
    judge_hit = rng.random((W, R)) < params.judge_exact[:, None]
    judge_pick = rng.random((W, R))
    miss_first = rng.random((W, R)) < params.task_check_miss[:, None]
    miss_second = rng.random((W, R)) < params.task_check_miss[:, None]
    human_ok = rng.random((W, R)) < params.human_resolves[:, None]
    draws = rng.random((W, R, 2))
    n_tasks = len(scenario.tasks)
    clean_runs = np.bincount(scenario.task_of[~scenario.planted], minlength=n_tasks)
    planted_runs = np.bincount(scenario.task_of[scenario.planted], minlength=n_tasks)
    f = params.fault_frequency[:, None]
    share_clean = (1.0 - f) / (clean_runs[scenario.task_of] * n_tasks)[None, :]
    share_planted = f / (planted_runs[scenario.task_of] * n_tasks)[None, :]
    weights = np.where(scenario.planted[None, :], share_planted, share_clean)
    return World(
        scenario=scenario,
        params=params,
        hit_w=hit_w.astype(np.int64),
        hit_r=hit_r.astype(np.int64),
        hit_s=hit_s.astype(np.int64),
        judge_hit=judge_hit,
        judge_pick=judge_pick,
        miss_first=miss_first,
        miss_second=miss_second,
        human_ok=human_ok,
        draws=draws,
        weights=weights,
    )
