"""The evaluation protocol of ADR 0026: the worlds of a fold, how a policy is chosen, and how it is judged on held-out tasks.

A fold holds out a group of tasks. Its **search world** is the other tasks with repeat set 0 and 40 futures: what every
search sees. Its **re-scoring world** is the same tasks with repeat set 1 and 100 fresh futures: what a policy is chosen on.
Its **test world** is the held-out tasks with repeat set 1 and 200 fresh futures (the same futures in every fold, so the folds
can be pooled): what a chosen policy is judged on. The risk model's scores are the out-of-fold ones, so a held-out task's
scores never came from a model that saw it.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from farevo.futures import ASSUMED_RANGES, FutureRanges, World, build_world, draw_params
from farevo.policy import (
    JUDGE_ROLLBACK,
    NAMED_STRATEGIES,
    Policy,
    fixed_policy_grid,
    recovery_only_grid,
)
from farevo.sim import (
    DEFAULT_SETTINGS,
    Replay,
    Score,
    SimSettings,
    replay,
    score,
    summarise_weighted,
)
from farevo.simdata import (
    ALL_SETS,
    Bools,
    Floats,
    Ints,
    Rates,
    SimInputs,
    build_scenario,
    fit_rates,
)

SEARCH_FUTURES = 40
RESCORE_FUTURES = 100
TEST_FUTURES = 200
SEEDS = {
    "search": 4_000_101,
    "search_world": 4_000_201,
    "rescore": 4_000_301,
    "rescore_world": 4_000_401,
    "test": 4_000_501,
    "test_world": 4_000_601,
}
TOLERANCE = 1e-9
FLAT_SCORE = 0.11  # the mean of the risk model's scores: a score that says nothing about which step is the mistake


def read_folds(scores_path: Path) -> dict[int, tuple[str, ...]]:
    """Which tasks each fold holds out, as phase 2 assigned them."""
    held: dict[int, set[str]] = {}
    with scores_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["fold"]:
                held.setdefault(int(row["fold"]), set()).add(row["task_id"])
    return {fold: tuple(sorted(tasks)) for fold, tasks in sorted(held.items())}


# -- the three worlds of a fold ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Material:
    fold: int
    column: str
    train: tuple[str, ...]
    held_out: tuple[str, ...]
    rates: Rates
    search: World
    rescore: World
    test: World


def _world(
    inputs: SimInputs,
    tasks: Sequence[str],
    *,
    repeat_set: int,
    column: str,
    rates: Rates,
    futures: int,
    params_seed: int,
    world_seed: int,
    name: str,
    ranges: FutureRanges = ASSUMED_RANGES,
) -> World:
    scenario = build_scenario(
        inputs, tasks, repeat_set=repeat_set, score_column=column, rates=rates, name=name
    )
    return build_world(scenario, draw_params(futures, params_seed, ranges), world_seed)


def build_test_world(
    inputs: SimInputs,
    fold: int,
    held_out: Sequence[str],
    rates: Rates,
    column: str,
    ranges: FutureRanges = ASSUMED_RANGES,
) -> World:
    """The held-out tasks of a fold, repeat set 1, with the scores in ``column`` (the risk model's, or a degraded version)."""
    return _world(
        inputs,
        held_out,
        repeat_set=1,
        column=column,
        rates=rates,
        futures=TEST_FUTURES,
        params_seed=SEEDS["test"],
        world_seed=SEEDS["test_world"] + fold,
        name=f"fold {fold} held out",
        ranges=ranges,
    )


def build_material(
    inputs: SimInputs,
    folds: Mapping[int, Sequence[str]],
    fold: int,
    *,
    score_model: str = "gbt",
    ranges: FutureRanges = ASSUMED_RANGES,
) -> Material:
    held = tuple(folds[fold])
    train = tuple(t for t in inputs.tasks if t not in held)
    if not train:
        raise ValueError(f"fold {fold} leaves no task to search on")
    column = f"{score_model}_fold{fold}"
    rates = fit_rates(inputs, train, 0)
    return Material(
        fold=fold,
        column=column,
        train=train,
        held_out=held,
        rates=rates,
        search=_world(
            inputs,
            train,
            repeat_set=0,
            column=column,
            rates=rates,
            futures=SEARCH_FUTURES,
            params_seed=SEEDS["search"] + fold,
            world_seed=SEEDS["search_world"] + fold,
            name=f"fold {fold} search",
            ranges=ranges,
        ),
        rescore=_world(
            inputs,
            train,
            repeat_set=1,
            column=column,
            rates=rates,
            futures=RESCORE_FUTURES,
            params_seed=SEEDS["rescore"] + fold,
            world_seed=SEEDS["rescore_world"] + fold,
            name=f"fold {fold} re-scoring",
            ranges=ranges,
        ),
        test=build_test_world(inputs, fold, held, rates, column, ranges),
    )


FINAL_FOLD = 0  # the search that holds no task out: the policy that is frozen for the fresh runs (ADR 0028, section 6)


def build_final_material(
    inputs: SimInputs, *, score_model: str = "gbt", ranges: FutureRanges = ASSUMED_RANGES
) -> Material:
    """The material of the **final** search: every task that has planted mistakes, none held out.

    A fold's search sees the tasks outside its group; the final one sees all of them, because the policy it finds is not
    judged on held-out tasks but on the fresh runs of ADR 0027, which were made after the policy was frozen. Its risk scores
    are the out-of-fold ones (the ``gbt`` column), so no task's scores came from a model that had seen it. The test world is
    the re-scoring world only to fill the field: nothing is held out, and nothing reads it."""
    train = tuple(inputs.tasks)
    if not train:
        raise ValueError("there is no task to search on")
    rates = fit_rates(inputs, train, 0)

    def world(repeat_set: int, futures: int, seed_key: str, world_key: str, name: str) -> World:
        return _world(
            inputs,
            train,
            repeat_set=repeat_set,
            column=score_model,
            rates=rates,
            futures=futures,
            params_seed=SEEDS[seed_key] + FINAL_FOLD,
            world_seed=SEEDS[world_key] + FINAL_FOLD,
            name=name,
            ranges=ranges,
        )

    rescore = world(1, RESCORE_FUTURES, "rescore", "rescore_world", "final re-scoring")
    return Material(
        fold=FINAL_FOLD,
        column=score_model,
        train=train,
        held_out=(),
        rates=rates,
        search=world(0, SEARCH_FUTURES, "search", "search_world", "final search"),
        rescore=rescore,
        test=rescore,
    )


FRESH_OFFSET = 100  # the fresh runs' world seed is SEEDS["test_world"] + 100: apart from every fold's and the final search's


def build_final_test_world(
    inputs: SimInputs,
    rates: Rates,
    column: str = "gbt",
    ranges: FutureRanges = ASSUMED_RANGES,
) -> World:
    """What the recorded data predict for the fresh runs: every recorded task, repeat set 1, the 200 test futures.

    It is the held-out test world of the final search with nothing held out, so it is the same recipe the folds were judged on;
    ``farevo freeze`` records the scores of a panel of policies on it, and the fresh runs are compared with them (H5)."""
    return build_test_world(inputs, FINAL_FOLD, tuple(inputs.tasks), rates, column, ranges)


def build_fresh_world(
    inputs: SimInputs,
    tasks: Sequence[str],
    rates: Rates,
    *,
    column: str = "gbt",
    ranges: FutureRanges = ASSUMED_RANGES,
) -> World:
    """The fresh runs of ``tasks`` on the 200 test futures of the folds, with both repeat sets pooled (ADR 0028, section 6).

    No search learnt from these runs and no policy was chosen on them, so both repeat sets are test data and pooling them
    only makes the estimates steadier. ``rates`` are the frozen ones, fitted on the recorded data before the fresh runs
    existed: they are not re-fitted here."""
    return _world(
        inputs,
        tasks,
        repeat_set=ALL_SETS,
        column=column,
        rates=rates,
        futures=TEST_FUTURES,
        params_seed=SEEDS["test"],
        world_seed=SEEDS["test_world"] + FRESH_OFFSET,
        name="fresh runs",
        ranges=ranges,
    )


def with_degraded_scores(
    inputs: SimInputs, levels: Mapping[str, float | None]
) -> tuple[SimInputs, list[str]]:
    """Add score columns that blend the risk model with position alone: ``level`` of 1 is the model, 0 is position alone,
    ``None`` is a flat score. Returns the inputs and the column prefixes added, one per level and fold."""
    scores = {name: dict(runs) for name, runs in inputs.scores.items()}
    added: list[str] = []
    folds = sorted({c.split("_fold")[1] for c in inputs.score_columns if c.startswith("gbt_fold")})
    for level_name, level in levels.items():
        for fold in folds:
            model, position = scores[f"gbt_fold{fold}"], scores[f"position_fold{fold}"]
            column = f"{level_name}_fold{fold}"
            scores[column] = {
                run_id: (
                    np.full_like(model[run_id], FLAT_SCORE)
                    if level is None
                    else level * model[run_id] + (1.0 - level) * position[run_id]
                )
                for run_id in model
            }
            added.append(column)
    columns = tuple(dict.fromkeys([*inputs.score_columns, *added]))
    return replace(inputs, scores=scores, score_columns=columns), added


# -- choosing a policy -----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Choice:
    """The policy chosen from some candidates on the re-scoring world."""

    policy: Policy
    score: Score
    reference: Score  # judge-guided rollback on the same world
    candidates: int
    eligible: int
    from_search: (
        bool  # False: nothing beat judge-guided rollback, so judge-guided rollback is the choice
    )


def eligible(
    candidate: Score, reference: Score, settings: SimSettings, cost_cap: float = 1.0
) -> bool:
    """Feasible, and no costlier (up to ``cost_cap`` times) and no more harmful than the reference."""
    return (
        candidate.mean_ask <= settings.human_limit + TOLERANCE
        and candidate.mean_cost <= cost_cap * reference.mean_cost + TOLERANCE
        and candidate.mean_harm <= reference.mean_harm + TOLERANCE
    )


def unique(policies: Iterable[Policy]) -> list[Policy]:
    seen: dict[tuple[float, ...], Policy] = {}
    for policy in policies:
        seen.setdefault((*policy.genes(), policy.oracle_alarm, policy.oracle_estimate), policy)
    return list(seen.values())


def choose(
    candidates: Iterable[Policy],
    world: World,
    settings: SimSettings = DEFAULT_SETTINGS,
    cost_cap: float = 1.0,
) -> Choice:
    """The pre-registered rule: among candidates that are feasible and no costlier or more harmful than judge-guided rollback,
    the one with the lowest worst-case failure rate on ``world``; if none is lower than judge-guided rollback's, that."""
    reference = score(JUDGE_ROLLBACK, world, settings)
    pool = unique(candidates)
    best: tuple[tuple[float, float, float], Policy, Score] | None = None
    count = 0
    for policy in pool:
        s = score(policy, world, settings)
        if not eligible(s, reference, settings, cost_cap):
            continue
        count += 1
        key = (s.cvar_fail, s.mean_cost, s.mean_harm)
        if best is None or key < best[0]:
            best = (key, policy, s)
    if best is None or best[2].cvar_fail >= reference.cvar_fail - TOLERANCE:
        return Choice(JUDGE_ROLLBACK, reference, reference, len(pool), count, from_search=False)
    return Choice(best[1], best[2], reference, len(pool), count, from_search=True)


@dataclass(frozen=True)
class Simple:
    """The strongest simple strategy of a fold, and how the others scored."""

    name: str
    policy: Policy
    score: Score
    others: Mapping[str, Score]


def simple_candidates() -> dict[str, list[Policy]]:
    """The simple strategies; two of them are the best of a grid."""
    groups = {name: [policy] for name, policy in NAMED_STRATEGIES.items()}
    groups["recovery rule with no checks"] = recovery_only_grid()
    groups["best fixed policy"] = fixed_policy_grid()
    return groups


def strongest_simple(
    world: World,
    settings: SimSettings = DEFAULT_SETTINGS,
    candidates: Mapping[str, Sequence[Policy]] | None = None,
) -> Simple:
    """The simple strategy with the lowest worst-case failure rate on ``world`` among those within judge-guided rollback's cost
    and harm. A grid's best is chosen on ``world`` too, so the baseline is as well tuned as the evolved policy is.
    ``candidates`` replaces the strategies of ADR 0026 (ADR 0028's may also ask a person)."""
    reference = score(JUDGE_ROLLBACK, world, settings)
    best_of: dict[str, tuple[Policy, Score]] = {}
    for name, policies in (candidates or simple_candidates()).items():
        top: tuple[Policy, Score] | None = None
        for policy in policies:
            s = score(policy, world, settings)
            if not eligible(s, reference, settings):
                continue
            if top is None or (s.cvar_fail, s.mean_cost) < (top[1].cvar_fail, top[1].mean_cost):
                top = (policy, s)
        if top is not None:
            best_of[name] = top
    if "judge rollback" not in best_of:  # the reference itself is always eligible
        best_of["judge rollback"] = (JUDGE_ROLLBACK, reference)
    name = min(best_of, key=lambda n: (best_of[n][1].cvar_fail, best_of[n][1].mean_cost))
    policy, s = best_of[name]
    return Simple(name, policy, s, {n: v[1] for n, v in best_of.items()})


# -- pooling the folds ------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Pooled:
    """The test worlds of all folds as one: every held-out task, each counting equally."""

    tasks: tuple[str, ...]
    run_ids: tuple[str, ...]
    codes: tuple[str, ...]
    task_of: Ints
    planted: Bools
    fold_of: Ints
    fault_frequency: Floats  # [W]
    weights: Floats  # [W, R]: sums to 1 in every future

    @property
    def futures(self) -> int:
        return int(self.weights.shape[0])


def pool(worlds: Mapping[int, World]) -> Pooled:
    folds = sorted(worlds)
    tasks = [t for f in folds for t in worlds[f].scenario.tasks]
    frequency = worlds[folds[0]].params.fault_frequency
    for f in folds:
        if not np.array_equal(worlds[f].params.fault_frequency, frequency):
            raise ValueError("the test worlds of the folds must share their futures to be pooled")
    n_tasks = len(tasks)
    offset, task_of, fold_of, weights = 0, [], [], []
    for f in folds:
        sc = worlds[f].scenario
        task_of.append(sc.task_of + offset)
        fold_of.append(np.full(sc.n_runs, f))
        weights.append(worlds[f].weights * len(sc.tasks) / n_tasks)
        offset += len(sc.tasks)
    return Pooled(
        tasks=tuple(tasks),
        run_ids=tuple(r for f in folds for r in worlds[f].scenario.run_ids),
        codes=tuple(c for f in folds for c in worlds[f].scenario.codes),
        task_of=np.concatenate(task_of),
        planted=np.concatenate([worlds[f].scenario.planted for f in folds]),
        fold_of=np.concatenate(fold_of),
        fault_frequency=frequency,
        weights=np.hstack(weights),
    )


def stack(replays: Mapping[int, Replay]) -> Replay:
    """The replays of the folds, side by side in fold order."""
    order = sorted(replays)
    return Replay(
        fail=np.hstack([replays[f].fail for f in order]),
        cost=np.hstack([replays[f].cost for f in order]),
        harm=np.hstack([replays[f].harm for f in order]),
        ask=np.hstack([replays[f].ask for f in order]),
        stop=np.hstack([replays[f].stop for f in order]),
        back=np.hstack([replays[f].back for f in order]),
    )


def pooled_score(pooled: Pooled, result: Replay, settings: SimSettings = DEFAULT_SETTINGS) -> Score:
    return summarise_weighted(result, pooled.weights, settings, pooled.task_of)


def replay_folds(
    policies: Mapping[int, Policy],
    worlds: Mapping[int, World],
    settings: SimSettings = DEFAULT_SETTINGS,
) -> Replay:
    """Each fold's own policy on its own test world, as one pooled replay."""
    return stack({f: replay(policies[f], worlds[f], settings) for f in worlds})


# -- the two-level bootstrap ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float


METRICS = ("worst-case failure", "mean failure", "cost", "harm")


def parent_clusters(pooled: Pooled, parent_of: Mapping[str, str]) -> Ints:
    """One label per pooled run: planted runs copied from the same parent run share a label, every other run has its own.

    ``parent_of`` maps a planted run's id to the id of the clean run it was copied from."""
    labels: dict[str, int] = {}
    out = np.empty(len(pooled.run_ids), dtype=np.int64)
    for i, (run_id, planted) in enumerate(zip(pooled.run_ids, pooled.planted, strict=True)):
        key = parent_of.get(run_id, run_id) if planted else run_id
        out[i] = labels.setdefault(key, len(labels))
    return out


def _members(index: Ints, labels: Ints) -> list[Ints]:
    """The runs of ``index`` grouped by label, in order of first appearance."""
    grouped: dict[int, list[int]] = {}
    for i in index:
        grouped.setdefault(int(labels[i]), []).append(int(i))
    return [np.asarray(members, dtype=np.int64) for members in grouped.values()]


def resample_weights(
    pooled: Pooled, draws: int, seed: int, planted_cluster: Ints | None = None
) -> tuple[Floats, Floats]:
    """Bootstrap weights for the clean runs and for the planted runs, ``[run, draw]``: tasks are drawn with replacement,
    then, within each drawn task, clean runs and planted runs are drawn with replacement.

    With ``planted_cluster`` (one label per pooled run, see ``parent_clusters``) the planted runs of a drawn task are drawn in
    whole clusters, so that planted runs copied from one parent run enter or leave a draw together: they are not independent
    evidence. A drawn cluster counts with all its planted runs and the weights are normalised by the number of planted runs
    drawn, so each drawn task still carries the same total weight. When every cluster holds one run, this is the plain draw."""
    rng = np.random.default_rng(seed)
    n_tasks = len(pooled.tasks)
    n_runs = len(pooled.task_of)
    clean = np.zeros((n_runs, draws))
    planted = np.zeros((n_runs, draws))
    groups = [
        (
            np.flatnonzero((pooled.task_of == t) & ~pooled.planted),
            np.flatnonzero((pooled.task_of == t) & pooled.planted),
        )
        for t in range(n_tasks)
    ]
    clusters = (
        None
        if planted_cluster is None
        else [_members(planted_group, planted_cluster) for _, planted_group in groups]
    )
    for d in range(draws):
        times = rng.multinomial(n_tasks, np.full(n_tasks, 1.0 / n_tasks))
        for t in range(n_tasks):
            if times[t] == 0:
                continue
            for index, target in zip(groups[t], (clean, planted), strict=True):
                if clusters is not None and target is planted:
                    members = clusters[t]
                    k = len(members)
                    counts = rng.multinomial(int(times[t]) * k, np.full(k, 1.0 / k))
                    drawn = sum(int(c) * len(m) for c, m in zip(counts, members, strict=True))
                    for c, m in zip(counts, members, strict=True):
                        target[m, d] = int(c) * int(times[t]) / (drawn * n_tasks)
                    continue
                size = len(index)
                counts = rng.multinomial(int(times[t]) * size, np.full(size, 1.0 / size))
                target[index, d] = counts / (size * n_tasks)
    return clean, planted


def _metrics(
    pooled: Pooled, result: Replay, clean: Floats, planted: Floats, level: float
) -> dict[str, Floats]:
    """The four metrics for every bootstrap draw."""
    f = pooled.fault_frequency[:, None]

    def per_future(values: Floats) -> Floats:
        return (1.0 - f) * (values @ clean) + f * (values @ planted)

    fail = per_future(result.fail.astype(float))
    count = max(1, math.ceil((1.0 - level) * fail.shape[0] - 1e-9))
    worst = np.sort(fail, axis=0)[::-1][:count].mean(axis=0)
    return {
        "worst-case failure": worst,
        "mean failure": fail.mean(axis=0),
        "cost": per_future(result.cost).mean(axis=0),
        "harm": per_future(result.harm).mean(axis=0),
    }


def bootstrap_differences(
    pooled: Pooled,
    replays: Mapping[str, Replay],
    comparisons: Sequence[tuple[str, str]],
    *,
    draws: int = 1000,
    seed: int = 0,
    confidence: float = 0.95,
    settings: SimSettings = DEFAULT_SETTINGS,
    planted_cluster: Ints | None = None,
) -> dict[tuple[str, str], dict[str, Interval]]:
    """For each ``(a, b)``: the difference a - b in each metric, with a percentile interval over the bootstrap draws.
    The same draws are used for every policy, so differences are paired. ``planted_cluster`` draws planted runs that share
    a parent together (see ``resample_weights``); without it every run is drawn on its own."""
    clean, planted = resample_weights(pooled, draws, seed, planted_cluster)
    needed = {name for pair in comparisons for name in pair}
    boot = {
        name: _metrics(pooled, replays[name], clean, planted, settings.cvar_level)
        for name in needed
    }
    point = {name: pooled_score(pooled, replays[name], settings) for name in needed}
    values = {
        name: {
            "worst-case failure": point[name].cvar_fail,
            "mean failure": point[name].mean_fail,
            "cost": point[name].mean_cost,
            "harm": point[name].mean_harm,
        }
        for name in needed
    }
    tail = (1.0 - confidence) / 2.0 * 100.0
    out: dict[tuple[str, str], dict[str, Interval]] = {}
    for a, b in comparisons:
        out[(a, b)] = {}
        for metric in METRICS:
            spread = boot[a][metric] - boot[b][metric]
            low, high = np.percentile(spread, [tail, 100.0 - tail])
            out[(a, b)][metric] = Interval(
                float(values[a][metric] - values[b][metric]), float(low), float(high)
            )
    return out


def widen(
    registered: Mapping[str, Interval], clustered: Mapping[str, Interval]
) -> dict[str, Interval]:
    """Each interval of ``registered`` stretched to also cover the one of ``clustered``: the estimate stays, and the result is
    never narrower than either. It is what ADR 0028 (amendment 1e) uses for H1, so that treating runs from one parent as
    independent can only make the verdict harder to reach, never easier."""
    return {
        metric: Interval(
            registered[metric].estimate,
            min(registered[metric].low, clustered[metric].low),
            max(registered[metric].high, clustered[metric].high),
        )
        for metric in registered
    }


def confirmed(differences: Mapping[str, Interval]) -> bool:
    """The pre-registered test: the worst-case failure rate is lower with an interval that excludes zero, and cost and harm
    are not higher."""
    return (
        differences["worst-case failure"].high < 0.0
        and differences["cost"].estimate <= TOLERANCE
        and differences["harm"].estimate <= TOLERANCE
    )


# -- looking at the pooled results -------------------------------------------------------------------------------------------
def by_task(
    pooled: Pooled, result: Replay, settings: SimSettings = DEFAULT_SETTINGS
) -> dict[str, dict[str, float]]:
    """Worst-case and mean failure, and cost, of each held-out task."""
    out: dict[str, dict[str, float]] = {}
    f = pooled.fault_frequency
    for t, task in enumerate(pooled.tasks):
        clean = (pooled.task_of == t) & ~pooled.planted
        planted = (pooled.task_of == t) & pooled.planted

        def rate(values: Floats, clean: Bools = clean, planted: Bools = planted) -> Floats:
            return (1.0 - f) * values[:, clean].mean(axis=1) + f * values[:, planted].mean(axis=1)

        fail = rate(result.fail.astype(float))
        count = max(1, math.ceil((1.0 - settings.cvar_level) * len(fail) - 1e-9))
        out[task] = {
            "worst-case failure": float(np.sort(fail)[::-1][:count].mean()),
            "mean failure": float(fail.mean()),
            "cost": float(rate(result.cost).mean()),
        }
    return out


def by_fault_code(
    pooled: Pooled, result: Replay, settings: SimSettings = DEFAULT_SETTINGS
) -> dict[str, dict[str, float]]:
    """Failure rate of the planted runs of each fault code (given that a mistake was planted)."""
    out: dict[str, dict[str, float]] = {}
    codes = np.array(pooled.codes)
    for code in sorted({c for c in pooled.codes if c}):
        mine = pooled.planted & (codes == code)
        fail = result.fail[:, mine].mean(axis=1)
        count = max(1, math.ceil((1.0 - settings.cvar_level) * len(fail) - 1e-9))
        out[code] = {
            "runs": int(mine.sum()),
            "mean failure": float(fail.mean()),
            "worst-case failure": float(np.sort(fail)[::-1][:count].mean()),
        }
    return out
