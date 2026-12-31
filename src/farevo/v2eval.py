"""The analysis of ADR 0028's campaigns: choose a policy in each cell and fold, score it on tasks it never saw, and compare it
with the strongest simple strategy of the same world.

A **cell** is a whole system: how a risk gene is read, which re-read check the scenarios use and which objectives the search
had. The policies a cell's search found, the simple strategies and the judge-guided rollback that sets the eligibility bar
are all scored in that cell's own world, so a cell is compared with its own baseline.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from farevo.baselines import simple_candidates_ask
from farevo.campaign2 import CELLS, Cell, Paths, StoredRun, inputs_for, load_runs, material_for
from farevo.futures import World
from farevo.policy import CLASSES, JUDGE_ROLLBACK, Policy
from farevo.protocol import (
    Choice,
    Material,
    Pooled,
    Simple,
    bootstrap_differences,
    by_task,
    pool,
    pooled_score,
    read_folds,
    replay_folds,
    strongest_simple,
    unique,
)
from farevo.sim import Score, SimSettings, score
from farevo.simdata import Floats

TOLERANCE = 1e-9
DAMAGE = 0.02  # a task is damaged when the evolved policy's worst-case failure exceeds the simple strategy's by more than this
RULES = ("A", "B")
Say = Callable[[str], None]


def rule_key(rule: str, s: Score) -> tuple[float, float, float]:
    """What a selection rule minimises (ADR 0028, section 4)."""
    if rule == "A":
        return (s.cvar_fail, s.mean_cost, s.mean_harm)
    if rule == "B":
        return (s.worst_task_fail, s.cvar_fail, s.mean_cost)
    raise ValueError(f"unknown selection rule {rule!r}")


METRICS = ("cvar_fail", "mean_fail", "mean_cost", "mean_harm", "mean_ask", "worst_task_fail")


def _score_chunk(
    paths: Paths, cell_name: str, fold: int, genes: Sequence[Sequence[float]], where: str
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """The metrics of a chunk of policies on one world of a fold (a worker's job; the world is built once per process)."""
    cell = CELLS[cell_name]
    material = material_for(paths, fold, cell.reread)
    world = material.rescore if where == "rescore" else material.test
    settings = cell.settings()
    rows = []
    for g in genes:
        s = score(Policy.from_genes(list(g)), world, settings)
        rows.append([getattr(s, m) for m in METRICS])
    return np.array(rows, dtype=np.float64).reshape(-1, len(METRICS))


def score_pool(
    paths: Paths,
    cell_name: str,
    fold: int,
    policies: Sequence[Policy],
    workers: int,
    where: str = "rescore",
    chunk: int = 400,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """The metrics of every policy on the re-scoring (or test) world of a fold, spread over ``workers`` processes."""
    genes = [p.genes() for p in policies]
    pieces = [genes[i : i + chunk] for i in range(0, len(genes), chunk)]
    if workers <= 1 or len(pieces) <= 1:
        parts = [_score_chunk(paths, cell_name, fold, piece, where) for piece in pieces]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool_:
            futures = [
                pool_.submit(_score_chunk, paths, cell_name, fold, piece, where) for piece in pieces
            ]
            parts = [f.result() for f in futures]
    return np.vstack(parts) if parts else np.empty((0, len(METRICS)))


def choose_from_metrics(
    policies: Sequence[Policy],
    metrics: np.ndarray[Any, np.dtype[np.float64]],
    world: World,
    settings: SimSettings,
    rule: str,
) -> Choice:
    """Among the policies that are feasible and no costlier and no more harmful than judge-guided rollback on ``world``,
    the one ``rule`` prefers; judge-guided rollback itself if none is better on the rule's own measure."""
    reference = score(JUDGE_ROLLBACK, world, settings)
    ok = (
        (metrics[:, METRICS.index("mean_ask")] <= settings.human_limit + TOLERANCE)
        & (metrics[:, METRICS.index("mean_cost")] <= reference.mean_cost + TOLERANCE)
        & (metrics[:, METRICS.index("mean_harm")] <= reference.mean_harm + TOLERANCE)
    )
    index = np.flatnonzero(ok)
    keys = {
        "A": ("cvar_fail", "mean_cost", "mean_harm"),
        "B": ("worst_task_fail", "cvar_fail", "mean_cost"),
    }[rule]
    columns = [METRICS.index(k) for k in keys]
    best = None
    if len(index):
        order = np.lexsort(tuple(metrics[index, c] for c in reversed(columns)))
        best = int(index[order[0]])
    first = METRICS.index(keys[0])
    reference_first = rule_key(rule, reference)[0]
    if best is None or metrics[best, first] >= reference_first - TOLERANCE:
        return Choice(
            JUDGE_ROLLBACK, reference, reference, len(policies), len(index), from_search=False
        )
    chosen = policies[best]
    return Choice(
        chosen,
        score(chosen, world, settings),
        reference,
        len(policies),
        len(index),
        from_search=True,
    )


def candidates_of(runs: Sequence[StoredRun]) -> list[Policy]:
    return unique(p for run in runs for p in run.policies)


def score_row(s: Score) -> dict[str, float]:
    return {
        "worst-case failure": s.cvar_fail,
        "mean failure": s.mean_fail,
        "cost": s.mean_cost,
        "harm": s.mean_harm,
        "human requests": s.mean_ask,
        "worst-task failure": s.worst_task_fail,
    }


def policy_row(policy: Policy) -> dict[str, Any]:
    return {
        "genes": policy.genes(),
        "label": policy.label(),
        "words": policy.describe(),
        "checks": [c.value for c in policy.checks],
    }


def evaluate_cell(
    cell_name: str,
    cell: Cell,
    paths: Paths,
    runs: Mapping[tuple[int, str, str], Sequence[StoredRun]],
    folds: Sequence[int],
    algorithm: str,
    say: Say,
    *,
    draws: int,
    workers: int,
) -> dict[str, Any]:
    settings = cell.settings()
    materials: dict[int, Material] = {f: material_for(paths, f, cell.reread) for f in folds}
    simple: dict[int, Simple] = {}
    say(f"  {cell_name}: the strongest simple strategy that may ask, on each fold")
    for f in folds:
        simple[f] = strongest_simple(materials[f].rescore, settings, simple_candidates_ask())
    simple_policies = {f: simple[f].policy for f in folds}
    test_worlds = {f: materials[f].test for f in folds}
    pooled = pool(test_worlds)
    simple_replay = replay_folds(simple_policies, test_worlds, settings)
    out: dict[str, Any] = {
        "cell": cell_name,
        "threshold_mode": cell.threshold_mode,
        "reread": cell.reread,
        "suite": cell.suite,
        "simple": {
            str(f): {
                "name": simple[f].name,
                "policy": policy_row(simple[f].policy),
                "rescored": score_row(simple[f].score),
            }
            for f in folds
        },
        "rules": {},
    }
    pools: dict[int, list[Policy]] = {}
    metrics: dict[int, np.ndarray[Any, np.dtype[np.float64]]] = {}
    for f in folds:
        pools[f] = candidates_of(runs[(f, cell_name, algorithm)])
        say(f"  {cell_name} fold {f}: scoring {len(pools[f])} candidates on the re-scoring world")
        metrics[f] = score_pool(paths, cell_name, f, pools[f], workers)
    for rule in RULES:
        chosen: dict[int, Choice] = {
            f: choose_from_metrics(pools[f], metrics[f], materials[f].rescore, settings, rule)
            for f in folds
        }
        policies = {f: chosen[f].policy for f in folds}
        evolved_replay = replay_folds(policies, test_worlds, settings)
        replays = {"evolved": evolved_replay, "simple": simple_replay}
        diffs = bootstrap_differences(
            pooled, replays, [("evolved", "simple")], draws=draws, seed=17, settings=settings
        )[("evolved", "simple")]
        per_task_e = by_task(pooled, evolved_replay, settings)
        per_task_s = by_task(pooled, simple_replay, settings)
        damaged = [
            t
            for t in pooled.tasks
            if per_task_e[t]["worst-case failure"] - per_task_s[t]["worst-case failure"] > DAMAGE
        ]
        by_fold = {}
        for f in folds:
            test = test_worlds[f]
            by_fold[str(f)] = {
                "held_out_tasks": list(materials[f].held_out),
                "evolved": score_row(score(policies[f], test, settings)),
                "simple": score_row(score(simple_policies[f], test, settings)),
                "chosen": policy_row(policies[f]),
                "rescored": score_row(chosen[f].score),
                "judge_rollback": score_row(chosen[f].reference),
                "candidates": chosen[f].candidates,
                "eligible": chosen[f].eligible,
                "better_than_judge": chosen[f].from_search,
                "n_checks": sum(c.value != "none" for c in policies[f].checks),
            }
        out["rules"][rule] = {
            "pooled": {
                "evolved": score_row(pooled_score(pooled, evolved_replay, settings)),
                "simple": score_row(pooled_score(pooled, simple_replay, settings)),
            },
            "difference": {
                m: {"estimate": v.estimate, "low": v.low, "high": v.high} for m, v in diffs.items()
            },
            "per_task": {
                "evolved": per_task_e,
                "simple": per_task_s,
            },
            "damaged_tasks": damaged,
            "by_fold": by_fold,
            "checks_used": checks_used({f: policies[f] for f in folds}),
        }
    return out


def checks_used(policies: Mapping[int, Policy]) -> dict[str, Any]:
    counts = {"none": 0, "rule": 0, "re-read": 0, "second model": 0}
    for policy in policies.values():
        for check in policy.checks:
            counts[check.value] += 1
    return {
        "counts": counts,
        "classes": {
            str(f): dict(zip(CLASSES, (c.value for c in p.checks), strict=True))
            for f, p in policies.items()
        },
    }


def analyse_cells(
    paths: Paths,
    cells: Sequence[str],
    algorithm: str = "nsga2",
    *,
    draws: int = 1000,
    workers: int = 8,
    say: Say = print,
) -> dict[str, Any]:
    """Choose and score a policy in each cell. Every (fold, cell) needs its runs."""
    started = time.monotonic()
    runs = load_runs(paths)
    inputs = inputs_for(
        str(paths.steps),
        str(paths.scores),
        str(paths.outcomes),
        str(paths.aware),
        CELLS[cells[0]].reread,
    )
    folds = sorted(read_folds(paths.scores))
    missing = sorted(
        (f, c, algorithm) for f in folds for c in cells if (f, c, algorithm) not in runs
    )
    if missing:
        raise ValueError(f"no results yet for {missing[:4]}...: run 'farevo search2' first")
    results: dict[str, Any] = {
        "cells": {},
        "folds": {str(f): list(read_folds(paths.scores)[f]) for f in folds},
    }
    for name in cells:
        results["cells"][name] = evaluate_cell(
            name, CELLS[name], paths, runs, folds, algorithm, say, draws=draws, workers=workers
        )
    results["tasks"] = sorted(inputs.tasks)
    results["seconds"] = round(time.monotonic() - started, 1)
    return results


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=float) + "\n", encoding="utf-8")


def summary_table(results: Mapping[str, Any]) -> str:
    """A plain-text table of the cells: pooled worst-case failure (evolved against simple), damaged tasks, checks."""
    lines = [
        f"{'cell':14s} rule  evolved wcf  simple wcf  diff (95% interval)            damaged  worst-task  checks/fold"
    ]
    for name, cell in results["cells"].items():
        for rule, r in cell["rules"].items():
            e, s = r["pooled"]["evolved"], r["pooled"]["simple"]
            d = r["difference"]["worst-case failure"]
            n_checks = [f["n_checks"] for f in r["by_fold"].values()]
            lines.append(
                f"{name:14s} {rule:4s}  {e['worst-case failure']:10.4f}  {s['worst-case failure']:10.4f}  "
                f"{d['estimate']:+.4f} ({d['low']:+.4f}, {d['high']:+.4f})  {len(r['damaged_tasks']):7d}  "
                f"{e['worst-task failure']:10.4f}  {n_checks}"
            )
    return "\n".join(lines)


__all__ = [
    "Floats",
    "Pooled",
    "analyse_cells",
    "choose_from_metrics",
    "summary_table",
    "write_json",
]
