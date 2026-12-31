"""The analysis of phase 3: what the searches found, which policy is chosen, and how it does on tasks it never saw.

Everything here follows ADR 0026. The functions return plain dictionaries, which ``policyreport`` turns into the results file
and the report.
"""

from __future__ import annotations

import json
import platform
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from farevo.campaign import (
    ABLATION_KINDS,
    SEARCH_KINDS,
    Paths,
    Plan,
    StoredRun,
    inputs_for,
    load_runs,
    load_tuned,
    material_for,
    tuning_path,
)
from farevo.checks import CheckKind
from farevo.config import farevo_source_hash, file_sha256
from farevo.futures import World
from farevo.indicators import (
    front_union,
    holm,
    hypervolume,
    igd_plus,
    rank_sum_p,
    reference_point,
    vargha_delaney_a12,
)
from farevo.policy import (
    CHECK_WORDS,
    CLASS_WORDS,
    CLASSES,
    JUDGE_ROLLBACK,
    ORACLE_ALL,
    ORACLE_ROLLBACK,
    RESTART,
    SECOND_ON_PERMANENT,
    Policy,
)
from farevo.protocol import (
    Choice,
    Interval,
    Material,
    Simple,
    bootstrap_differences,
    build_test_world,
    by_fault_code,
    by_task,
    choose,
    confirmed,
    pool,
    pooled_score,
    replay_folds,
    strongest_simple,
    unique,
    with_degraded_scores,
)
from farevo.sim import DEFAULT_SETTINGS, Replay, Score, SimSettings, score, summarise_weighted

COST_CAPS = (1.05, 1.10, 1.25)  # sensitivity analysis only; the main test uses 1.0
# the policy chosen from each of the other searches, by the same rule as NSGA-II's, scored on the held-out tasks too
OTHER_SEARCH_POLICIES = {
    "random search policy": "random",
    "hill-climbing policy": "hill",
    "greedy policy": "greedy",
    "best of the 1,024 check assignments": "grid",
}
BREAK_EVEN_LEVELS: dict[str, float | None] = {
    "blend100": 1.0,
    "blend75": 0.75,
    "blend50": 0.5,
    "blend25": 0.25,
    "blend0": 0.0,
    "flat": None,
}
BREAK_EVEN_WORDS = {
    "blend100": "the risk model",
    "blend75": "75% model, 25% position",
    "blend50": "half model, half position",
    "blend25": "25% model, 75% position",
    "blend0": "position alone",
    "flat": "no information (flat score)",
}
SEARCH_NAMES = {
    "nsga2": "NSGA-II",
    "random": "random search",
    "hill": "hill climbing",
    "greedy": "greedy one gene at a time",
}
ABLATION_NAMES = {
    "A1": "checks first, recovery second",
    "A2": "no learned risk model (position only)",
    "A3": "mean failure instead of worst-case failure",
    "A4": "only what was measured (no second model, no judge)",
}
Say = Callable[[str], None]


# -- turning results into plain data ------------------------------------------------------------------------------------------
def plain(value: Any) -> Any:
    if isinstance(value, Interval):
        return {"estimate": value.estimate, "low": value.low, "high": value.high}
    if isinstance(value, Enum):
        return value.name.lower()
    if is_dataclass(value) and not isinstance(value, type):
        return plain(asdict(value))
    if isinstance(value, Mapping):
        return {
            (" vs ".join(k) if isinstance(k, tuple) else str(k)): plain(v) for k, v in value.items()
        }
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def score_row(s: Score) -> dict[str, float]:
    return {
        "worst-case failure": s.cvar_fail,
        "mean failure": s.mean_fail,
        "cost": s.mean_cost,
        "harm": s.mean_harm,
        "human requests": s.mean_ask,
    }


def policy_row(policy: Policy) -> dict[str, Any]:
    return {
        "genes": policy.genes(),
        "label": policy.label(),
        "words": policy.describe(),
        "checks": [c.name.lower() for c in policy.checks],
        "oracle_alarm": policy.oracle_alarm,
        "oracle_estimate": policy.oracle_estimate,
    }


# -- A. the searches compared ---------------------------------------------------------------------------------------------------
def compare_searches(
    runs: Mapping[tuple[int, str], Sequence[StoredRun]], folds: Sequence[int]
) -> dict[str, Any]:
    """Hypervolume and IGD+ of every run, the tests of NSGA-II against each other search, and how each search converged."""
    per_fold: dict[str, Any] = {}
    p_hv: list[float] = []
    p_igd: list[float] = []
    keys: list[tuple[int, str]] = []
    for fold in folds:
        fronts = {
            k: [r.objectives for r in sorted(runs[(fold, k)], key=lambda r: r.job.run)]
            for k in SEARCH_KINDS
        }
        grid = runs[(fold, "grid")][0].objectives
        everything = [front for group in fronts.values() for front in group] + [grid]
        ref = reference_point(everything)
        union = front_union(everything)
        hv = {k: [hypervolume(f, ref) for f in group] for k, group in fronts.items()}
        igd = {k: [igd_plus(f, union) for f in group] for k, group in fronts.items()}
        grid_hv, grid_igd = hypervolume(grid, ref), igd_plus(grid, union)
        tests: dict[str, Any] = {}
        for other in SEARCH_KINDS[1:]:
            p1, p2 = rank_sum_p(hv["nsga2"], hv[other]), rank_sum_p(igd["nsga2"], igd[other])
            p_hv.append(p1)
            p_igd.append(p2)
            keys.append((fold, other))
            tests[other] = {
                "hv_p": p1,
                "hv_a12": vargha_delaney_a12(hv["nsga2"], hv[other]),
                "igd_p": p2,
                "igd_a12": vargha_delaney_a12(
                    igd[other], igd["nsga2"]
                ),  # chance NSGA-II's IGD+ is the smaller
            }
        convergence: dict[str, Any] = {}
        for kind in SEARCH_KINDS:
            traces = [r.trace for r in runs[(fold, kind)]]
            marks = sorted(set.intersection(*({spent for spent, _ in t} for t in traces)))
            lookups = [dict(t) for t in traces]
            series = np.array([[hypervolume(lookup[m], ref) for m in marks] for lookup in lookups])
            convergence[kind] = {
                "evaluations": marks,
                "median": np.median(series, axis=0),
                "q25": np.quantile(series, 0.25, axis=0),
                "q75": np.quantile(series, 0.75, axis=0),
            }
        per_fold[str(fold)] = {
            "reference_point": ref,
            "reference_front_size": len(union),
            "hypervolume": {
                k: {
                    "median": float(np.median(v)),
                    "q25": float(np.quantile(v, 0.25)),
                    "q75": float(np.quantile(v, 0.75)),
                    "values": v,
                }
                for k, v in hv.items()
            },
            "igd_plus": {
                k: {
                    "median": float(np.median(v)),
                    "q25": float(np.quantile(v, 0.25)),
                    "q75": float(np.quantile(v, 0.75)),
                    "values": v,
                }
                for k, v in igd.items()
            },
            "grid": {
                "hypervolume": grid_hv,
                "igd_plus": grid_igd,
                "front_size": len(grid),
                "nsga2_win_rate_hv": float(np.mean([v > grid_hv for v in hv["nsga2"]])),
                "nsga2_win_rate_igd": float(np.mean([v < grid_igd for v in igd["nsga2"]])),
            },
            "front_sizes": {
                k: float(np.median([len(f) for f in group])) for k, group in fronts.items()
            },
            "tests": tests,
            "convergence": convergence,
            "seconds_per_run": {
                k: float(np.median([r.seconds for r in runs[(fold, k)]])) for k in SEARCH_KINDS
            },
        }
    adjusted_hv, adjusted_igd = holm(p_hv), holm(p_igd)
    for (fold, other), a, b in zip(keys, adjusted_hv, adjusted_igd, strict=True):
        per_fold[str(fold)]["tests"][other]["hv_p_holm"] = a
        per_fold[str(fold)]["tests"][other]["igd_p_holm"] = b
    wins = {
        str(fold): all(
            per_fold[str(fold)]["hypervolume"]["nsga2"]["median"]
            > per_fold[str(fold)]["hypervolume"][k]["median"]
            for k in SEARCH_KINDS[1:]
        )
        for fold in folds
    }
    return {"folds": per_fold, "nsga2_best_median_hv": wins, "tests_corrected_together": len(keys)}


# -- B. choosing ------------------------------------------------------------------------------------------------------------------
def candidates_of(
    runs: Mapping[tuple[int, str], Sequence[StoredRun]], fold: int, kind: str
) -> list[Policy]:
    return unique(policy for run in runs[(fold, kind)] for policy in run.policies)


def choose_all(
    runs: Mapping[tuple[int, str], Sequence[StoredRun]],
    folds: Sequence[int],
    materials: Mapping[int, Material],
    position: Mapping[int, Material],
    settings: SimSettings,
    say: Say,
) -> dict[int, dict[str, Choice]]:
    """For each fold, the policy chosen from each search's candidates, and NSGA-II's at three looser cost caps."""
    out: dict[int, dict[str, Choice]] = {}
    for fold in folds:
        started = time.monotonic()
        picks: dict[str, Choice] = {}
        for kind in (*SEARCH_KINDS, "grid", "A1", "A3", "A4"):
            picks[kind] = choose(candidates_of(runs, fold, kind), materials[fold].rescore, settings)
        picks["A2"] = choose(candidates_of(runs, fold, "A2"), position[fold].rescore, settings)
        nsga = candidates_of(runs, fold, "nsga2")
        for cap in COST_CAPS:
            picks[f"nsga2 cap {cap}"] = choose(
                nsga, materials[fold].rescore, settings, cost_cap=cap
            )
        out[fold] = picks
        say(f"  fold {fold}: chosen in {time.monotonic() - started:.0f} s")
    return out


# -- C0. does the answer depend on what was assumed? -----------------------------------------------------------------------------
ASSUMED = {
    "second_hit": "how often a second-model check catches a harmful step",
    "second_false_alarm": "how often a second-model check raises a false alarm",
    "judge_exact": "how often the LLM judge names the mistake step exactly",
    "human_resolves": "how often a person who is asked resolves the case",
    "fault_frequency": "the share of runs that contain a mistake",
}


def subset(result: Replay, futures: Any) -> Replay:
    return Replay(
        fail=result.fail[futures],
        cost=result.cost[futures],
        harm=result.harm[futures],
        ask=result.ask[futures],
        stop=result.stop[futures],
        back=result.back[futures],
    )


def sensitivity(
    pooled: Any, replays: Mapping[str, Replay], params: Any, settings: SimSettings
) -> dict[str, Any]:
    """The held-out result in the lowest, middle and highest third of the futures for each assumed or sampled quantity.

    Exploratory (not in the protocol): it shows how much of the advantage rests on what was assumed about the second model,
    the judge and the people, and on how often mistakes happen. Point estimates only; each third has a third of the futures.
    """
    names = ("evolved", "strongest simple strategy", "judge-guided rollback")
    out: dict[str, Any] = {}
    for attribute, words in ASSUMED.items():
        values = np.asarray(getattr(params, attribute))
        order = np.argsort(values, kind="stable")
        thirds: dict[str, Any] = {}
        for label, futures in zip(
            ("lowest third", "middle third", "highest third"), np.array_split(order, 3), strict=True
        ):
            scores = {
                name: summarise_weighted(
                    subset(replays[name], futures), pooled.weights[futures], settings
                )
                for name in names
            }
            thirds[label] = {
                "range": [float(values[futures].min()), float(values[futures].max())],
                "futures": len(futures),
                **{name: score_row(s) for name, s in scores.items()},
                "evolved minus strongest simple": {
                    "worst-case failure": scores["evolved"].cvar_fail
                    - scores["strongest simple strategy"].cvar_fail,
                    "mean failure": scores["evolved"].mean_fail
                    - scores["strongest simple strategy"].mean_fail,
                    "cost": scores["evolved"].mean_cost
                    - scores["strongest simple strategy"].mean_cost,
                },
            }
        out[attribute] = {"words": words, "thirds": thirds}
    return out


# -- C1. what each check does on each held-out task ---------------------------------------------------------------------------------
def check_removal(
    policies: Mapping[int, Policy], worlds: Mapping[int, World], settings: SimSettings
) -> list[dict[str, Any]]:
    """For each fold's policy, each check it uses and each held-out task of the fold: the task's worst-case failure, mean failure
    and cost with the policy as chosen and with that one check taken out.

    Exploratory (not in the protocol; nothing is chosen from it): it shows which checks carry a result and which ones lose it
    on a task whose actions the training tasks did not prepare the policy for."""
    rows: list[dict[str, Any]] = []
    for fold in sorted(policies):
        policy, world = policies[fold], worlds[fold]
        single = pool({fold: world})
        as_chosen = by_task(single, replay_folds({fold: policy}, {fold: world}, settings), settings)
        for index, kind in enumerate(policy.checks):
            if kind == CheckKind.NONE:
                continue
            checks = tuple(CheckKind.NONE if i == index else c for i, c in enumerate(policy.checks))
            without = by_task(
                single,
                replay_folds({fold: policy.with_(checks=checks)}, {fold: world}, settings),
                settings,
            )
            for task in single.tasks:
                rows.append(
                    {
                        "fold": fold,
                        "task": task,
                        "action": CLASS_WORDS[CLASSES[index]],
                        "check": CHECK_WORDS[kind],
                        "risk_threshold": policy.risks[index],
                        "with_check": as_chosen[task],
                        "without_check": without[task],
                    }
                )
    return rows


# -- C. held out ---------------------------------------------------------------------------------------------------------------
def checks_used(policies: Mapping[int, Policy]) -> dict[str, Any]:
    """How the chosen policies use checks: which kind before which class of action."""
    kinds = ("none", "rule", "reread", "model")
    counts = dict.fromkeys(kinds, 0)
    for policy in policies.values():
        for check in policy.checks:
            counts[check.name.lower()] += 1
    total = sum(counts.values())
    return {"counts": counts, "share_second_model": counts["model"] / total if total else 0.0}


def held_out(
    chosen: Mapping[int, Mapping[str, Choice]],
    simple: Mapping[int, Simple],
    materials: Mapping[int, Material],
    position: Mapping[int, Material],
    plan: Plan,
    settings: SimSettings,
    say: Say,
) -> dict[str, Any]:
    folds = sorted(materials)
    worlds = {f: materials[f].test for f in folds}
    worlds_position = {f: position[f].test for f in folds}
    pooled = pool(worlds)
    if pool(worlds_position).run_ids != pooled.run_ids:
        raise ValueError("the position-only test worlds must replay the same runs")

    def each(make: Callable[[int], Policy]) -> dict[int, Policy]:
        return {f: make(f) for f in folds}

    evolved = {f: chosen[f]["nsga2"].policy for f in folds}
    named: dict[str, tuple[dict[int, Policy], bool]] = {
        "evolved": (evolved, False),
        "strongest simple strategy": (each(lambda f: simple[f].policy), False),
        "restart": (each(lambda _: RESTART), False),
        "judge-guided rollback": (each(lambda _: JUDGE_ROLLBACK), False),
        "second model before permanent actions": (each(lambda _: SECOND_ON_PERMANENT), False),
        "oracle rollback": (each(lambda _: ORACLE_ROLLBACK), False),
        "oracle checks and rollback": (each(lambda _: ORACLE_ALL), False),
        "evolved, knowing the mistake step": (
            each(lambda f: evolved[f].with_(oracle_estimate=True)),
            False,
        ),
        "evolved, checks and rollback both know": (
            each(lambda f: evolved[f].with_(oracle_alarm=True, oracle_estimate=True)),
            False,
        ),
        "random search policy": (each(lambda f: chosen[f]["random"].policy), False),
        "hill-climbing policy": (each(lambda f: chosen[f]["hill"].policy), False),
        "greedy policy": (each(lambda f: chosen[f]["greedy"].policy), False),
        "best of the 1,024 check assignments": (each(lambda f: chosen[f]["grid"].policy), False),
        "A1 checks first, recovery second": (each(lambda f: chosen[f]["A1"].policy), False),
        "A2 no learned risk model": (each(lambda f: chosen[f]["A2"].policy), True),
        "A3 mean failure": (each(lambda f: chosen[f]["A3"].policy), False),
        "A4 only what was measured": (each(lambda f: chosen[f]["A4"].policy), False),
        "strongest simple strategy plus the evolved checks": (
            each(
                lambda f: simple[f].policy.with_(checks=evolved[f].checks, risks=evolved[f].risks)
            ),
            False,
        ),
        "evolved without its checks": (
            each(lambda f: evolved[f].with_(checks=(CheckKind.NONE,) * 5)),
            False,
        ),
    }
    assert set(OTHER_SEARCH_POLICIES) <= set(named), "the report reads these names"
    for cap in COST_CAPS:
        capped = {f: chosen[f][f"nsga2 cap {cap}"].policy for f in folds}
        named[f"evolved, cost up to {cap:.2f} x judge-guided rollback's"] = (capped, False)
    say(f"  replaying {len(named)} policies on the held-out tasks")
    replays: dict[str, Replay] = {
        name: replay_folds(policies, worlds_position if use_position else worlds, settings)
        for name, (policies, use_position) in named.items()
    }
    pooled_scores = {name: pooled_score(pooled, r, settings) for name, r in replays.items()}
    main = ("evolved", "strongest simple strategy")
    comparisons = [
        main,
        ("evolved", "restart"),
        ("evolved", "judge-guided rollback"),
        ("evolved", "second model before permanent actions"),
        ("evolved", "oracle rollback"),
        ("evolved", "oracle checks and rollback"),
        ("evolved, knowing the mistake step", "evolved"),
        ("evolved, checks and rollback both know", "evolved"),
        ("evolved", "random search policy"),
        ("evolved", "hill-climbing policy"),
        ("evolved", "greedy policy"),
        ("evolved", "best of the 1,024 check assignments"),
        *[
            (name, "strongest simple strategy")
            for name in (
                "random search policy",
                "hill-climbing policy",
                "greedy policy",
                "best of the 1,024 check assignments",
            )
        ],
        *[
            (name, "strongest simple strategy")
            for name in named
            if name.startswith(("A1", "A2", "A3", "A4"))
        ],
        *[(name, "evolved") for name in named if name.startswith(("A1", "A2", "A3", "A4"))],
        *[(name, "strongest simple strategy") for name in named if "cost up to" in name],
        ("strongest simple strategy", "judge-guided rollback"),
        ("strongest simple strategy plus the evolved checks", "strongest simple strategy"),
        ("evolved without its checks", "strongest simple strategy"),
        ("evolved", "strongest simple strategy plus the evolved checks"),
        ("evolved", "evolved without its checks"),
    ]
    say(f"  bootstrap: {len(comparisons)} comparisons, {plan.bootstrap_draws} draws")
    differences = bootstrap_differences(
        pooled, replays, comparisons, draws=plan.bootstrap_draws, seed=2026_12_23, settings=settings
    )
    per_fold = {
        str(f): {
            "held_out_tasks": list(materials[f].held_out),
            "evolved": score_row(score(chosen[f]["nsga2"].policy, materials[f].test, settings)),
            "strongest simple strategy": score_row(
                score(simple[f].policy, materials[f].test, settings)
            ),
            "judge-guided rollback": score_row(score(JUDGE_ROLLBACK, materials[f].test, settings)),
            **{
                name: score_row(score(chosen[f][kind].policy, materials[f].test, settings))
                for name, kind in OTHER_SEARCH_POLICIES.items()
            },
        }
        for f in folds
    }
    return {
        "pooled": {name: score_row(s) for name, s in pooled_scores.items()},
        "differences": differences,
        "main_test": {
            "comparison": "evolved minus strongest simple strategy",
            "differences": differences[main],
            "confirmed": confirmed(differences[main]),
        },
        "by_fold": per_fold,
        "by_task": {
            name: by_task(pooled, replays[name], settings)
            for name in ("evolved", "strongest simple strategy", "judge-guided rollback", "restart")
        },
        "by_fault_code": {
            name: by_fault_code(pooled, replays[name], settings)
            for name in ("evolved", "strongest simple strategy", "judge-guided rollback", "restart")
        },
        "by_assumption": sensitivity(pooled, replays, worlds[folds[0]].params, settings),
        "check_removal": check_removal(evolved, worlds, settings),
        "tasks": list(pooled.tasks),
        "checks_used": {
            "evolved": checks_used(evolved),
            "strongest simple strategy": checks_used({f: simple[f].policy for f in folds}),
        },
        "_replays": replays,
        "_pooled": pooled,
    }


# -- D. a worse risk model ---------------------------------------------------------------------------------------------------------
def auc_of(inputs: Any, column: str, materials: Mapping[int, Material]) -> float:
    """How well a score column ranks the planted mistake step among the steps of the held-out planted runs, pooled."""
    from sklearn.metrics import roc_auc_score  # noqa: PLC0415

    labels: list[int] = []
    values: list[float] = []
    for fold, material in materials.items():
        scenario = material.test.scenario
        for run_id in np.array(scenario.run_ids)[scenario.planted]:
            run = inputs.runs[run_id]
            scores = inputs.scores[f"{column}_fold{fold}"][run_id]
            labels += [int(step == run.k) for step in range(run.n)]
            values += [float(x) for x in scores[: run.n]]
    return float(roc_auc_score(labels, values))


def break_even(
    paths: Paths,
    materials: Mapping[int, Material],
    chosen: Mapping[int, Mapping[str, Choice]],
    simple: Mapping[int, Simple],
    plan: Plan,
    settings: SimSettings,
    say: Say,
) -> dict[str, Any]:
    """The chosen policies, fixed, on held-out tasks whose risk scores are made less informative; the strongest simple
    strategy is replayed on the same degraded scores."""
    inputs, _ = inputs_for(paths)
    degraded, _ = with_degraded_scores(inputs, BREAK_EVEN_LEVELS)
    folds = sorted(materials)
    rows: list[dict[str, Any]] = []
    for name in BREAK_EVEN_LEVELS:
        worlds = {
            f: build_test_world(
                degraded, f, materials[f].held_out, materials[f].rates, f"{name}_fold{f}"
            )
            for f in folds
        }
        pooled = pool(worlds)
        replays = {
            "evolved": replay_folds(
                {f: chosen[f]["nsga2"].policy for f in folds}, worlds, settings
            ),
            "strongest simple strategy": replay_folds(
                {f: simple[f].policy for f in folds}, worlds, settings
            ),
            "judge-guided rollback": replay_folds(
                dict.fromkeys(folds, JUDGE_ROLLBACK), worlds, settings
            ),
        }
        differences = bootstrap_differences(
            pooled,
            replays,
            [("evolved", "strongest simple strategy"), ("evolved", "judge-guided rollback")],
            draws=plan.bootstrap_draws,
            seed=2026_12_24,
            settings=settings,
        )
        rows.append(
            {
                "level": name,
                "words": BREAK_EVEN_WORDS[name],
                "auc": auc_of(degraded, name, materials),
                "against_strongest_simple": differences[("evolved", "strongest simple strategy")],
                "against_judge": differences[("evolved", "judge-guided rollback")],
                "evolved": score_row(pooled_score(pooled, replays["evolved"], settings)),
                "strongest_simple": score_row(
                    pooled_score(pooled, replays["strongest simple strategy"], settings)
                ),
            }
        )
        say(f"  {BREAK_EVEN_WORDS[name]}: AUC {rows[-1]['auc']:.3f}")
    return {"rows": rows}


# -- E. the predictions ---------------------------------------------------------------------------------------------------------------
HELD, PARTLY, MISSED, UNJUDGED = "held", "partly held", "did not hold", "cannot be judged"


def judge_checks(counts: Mapping[str, int]) -> tuple[str, str]:
    """Prediction 2 has two parts: few checks, and rarely a second model. Counted over the check slots of the chosen policies."""
    total = sum(counts.values())
    used = total - counts.get("none", 0)
    second = counts.get("model", 0)
    share_second = second / used if used else 0.0
    few_second = share_second <= 0.25
    few_checks = used <= total / 2
    verdict = HELD if few_second and few_checks else PARTLY if few_second or few_checks else MISSED
    words = f"{used} of {total} check slots hold a check, {second} of them a second-model check ({share_second:.0%} of the checks)"
    return verdict, words


def judge_position(full: float, position: float, re_evolved: float | None) -> tuple[str, str]:
    """Prediction 5: the advantage over the strongest simple strategy (a negative difference) has gone, or has at least
    halved, when the risk scores are replaced by position alone. ``full`` and ``position`` are the held-out differences with
    the learned scores and with position-only scores; ``re_evolved`` is the difference of the policy evolved on position only."""
    words = (
        f"difference to the strongest simple strategy {full:+.3f} with the risk model and {position:+.3f} with position-only "
        "scores on the held-out tasks"
    )
    if re_evolved is not None:
        words += f"; {re_evolved:+.3f} when the policy is evolved on position-only scores (A2)"
    if full >= 0:
        return UNJUDGED, words + "; there was no advantage with the risk model to lose"
    return (HELD if position >= 0.5 * full else MISSED), words


def scorecard(
    search: Mapping[str, Any],
    result: Mapping[str, Any],
    breakeven: Mapping[str, Any],
    runs: Mapping[tuple[int, str], Sequence[StoredRun]],
) -> list[dict[str, Any]]:
    """The six predictions of ADR 0026, each checked against what happened."""
    main = result["main_test"]["differences"]["worst-case failure"]
    simple = result["pooled"]["strongest simple strategy"]["worst-case failure"]
    relative = -main.estimate / simple if simple > 0 else float("nan")
    checks_verdict, checks_words = judge_checks(result["checks_used"]["evolved"]["counts"])
    gain = {
        name: -result["differences"][(name, "strongest simple strategy")][
            "worst-case failure"
        ].estimate
        for name in ("A4 only what was measured", "evolved")
        if (name, "strongest simple strategy") in result["differences"]
    }
    a4_share = (
        gain["A4 only what was measured"] / gain["evolved"]
        if gain.get("evolved", 0.0) > 0
        else float("nan")
    )
    by_level = {
        r["level"]: r["against_strongest_simple"]["worst-case failure"] for r in breakeven["rows"]
    }
    a2 = result["differences"].get(("A2 no learned risk model", "strongest simple strategy"))
    position_verdict, position_words = judge_position(
        by_level["blend100"].estimate,
        by_level["blend0"].estimate,
        a2["worst-case failure"].estimate if a2 else None,
    )
    seconds = float(
        np.median(
            [r.seconds for (_, kind), group in runs.items() if kind == "nsga2" for r in group]
        )
    )
    all_wins = all(search["nsga2_best_median_hv"].values())

    def card(number: int, claim: str, outcome: str, verdict: str) -> dict[str, Any]:
        return {
            "number": number,
            "claim": claim,
            "outcome": outcome,
            "held": verdict == HELD,
            "verdict": verdict,
        }

    folds_won = sum(search["nsga2_best_median_hv"].values())
    return [
        card(
            1,
            "NSGA-II reaches a larger hypervolume than random search, hill climbing and the greedy search on every fold",
            f"NSGA-II had the highest median hypervolume on {folds_won} of {len(search['nsga2_best_median_hv'])} folds",
            HELD if all_wins else MISSED,
        ),
        card(
            2,
            "the chosen policies check little and rarely use a second model",
            checks_words,
            checks_verdict,
        ),
        card(
            3,
            "held out, a 10 to 40% lower worst-case failure rate than the strongest simple strategy, with an interval that includes zero",
            f"{relative:.0%} lower (interval {main.low:+.3f} to {main.high:+.3f}); "
            f"{'excludes' if main.high < 0 else 'includes'} zero",
            HELD if 0.10 <= relative <= 0.40 and main.high >= 0.0 else MISSED,
        ),
        card(
            4,
            "A4 (only what was measured) gets at least half of the full search's gain",
            f"A4 gets {a4_share:.0%} of the full search's gain"
            if np.isfinite(a4_share)
            else "the full search had no gain to share",
            HELD if np.isfinite(a4_share) and a4_share >= 0.5 else MISSED,
        ),
        card(
            5,
            "the advantage disappears when the risk model is as informative as position alone",
            position_words,
            position_verdict,
        ),
        card(
            6,
            "one 20,000-evaluation NSGA-II run takes under three minutes on this laptop",
            f"median {seconds:.0f} s per run (several searches shared the laptop at once)",
            HELD if seconds < 180.0 else MISSED,
        ),
    ]


# -- everything ---------------------------------------------------------------------------------------------------------------
def analyse(paths: Paths, plan: Plan, say: Say = print) -> dict[str, Any]:
    started = time.monotonic()
    settings = DEFAULT_SETTINGS
    _, folds_map = inputs_for(paths)
    folds = sorted(folds_map)
    say("loading the stored runs")
    runs = load_runs(paths)
    expected = {(f, k) for f in folds for k in (*SEARCH_KINDS, "grid", *ABLATION_KINDS)}
    missing = sorted(expected - set(runs))
    if missing:
        raise ValueError(f"no results yet for {missing[:4]}...: run 'farevo search' first")
    materials = {f: material_for(paths, f) for f in folds}
    position = {f: material_for(paths, f, "position") for f in folds}
    say("comparing the searches")
    search = compare_searches(runs, folds)
    say("choosing a policy for each fold")
    chosen = choose_all(runs, folds, materials, position, settings, say)
    simple = {f: strongest_simple(materials[f].rescore, settings) for f in folds}
    say("scoring on the held-out tasks")
    result = held_out(chosen, simple, materials, position, plan, settings, say)
    say("making the risk model less informative")
    breakeven = break_even(paths, materials, chosen, simple, plan, settings, say)
    cards = scorecard(search, result, breakeven, runs)
    selection = {
        str(f): {
            "held_out_tasks": list(materials[f].held_out),
            "training_tasks": list(materials[f].train),
            "rates": asdict(materials[f].rates),
            "tuned_nsga2_settings": asdict(load_tuned(paths, f)),
            "recorded_share_of_lookups": {
                "search": materials[f].search.scenario.recorded_share,
                "rescore": materials[f].rescore.scenario.recorded_share,
                "test": materials[f].test.scenario.recorded_share,
            },
            "strongest_simple": {
                "name": simple[f].name,
                "policy": policy_row(simple[f].policy),
                "rescored": score_row(simple[f].score),
                "others": {k: score_row(v) for k, v in simple[f].others.items()},
            },
            "chosen": {
                name: {
                    "policy": policy_row(c.policy),
                    "rescored": score_row(c.score),
                    "judge_rollback": score_row(c.reference),
                    "candidates": c.candidates,
                    "eligible": c.eligible,
                    "better_than_judge": c.from_search,
                }
                for name, c in chosen[f].items()
            },
        }
        for f in folds
    }
    tuning: dict[str, Any] = {}
    for f in folds:
        tuned = _read(tuning_path(paths, f))
        tuning[str(f)] = {
            "best": tuned.get("best"),
            "best_hypervolume": tuned.get("best_hypervolume"),
            "history": tuned.get("history", []),
        }
    result_public = {k: v for k, v in result.items() if not k.startswith("_")}
    return {
        "provenance": {
            "farevo_code_hash": farevo_source_hash(),
            "search_code_hash": _read(paths.out / "campaign.json")
            .get("fingerprint", {})
            .get("farevo_code_hash"),
            "steps_sha256": file_sha256(paths.steps),
            "risk_scores_sha256": file_sha256(paths.scores),
            "outcomes_sha256": file_sha256(paths.outcomes),
            "plan": asdict(plan),
            "settings": asdict(settings),
            "python": platform.python_version(),
            "libraries": _versions(),
            "analysis_seconds": round(time.monotonic() - started, 1),
        },
        "folds": {str(f): list(folds_map[f]) for f in folds},
        "search_comparison": search,
        "selection": selection,
        "held_out": result_public,
        "break_even": breakeven,
        "tuning": tuning,
        "predictions": cards,
        "ablation_names": ABLATION_NAMES,
        "search_names": SEARCH_NAMES,
    }


def _read(path: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return loaded


def _versions() -> dict[str, str]:
    from importlib.metadata import version  # noqa: PLC0415

    return {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "pymoo", "optuna")}
