"""Freezing the policy that the fresh runs will judge (ADR 0027 and ADR 0028, section 6).

The fresh runs are a real test only if the policy was fixed before anyone looked at them. ``farevo freeze`` reads the finished
searches of a campaign (never the fresh runs), picks one policy and one comparison baseline by the registered rule, and writes
a **record**: the genes, the rates and future ranges they were built with, what the recorded data predict for a panel of
policies, and the hash of every input. The record's own SHA-256 goes into ADR 0027 before the fresh runs are opened, and
``farevo confirm`` refuses a record whose hash does not match the one written there.

What is chosen
  * the **frozen policy**: the policy ``rule`` prefers among the candidates of the final search (no task held out), scored on
    the final re-scoring world, restricted to those that are feasible and no costlier and no more harmful than judge-guided
    rollback (the same rule the folds used);
  * the **frozen simple strategy**: the strongest simple strategy that may ask a person, chosen on the same world;
  * a **panel** of policies (those two, judge-guided rollback, the four fold policies and the best of every simple family)
    whose predicted scores are recorded, so that H5 (does the simulator rank policies as the fresh runs do?) is decided by
    numbers written down before the fresh runs exist.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from farevo.baselines import simple_candidates_ask
from farevo.campaign2 import (
    CELLS,
    Paths,
    Plan,
    StoredRun,
    inputs_for,
    load_runs,
    material_for,
    package_hash,
    ranges_of,
)
from farevo.config import file_sha256
from farevo.futures import FutureRanges, World
from farevo.policy import CHECK_WORDS, CLASS_WORDS, CLASSES, JUDGE_ROLLBACK, Policy
from farevo.protocol import (
    FINAL_FOLD,
    Material,
    build_final_test_world,
    eligible,
    read_folds,
    strongest_simple,
)
from farevo.sim import SimSettings, score
from farevo.simdata import SimInputs
from farevo.v2eval import RULES, candidates_of, choose_from_metrics, score_pool, score_row

RECORD_KIND = "farevo-freeze"
RECORD_VERSION = 1
Say = Callable[[str], None]

# the files whose hashes the record keeps, so that the fresh analysis can show it used the same inputs
INPUT_NAMES = ("steps", "scores", "outcomes", "aware")


# -- the record and its hash ---------------------------------------------------------------------------------------------------
def canonical(data: Mapping[str, Any]) -> bytes:
    """One byte string for one record: sorted keys, no spaces, floats as Python writes them."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=float).encode("utf-8")


def record_hash(record: Mapping[str, Any]) -> str:
    """SHA-256 of the record without its own ``sha256`` entry."""
    body = {k: v for k, v in record.items() if k != "sha256"}
    return hashlib.sha256(canonical(body)).hexdigest()


def write_record(path: Path, record: dict[str, Any]) -> str:
    """Add the record's hash to it and write it; returns the hash."""
    digest = record_hash(record)
    sealed = {**record, "sha256": digest}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(sealed, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )
    return digest


def read_record(path: Path, expect: str | None = None) -> dict[str, Any]:
    """Read a record and check it: it is a freeze record, it was not edited, and (when given) its hash is the one that was
    written in ADR 0027 at the time of the freeze."""
    record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if record.get("kind") != RECORD_KIND:
        raise ValueError(f"{path} is not a freeze record")
    if int(record.get("version", 0)) != RECORD_VERSION:
        raise ValueError(
            f"{path} is a version {record.get('version')} record; this code reads {RECORD_VERSION}"
        )
    stored = str(record.get("sha256", ""))
    actual = record_hash(record)
    if stored != actual:
        raise ValueError(
            f"{path} has been changed since it was written (its hash is {actual[:16]}, it says {stored[:16]})"
        )
    if expect is not None and expect.strip().lower() != actual:
        raise ValueError(
            f"{path} has the hash {actual}, not the {expect.strip().lower()} that was written down at the freeze"
        )
    return record


# -- words and rows ------------------------------------------------------------------------------------------------------------
def words_for(policy: Policy, settings: SimSettings) -> list[str]:
    """The policy in plain words. In ``quantile`` mode a risk gene is a share of a task's own actions, not a risk value."""
    if settings.threshold_mode != "quantile":
        return policy.describe()
    lines: list[str] = []
    for name, check, level in zip(CLASSES, policy.checks, policy.risks, strict=True):
        what = CLASS_WORDS[name]
        if check.value == "none":
            lines.append(f"Before {what}: no check.")
        elif level <= 0.0:
            lines.append(f"Before {what}: {CHECK_WORDS[check]}, every time.")
        else:
            share = 100.0 * (1.0 - level)
            lines.append(
                f"Before {what}: {CHECK_WORDS[check]} on about the riskiest {share:.0f}% of them in each task."
            )
    return [*lines, *policy.describe()[len(CLASSES) :]]


def policy_entry(policy: Policy, settings: SimSettings) -> dict[str, Any]:
    return {
        "genes": policy.genes(),
        "label": policy.label(),
        "words": words_for(policy, settings),
        "checks": [c.value for c in policy.checks],
        "risks": list(policy.risks),
    }


def settings_entry(settings: SimSettings) -> dict[str, Any]:
    return dict(asdict(settings))


def ranges_entry(ranges: FutureRanges) -> dict[str, list[float]]:
    return {k: [float(v[0]), float(v[1])] for k, v in asdict(ranges).items()}


def rates_entry(material: Material) -> dict[str, float]:
    r = material.rates
    return {"r1": r.r1, "r0_off": r.r0_off, "r0_on": r.r0_on}


# -- making the record -------------------------------------------------------------------------------------------------------
def _check_finished(
    runs: Mapping[tuple[int, str, str], Sequence[StoredRun]],
    folds: Sequence[int],
    cell: str,
    algorithm: str,
    expected: int,
) -> None:
    for fold in (*folds, FINAL_FOLD):
        done = len(runs.get((fold, cell, algorithm), ()))
        if done < expected:
            where = "the final search" if fold == FINAL_FOLD else f"fold {fold}"
            raise ValueError(
                f"{cell} / {algorithm}: {where} has {done} of {expected} runs; let the search finish "
                "(and a campaign needs --final to have a final search)"
            )


def _choose(
    paths: Paths,
    cell_name: str,
    fold: int,
    runs: Sequence[StoredRun],
    material: Material,
    settings: SimSettings,
    rule: str,
    workers: int,
) -> tuple[Policy, dict[str, Any]]:
    """The policy ``rule`` prefers among the candidates of ``runs``, scored on the re-scoring world of ``fold``."""
    candidates = candidates_of(runs)
    metrics = score_pool(paths, cell_name, fold, candidates, workers)
    choice = choose_from_metrics(candidates, metrics, material.rescore, settings, rule)
    return choice.policy, {
        "candidates": choice.candidates,
        "eligible": choice.eligible,
        "better_than_judge": choice.from_search,
        "rescored": score_row(choice.score),
        "judge_rollback_rescored": score_row(choice.reference),
    }


def family_bests(world: World, settings: SimSettings) -> dict[str, Policy]:
    """The best eligible policy of each simple family on ``world`` (the same rule as ``strongest_simple``, which takes the best
    of these), so that the panel has simple strategies of every kind and every asking level that was allowed."""
    reference = score(JUDGE_ROLLBACK, world, settings)
    out: dict[str, Policy] = {}
    for family, policies in simple_candidates_ask().items():
        top: tuple[float, float, Policy] | None = None
        for policy in policies:
            s = score(policy, world, settings)
            if not eligible(s, reference, settings):
                continue
            if top is None or (s.cvar_fail, s.mean_cost) < (top[0], top[1]):
                top = (s.cvar_fail, s.mean_cost, policy)
        if top is not None:
            out[family] = top[2]
    return out


def make_record(
    paths: Paths,
    plan: Plan,
    *,
    cell_name: str,
    rule: str,
    algorithm: str = "nsga2",
    workers: int = 1,
    say: Say = print,
    now: datetime | None = None,
    risk_model: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The freeze record of one cell and rule. Reads the finished searches and the recorded data; never a fresh run."""
    if rule not in RULES:
        raise ValueError(f"the selection rule is one of {', '.join(RULES)}, not {rule!r}")
    if cell_name not in plan.cells:
        raise ValueError(f"the campaign has no cell {cell_name!r} (it has {', '.join(plan.cells)})")
    if algorithm not in plan.algorithms:
        raise ValueError(f"the campaign has no algorithm {algorithm!r}")
    if not plan.final:
        raise ValueError("the campaign has no final search: run 'farevo search2 --final' first")
    cell = CELLS[cell_name]
    settings = cell.settings()
    runs = load_runs(paths)
    folds = sorted(read_folds(paths.scores))
    _check_finished(runs, folds, cell_name, algorithm, plan.runs)

    say(f"Final search of {cell_name}: choosing by rule {rule}")
    final = material_for(paths, FINAL_FOLD, cell.reread)
    frozen, info = _choose(
        paths,
        cell_name,
        FINAL_FOLD,
        runs[(FINAL_FOLD, cell_name, algorithm)],
        final,
        settings,
        rule,
        workers,
    )
    say(f"  frozen policy: {frozen.label()}")
    simple = strongest_simple(final.rescore, settings, simple_candidates_ask())
    say(f"  strongest simple strategy that may ask: {simple.name} ({simple.policy.label()})")

    panel: dict[str, Policy] = {
        "frozen policy": frozen,
        "strongest simple": simple.policy,
        "judge rollback": JUDGE_ROLLBACK,
    }
    fold_info: dict[str, Any] = {}
    for fold in folds:
        material = material_for(paths, fold, cell.reread)
        chosen, detail = _choose(
            paths,
            cell_name,
            fold,
            runs[(fold, cell_name, algorithm)],
            material,
            settings,
            rule,
            workers,
        )
        panel[f"fold {fold} policy"] = chosen
        fold_info[str(fold)] = {**detail, "policy": policy_entry(chosen, settings)}
    for family, policy in family_bests(final.rescore, settings).items():
        panel.setdefault(f"best of {family}", policy)

    say("  scoring the panel on the world the recorded data predict")
    inputs = _inputs(paths, cell.reread)
    predicted_world = build_final_test_world(inputs, final.rates, "gbt", ranges_of(paths))
    predicted = {name: score(policy, predicted_world, settings) for name, policy in panel.items()}

    stamp = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    return {
        "kind": RECORD_KIND,
        "version": RECORD_VERSION,
        "frozen_at": stamp,
        "cell": cell_name,
        "threshold_mode": cell.threshold_mode,
        "reread": cell.reread,
        "suite": cell.suite,
        "rule": rule,
        "algorithm": algorithm,
        "settings": settings_entry(settings),
        "tasks": list(final.train),
        "folds": {str(f): list(read_folds(paths.scores)[f]) for f in folds},
        "campaign": {
            "plan": {
                "cells": list(plan.cells),
                "algorithms": list(plan.algorithms),
                "evaluations": plan.evaluations,
                "runs": plan.runs,
                "final": plan.final,
            },
            "fingerprint": json.loads((paths.out / "campaign.json").read_text(encoding="utf-8"))[
                "fingerprint"
            ],
        },
        "world": {
            "source": "measured" if paths.world is not None else "assumed",
            "sha256": file_sha256(paths.world) if paths.world is not None else "",
            "ranges": ranges_entry(ranges_of(paths)),
        },
        "rates": rates_entry(final),
        "policy": {**policy_entry(frozen, settings), "choice": info},
        "simple": {
            "name": simple.name,
            **policy_entry(simple.policy, settings),
            "rescored": score_row(simple.score),
        },
        "per_fold": fold_info,
        "panel": [  # a list, so that the order it was written in survives the sorted keys of the file
            {"name": name, "policy": policy_entry(panel[name], settings), "predicted": score_row(s)}
            for name, s in predicted.items()
        ],
        "inputs": {
            "steps": file_sha256(paths.steps),
            "scores": file_sha256(paths.scores),
            "outcomes": file_sha256(paths.outcomes),
            "aware": file_sha256(paths.aware),
        },
        "risk_model": dict(risk_model) if risk_model is not None else None,
        "code": {"farevo_hash": package_hash()},
    }


def _inputs(paths: Paths, reread: str) -> SimInputs:
    return inputs_for(
        str(paths.steps), str(paths.scores), str(paths.outcomes), str(paths.aware), reread
    )


def panel_policies(record: Mapping[str, Any]) -> dict[str, Policy]:
    """The panel of a record as policies, in the order it was written."""
    return {item["name"]: Policy.from_genes(item["policy"]["genes"]) for item in record["panel"]}


def predicted_scores(record: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    return {item["name"]: dict(item["predicted"]) for item in record["panel"]}


def summary(record: Mapping[str, Any]) -> str:
    """What to read before writing the hash into ADR 0027."""
    lines = [
        f"cell {record['cell']}, rule {record['rule']}, algorithm {record['algorithm']}, "
        f"world {record['world']['source']}, frozen {record['frozen_at']}",
        "",
        "Frozen policy (what the evolved search chose):",
        *(f"  {line}" for line in record["policy"]["words"]),
        "",
        f"Strongest simple strategy that may ask: {record['simple']['name']}",
        *(f"  {line}" for line in record["simple"]["words"]),
        "",
        "Predicted from the recorded data (200 futures, every recorded task):",
        f"  {'policy':34s} {'worst-case':>10s} {'mean':>8s} {'cost':>8s} {'harm':>8s} {'asks':>8s}",
    ]
    for item in record["panel"]:
        name, p = item["name"], item["predicted"]
        lines.append(
            f"  {name:34s} {p['worst-case failure']:10.4f} {p['mean failure']:8.4f} {p['cost']:8.3f} "
            f"{p['harm']:8.3f} {p['human requests']:8.4f}"
        )
    return "\n".join(lines)


__all__ = [
    "RECORD_KIND",
    "canonical",
    "family_bests",
    "make_record",
    "panel_policies",
    "predicted_scores",
    "read_record",
    "record_hash",
    "summary",
    "write_record",
]
