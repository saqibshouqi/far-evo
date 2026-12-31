"""Exploratory follow-ups to ADR 0026, run after the first look at the held-out result. Nothing here is part of the protocol.

It reads the policies the final analysis chose (``policy-results.json``) and the campaign's data, replays variants on the held-out
tasks (pooled over the four folds as in the main test), and writes ``exploratory-followups.md`` with 95% bootstrap intervals.

    python -I scripts/phase3_followups.py data/phase3 results/phase3/policy-results.json results/phase3

1. Which part of the evolved recovery rule carries the held-out gain? Each search's chosen policy with one thing removed at a time:
   its checks; the LLM judge (the risk model is then the only estimator); the people (the human threshold is 0).
2. Do the simple strategies lose only because they never ask a person? The pre-registered grids of simple strategies leave the human
   threshold at 0. Here the same grids are crossed with a range of thresholds and the best policy is chosen by the same rule as the
   evolved one (lowest worst-case failure on the training tasks' fresh futures, within judge-guided rollback's cost and harm, and
   within the 0.02 people limit), then scored on the held-out tasks.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from farevo.campaign import load_campaign, material_for
from farevo.checks import CheckKind
from farevo.config import file_sha256
from farevo.policy import Estimator, Policy, fixed_policy_grid, recovery_only_grid
from farevo.protocol import bootstrap_differences, choose, pool, pooled_score, replay_folds
from farevo.sim import DEFAULT_SETTINGS

SEARCHES = {  # the chosen policy of each search, as named in policy-results.json
    "NSGA-II (the evolved policy)": "nsga2",
    "random search": "random",
    "hill climbing": "hill",
    "greedy search": "greedy",
}
STRONGEST = "strongest simple strategy"
PEOPLE_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)  # the human threshold; 0 never asks


def without_checks(p: Policy) -> Policy:
    return p.with_(checks=(CheckKind.NONE,) * 5)


def without_judge(p: Policy) -> Policy:
    return p.with_(estimator=Estimator.RISK)


def without_people(p: Policy) -> Policy:
    return p.with_(human_threshold=0.0)


VARIANTS: dict[str, Callable[[Policy], Policy]] = {
    "as chosen": lambda p: p,
    "no checks": without_checks,
    "no checks, no judge": lambda p: without_judge(without_checks(p)),
    "no checks, nobody asked": lambda p: without_people(without_checks(p)),
    "no checks, no judge, nobody asked": lambda p: without_people(without_judge(without_checks(p))),
}


def with_people(grid: list[Policy]) -> list[Policy]:
    return [p.with_(human_threshold=t) for p in grid for t in PEOPLE_GRID]


def interval(
    differences: Mapping[tuple[str, str], Mapping[str, Any]], key: tuple[str, str] | None
) -> str:
    if key is None:
        return ""
    d = differences[key]["worst-case failure"]
    return f"{d.estimate:+.3f} ({d.low:+.3f} to {d.high:+.3f})"


def main(campaign_dir: Path, results_json: Path, out_dir: Path) -> None:
    paths, plan = load_campaign(campaign_dir)
    data = json.loads(results_json.read_text(encoding="utf-8"))
    folds = sorted(int(f) for f in data["selection"])
    materials = {f: material_for(paths, f) for f in folds}
    worlds = {f: materials[f].test for f in folds}
    pooled = pool(worlds)

    def genes(f: int, key: str) -> Policy:
        return Policy.from_genes(data["selection"][str(f)]["chosen"][key]["policy"]["genes"])

    strongest = {
        f: Policy.from_genes(data["selection"][str(f)]["strongest_simple"]["policy"]["genes"])
        for f in folds
    }
    replays = {STRONGEST: replay_folds(strongest, worlds, DEFAULT_SETTINGS)}
    for label, kind in SEARCHES.items():
        chosen = {f: genes(f, kind) for f in folds}
        for variant, change in VARIANTS.items():
            replays[f"{label}, {variant}"] = replay_folds(
                {f: change(p) for f, p in chosen.items()}, worlds, DEFAULT_SETTINGS
            )

    # 2. the simple strategies, allowed to ask people, chosen by the same rule on the same training tasks
    candidates = [*with_people(recovery_only_grid()), *with_people(fixed_policy_grid())]
    asking = {f: choose(candidates, materials[f].rescore, DEFAULT_SETTINGS).policy for f in folds}
    ASK = "strongest simple strategy that may also ask people"
    replays[ASK] = replay_folds(asking, worlds, DEFAULT_SETTINGS)

    evolved_bare = "NSGA-II (the evolved policy), no checks"
    comparisons = [(name, STRONGEST) for name in replays if name != STRONGEST]
    comparisons += [
        (ASK, STRONGEST),
        ("NSGA-II (the evolved policy), as chosen", ASK),
        (evolved_bare, ASK),
    ]
    differences = bootstrap_differences(
        pooled,
        replays,
        list(dict.fromkeys(comparisons)),
        draws=plan.bootstrap_draws,
        seed=2026_12_24,
        settings=DEFAULT_SETTINGS,
    )

    base = pooled_score(pooled, replays[STRONGEST], DEFAULT_SETTINGS)
    lines = [
        "# Exploratory follow-ups to the phase 3 result",
        "",
        f"Computed from `{results_json.name}` (sha256 {file_sha256(results_json)[:16]}, written by analysis code "
        f"`{data['provenance']['farevo_code_hash']}`) and the campaign in `{campaign_dir.name}`; "
        f"{plan.bootstrap_draws} bootstrap draws.",
        "",
        "Not part of the protocol of ADR 0026; nothing was chosen from these numbers. Held-out tasks, four folds pooled as in the "
        "main test. Intervals are 95% bootstrap intervals of the worst-case failure rate minus the comparison policy's (negative: "
        f"better). Strongest simple strategy: {base.cvar_fail:.1%} worst-case failure, cost {base.mean_cost:.2f}.",
        "",
        "## 1. Which part of the recovery rule carries the gain?",
        "",
        "Each search's chosen policy, with one thing removed at a time.",
        "",
        "| search | variant | worst-case failure | mean failure | cost | people asked per task | against the strongest simple strategy |",
        "|---|---|---|---|---|---|---|",
    ]
    for label in SEARCHES:
        for variant in VARIANTS:
            name = f"{label}, {variant}"
            s = pooled_score(pooled, replays[name], DEFAULT_SETTINGS)
            d = differences[(name, STRONGEST)]["worst-case failure"]
            lines.append(
                f"| {label} | {variant} | {s.cvar_fail:.1%} | {s.mean_fail:.1%} | {s.mean_cost:.2f} | {s.mean_ask:.3f} | "
                f"{d.estimate:+.3f} ({d.low:+.3f} to {d.high:+.3f}) |"
            )
    lines += [
        "",
        "## 2. A simple strategy that may also ask people",
        "",
        "The pre-registered simple strategies never ask a person. Here the recovery-rule grid (90 policies) and the fixed-policy "
        f"grid (128) are crossed with the human thresholds {', '.join(f'{t:g}' for t in PEOPLE_GRID)} and the best is chosen on "
        "each fold's training tasks by the evolved policy's rule, within the 0.02 people limit.",
        "",
        "| policy | worst-case failure | mean failure | cost | harm | people asked per task | against the strongest simple strategy | against the simple strategy that may ask |",
        "|---|---|---|---|---|---|---|---|",
    ]
    rows = [
        (STRONGEST, None, None),
        (ASK, (ASK, STRONGEST), None),
        (evolved_bare, (evolved_bare, STRONGEST), (evolved_bare, ASK)),
        (
            "NSGA-II (the evolved policy), as chosen",
            ("NSGA-II (the evolved policy), as chosen", STRONGEST),
            ("NSGA-II (the evolved policy), as chosen", ASK),
        ),
    ]
    for name, against_simple, against_ask in rows:
        s = pooled_score(pooled, replays[name], DEFAULT_SETTINGS)
        lines.append(
            f"| {name} | {s.cvar_fail:.1%} | {s.mean_fail:.1%} | {s.mean_cost:.2f} | {s.mean_harm:.3f} | {s.mean_ask:.3f} | "
            f"{interval(differences, against_simple)} | {interval(differences, against_ask)} |"
        )
    lines += [
        "",
        "The simple strategy that may ask people, as chosen on each fold's training tasks:",
        "",
    ]
    for f in folds:
        p = asking[f]
        lines.append(
            f"* fold {f}: cost weight {p.cost_weight:g}, {p.estimator.name.lower()} estimator, "
            f"{'refresh' if p.refresh else 'no refresh'}, fallback {p.fallback.name.lower()}, "
            f"human threshold {p.human_threshold:g}, checks: "
            + (", ".join(c.name.lower() for c in p.checks if c != CheckKind.NONE) or "none")
        )
    text = "\n".join(lines) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "exploratory-followups.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
