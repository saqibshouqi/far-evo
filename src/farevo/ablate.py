"""Which part of the frozen policy carries the gain (ADR 0028, amendment 1i; exploratory).

The frozen policy and the strongest simple strategy that may ask a person differ in a handful of settings: a check before one
class of action, how far back to resume, when to ask a person, whether to refresh the agent's memory. ``farevo ablate`` scores
every mixture of those settings, each taken from the frozen policy or from the simple strategy (all ``2**k`` mixtures while ``k`` is
at most ``FULL_LIMIT``, otherwise one change at a time in both directions). From the scores the report says how much of the gap
each setting accounts for on its own (added to the simple strategy, or removed from the frozen policy) and on average over the
other settings, and how far the frozen policy is from two upper bounds: an oracle that knows the mistake step when it recovers,
and an oracle that stops exactly at the mistake.

Development data only: the recorded runs, the world the policy was frozen in and the 200 test futures of the folds, so every row
is the same recipe as the freeze record's panel. Intervals are the registered two-level bootstrap widened to cover the bootstrap
that draws whole parent families (the interval of H1, amendment 1e). Nothing is chosen here and no fresh run is read.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from farevo.checks import CheckKind
from farevo.freeze import panel_policies
from farevo.futures import ranges_from_json
from farevo.policy import (
    CHECK_WORDS,
    CLASS_WORDS,
    CLASSES,
    ESTIMATOR_WORDS,
    FALLBACK_WORDS,
    GENE_NAMES,
    Policy,
)
from farevo.protocol import (
    Interval,
    bootstrap_differences,
    build_final_test_world,
    parent_clusters,
    pool,
    pooled_score,
    widen,
)
from farevo.sim import SimSettings, replay
from farevo.simdata import Rates, SimInputs
from farevo.v2eval import score_row

Say = Callable[[str], None]
EVOLVED, SIMPLE, JUDGE = "frozen policy", "strongest simple", "judge rollback"
PRIMARY = "worst-case failure"
FULL_LIMIT = 8
RECOVERY_WORDS = {
    "cost_weight": "cost weight for choosing how far back to resume",
    "human_threshold": "chance of rescue below which a person is asked",
    "refresh": "memory refresh before resuming",
    "estimator": "source of the estimate of the mistake step",
    "fallback": "fallback when the resumed run fails too",
}
BOUNDS = {
    "frozen policy, knowing the mistake step when it recovers": {"oracle_estimate": True},
    "frozen policy, stopping exactly at the mistake": {"oracle_alarm": True},
    "frozen policy, with both oracles": {"oracle_estimate": True, "oracle_alarm": True},
}


def factors(frozen: Policy, simple: Policy) -> dict[str, tuple[str, ...]]:
    """The settings in which the two policies differ, each as the genes that move together (a check and its risk threshold).

    A risk threshold only matters where there is a check, so two policies that both run no check before a class do not differ
    there whatever their thresholds are."""
    groups: dict[str, tuple[str, ...]] = {}
    for i, name in enumerate(CLASSES):
        a, b = frozen.checks[i], simple.checks[i]
        if a == b == CheckKind.NONE or (a == b and frozen.risks[i] == simple.risks[i]):
            continue
        groups[f"check before {CLASS_WORDS[name]}"] = (f"check_{name}", f"risk_{name}")
    mine, theirs = frozen.genes(), simple.genes()
    for gene, words in RECOVERY_WORDS.items():
        if mine[GENE_NAMES.index(gene)] != theirs[GENE_NAMES.index(gene)]:
            groups[words] = (gene,)
    return groups


def mix(base: Policy, donor: Policy, genes: Iterable[str]) -> Policy:
    """``base`` with the named genes taken from ``donor``; the oracle flags of ``base`` are kept."""
    values, other = base.genes(), donor.genes()
    for gene in genes:
        i = GENE_NAMES.index(gene)
        values[i] = other[i]
    return Policy.from_genes(values).with_(
        oracle_alarm=base.oracle_alarm, oracle_estimate=base.oracle_estimate
    )


def mixtures(names: Sequence[str]) -> list[frozenset[str]]:
    """The settings that come from the frozen policy in each scored mixture (the others come from the simple strategy)."""
    if len(names) <= FULL_LIMIT:
        return [
            frozenset(chosen)
            for size in range(len(names) + 1)
            for chosen in itertools.combinations(names, size)
        ]
    everything = frozenset(names)
    ordered = [
        frozenset(),
        everything,
        *(frozenset([n]) for n in names),
        *(everything - {n} for n in names),
    ]
    return list(dict.fromkeys(ordered))


def label(chosen: frozenset[str], names: Sequence[str]) -> str:
    """The name of a mixture in the tables."""
    if not chosen:
        return SIMPLE
    if len(chosen) == len(names):
        return EVOLVED
    return "simple strategy with the frozen policy's " + " and ".join(
        n for n in names if n in chosen
    )


def value_words(policy: Policy, group: Sequence[str]) -> str:
    """What a policy does in one setting, in words."""
    first = group[0]
    if first.startswith("check_"):
        i = CLASSES.index(first.removeprefix("check_"))
        kind = policy.checks[i]
        return (
            CHECK_WORDS[kind]
            if kind == CheckKind.NONE
            else f"{CHECK_WORDS[kind]} at risk {policy.risks[i]:.2f}"
        )
    if first == "refresh":
        return "yes" if policy.refresh else "no"
    if first == "estimator":
        return ESTIMATOR_WORDS[policy.estimator]
    if first == "fallback":
        return FALLBACK_WORDS[policy.fallback]
    return f"{policy.genes()[GENE_NAMES.index(first)]:.2f}"


def _json(interval: Interval) -> dict[str, float]:
    return {"estimate": interval.estimate, "low": interval.low, "high": interval.high}


def blocks_of(
    names: Sequence[str], groups: Mapping[str, tuple[str, ...]]
) -> dict[str, frozenset[str]]:
    """The two blocks the question 'checks or recovery rule?' splits the settings into: every check, and every other setting
    (how far back to resume, when to ask a person, the memory refresh, the estimate of the mistake step, the fallback)."""
    checks = frozenset(n for n in names if groups[n][0].startswith("check_"))
    recovery = frozenset(names) - checks
    return {
        name: members for name, members in (("checks", checks), ("recovery", recovery)) if members
    }


def run_ablation(
    record: Mapping[str, Any],
    inputs: SimInputs,
    *,
    draws: int = 1000,
    seed: int = 31,
    say: Say = print,
) -> dict[str, Any]:
    """Score every mixture, the upper bounds and the panel's other policies in the world of the record."""
    settings = SimSettings(**record["settings"])
    rates = Rates(**record["rates"])
    ranges = ranges_from_json(record["world"]["ranges"])
    panel = panel_policies(record)
    frozen, simple = panel[EVOLVED], panel[SIMPLE]
    groups = factors(frozen, simple)
    names = list(groups)
    blocks = blocks_of(names, groups)
    full = len(names) <= FULL_LIMIT
    chosen_sets = list(
        dict.fromkeys([*mixtures(names), *blocks.values()])
    )  # the two block corners are always scored

    policies: dict[str, Policy] = {}
    keys: dict[frozenset[str], str] = {}
    for chosen in chosen_sets:
        key = label(chosen, names)
        if len(chosen) != len(names) and chosen in blocks.values():
            key = "simple strategy with the frozen policy's " + next(
                b for b, members in blocks.items() if members == chosen
            )
        keys[chosen] = key
        if not chosen:
            policies[key] = simple  # the two ends are the record's own policies
        elif len(chosen) == len(names):
            policies[key] = frozen
        else:
            policies[key] = mix(
                simple, frozen, [g for n in names if n in chosen for g in groups[n]]
            )
    policies.setdefault(EVOLVED, frozen)  # also when the two policies do not differ in any setting
    policies.setdefault(SIMPLE, simple)
    bounds = {name: frozen.with_(**flags) for name, flags in BOUNDS.items()}
    bounds["strongest simple, knowing the mistake step when it recovers"] = simple.with_(
        oracle_estimate=True
    )
    others = {JUDGE: panel[JUDGE], **bounds}
    everything = {**policies, **others}

    say(f"scoring {len(everything)} policies on every recorded task in the world of the record")
    world = build_final_test_world(inputs, rates, "gbt", ranges)
    pooled = pool({0: world})
    replays = {name: replay(policy, world, settings) for name, policy in everything.items()}
    rows = {name: score_row(pooled_score(pooled, r, settings)) for name, r in replays.items()}
    limit = settings.human_limit + 1e-9
    allowed = {name: row["human requests"] <= limit for name, row in rows.items()}

    # The replayed runs are the clean successes and the planted runs, so a run either succeeds on its own or is a
    # planted run that fails; the two kinds are disjoint and cover every run.
    scenario = world.scenario
    kinds = {
        "planted runs that fail on their own": scenario.planted & ~scenario.success,
        "runs that succeed on their own": scenario.success,
    }
    by_kind = {
        kind: {
            "runs": int(mask.sum()),
            "failure": {
                name: float(replays[name].fail[:, mask].mean()) for name in (EVOLVED, SIMPLE, JUDGE)
            },
        }
        for kind, mask in kinds.items()
    }

    ends = frozenset(names)
    comparisons: list[tuple[str, str]] = [(EVOLVED, SIMPLE)]
    comparisons += [(name, EVOLVED) for name in everything if name != EVOLVED]
    contrasts = []
    for name in names:
        added, removed = keys[frozenset([name])], keys[ends - {name}]
        contrasts.append((name, added, removed))
        comparisons += [(added, SIMPLE), (EVOLVED, removed)]
    block_contrasts = []
    for name, members in blocks.items():
        added, removed = keys[members], keys[ends - members]
        block_contrasts.append((name, members, added, removed))
        comparisons += [(added, SIMPLE), (EVOLVED, removed)]
    comparisons = list(dict.fromkeys(comparisons))

    cluster = parent_clusters(
        pooled, {r.run_id: r.parent for r in inputs.runs.values() if r.planted}
    )
    say(f"bootstrapping {draws} draws, runs one by one and then in whole parent families")
    plain = bootstrap_differences(
        pooled, replays, comparisons, draws=draws, seed=seed, settings=settings
    )
    by_parent = bootstrap_differences(
        pooled, replays, comparisons, draws=draws, seed=seed, settings=settings,
        planted_cluster=cluster,
    )  # fmt: skip
    diffs = {pair: widen(plain[pair], by_parent[pair]) for pair in comparisons}

    def effect(added: str, removed: str) -> dict[str, Any]:
        """What having the frozen policy's setting does, from the simple strategy and from the frozen policy."""
        return {
            "added_to_simple": {m: _json(i) for m, i in diffs[(added, SIMPLE)].items()},
            "removed_from_frozen": {m: _json(i) for m, i in diffs[(EVOLVED, removed)].items()},
            "added_allowed": allowed[
                added
            ],  # the simple strategy with the change stays within the people-asked limit
            "removed_allowed": allowed[
                removed
            ],  # ... and the frozen policy with the change undone does
        }

    effects = []
    for name, added, removed in contrasts:
        entry: dict[str, Any] = {
            "setting": name,
            "genes": list(groups[name]),
            "frozen": value_words(frozen, groups[name]),
            "simple": value_words(simple, groups[name]),
            **effect(added, removed),
        }
        if full:
            steps = [
                rows[keys[c | {name}]][PRIMARY] - rows[keys[c]][PRIMARY]
                for c in chosen_sets
                if name not in c and allowed[keys[c]] and allowed[keys[c | {name}]]
            ]
            entry["average_effect"] = sum(steps) / len(steps) if steps else None
            entry["average_over"] = len(steps)
        effects.append(entry)
    block_effects = [
        {"block": name, "settings": sorted(members), **effect(added, removed)}
        for name, members, added, removed in block_contrasts
    ]

    return {
        "freeze": {
            "sha256": record["sha256"],
            "cell": record["cell"],
            "rule": record["rule"],
            "world": record["world"]["source"],
        },
        "scored_on": {
            "tasks": len(pooled.tasks),
            "runs": len(pooled.task_of),
            "planted_runs": int(pooled.planted.sum()),
            "futures": int(world.size),
        },
        "human_limit": settings.human_limit,
        "full_factorial": full,
        "settings": [
            {
                "setting": n,
                "genes": list(groups[n]),
                "frozen": value_words(frozen, groups[n]),
                "simple": value_words(simple, groups[n]),
            }
            for n in names
        ],
        "mixtures": [
            {
                "label": keys[c],
                "from_frozen": [n for n in names if n in c],
                "row": rows[keys[c]],
                "allowed": allowed[keys[c]],
                "versus_frozen": (
                    None
                    if keys[c] == EVOLVED
                    else {m: _json(i) for m, i in diffs[(keys[c], EVOLVED)].items()}
                ),
            }
            for c in chosen_sets
        ],
        "effects": effects,
        "blocks": block_effects,
        "by_kind": by_kind,
        "others": [
            {
                "label": name,
                "row": rows[name],
                "versus_frozen": {m: _json(i) for m, i in diffs[(name, EVOLVED)].items()},
            }
            for name in others
        ],
        "frozen_minus_simple": {m: _json(i) for m, i in diffs[(EVOLVED, SIMPLE)].items()},
        "draws": draws,
        "seed": seed,
    }


# -- the report ------------------------------------------------------------------------------------------------------------------
def _pts(x: float) -> str:
    return f"{100.0 * x:+.2f}"


def _pct(x: float) -> str:
    return f"{100.0 * x:.2f}%"


def _span(interval: Mapping[str, float], flag: bool = False) -> str:
    """An effect with its interval; a dagger marks a change whose policy asks more people than the limit allows."""
    mark = " \u2020" if flag else ""
    return (
        f"{_pts(interval['estimate'])} ({_pts(interval['low'])} to {_pts(interval['high'])}){mark}"
    )


def report(results: Mapping[str, Any]) -> str:
    """The analysis as markdown, in plain words first."""
    freeze, on = results["freeze"], results["scored_on"]
    gap = results["frozen_minus_simple"][PRIMARY]
    limit = results.get("human_limit", 0.02)
    lines = [
        "# Which part of the frozen policy carries the gain (exploratory)",
        "",
        f"Freeze record `{freeze['sha256'][:16]}`, cell {freeze['cell']}, rule {freeze['rule']}, world {freeze['world']}. "
        f"Scored on the {on['tasks']} recorded tasks ({on['runs']} runs, {on['planted_runs']} planted), the same futures as the "
        "record's panel. Differences are in percentage points of worst-case failure (the mean of the worst tenth of futures); a "
        "negative number means fewer failures. Intervals: the registered bootstrap widened to cover a bootstrap of whole parent "
        "families. Development data, nothing here is a test.",
        "",
        f"The frozen policy against the strongest simple strategy that may ask: {_span(gap)} points.",
        "",
    ]
    settings = results["settings"]
    if not settings:
        lines += ["The two policies do not differ in any setting.", ""]
        return "\n".join(lines) + "\n"
    lines += [
        "## What differs",
        "",
        "| setting | frozen policy | strongest simple |",
        "|---|---|---|",
        *(f"| {s['setting']} | {s['frozen']} | {s['simple']} |" for s in settings),
        "",
        "## The checks, or the recovery rule?",
        "",
        "The settings fall in two blocks: the checks, and everything else (how far back to resume, when to ask a person, the "
        "memory refresh). Each cell is what it does to worst-case failure to have the frozen policy's block instead of the "
        "simple strategy's, changing only that block.",
        "",
        "| block | starting from the simple strategy | starting from the frozen policy |",
        "|---|---|---|",
        *(
            f"| {b['block']} | {_span(b['added_to_simple'][PRIMARY], not b['added_allowed'])} | "
            f"{_span(b['removed_from_frozen'][PRIMARY], not b['removed_allowed'])} |"
            for b in results["blocks"]
        ),
        "",
        "## Each setting on its own",
        "",
        "The same, one setting at a time. The second column is the frozen policy minus the frozen policy with that setting "
        "changed back. A setting that matters from one start but not the other interacts with the others. "
        f"\u2020 marks a change whose policy asks more people than the limit of {limit:g} per run, so it is not an allowed policy; "
        "the settings that change how many people are asked (when to ask, the memory refresh) trade against each other "
        "through that limit and are best read together. The last column averages only over pairs of allowed policies.",
        "",
        "| setting | starting from the simple strategy | starting from the frozen policy"
        + (" | average over allowed starts |" if results["full_factorial"] else " |"),
        "|---|---|---|" + ("---|" if results["full_factorial"] else ""),
    ]
    for e in results["effects"]:
        mean = e.get("average_effect")
        average = (
            "" if not results["full_factorial"] else f" {'n/a' if mean is None else _pts(mean)} |"
        )
        lines.append(
            f"| {e['setting']} | {_span(e['added_to_simple'][PRIMARY], not e['added_allowed'])} | "
            f"{_span(e['removed_from_frozen'][PRIMARY], not e['removed_allowed'])} |{average}"
        )
    usable = [e for e in results["effects"] if e["added_allowed"]]
    if usable:
        best = min(usable, key=lambda e: e["added_to_simple"][PRIMARY]["estimate"])
        lines += [
            "",
            "Among the changes that keep the simple strategy within the limit, the one that lowers its failure most is "
            f"the {best['setting']}, at {_span(best['added_to_simple'][PRIMARY])} points.",
        ]
    kinds = results.get("by_kind")
    if kinds:
        lines += [
            "",
            "## Failures rescued and successes broken",
            "",
            "The share of runs of each kind that end in failure, averaged over the futures and unweighted over runs. It is "
            "not the pooled failure rate of the other tables, which weights the runs by how often a mistake is planted. "
            "The simulator replays the clean successes and the planted runs, so a clean run that failed on its own is not "
            "among them. Read the first row as the share of the planted failures that are still failures at the end "
            "(one minus it is the share rescued) and the second as the share of runs that would have succeeded that the "
            "policy breaks. Lower is better in both rows.",
            "",
            "| kind of run | runs | frozen policy | strongest simple | judge rollback |",
            "|---|---|---|---|---|",
        ]
        for kind, k in kinds.items():
            rates = [_pct(k["failure"][n]) for n in (EVOLVED, SIMPLE, JUDGE)]
            lines.append(f"| {kind} | {k['runs']} | {rates[0]} | {rates[1]} | {rates[2]} |")
    lines += [
        "",
        "## Every mixture",
        "",
        f"'Allowed' means it asks at most {limit:g} people per run on average, the limit every searched policy had to keep.",
        "",
        "| mixture | worst-case failure | against the frozen policy | cost | harm | people asked per run | allowed |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in results["mixtures"]:
        row = m["row"]
        versus = "-" if m["versus_frozen"] is None else _span(m["versus_frozen"][PRIMARY])
        lines.append(
            f"| {m['label']} | {_pct(row[PRIMARY])} | {versus} | {row['cost']:.2f} | {row['harm']:.3f} | "
            f"{row['human requests']:.3f} | {'yes' if m.get('allowed', True) else 'no'} |"
        )
    lines += [
        "",
        "## Other policies and the upper bounds",
        "",
        "The oracle rows know where the mistake is: they bound what better attribution or better checks could give, and no real "
        "policy can reach them. They are not held to the people-asked limit.",
        "",
        "| policy | worst-case failure | against the frozen policy | cost | harm | people asked per run |",
        "|---|---|---|---|---|---|",
    ]
    for o in results["others"]:
        row = o["row"]
        lines.append(
            f"| {o['label']} | {_pct(row[PRIMARY])} | {_span(o['versus_frozen'][PRIMARY])} | {row['cost']:.2f} | "
            f"{row['harm']:.3f} | {row['human requests']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def write_outputs(results: Mapping[str, Any], out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out / "ablation-results.json", out / "ablation-report.md"
    json_path.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    md_path.write_text(report(results), encoding="utf-8", newline="\n")
    return [json_path, md_path]
