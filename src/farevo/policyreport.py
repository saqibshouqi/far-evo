"""Writing the phase-3 results: the results file, the report, the fronts and the chosen policies."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any

from farevo.campaign import Paths, load_runs
from farevo.policyeval import ABLATION_NAMES, SEARCH_NAMES, plain

CONFIRMED = "confirmed"
NOT_CONFIRMED = "not confirmed"


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def _signed(x: float, digits: int = 3) -> str:
    return f"{x:+.{digits}f}"


def _interval(d: Mapping[str, float], digits: int = 3) -> str:
    return f"{_signed(d['estimate'], digits)} ({_signed(d['low'], digits)} to {_signed(d['high'], digits)})"


def _table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _diff(data: Mapping[str, Any], a: str, b: str) -> Mapping[str, Mapping[str, float]]:
    found: Mapping[str, Mapping[str, float]] = data["held_out"]["differences"][f"{a} vs {b}"]
    return found


def render_report(data: Mapping[str, Any]) -> str:
    held = data["held_out"]
    pooled = held["pooled"]
    main = held["main_test"]
    diff = main["differences"]
    plan = data["provenance"]["plan"]
    evolved, simple = pooled["evolved"], pooled["strongest simple strategy"]
    judge, restart = pooled["judge-guided rollback"], pooled["restart"]
    relative = (
        -diff["worst-case failure"]["estimate"] / simple["worst-case failure"]
        if simple["worst-case failure"]
        else 0.0
    )
    verdict = CONFIRMED if main["confirmed"] else NOT_CONFIRMED
    out: list[str] = []
    w = out.append

    w(
        "# FAR-Evo phase 3: does a searched policy beat the simple strategies on tasks it never saw?\n"
    )
    w(
        f"Code `{data['provenance']['farevo_code_hash']}` (the searches ran on `{data['provenance']['search_code_hash']}`). "
        f"Search budget: {plan['evaluations']:,} evaluations a run, "
        f"{plan['runs']} runs per search per fold, {plan['ablation_runs']} runs per ablation per fold, 4 folds. "
        "The protocol (ADR 0026) was written before any search was run and before any held-out task was scored; "
        "only the main test below was set up as a test, every other comparison is descriptive, and what was changed after "
        "the first real run is listed in the ADR.\n"
    )

    w("## The answer\n")
    w(
        f"On the ten tasks that have planted mistakes, each scored by the policy that never saw it, the pre-registered test is "
        f"**{verdict}**.\n"
    )
    w(
        _table(
            ["", "evolved policy", "strongest simple strategy", "difference (95% interval)"],
            [
                [
                    "worst-case failure rate",
                    _pct(evolved["worst-case failure"]),
                    _pct(simple["worst-case failure"]),
                    f"{_interval(diff['worst-case failure'])}",
                ],
                [
                    "mean failure rate",
                    _pct(evolved["mean failure"]),
                    _pct(simple["mean failure"]),
                    _interval(diff["mean failure"]),
                ],
                [
                    "cost (model calls per run)",
                    f"{evolved['cost']:.2f}",
                    f"{simple['cost']:.2f}",
                    _interval(diff["cost"], 2),
                ],
                [
                    "harm (permanent steps in failed attempts)",
                    f"{evolved['harm']:.3f}",
                    f"{simple['harm']:.3f}",
                    _interval(diff["harm"]),
                ],
                [
                    "people asked (per task)",
                    f"{evolved['human requests']:.3f}",
                    f"{simple['human requests']:.3f}",
                    "",
                ],
            ],
        )
    )
    w("")
    w(
        f"The evolved policy's worst-case failure rate is {_pct(abs(relative))} {'lower' if relative >= 0 else 'higher'} than the "
        f"strongest simple strategy's. The test needs the upper end of the interval to be below zero, with cost and harm not higher: "
        f"the upper end is {_signed(diff['worst-case failure']['high'])}, the cost difference {_signed(diff['cost']['estimate'], 2)} "
        f"and the harm difference {_signed(diff['harm']['estimate'])}. For orientation, judge-guided rollback (study 1's strategy) has a "
        f"worst-case failure rate of {_pct(judge['worst-case failure'])} and restarting {_pct(restart['worst-case failure'])}.\n"
    )
    w(
        "*Worst-case failure rate* is the mean failure rate in the worst tenth of the sampled futures (futures differ in how often "
        "mistakes happen and how well the checks work). Every number that depends on an assumed check or judge rate is marked in the "
        "last section.\n"
    )

    w("## The folds, one by one\n")
    rows = []
    for fold in sorted(data["selection"], key=int):
        sel = data["selection"][fold]
        by_fold = held["by_fold"][fold]
        rows.append(
            [
                fold,
                ", ".join(sel["held_out_tasks"]),
                sel["chosen"]["nsga2"]["candidates"],
                "found one"
                if sel["chosen"]["nsga2"]["better_than_judge"]
                else "none beat judge-guided rollback",
                sel["strongest_simple"]["name"],
                _pct(by_fold["evolved"]["worst-case failure"]),
                _pct(by_fold["strongest simple strategy"]["worst-case failure"]),
            ]
        )
    w(
        _table(
            [
                "fold",
                "held-out tasks",
                "candidates",
                "the search",
                "strongest simple strategy",
                "evolved (held out)",
                "simple (held out)",
            ],
            rows,
        )
    )
    w("")
    w("### The chosen policies in plain words\n")
    for fold in sorted(data["selection"], key=int):
        sel = data["selection"][fold]
        pick = sel["chosen"]["nsga2"]
        w(f"**Fold {fold}** (judged on {', '.join(sel['held_out_tasks'])}):\n")
        for line in pick["policy"]["words"]:
            w(f"- {line}")
        w("")

    w("## How the searches compare\n")
    search = data["search_comparison"]["folds"]
    rows = []
    for kind, name in SEARCH_NAMES.items():
        rows.append(
            [name]
            + [f"{search[f]['hypervolume'][kind]['median']:.4f}" for f in sorted(search, key=int)]
            + [f"{median(search[f]['seconds_per_run'][kind] for f in search):.0f} s"]
        )
    rows.append(
        ["all 1,024 check assignments"]
        + [f"{search[f]['grid']['hypervolume']:.4f}" for f in sorted(search, key=int)]
        + ["-"]
    )
    w(
        "Median hypervolume of the final front (larger is better; one column per fold, last column: time per run):\n"
    )
    w(_table(["search", *[f"fold {f}" for f in sorted(search, key=int)], "time"], rows))
    w("")
    rows = []
    for fold in sorted(search, key=int):
        for kind in ("random", "hill", "greedy"):
            t = search[fold]["tests"][kind]
            rows.append(
                [
                    fold,
                    SEARCH_NAMES[kind],
                    f"{t['hv_a12']:.2f}",
                    f"{t['hv_p_holm']:.3g}",
                    f"{t['igd_a12']:.2f}",
                    f"{t['igd_p_holm']:.3g}",
                ]
            )
    w(
        "NSGA-II against each other search: the chance an NSGA-II run is better than a run of the other search (A12; 0.5 is no "
        "difference) and the Holm-corrected rank-sum p-value, for hypervolume and for IGD+.\n"
    )
    w(_table(["fold", "against", "A12 (hypervolume)", "p", "A12 (IGD+)", "p"], rows))
    w("")
    rows = [
        [f, f"{search[f]['grid']['nsga2_win_rate_hv']:.0%}", f"{search[f]['grid']['front_size']}"]
        for f in sorted(search, key=int)
    ]
    w(
        "Share of NSGA-II runs whose hypervolume beats the 1,024-assignment search (a single deterministic front):\n"
    )
    w(_table(["fold", "NSGA-II wins", "its front size"], rows))
    w("")

    w("## Do better fronts give better policies on unseen tasks?\n")
    w(
        "Each search's own policy, chosen by the same rule (the lowest worst-case failure rate on fresh futures of the training "
        "tasks, among the policies that cost no more than judge-guided rollback). Each cell: worst-case failure rate on the "
        "training tasks, then on the held-out tasks of that fold.\n"
    )
    folds_sorted = sorted(data["selection"], key=int)
    kinds = (
        ("nsga2", "evolved", "NSGA-II"),
        ("random", "random search policy", "random search"),
        ("hill", "hill-climbing policy", "hill climbing"),
        ("greedy", "greedy policy", "greedy one gene at a time"),
        ("grid", "best of the 1,024 check assignments", "all 1,024 check assignments"),
    )
    rows = []
    for kind, name, label in kinds:
        cells = [
            f"{_pct(data['selection'][f]['chosen'][kind]['rescored']['worst-case failure'])} -> "
            f"{_pct(held['by_fold'][f][name]['worst-case failure'])}"
            for f in folds_sorted
        ]
        against_simple = (
            diff if name == "evolved" else _diff(data, name, "strongest simple strategy")
        )
        against_nsga = (
            ""
            if name == "evolved"
            else _interval(_diff(data, "evolved", name)["worst-case failure"])
        )
        rows.append(
            [
                label,
                *cells,
                _pct(pooled[name]["worst-case failure"]),
                _interval(against_simple["worst-case failure"]),
                against_nsga,
                f"{pooled[name]['cost']:.2f}",
            ]
        )
    cells = [
        f"{_pct(data['selection'][f]['strongest_simple']['rescored']['worst-case failure'])} -> "
        f"{_pct(held['by_fold'][f]['strongest simple strategy']['worst-case failure'])}"
        for f in folds_sorted
    ]
    rows.append(
        [
            "strongest simple strategy",
            *cells,
            _pct(simple["worst-case failure"]),
            "",
            "",
            f"{simple['cost']:.2f}",
        ]
    )
    w(
        _table(
            [
                "search",
                *[f"fold {f}: training -> held out" for f in folds_sorted],
                "held out, pooled",
                "against the strongest simple strategy",
                "NSGA-II minus this search",
                "cost",
            ],
            rows,
        )
    )
    four = ("nsga2", "random", "hill", "greedy")
    four_names = {
        "nsga2": "evolved",
        "random": "random search policy",
        "hill": "hill-climbing policy",
        "greedy": "greedy policy",
    }
    train_best = sum(
        min(four, key=lambda k: data["selection"][f]["chosen"][k]["rescored"]["worst-case failure"])
        == "nsga2"
        for f in folds_sorted
    )
    held_best = sum(
        min(four, key=lambda k: held["by_fold"][f][four_names[k]]["worst-case failure"]) == "nsga2"
        for f in folds_sorted
    )
    pooled_best = min(four, key=lambda k: pooled[four_names[k]]["worst-case failure"])
    w(
        f"\nOn the training tasks NSGA-II's policy has the lowest worst-case failure rate of the four searches in {train_best} of "
        f"{len(folds_sorted)} folds; on the held-out tasks it has the lowest in {held_best} of {len(folds_sorted)} folds, and "
        f"pooled the lowest is {SEARCH_NAMES[pooled_best]}'s. "
        + (
            "NSGA-II's lead on the training tasks carried over to the held-out tasks.\n"
            if pooled_best == "nsga2"
            else "NSGA-II's lead on the training tasks did not carry over to the held-out tasks. The differences between the "
            "searches' held-out results are small next to their intervals, so this says what happened in this experiment, "
            "not that one search is better.\n"
        )
    )

    w("## Does searching checks and recovery together matter? The ablations\n")
    rows = []
    for name in (
        "A1 checks first, recovery second",
        "A2 no learned risk model",
        "A3 mean failure",
        "A4 only what was measured",
    ):
        d = _diff(data, name, "strongest simple strategy")["worst-case failure"]
        e = _diff(data, name, "evolved")["worst-case failure"]
        rows.append(
            [
                f"{name[:2]}: {ABLATION_NAMES[name[:2]]}",
                _pct(pooled[name]["worst-case failure"]),
                f"{pooled[name]['cost']:.2f}",
                _interval(d),
                _interval(e),
            ]
        )
    w(
        _table(
            [
                "variant",
                "worst-case failure",
                "cost",
                "against the strongest simple strategy",
                "against the full evolved policy",
            ],
            rows,
        )
    )
    w("")

    w("## How close to knowing where the mistake is?\n")
    rows = []
    for name in (
        "evolved",
        "evolved, knowing the mistake step",
        "evolved, checks and rollback both know",
        "oracle rollback",
        "oracle checks and rollback",
    ):
        rows.append(
            [
                name,
                _pct(pooled[name]["worst-case failure"]),
                f"{pooled[name]['cost']:.2f}",
                f"{pooled[name]['harm']:.3f}",
            ]
        )
    w(_table(["policy", "worst-case failure", "cost", "harm"], rows))
    w(
        "\nThe oracle rows are not deployable: they know the mistake step (and, in the last two, stop exactly there).\n"
    )

    w("## Where does the gain come from: the checks or the recovery rule? (exploratory)\n")
    w(
        "Not part of the protocol. The evolved policy is a set of checks plus a recovery rule (which step to go back to, when to "
        "ask a person, what to do when the resumed run fails too). Crossing the evolved checks and the evolved recovery rule with "
        "the strongest simple strategy's, on the held-out tasks:\n"
    )
    rows = []
    for label, name in (
        ("strongest simple strategy (its recovery rule, no checks)", "strongest simple strategy"),
        (
            "its recovery rule plus the evolved checks",
            "strongest simple strategy plus the evolved checks",
        ),
        ("evolved recovery rule, no checks", "evolved without its checks"),
        ("evolved checks and evolved recovery rule", "evolved"),
    ):
        against = (
            ""
            if name == "strongest simple strategy"
            else _interval(
                (diff if name == "evolved" else _diff(data, name, "strongest simple strategy"))[
                    "worst-case failure"
                ]
            )
        )
        rows.append(
            [
                label,
                _pct(pooled[name]["worst-case failure"]),
                _pct(pooled[name]["mean failure"]),
                f"{pooled[name]['cost']:.2f}",
                f"{pooled[name]['harm']:.3f}",
                against,
            ]
        )
    w(
        _table(
            [
                "policy",
                "worst-case failure",
                "mean failure",
                "cost",
                "harm",
                "against the strongest simple strategy",
            ],
            rows,
        )
    )
    w("")
    w("### Which checks matter on which held-out task?\n")
    removal = held["check_removal"]

    def shift(r: Mapping[str, Any]) -> float:
        return float(
            r["without_check"]["worst-case failure"] - r["with_check"]["worst-case failure"]
        )

    lower = sum(shift(r) < -1e-9 for r in removal)
    higher = sum(shift(r) > 1e-9 for r in removal)
    w(
        f"Each check of each evolved policy was taken out on its own and the fold's held-out tasks were replayed: of the "
        f"{len(removal)} pairs of a check and a held-out task, {lower} have a lower worst-case failure rate without the check and "
        f"{higher} a higher one. The pairs that move by two points or more:\n"
    )
    big = sorted((r for r in removal if abs(shift(r)) >= 0.02), key=lambda r: -abs(shift(r)))[:14]
    if big:
        rows = [
            [
                r["fold"],
                r["task"],
                f"{r['check']} before {r['action']} when the risk is at least {r['risk_threshold']:.2f}",
                f"{_pct(r['with_check']['worst-case failure'])} -> {_pct(r['without_check']['worst-case failure'])}",
                f"{r['with_check']['cost']:.2f} -> {r['without_check']['cost']:.2f}",
            ]
            for r in big
        ]
        w(
            _table(
                [
                    "fold",
                    "held-out task",
                    "check",
                    "worst-case failure with -> without it",
                    "cost with -> without it",
                ],
                rows,
            )
        )
    else:
        w("No check moves a held-out task's worst-case failure rate by two points or more.")
    w("")

    w("## What if the risk model were worse?\n")
    rows = []
    for row in data["break_even"]["rows"]:
        d = row["against_strongest_simple"]["worst-case failure"]
        rows.append(
            [
                row["words"],
                f"{row['auc']:.3f}",
                _pct(row["evolved"]["worst-case failure"]),
                _pct(row["strongest_simple"]["worst-case failure"]),
                _interval(d),
            ]
        )
    w(
        "The chosen policies are kept as they are and the held-out tasks' risk scores are blended with position alone (AUC is of the scores on the held-out planted runs):\n"
    )
    w(_table(["scores", "AUC", "evolved", "strongest simple", "difference (95% interval)"], rows))
    w("")

    w("## A looser cost limit\n")
    rows = []
    for name in sorted(n for n in pooled if "cost up to" in n):
        d = _diff(data, name, "strongest simple strategy")["worst-case failure"]
        rows.append(
            [
                name.replace("evolved, ", ""),
                _pct(pooled[name]["worst-case failure"]),
                f"{pooled[name]['cost']:.2f}",
                _interval(d),
            ]
        )
    rows.insert(
        0,
        [
            "cost up to 1.00 x (the main test)",
            _pct(evolved["worst-case failure"]),
            f"{evolved['cost']:.2f}",
            _interval(diff["worst-case failure"]),
        ],
    )
    w(
        "The main test limits the chosen policy's cost to judge-guided rollback's. A sensitivity analysis, reported but not used for the test:\n"
    )
    w(
        _table(
            ["cost limit", "worst-case failure", "cost", "against the strongest simple strategy"],
            rows,
        )
    )
    w("")

    w("## By task and by kind of mistake\n")
    tasks = held["by_task"]
    rows = [
        [
            task,
            _pct(tasks["evolved"][task]["worst-case failure"]),
            _pct(tasks["strongest simple strategy"][task]["worst-case failure"]),
            _pct(tasks["judge-guided rollback"][task]["worst-case failure"]),
            _pct(tasks["restart"][task]["worst-case failure"]),
        ]
        for task in tasks["evolved"]
    ]
    w(
        _table(
            ["held-out task", "evolved", "strongest simple", "judge-guided rollback", "restart"],
            rows,
        )
    )
    w("")
    codes = held["by_fault_code"]
    rows = [
        [
            code,
            codes["evolved"][code]["runs"],
            _pct(codes["evolved"][code]["mean failure"]),
            _pct(codes["strongest simple strategy"][code]["mean failure"]),
            _pct(codes["judge-guided rollback"][code]["mean failure"]),
        ]
        for code in codes["evolved"]
    ]
    w("Failure rate of the planted runs of each fault code (given that a mistake was planted):\n")
    w(_table(["fault code", "runs", "evolved", "strongest simple", "judge-guided rollback"], rows))
    w("")

    w("## Does the answer depend on what was assumed? (exploratory)\n")
    w(
        "Not part of the protocol. The 200 held-out futures are split into the lowest, middle and highest third of each assumed or "
        "sampled quantity; each cell is the worst-case failure rate of the evolved policy minus the strongest simple strategy's in "
        "that third of the futures (negative: the evolved policy is better). Point estimates only.\n"
    )
    rows = []
    for block in held["by_assumption"].values():
        cells = []
        for label in ("lowest third", "middle third", "highest third"):
            third = block["thirds"][label]
            diff_third = third["evolved minus strongest simple"]["worst-case failure"]
            cells.append(
                f"{_signed(diff_third)} ({third['range'][0]:.2f} to {third['range'][1]:.2f})"
            )
        rows.append([block["words"], *cells])
    w(_table(["quantity", "lowest third (range)", "middle third", "highest third"], rows))
    w("")

    w("## The predictions made in advance\n")
    rows = [[p["number"], p["claim"], p["outcome"], p["verdict"]] for p in data["predictions"]]
    w(_table(["#", "prediction", "what happened", ""], rows))
    w("")

    w("## What this rests on, and what it does not show\n")
    sel1 = data["selection"][sorted(data["selection"], key=int)[0]]
    share = sel1["recorded_share_of_lookups"]
    w(
        "- **Assumed, not measured:** how often a second-model check catches a harmful step (50 to 95%) or raises a false alarm "
        "(1 to 10%), how often an LLM judge names the mistake step exactly (35 to 65%), how often the task check misses a failure "
        "(0 to 10%) and how often a person resolves a case (70 to 100%). No second-model check or judge was run on these data. "
        "The A4 row and the oracle rows show how much of the result depends on them.\n"
        f"- **Recorded versus filled in:** a resume that was recorded is replayed as recorded; where none was recorded the scenario's "
        f"pooled rate is used. In fold 1 the share of lookups with a recorded sample was {share['search']:.0%} (search), "
        f"{share['rescore']:.0%} (re-scoring) and {share['test']:.0%} (held-out).\n"
        "- **Ten tasks, not twelve:** `bug_triage` and `inventory_reorder` never succeed, so they have no planted mistakes. "
        "The intervals are wide because a policy is judged on ten tasks and on runs that share parent runs.\n"
        "- **Natural failures** (clean runs that fail by themselves) are not in this analysis.\n"
        "- **One lab, one model:** Qwen3-8B on twelve synthetic tasks; nothing here says the policies transfer to other agents.\n"
    )
    return "\n".join(out) + "\n"


def write_fronts(paths: Paths, target: Path) -> int:
    runs = load_runs(paths)
    count = 0
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fold", "kind", "run", "worst_case_failure", "cost", "harm"])
        for (fold, kind), group in sorted(runs.items()):
            for stored in sorted(group, key=lambda r: r.job.run):
                for row in stored.objectives:
                    writer.writerow([fold, kind, stored.job.run, *(f"{x:.6f}" for x in row)])
                    count += 1
    return count


def write_outputs(
    results: Mapping[str, Any], paths: Paths, target: Path | None = None
) -> list[Path]:
    """Write the results file, the report, the fronts and the chosen policies (next to the runs unless ``target`` says where)."""
    out = target or paths.out
    out.mkdir(parents=True, exist_ok=True)
    data = plain(results)
    files = [
        out / "policy-results.json",
        out / "policy-report.md",
        out / "fronts.csv",
        out / "chosen-policies.json",
    ]
    files[0].write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    files[1].write_text(render_report(data), encoding="utf-8")
    write_fronts(paths, files[2])
    chosen = {
        fold: {
            "held_out_tasks": sel["held_out_tasks"],
            "evolved": sel["chosen"]["nsga2"],
            "strongest_simple": sel["strongest_simple"],
            "held_out": data["held_out"]["by_fold"][fold],
        }
        for fold, sel in data["selection"].items()
    }
    files[3].write_text(json.dumps(chosen, indent=1) + "\n", encoding="utf-8")
    return files
