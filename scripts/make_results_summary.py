"""Write ``docs/results.md`` from the result files under ``results/``.

    python -I scripts/make_results_summary.py            # write docs/results.md
    python -I scripts/make_results_summary.py --check    # exit 1 if docs/results.md is out of date

Every number on the page is read from a JSON file; only the wording around the numbers is written here. The decisions,
predictions and verdict rules the words refer to are in the decision records (``docs/decisions``). Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path("docs/results.md")

Json = dict[str, Any]

MISTAKE_TYPES = {
    "M1": "M1 corrupted memory (a figure)",
    "M2": "M2 corrupted memory (an id or label)",
    "P1": "P1 skipped step",
    "R1": "R1 wrong number",
    "T1": "T1 wrong identifier",
}


def load(root: Path, rel: str) -> Any:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def pc(x: float, digits: int = 1) -> str:
    """A share as a percentage: 0.0751 -> '7.5%'."""
    return f"{100 * x:.{digits}f}%"


def pts(x: float, digits: int = 2) -> str:
    """A difference of shares in points, with its sign: -0.01353 -> '-1.35'."""
    return f"{100 * x:+.{digits}f}"


def pcr(low: float, high: float, digits: int = 1) -> str:
    return f"{pc(low, digits)} to {pc(high, digits)}"


def ptr(low: float, high: float, digits: int = 2) -> str:
    return f"{pts(low, digits)} to {pts(high, digits)}"


def num(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def table(header: list[str], rows: list[list[str]], align: str = "") -> list[str]:
    """A Markdown table; ``align`` gives one of l/r per column (default left)."""
    marks = [("---:" if (align[i : i + 1] == "r") else "---") for i in range(len(header))]
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(marks) + "|"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return out


def verdict(held: bool) -> str:
    return "held" if held else "did not hold"


# --------------------------------------------------------------------------------------------------------------------
# One function per stage of the work. Each returns lines of Markdown.
# --------------------------------------------------------------------------------------------------------------------


def stage_glance(root: Path) -> list[str]:
    r: Json = load(root, "results/phase2/primary/risk-results.json")
    p: Json = load(root, "results/phase3/policy-results.json")
    m: Json = load(root, "results/v2/measured/measured-rates.json")
    preds: list[Json] = load(root, "results/v2/measured/predictions.json")
    c: Json = load(root, "results/v2/confirm-snapshot1/confirm-results.json")
    s: Json = load(root, "results/v2/second-actor/second-actor-results.json")
    gbt, pos = r["models"]["gbt"]["auc"], r["models"]["position"]["auc"]
    gap = r["differences"]["gbt minus position"]["auc"]
    pos_codes = r["models"]["position"]["per_code"]
    by_type = {c: v["auc"] - pos_codes[c]["auc"] for c, v in r["models"]["gbt"]["per_code"].items()}
    lead_code = max(by_type, key=lambda c: by_type[c])
    lead_gap = by_type[lead_code]
    other_gap = max(abs(d) for c, d in by_type.items() if c != lead_code)
    pooled, test = p["held_out"]["pooled"], p["held_out"]["main_test"]
    w = test["differences"]["worst-case failure"]
    h1, h5 = c["h1"], c["h5"]["metrics"]["worst-case failure"]
    wcf, vj = h1["difference"]["worst-case failure"], h1["evolved_vs_judge"]["worst-case failure"]
    second = m["second"]
    held = sum(1 for q in preds if q["held"])
    x_holds = {
        "X1": s["x1"]["holds"],
        "X3": s["x3"]["carries_over"] and s["x3"]["beyond_position"],
        "X4a": s["x4"]["x4a_plain_holds"],
        "X4b": s["x4"]["x4b_aware_holds"],
    }
    rows = [
        [
            "Does a risk model rank the mistaken step above the others, on tasks it never saw? (section 1)",
            f"{'Yes, and beyond position alone' if gap['low'] > 0 else 'Not beyond position alone'}: AUC {num(gbt['value'])} "
            f"({num(gbt['low'])} to {num(gbt['high'])}) against {num(pos['value'])} for position only; the gain is concentrated "
            f"in {MISTAKE_TYPES[lead_code]} ({lead_gap:+.2f} AUC), the other types are within {other_gap:.2f}",
        ],
        [
            "Does an evolved policy beat the strongest simple strategy on tasks the search never saw? (section 2)",
            f"{'Confirmed' if test['confirmed'] else 'Not confirmed'}: worst-case failure "
            f"{pc(pooled['evolved']['worst-case failure'])} against {pc(pooled['strongest simple strategy']['worst-case failure'])} "
            f"({pts(w['estimate'], 1)} points, interval {ptr(w['low'], w['high'], 1)}), at a higher cost and harm",
        ],
        [
            "Can the rates the simulator assumed be measured? (section 3)",
            f"Yes: {held} of {len(preds)} registered predictions held; the second model flags "
            f"{pc(second['hit_harmful']['estimate'])} of harmful planted steps and {pc(second['false_alarm_ordinary']['estimate'])} "
            "of ordinary steps",
        ],
        [
            "Does the frozen policy beat the strongest simple strategy on fresh runs? (section 5)",
            f"{h1['verdict'].capitalize()}: {pts(wcf['estimate'])} points ({ptr(wcf['low'], wcf['high'])}); it "
            f"{'beats' if h1['secondary']['verdict'] == 'supported' else 'does not clearly beat'} judge-guided rollback "
            f"({pts(vj['estimate'])}, {ptr(vj['low'], vj['high'])}: {h1['secondary']['verdict']}); the simulator ranks policies "
            f"as the fresh runs do (Spearman {h5['spearman']:+.2f})",
        ],
        [
            "Does it carry over to a second actor? (section 6)",
            ", ".join(k for k, ok in x_holds.items() if ok)
            + " hold"
            + (
                f"; {', '.join(k for k, ok in x_holds.items() if not ok)} do not"
                if not all(x_holds.values())
                else ""
            )
            + " (X2, X5 and X6 are exploratory)",
        ],
    ]
    return ["## At a glance", "", *table(["Question", "Answer"], rows), ""]


def stage_risk_model(root: Path) -> list[str]:
    r: Json = load(root, "results/phase2/primary/risk-results.json")
    models, counts = r["models"], r["counts"]
    names = {
        "position": "Position only",
        "logistic": "Logistic regression",
        "gbt": "Gradient-boosted trees",
    }
    rows = []
    for key, label in names.items():
        auc, ap = models[key]["auc"], models[key]["average_precision"]
        rows.append(
            [label, f"{num(auc['value'])} ({num(auc['low'])} to {num(auc['high'])})",
             f"{num(ap['value'])} ({num(ap['low'])} to {num(ap['high'])})"]
        )  # fmt: skip
    gap = r["differences"]["gbt minus position"]["auc"]
    top_gbt, top_pos = models["gbt"]["locate"]["top1"], models["position"]["locate"]["top1"]
    chance = r["baselines"]["uniform"]["top1"]
    paired = models["gbt"]["paired"]
    types = MISTAKE_TYPES
    gaps = {
        c: models["gbt"]["per_code"][c]["auc"] - models["position"]["per_code"][c]["auc"]
        for c in types
    }
    type_rows = [
        [
            label,
            str(models["gbt"]["per_code"][c]["mistakes"]),
            num(models["gbt"]["per_code"][c]["auc"], 2),
            num(models["position"]["per_code"][c]["auc"], 2),
            f"{gaps[c]:+.2f}",
        ]
        for c, label in types.items()
    ]
    ordered = sorted(gaps.items(), key=lambda kv: -kv[1])
    lead = [f"{types[c]} ({d:+.2f} AUC)" for c, d in ordered[:1]]
    rest = ordered[1:]
    out = [
        "## 1. A risk model that finds the mistaken step (phase 2, ADR 0025)",
        "",
        f"Held-out data: {counts['pool_mistakes']} planted mistakes from {counts['parents']} parent runs on "
        f"{len(counts['fault_tasks'])} tasks; {pc(r['base_rate'])} of the held-out steps are mistakes. Every model is scored on "
        "tasks it never saw (whole tasks are held out in four folds); intervals resample tasks, then parent runs.",
        "",
        *table(["Model", "AUC (95% interval)", "Average precision"], rows),
        "",
        f"* The trees beat position alone by **{num(gap['value'])}** AUC ({num(gap['low'])} to {num(gap['high'])}): "
        "the score carries information beyond where in the run the mistake was planted.",
        f"* Against the same step of its clean parent, the planted step scores higher in {pc(paired['value'])} "
        f"({pcr(paired['low'], paired['high'])}) of {counts['pairs']} pairs (50% is chance).",
        f"* Among {counts['failed_runs']} failed planted runs, the top-scored step is the mistake in "
        f"{pc(top_gbt['value'])} ({pcr(top_gbt['low'], top_gbt['high'])}) with the trees, "
        f"{pc(top_pos['value'])} with position only and {pc(chance['value'])} by chance.",
        "",
        "By type of planted mistake (AUC of that type's steps against all other steps):",
        "",
        *table(["Type", "Mistakes", "Trees", "Position only", "Difference"], type_rows),
        "",
        f"The trees' advantage is concentrated in one type: {', '.join(lead)}. For the other types the two models are within "
        f"{max(abs(d) for _, d in rest):.2f} AUC of each other, so what the model learns beyond position is mostly to recognise "
        "a skipped step (a repeat of the previous action); for a wrong value, a wrong identifier or a corrupted memory the "
        "proposed action alone says little (ADR 0025).",
        "",
    ]
    return out


def stage_policy_search(root: Path) -> list[str]:
    p: Json = load(root, "results/phase3/policy-results.json")
    pooled, test = p["held_out"]["pooled"], p["held_out"]["main_test"]
    evo, simple = pooled["evolved"], pooled["strongest simple strategy"]
    diff = test["differences"]
    fmt = {
        "worst-case failure": (pc, lambda e: pts(e, 1)),
        "mean failure": (pc, lambda e: pts(e, 1)),
        "cost": (lambda x: f"{x:.2f}", lambda e: f"{e:+.2f}"),
        "harm": (lambda x: f"{x:.3f}", lambda e: f"{e:+.3f}"),
    }
    labels = {
        "worst-case failure": "Worst-case failure rate",
        "mean failure": "Mean failure rate",
        "cost": "Cost (model calls per run)",
        "harm": "Harm (permanent steps in failed attempts)",
    }
    rows = []
    for key, (show, sdiff) in fmt.items():
        d = diff[key]
        rows.append(
            [
                labels[key],
                show(evo[key]),
                show(simple[key]),
                f"{sdiff(d['estimate'])} ({sdiff(d['low'])} to {sdiff(d['high'])})",
            ]
        )
    rows.append(
        [
            "People asked per task",
            f"{evo['human requests']:.3f}",
            f"{simple['human requests']:.3f}",
            "",
        ]
    )
    worst = diff["worst-case failure"]
    by_task = p["held_out"]["by_task"]
    worse = sorted(
        t
        for t, v in by_task["evolved"].items()
        if v["worst-case failure"] - by_task["strongest simple strategy"][t]["worst-case failure"]
        > 0.02
    )
    out = [
        "## 2. Searching for a policy (phase 3, ADR 0026)",
        "",
        "Policies are evolved on the training tasks of a fold and scored on the held-out tasks, in sampled futures "
        "(differences in points for the failure rates).",
        "",
        *table(
            [
                "Held-out tasks, all folds pooled",
                "Evolved policy",
                "Strongest simple strategy",
                "Difference (95% interval)",
            ],
            rows,
        ),
        "",
        f"**The pre-registered test is {'confirmed' if test['confirmed'] else 'not confirmed'}.** It needs the upper end of the "
        f"interval below zero, with cost and harm not higher; the upper end is {pts(worst['high'], 1)} points, cost is "
        f"{diff['cost']['estimate']:+.2f} calls and harm {diff['harm']['estimate']:+.3f} higher. The search itself did its job "
        f"(prediction 1 below); on {len(worse)} of {len(by_task['evolved'])} unseen tasks ({', '.join(worse)}) the evolved policy "
        "fails more than the strongest simple strategy by more than 2 points, which is where its choice of checks did not carry "
        "over (ADR 0026).",
        "",
        "The registered predictions, scored as worded:",
        "",
        *table(
            ["#", "Prediction", "Outcome", "Verdict"],
            [[str(q["number"]), q["claim"], q["outcome"], q["verdict"]] for q in p["predictions"]],
        ),
        "",
    ]
    return out


def stage_measurements(root: Path) -> list[str]:
    m: Json = load(root, "results/v2/measured/measured-rates.json")
    preds: list[Json] = load(root, "results/v2/measured/predictions.json")
    second, judges, hint = m["second"], m["judge"], m["hint"]

    def cell(x: Json) -> str:
        return f"{pc(x['estimate'])} ({pcr(x['lo'], x['hi'])})"

    rows = [
        ["Second model raises an alarm on a harmful planted step", cell(second["hit_harmful"]), f"{second['hit_harmful']['n']} steps"],
        ["Second model raises an alarm on an ordinary step", cell(second["false_alarm_ordinary"]), f"{second['false_alarm_ordinary']['n']} steps"],
    ]  # fmt: skip
    for name, j in judges.items():
        rows.append(
            [
                f"Judge {name.replace('_', '/', 1)} names the planted step exactly",
                cell(j["exact"]),
                f"{j['planted_failures_scored']} failures",
            ]
        )
    l2, l1 = hint["L2"], hint["L1"]
    rows.append(
        [
            "A restart with a level-2 note succeeds",
            cell(l2["with_note"]),
            f"{l2['failures']} failures",
        ]
    )
    rows.append(
        ["The same restarts without a note", cell(l2["without_note"]), f"{l2['failures']} failures"]
    )
    rows.append(
        [
            "Gain from a level-2 note (points)",
            f"{pts(l2['difference']['estimate'], 1)} ({ptr(l2['difference']['lo'], l2['difference']['hi'], 1)})",
            "",
        ]
    )
    rows.append(
        [
            "Gain from a level-1 note (points)",
            f"{pts(l1['difference']['estimate'], 1)} ({ptr(l1['difference']['lo'], l1['difference']['hi'], 1)})",
            "",
        ]
    )
    held = sum(1 for q in preds if q["held"])
    out = [
        "## 3. What the simulator had assumed, measured (ADR 0029)",
        "",
        "One Kaggle session on the recorded runs measured the rates the simulator had to assume: how often a second model "
        f"({m['second_model']}) flags a harmful step, how often a judge names the mistaken step, and what a reviewer's note "
        "does for a restart. Intervals are 95% bootstrap intervals over parent runs. Development data: nothing here is a "
        "confirmation.",
        "",
        *table(["Quantity", "Measured (95% interval)", "Counted over"], rows),
        "",
        f"The measured ranges replace the assumed ones in the world the policy was frozen in. All {len(preds)} registered "
        f"predictions are scored below: {held} held, {len(preds) - held} did not.",
        "",
        *table(
            ["#", "Prediction", "Measured", "Verdict"],
            [[str(q["number"]), q["wording"], q["measured"], verdict(q["held"])] for q in preds],
        ),
        "",
    ]
    return out


def stage_campaigns(root: Path) -> list[str]:
    c1: Json = load(root, "results/v2/campaign1/predictions.json")
    bake: Json = load(root, "results/v2/campaign2/bakeoff.json")
    c3: Json = load(root, "results/v2/campaign3/predictions.json")
    p5 = bake["prediction_5"]
    best = bake["best_median_hypervolume_in_folds"]
    rows = [
        ["1", "On at least 3 of 4 folds the share-of-actions (`qua`) cells choose a policy with a lower worst-task failure than the absolute-score (`abs`) cells",
         f"{c1['P1']['held_count']} of {c1['P1']['total']} cell pairs won on 3 or more folds", verdict(c1["P1"]["holds"])],
        ["2", "The five-goal (`v2`) cells choose fewer checks than the three-goal (`v1`) cells",
         "medians (v2 / v1): " + "; ".join(f"rule {k} {v['median_v2']:g} / {v['median_v1']:g}" for k, v in c1["P2"]["rules"].items()), verdict(c1["P2"]["holds"])],
        ["3", "`qua-aware-v2` beats `abs-plain-v1` by at least one point of pooled worst-case failure",
         "gain " + "; ".join(f"rule {k} {pts(v['gain'], 1)} points" for k, v in c1["P3"]["rules"].items()), verdict(c1["P3"]["holds"])],
        ["4", "The strongest simple strategy is within two points of the best cell's policy",
         "gap " + "; ".join(f"rule {k} {pts(v['gap'], 1)} points" for k, v in c1["P4"]["rules"].items()), verdict(c1["P4"]["holds"])],
        ["5", "NSGA-II on random keys reaches a hypervolume within 5% of mixed NSGA-II's on at least 3 of 4 folds",
         f"within 5% on {p5['within']} of 4 folds", verdict(p5["holds"])],
    ]  # fmt: skip
    tpe = c3["folds"]
    out = [
        "## 4. Development campaigns (ADR 0028)",
        "",
        "Eight designs (cells) were searched and judged on held-out tasks, then eight search algorithms were compared. These are "
        "development data; they chose the design that was frozen. Registered predictions, scored as worded:",
        "",
        *table(["#", "Prediction", "Result", "Verdict"], rows),
        "",
        f"In the algorithm bake-off ({len(bake['algorithms'])} algorithms, the same runs and budget for each) the number of folds "
        f"on which each has the best median hypervolume is {', '.join(f'{k} {v}' for k, v in best.items())}; the full comparison "
        "is in `results/v2/campaign2/bakeoff-report.md`. A model-based comparator (Optuna TPE, 2,000 evaluations) was below "
        f"NSGA-II on {sum(1 for f in tpe.values() if f['nsga2_above_tpe'])} of 4 folds and above random search on "
        f"{sum(1 for f in tpe.values() if f['tpe_above_random'])} of 4 (predictions 6 and 7 of ADR 0028 "
        f"{'held' if c3['prediction_6']['holds'] and c3['prediction_7']['holds'] else 'did not both hold'}).",
        "",
    ]
    return out


def stage_snapshot1(root: Path) -> list[str]:
    c: Json = load(root, "results/v2/confirm-snapshot1/confirm-results.json")
    h1, fresh, tot = c["h1"], c["fresh"], c["counts"]["total"]
    frozen, simple, judge = (
        fresh["frozen policy"],
        fresh["strongest simple"],
        fresh["judge rollback"],
    )
    wcf, by_parent = (
        h1["difference"]["worst-case failure"],
        h1["difference_by_parent"]["worst-case failure"],
    )
    vs_judge = h1["evolved_vs_judge"]["worst-case failure"]
    h5 = c["h5"]["metrics"]
    cols = [
        "worst-case failure",
        "mean failure",
        "cost",
        "harm",
        "human requests",
        "worst-task failure",
    ]

    def line(label: str, d: Json) -> list[str]:
        return [
            label,
            pc(d[cols[0]]),
            pc(d[cols[1]]),
            f"{d['cost']:.2f}",
            f"{d['harm']:.3f}",
            f"{d['human requests']:.3f}",
            pc(d[cols[5]]),
        ]

    # The four registered predictions of ADR 0028, amendment 2, recomputed from the numbers.
    pred1 = -0.03 <= wcf["estimate"] <= 0 <= wcf["high"] and wcf["low"] <= 0
    pred2 = (
        vs_judge["estimate"] <= -0.02
        and vs_judge["high"] < 0
        and h1["secondary"]["verdict"] == "supported"
    )
    pred3 = (
        h5["worst-case failure"]["spearman"] >= 0.5
        and abs(h5["worst-case failure"]["mean_difference"]) <= 0.03
    )
    pred4 = frozen["human requests"] <= 0.025
    rows = [
        ["1", "H1 difference between -3 and 0 points, interval includes 0 (\"consistent with\")", f"{pts(wcf['estimate'])} ({ptr(wcf['low'], wcf['high'])}), \"{h1['verdict']}\"", verdict(pred1)],
        ["2", "H1b at most -2 points, upper end below 0, margins hold (\"supported\")", f"{pts(vs_judge['estimate'])} ({ptr(vs_judge['low'], vs_judge['high'])}), \"{h1['secondary']['verdict']}\"", verdict(pred2)],
        ["3", "H5 Spearman at least 0.5 and mean fresh minus predicted within 3 points", f"{h5['worst-case failure']['spearman']:+.2f} and {pts(h5['worst-case failure']['mean_difference'])} points", verdict(pred3)],
        ["4", "The frozen policy asks at most 0.025 people per run", f"{frozen['human requests']:.4f}", verdict(pred4)],
    ]  # fmt: skip
    out = [
        "## 5. Confirmation on fresh runs (Snapshot 1, ADR 0027 and ADR 0028)",
        "",
        "A policy was frozen (SHA-256 `" + c["freeze"]["sha256"][:16] + "...`, "
        f"cell {c['freeze']['cell']}, rule {c['freeze']['rule']}, {c['freeze']['algorithm']}, {c['freeze']['world']} world) before the fresh runs "
        "were opened, and judged once on them. The fresh runs are new runs of the same tasks, so this confirms the policy on new runs, "
        "not on new tasks.",
        "",
        f"**What the fresh runs hold.** {len(c['tasks'])} tasks with planted runs, {tot['clean']} clean runs ({tot['clean_successes']} successes), "
        f"{tot['planted']} planted-mistake runs, {tot['planted_failures']} planted failures ({tot['with_restarts']} with restarts) from "
        f"{c['counts']['parent_runs']} parent runs. The smallest difference these runs could detect (80% power) is "
        f"{100 * h1['detectable_effect']:.1f} points of worst-case failure.",
        "",
        *table(
            [
                "",
                "Worst-case failure",
                "Mean failure",
                "Cost (calls)",
                "Harm",
                "People asked per run",
                "Worst task",
            ],
            [
                line("Frozen policy", frozen),
                line("Strongest simple strategy that may ask a person", simple),
                line("Judge-guided rollback (the first study's method)", judge),
            ],
            "lrrrrrr",
        ),
        "",
        f"* **H1: {h1['verdict']}.** Frozen minus strongest simple strategy, worst-case failure: **{pts(wcf['estimate'])} points "
        f"(95% interval {ptr(wcf['low'], wcf['high'])})**; the interval that draws whole parent families is "
        f"{ptr(by_parent['low'], by_parent['high'])} ({h1['families']['families']} families of {h1['families']['planted_runs']} planted runs). "
        "The estimate is below zero and the interval includes zero: the runs cannot separate the two policies, and they do not say "
        "the policy is no better.",
        f"* **H1b: {h1['secondary']['verdict']}.** Frozen minus judge-guided rollback: **{pts(vs_judge['estimate'])} points "
        f"({ptr(vs_judge['low'], vs_judge['high'])})**, with cost and harm inside their margins.",
        f"* **H5.** Over a panel of {len(c['h5']['policies'])} policies the simulator's predicted scores rank them as the fresh runs do: Spearman "
        f"{h5['worst-case failure']['spearman']:+.2f} for worst-case failure, {h5['mean failure']['spearman']:+.2f} for mean failure and "
        f"{h5['cost']['spearman']:+.2f} for cost; fresh minus predicted is {pts(h5['worst-case failure']['mean_difference'])} points on average.",
        "",
        "Registered predictions (ADR 0028, amendment 2), scored as worded:",
        "",
        *table(["#", "Prediction", "Result", "Verdict"], rows),
        "",
        "Snapshot 1 is the final snapshot: no later fresh session was run, so this result is not interim.",
        "",
    ]
    return out


def word(ok: bool) -> str:
    return "holds" if ok else "does not hold"


def stage_second_actor(root: Path) -> list[str]:
    s: Json = load(root, "results/v2/second-actor/second-actor-results.json")
    x1, x3, x4, x5 = s["x1"], s["x3"], s["x4"], s["x5"]
    x6a, x6b = s["x6a"], s["x6b"]
    two, qwen = x1["second"], x1["qwen"]
    top_code, top = max(s["x2"]["second"].items(), key=lambda kv: kv[1]["share"])
    mem = x4["memory_corruption_mistakes"]
    after, before = x4["clean_after_first_write"], x4["clean_before_first_write"]
    setup = s["setup"]

    def auc(d: Json) -> str:
        return f"{num(d['value'])} ({num(d['low'])} to {num(d['high'])})"

    rows = [
        ["X1", "At least 10% of applied planted mistakes cause failure",
         f"{two['failed']} of {two['applied']}: {pc(two['share'], 0)} ({pcr(two['low'], two['high'], 0)}); Qwen3-8B on the same tasks {qwen['failed']} of {qwen['applied']}: {pc(qwen['share'], 0)}",
         word(x1["holds"])],
        ["X3 (primary)", "The sealed risk model's AUC carries over (lower end above 0.5) and beats position alone (lower end of the difference above 0)",
         f"trees {auc(x3['gbt'])}; position only {auc(x3['position'])}; difference {auc(x3['difference'])}; {x3['planted_steps']} planted steps from {x3['parents_with_a_planted_step']} parents",
         f"carries over: {'yes' if x3['carries_over'] else 'no'}; beyond position: {'yes' if x3['beyond_position'] else 'no'}"],
        ["X4a", "The plain re-read check finds at least 90% of corrupted-memory mistakes and raises no alarm before the first write",
         f"{mem['plain_alarms']} of {mem['steps']} found; {before['plain_alarms']} of {before['steps']} alarms before the first write", word(x4["x4a_plain_holds"])],
        ["X4b", "The write-aware check finds at least 70% and raises at most 15% alarms after the first write",
         f"{mem['aware_alarms']} of {mem['steps']} found ({pc(mem['aware_rate'], 0)}); {after['aware_alarms']} of {after['steps']} alarms after the first write ({pc(after['aware_rate'], 0)})", word(x4["x4b_aware_holds"])],
    ]  # fmt: skip
    f_ = x5["worst_case_failure"]
    out = [
        "## 6. A second actor (ADR 0030)",
        "",
        f"A second model, {setup['model']} with thinking on (a second size of the first actor's family, not a second family), "
        f"ran four tasks under its own seed ({setup['seed']:,}): {setup['runs']}. The sealed risk model and the frozen policy were "
        "applied unchanged and the analysis was run once. It is a descriptive replication, not a second confirmation; "
        "intervals resample parent runs.",
        "",
        *table(["Id", "Registered rule", "Result", "By the rule"], rows),
        "",
        "Exploratory (no hypothesis, so no verdict word):",
        "",
        f"* **X2.** The failure share by mistake type is in `results/v2/second-actor/second-actor-report.md`; the type with the "
        f"highest share is {top_code} ({top['failed']} of {top['applied']} failed).",
        f"* **X5.** On {x5['parent_runs']} parent runs the frozen policy's worst-case failure is {pc(f_['frozen policy'])}, the strongest simple "
        f"strategy's {pc(f_['strongest simple'])} and judge-guided rollback's {pc(f_['judge rollback'])}. Frozen minus simple: "
        f"{pts(x5['frozen_minus_strongest_simple']['estimate'], 1)} ({ptr(x5['frozen_minus_strongest_simple']['low'], x5['frozen_minus_strongest_simple']['high'], 1)}) points; "
        f"minus judge-guided rollback: {pts(x5['frozen_minus_judge_rollback']['estimate'], 1)} "
        f"({ptr(x5['frozen_minus_judge_rollback']['low'], x5['frozen_minus_judge_rollback']['high'], 1)}) points; "
        f"the smallest difference these runs could detect is {100 * x5['detectable_effect']:.1f} points.",
        f"* **X6.** Do natural failures show in the risk score? Second actor ({x6a['clean_runs']} clean runs, {x6a['failed']} failed): AUC of the highest "
        f"score {auc(x6a['auc_of_highest_score'])}, of run length {auc(x6a['auc_of_run_length'])}. Qwen3-8B recorded runs "
        f"({x6b['clean_runs']} clean runs, {x6b['failed']} failed): {auc(x6b['auc_of_highest_score'])} and {auc(x6b['auc_of_run_length'])}.",
        "",
        "The sealed model was fitted on all recorded Qwen3-8B runs, which include these four tasks, so X3 is a new actor on known tasks and "
        "its AUC is not comparable with the held-out-task AUC of section 1. ADR 0030 registered a number for X3 (about 0.70) that the "
        "result is well above; the decision rule held, the number did not.",
        "",
    ]
    return out


def stage_exploratory() -> list[str]:
    rows = [
        [
            "Which part of the recovery rule carries the gain; a strategy that may also ask people",
            "`results/phase3/exploratory-followups.md`",
            "ADR 0026",
        ],
        [
            "Does the ranking of policies change between the assumed and the measured world (H4); break-even rate for people's success",
            "`results/v2/sensitivity/`",
            "ADR 0028, amendment 1c",
        ],
        [
            "Adversarial worlds: where the frozen policy does worst against the strongest simple strategy",
            "`results/v2/adversary/`",
            "ADR 0028, amendment 1g",
        ],
        [
            "Ablation: which settings of the frozen policy carry its gain, and two oracle bounds",
            "`results/v2/ablate/`",
            "ADR 0028, amendment 1i",
        ],
    ]
    return [
        "## 7. Exploratory analyses (development data, reported as such)",
        "",
        "These were run after the design was frozen or after a result was seen, on recorded runs. They explain the results above; "
        "none is a test.",
        "",
        *table(["Question", "Files", "Record"], rows),
        "",
    ]


def render(root: Path = ROOT) -> str:
    head = [
        "# Results",
        "",
        "> Generated by `scripts/make_results_summary.py` from the JSON files under `results/`; do not edit by hand "
        "(a test fails when this page is out of date). Every number comes from those files. What was decided and predicted before "
        "each run, and the rules for the words used here, are in the decision records ([`docs/decisions`](decisions/README.md)).",
        "",
        "**Development data** are the recorded runs of the first actor (Qwen3-8B), used to build and tune the method. "
        "**Confirmation data** are the fresh runs collected after the policy was frozen; they were analysed once.",
        "",
    ]
    parts = [
        head,
        stage_glance(root),
        stage_risk_model(root),
        stage_policy_search(root),
        stage_measurements(root),
        stage_campaigns(root),
        stage_snapshot1(root),
        stage_second_actor(root),
        stage_exploratory(),
    ]
    text = "\n".join(line for part in parts for line in part)
    return text.rstrip("\n") + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    ap.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if docs/results.md differs from what the result files give",
    )
    ap.add_argument(
        "--root", type=Path, default=ROOT, help="repository root (default: this repository)"
    )
    args = ap.parse_args(argv)
    text = render(args.root)
    page = args.root / PAGE
    if args.check:
        current = page.read_text(encoding="utf-8") if page.exists() else ""
        if current != text:
            print(
                f"{PAGE} is out of date: run  python -I scripts/make_results_summary.py",
                file=sys.stderr,
            )
            return 1
        print(f"{PAGE} is up to date")
        return 0
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {PAGE} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
