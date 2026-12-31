"""X1 to X6 of ADR 0030 (with Amendment 1), assembled once from the files that `second_actor_confirm.sh` builds. Nothing here is tuned:
every threshold, pool and interval is the one the record fixed before the first second-actor run.

    python -I scripts/second_actor_report.py --store STORE --steps STEPS.csv --scores SCORES.csv --aware AWARE.csv
        --qwen-store FROZEN --qwen-steps STEPS.csv --qwen-aware AWARE.csv --out DIR
        [--confirm CONFIRM.json] [--x6a A.json] [--x6b B.json]

Writes DIR/second-actor-results.json and DIR/second-actor-report.md.

* X1, X2: planted-mistake runs that were applied, read from the store (the second actor's and, for comparison, Qwen's on the same tasks).
* X3: the sealed risk model's AUC on the second actor's steps (ADR 0025's pool and label), with the position-only model as the yardstick.
* X4a, X4b: the plain and the write-aware re-read check on memory-corruption mistakes, and on clean steps before and after the first write.
* X5 (exploratory): the confirmation's numbers for the frozen policy, from `farevo confirm`; no verdict word is quoted.
* X6 (exploratory): the natural-failure check (`natural_failure_check.py`), the second actor's runs and the recorded Qwen runs.

Intervals: 95% percentile intervals from 2,000 draws that resample parent runs with replacement (one level), seed 6,000,017.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np

from farevo.risk import Dataset
from farevo.riskeval import Resampler, auc, wilson
from farevo.steptable import StepTable, read_csv

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

SEED = 6_000_017
DRAWS = 2000
X1_BAR = (
    0.10  # the engine's model-gate bar: planted mistakes cause failure in at least 10% of the runs
)
X4A_HIT, X4B_HIT, X4B_AFTER = 0.90, 0.70, 0.15  # Amendment 1
TOO_FEW_TYPE, TOO_FEW_MEMORY = 5, 10
QWEN_X3 = "Qwen: trees AUC 0.804 (0.751 to 0.854), position only 0.685 (0.644 to 0.729), difference +0.119 (ADR 0025, held-out tasks)"
CODES = ("R1", "T1", "P1", "M1", "M2")


def number(x: float) -> float | None:
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else float(x)


def fmt(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{x:.{digits}f}"


def pct(x: float | None) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{100 * x:.0f}%"


# -- X1 and X2 ------------------------------------------------------------------------------------------------------
def applied_faults(store: Path) -> list[dict[str, Any]]:
    """Every planted-mistake run where the mistake was applied: its parent, task, type and whether it failed."""
    db = sqlite3.connect(f"file:{store.as_posix()}?mode=ro", uri=True)
    try:
        return [
            {"parent": parent, "task": task, "code": code, "failed": not success}
            for parent, task, code, success in db.execute(
                "select r.parent_run_id, r.task_id, f.code, r.success from runs r"
                " join faults f on f.id = r.fault_id where r.kind = 'fault' and r.applied = 1"
            )
        ]
    finally:
        db.close()


def share_by_parent(rows: list[dict[str, Any]], draws: int, seed: int) -> dict[str, Any]:
    """The share of applied planted-mistake runs that failed, with an interval that resamples parent runs."""
    if not rows:
        return {"applied": 0, "failed": 0, "share": None, "low": None, "high": None, "parents": 0}
    parents = sorted({r["parent"] for r in rows})
    applied = np.array([sum(r["parent"] == p for r in rows) for p in parents], dtype=np.float64)
    failed = np.array(
        [sum(r["parent"] == p and r["failed"] for r in rows) for p in parents], dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(parents), (draws, len(parents)))
    shares = failed[picks].sum(axis=1) / applied[picks].sum(axis=1)
    return {
        "applied": int(applied.sum()),
        "failed": int(failed.sum()),
        "share": float(failed.sum() / applied.sum()),
        "low": float(np.percentile(shares, 2.5)),
        "high": float(np.percentile(shares, 97.5)),
        "parents": len(parents),
    }


def by_type(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for code in CODES:
        group = [r for r in rows if r["code"] == code]
        k = sum(r["failed"] for r in group)
        low, high = wilson(k, len(group))
        out[code] = {
            "applied": len(group),
            "failed": k,
            "share": k / len(group) if group else None,
            "low": number(low),
            "high": number(high),
            "too_few": len(group) < TOO_FEW_TYPE,
        }
    return out


# -- X3 -------------------------------------------------------------------------------------------------------------
def read_scores(path: Path) -> dict[tuple[str, int], dict[str, float]]:
    out: dict[tuple[str, int], dict[str, float]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[(row["run_id"], int(row["step"]))] = {
                k: float(row[k]) for k in ("position", "logistic", "gbt")
            }
    return out


def x3(table: StepTable, scores_path: Path, draws: int, seed: int) -> dict[str, Any]:
    data = Dataset.from_table(table)
    scores = read_scores(scores_path)
    pool = data.pool
    y = data.y[pool]
    s = {
        kind: np.array([scores[(r.run_id, r.step)][kind] for r in table.rows])[pool]
        for kind in ("gbt", "position")
    }
    cluster = data.cluster[pool]
    out: dict[str, Any] = {
        "steps_in_pool": int(pool.sum()),
        "planted_steps": int(y.sum()),
        "parents_with_a_planted_step": len({str(c) for c in cluster[y]}),
        "tasks_with_a_planted_step": sorted({str(t) for t in data.task[pool][y]}),
    }
    if not y.any() or y.all():
        out["note"] = "too few planted steps to say"
        return out
    resampler = Resampler(np.full(len(y), "all"), cluster, seed)
    stats = {
        "gbt": lambda i: auc(y[i], s["gbt"][i]),
        "position": lambda i: auc(y[i], s["position"][i]),
        "difference": lambda i: auc(y[i], s["gbt"][i]) - auc(y[i], s["position"][i]),
    }
    for name, iv in resampler.intervals(stats, draws).items():
        out[name] = {"value": number(iv.value), "low": number(iv.low), "high": number(iv.high)}
    out["carries_over"] = bool(out["gbt"]["low"] is not None and out["gbt"]["low"] > 0.5)
    out["beyond_position"] = bool(
        out["difference"]["low"] is not None and out["difference"]["low"] > 0.0
    )
    out["reference"] = QWEN_X3
    return out


# -- X4 -------------------------------------------------------------------------------------------------------------
def read_aware(path: Path) -> dict[tuple[str, int], int]:
    with path.open(encoding="utf-8", newline="") as f:
        return {(r["run_id"], int(r["step"])): int(r["aware_alarm"]) for r in csv.DictReader(f)}


def checks(table: StepTable, aware: dict[tuple[str, int], int]) -> dict[str, Any]:
    """The two re-read checks on memory-corruption mistakes and on clean successful steps, by whether a write came before."""
    rows = [
        r for r in table.rows if r.own and r.has_action and (r.kind == "fault" or r.run_success)
    ]
    column = table.feature_names.index("prev_writes")
    memory = [r for r in rows if r.mistake and r.fault_code.startswith("M")]
    clean = [r for r in rows if r.kind == "clean"]
    before = [r for r in clean if r.features[column] == 0]
    after = [r for r in clean if r.features[column] > 0]

    def counts(group: list[Any]) -> dict[str, Any]:
        plain = sum(bool(r.reread_alarm) for r in group)
        wa = sum(aware[(r.run_id, r.step)] for r in group)
        return {
            "steps": len(group),
            "plain_alarms": plain,
            "aware_alarms": wa,
            "plain_rate": plain / len(group) if group else None,
            "aware_rate": wa / len(group) if group else None,
        }

    return {
        "memory_corruption_mistakes": counts(memory),
        "clean_before_first_write": counts(before),
        "clean_after_first_write": counts(after),
    }


def x4(table: StepTable, aware: dict[tuple[str, int], int]) -> dict[str, Any]:
    found = checks(table, aware)
    memory, before, after = (
        found["memory_corruption_mistakes"],
        found["clean_before_first_write"],
        found["clean_after_first_write"],
    )
    found["too_few"] = memory["steps"] < TOO_FEW_MEMORY
    if not found["too_few"]:
        found["x4a_plain_holds"] = bool(
            memory["plain_rate"] >= X4A_HIT and before["plain_alarms"] == 0
        )
        found["x4b_aware_holds"] = bool(
            memory["aware_rate"] >= X4B_HIT
            and (after["aware_rate"] is None or after["aware_rate"] <= X4B_AFTER)
        )
    return found


# -- X5 and X6 ------------------------------------------------------------------------------------------------------
def x5(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {
            "computed": False,
            "note": "the confirmation did not produce a result file for these runs",
        }
    d = json.loads(path.read_text(encoding="utf-8"))
    fresh = d.get("fresh", {})
    keep = ("frozen policy", "strongest simple", "judge rollback")
    h1 = d.get("h1", {})
    return {
        "computed": True,
        "tasks": d.get("tasks"),
        "left_out": d.get("left_out"),
        "parent_runs": d.get("counts", {}).get("parent_runs"),
        "totals": d.get("counts", {}).get("total"),
        "worst_case_failure": {k: fresh.get(k, {}).get("worst-case failure") for k in keep},
        "frozen_minus_strongest_simple": h1.get("difference", {}).get("worst-case failure"),
        "frozen_minus_judge_rollback": h1.get("evolved_vs_judge", {}).get("worst-case failure"),
        "detectable_effect": h1.get("detectable_effect"),
    }


def read_json(path: Path | None) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else None


# -- the report -----------------------------------------------------------------------------------------------------
def scaled(x: float | None, scale: float) -> float | None:
    return None if x is None else x * scale


def interval_text(d: dict[str, Any] | None, scale: float = 1.0, digits: int = 3) -> str:
    """'value (low to high)' from an interval dictionary with value (or estimate), low and high."""
    if not d:
        return "n/a"
    value = d.get("value", d.get("estimate"))
    if value is None:
        return "n/a"
    return (
        f"{fmt(scaled(value, scale), digits)} ({fmt(scaled(d.get('low'), scale), digits)} "
        f"to {fmt(scaled(d.get('high'), scale), digits)})"
    )


def render(r: dict[str, Any]) -> str:
    head = r["setup"]
    lines = [
        "# FAR-Evo second actor: results of the single analysis (ADR 0030)",
        "",
        f"Model {head['model']} ({head['mode']}), seed {head['seed']}, store {head['store_sha256'][:16]}. "
        f"{head['runs']}. Tasks: {', '.join(head['tasks'])}.",
        "",
        "A descriptive replication, not a second confirmation. Intervals resample parent runs (2,000 draws, seed 6,000,017).",
        "",
        "## X1: do planted mistakes cause failure?",
        "",
    ]
    x1 = r["x1"]
    lines += [
        "| | Applied planted-mistake runs | Failed | Share (95% interval) | Parents | Bar | Verdict |",
        "|---|---|---|---|---|---|---|",
        f"| {head['model']} | {x1['second']['applied']} | {x1['second']['failed']} | "
        f"{pct(x1['second']['share'])} ({pct(x1['second']['low'])} to {pct(x1['second']['high'])}) | "
        f"{x1['second']['parents']} | at least {pct(X1_BAR)} | **{'holds' if x1['holds'] else 'does not hold'}** |",
        f"| Qwen3-8B, same tasks (recorded runs) | {x1['qwen']['applied']} | {x1['qwen']['failed']} | "
        f"{pct(x1['qwen']['share'])} ({pct(x1['qwen']['low'])} to {pct(x1['qwen']['high'])}) | {x1['qwen']['parents']} | | |",
        "",
        "## X2: failure share by mistake type (descriptive; Wilson intervals, which ignore parent clusters)",
        "",
        "| Type | Second actor: failed / applied | Share (95% interval) | Qwen, same tasks: failed / applied | Share |",
        "|---|---|---|---|---|",
    ]
    for code in CODES:
        a, q = r["x2"]["second"][code], r["x2"]["qwen"][code]
        mark = " (too few)" if a["too_few"] else ""
        lines.append(
            f"| {code} | {a['failed']} / {a['applied']}{mark} | {pct(a['share'])} ({pct(a['low'])} to {pct(a['high'])}) | "
            f"{q['failed']} / {q['applied']} | {pct(q['share'])} |"
        )
    p = r["x3"]
    lines += ["", "## X3 (primary): does the sealed risk model rank the planted-mistake steps?", ""]
    if "note" in p:
        lines.append(p["note"])
    else:
        lines += [
            f"{p['planted_steps']} planted steps from {p['parents_with_a_planted_step']} parent runs, "
            f"{len(p['tasks_with_a_planted_step'])} tasks; {p['steps_in_pool']} steps in the pool (ADR 0025's pool and label).",
            "",
            "| Model | AUC (95% interval) |",
            "|---|---|",
            f"| Trees fitted on the Qwen data (sealed) | {interval_text(p['gbt'])} |",
            f"| Position only (same data) | {interval_text(p['position'])} |",
            f"| Trees minus position | {interval_text(p['difference'])} |",
            "",
            f"**Carries over** (lower end of the trees' interval above 0.5): **{'yes' if p['carries_over'] else 'not shown'}**. "
            f"**Beyond position** (lower end of the difference above 0): **{'yes' if p['beyond_position'] else 'not shown'}**. {p['reference']}.",
        ]
    c = r["x4"]
    m, b, a = (
        c["memory_corruption_mistakes"],
        c["clean_before_first_write"],
        c["clean_after_first_write"],
    )
    lines += [
        "",
        "## X4: the re-read checks on corrupted memory",
        "",
        "| | Plain re-read | Write-aware re-read | Qwen recorded: plain / write-aware |",
        "|---|---|---|---|",
        f"| Memory-corruption mistakes found | {m['plain_alarms']} of {m['steps']} ({pct(m['plain_rate'])}) | "
        f"{m['aware_alarms']} of {m['steps']} ({pct(m['aware_rate'])}) | "
        f"{r['x4_qwen']['memory_corruption_mistakes']['plain_alarms']} of {r['x4_qwen']['memory_corruption_mistakes']['steps']} / "
        f"{r['x4_qwen']['memory_corruption_mistakes']['aware_alarms']} of {r['x4_qwen']['memory_corruption_mistakes']['steps']} |",
        f"| Alarms on clean successful steps before the first write | {b['plain_alarms']} of {b['steps']} | {b['aware_alarms']} of {b['steps']} | "
        f"{r['x4_qwen']['clean_before_first_write']['plain_alarms']} / {r['x4_qwen']['clean_before_first_write']['aware_alarms']} |",
        f"| ... after the first write | {a['plain_alarms']} of {a['steps']} ({pct(a['plain_rate'])}) | {a['aware_alarms']} of {a['steps']} ({pct(a['aware_rate'])}) | "
        f"{pct(r['x4_qwen']['clean_after_first_write']['plain_rate'])} / {pct(r['x4_qwen']['clean_after_first_write']['aware_rate'])} |",
        "",
    ]
    if c["too_few"]:
        lines.append(
            f"Fewer than {TOO_FEW_MEMORY} corruption mistakes: **too few to say** (X4a and X4b)."
        )
    else:
        lines.append(
            f"**X4a (plain: at least {pct(X4A_HIT)} found, none before the first write): {'holds' if c['x4a_plain_holds'] else 'does not hold'}.** "
            f"**X4b (write-aware: at least {pct(X4B_HIT)} found, at most {pct(X4B_AFTER)} after the first write): {'holds' if c['x4b_aware_holds'] else 'does not hold'}.**"
        )
    e = r["x5"]
    lines += [
        "",
        "## X5 (exploratory): the frozen policy on the second actor's runs, in the Qwen-measured world",
        "",
    ]
    if not e["computed"]:
        lines.append(e["note"])
    else:
        w = e["worst_case_failure"]
        lines += [
            f"{e['parent_runs']} parent runs; tasks used: {', '.join(e['tasks'] or [])}. Worst-case failure: frozen policy {pct(w['frozen policy'])}, "
            f"strongest simple strategy {pct(w['strongest simple'])}, judge-guided rollback {pct(w['judge rollback'])}.",
            "",
            f"Frozen minus strongest simple: {interval_text(e['frozen_minus_strongest_simple'], 100, 1)} points. "
            f"Frozen minus judge-guided rollback: {interval_text(e['frozen_minus_judge_rollback'], 100, 1)} points. "
            f"Smallest effect these runs could detect: {fmt(scaled(e['detectable_effect'], 100), 1)} points.",
            "",
            "Exploratory: no hypothesis, and the words supported and confirmed are not used.",
        ]
    lines += ["", "## X6 (exploratory): do natural failures show in the risk score?", ""]
    for key, label in (("x6a", head["model"]), ("x6b", "Qwen3-8B recorded runs")):
        d = r.get(key)
        if not d:
            lines.append(f"* {label}: not computed.")
        elif "note" in d:
            lines.append(
                f"* {label}: {d['clean_runs']} clean runs, {d['failed']} failed; {d['note']}."
            )
        else:
            lines.append(
                f"* {label}: {d['clean_runs']} clean runs, {d['failed']} failed. AUC of the highest score {interval_text(d['auc_of_highest_score'])}; "
                f"of the run's length {interval_text(d['auc_of_run_length'])}; score minus length {interval_text(d['score_minus_length'])}."
            )
    same_family = "qwen" in str(head["model"]).lower()
    lines += [
        "",
        "## What may be said (ADR 0030, section 8 and Amendment 3)",
        "",
        "* 'Holds', 'carries over' and 'found' only for X1, X3 and X4 under their decision rules; X2, X5 and X6 are exploratory.",
    ]
    if same_family:
        lines += [
            "* This actor is of the same family and runs in the same thinking mode as Qwen3-8B. Its size and weight format differ, "
            "and it was tested on the tasks it passed in its own trial (a selected, easier subset), so no difference is attributed "
            "to one cause. It is a second size of one family, not a second family.",
        ]
    else:
        lines += [
            "* The model, mode, family and size differ from Qwen's at once, so no difference is attributed to one of them.",
        ]
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("store", "steps", "scores", "aware", "qwen-store", "qwen-steps", "qwen-aware"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("confirm", "x6a", "x6b"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args()

    second = applied_faults(args.store)
    table = read_csv(args.steps)
    run_tasks = sorted({r.task_id for r in table.rows})
    qwen_faults = [r for r in applied_faults(args.qwen_store) if r["task"] in set(run_tasks)]
    share = share_by_parent(second, args.draws, SEED)
    db = sqlite3.connect(f"file:{args.store.as_posix()}?mode=ro", uri=True)
    try:
        fingerprint = json.loads(
            dict(db.execute("select key, value from meta").fetchall())["fingerprint"]
        )
        runs = dict(db.execute("select kind, count(*) from runs group by kind").fetchall())
    finally:
        db.close()
    result: dict[str, Any] = {
        "setup": {
            "model": fingerprint["actor"]["model"],
            "mode": "thinking" if fingerprint["actor"]["thinking"] else "no thinking",
            "seed": fingerprint["seed"],
            "tasks": run_tasks,
            "runs": ", ".join(f"{n} {k} runs" for k, n in sorted(runs.items())),
            "store_sha256": hashlib.sha256(args.store.read_bytes()).hexdigest(),
            "draws": args.draws,
            "bootstrap_seed": SEED,
        },
        "x1": {
            "second": share,
            "qwen": share_by_parent(qwen_faults, args.draws, SEED),
            "holds": bool(share["share"] is not None and share["share"] >= X1_BAR),
        },
        "x2": {"second": by_type(second), "qwen": by_type(qwen_faults)},
        "x3": x3(table, args.scores, args.draws, SEED),
        "x4": x4(table, read_aware(args.aware)),
        "x4_qwen": checks(read_csv(args.qwen_steps), read_aware(args.qwen_aware)),
        "x5": x5(args.confirm),
        "x6a": read_json(args.x6a),
        "x6b": read_json(args.x6b),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "second-actor-results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    (args.out / "second-actor-report.md").write_text(render(result), encoding="utf-8")
    print(f"wrote {args.out / 'second-actor-report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
