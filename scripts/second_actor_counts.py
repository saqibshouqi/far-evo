"""Counts for the second actor (ADR 0030): the trial table with the registered rule applied, and engine-health counts of the
collection store. It prints no rate of any planted-mistake run, no score and nothing about a policy or a check.

    python -I scripts/second_actor_counts.py trial DIR [--json F]        DIR holds trial-<name>.sqlite files (a COPY of the output)
    python -I scripts/second_actor_counts.py collection STORE [--json F]  STORE is a COPY of the collection's farevo.sqlite

Trial (level 1 of ADR 0030, section 6): the stores hold clean runs only, so a pass rate is a capability number, not a result.
It reproduces the table of `farevo compare` and applies section 3 of the record: the setting with the most passing tasks (ties:
more clean runs passed, then fewer seconds per model call), at least 4 passing tasks, the format re-run test, the fallback, and
the three trial predictions T1 to T3.

Collection (level 2): sessions, jobs, runs by kind, planted failures and those with a restart, the parent runs they come from,
per-task counts, errors and retries, the share of runs that ended by `parse_failure_limit` (a format-health number), and where
the next session goes under the registered rule of section 5 (fewer than 16 parent runs: the second actor).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from farevo.bench import CALL_ESTIMATES

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

# ADR 0030: the engine's gate bars (farevo.report), the registered minimum and the registered counts.
CLEAN_PASS_RATE = 0.60
MIN_RUNS_PER_TASK = 3
MIN_PASSING_TASKS = 4
QWEN_TRIAL_TASKS = (
    7  # Qwen3-8B with thinking, 17 Dec trial (ADR 0024): T2 says no setting passes as many
)
PARENTS_FOR_SECOND_ACTOR = 16
LOG_ARGS = ["--enable-log-requests", "--enable-log-outputs"]
# name: (model, thinking, family, the sets of extra vLLM arguments tried in order). A test keeps this equal to the
# notebooks' CANDIDATES (round 1: first notebook, round 2: the round-2 notebook; amendment 2 of ADR 0030).
CANDIDATES: dict[str, tuple[str, bool, str, list[list[str]]]] = {
    "granite-8b": ("ibm-granite/granite-3.3-8b-instruct", False, "other", [[]]),
    "r1-llama-8b": (
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        True,
        "other",
        [["--reasoning-parser", "deepseek_r1"]],
    ),
    "olmo3-7b-think": (
        "allenai/Olmo-3-7B-Think",
        True,
        "other",
        [["--reasoning-parser", "deepseek_r1"]],
    ),
    "glm4-9b": ("zai-org/GLM-4-9B-0414", False, "other", [[]]),
    "r1-llama-8b-raw": (
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        True,
        "other",
        [LOG_ARGS],
    ),
    "olmo3-7b-think-r2": (
        "allenai/Olmo-3-7B-Think",
        True,
        "other",
        [["--reasoning-parser", "olmo3", *LOG_ARGS], LOG_ARGS],
    ),
    "qwen3-14b-awq": ("Qwen/Qwen3-14B-AWQ", True, "qwen", [[]]),
}
SETTINGS = tuple(CANDIDATES)
ROUND_ONE = ("granite-8b", "r1-llama-8b", "olmo3-7b-think")
FALLBACK = "qwen3-14b-awq"  # the registered fallback of section 3, item 5: the same family as the Qwen chain
RERUN_OF = {"r1-llama-8b-raw": "r1-llama-8b"}  # the one format re-run of section 3, item 4
FORMAT_ENDING = "parse_failure_limit"


def _open(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)


def _seconds(started: str, ended: str | None) -> float:
    if not ended:
        return 0.0
    return (datetime.fromisoformat(ended) - datetime.fromisoformat(started)).total_seconds()


def trial_row(name: str, path: Path) -> dict[str, Any]:
    """One trial store: the numbers of one row of `farevo compare`, plus how the runs ended."""
    db = _open(path)
    try:
        model = json.loads(
            dict(db.execute("select key, value from meta").fetchall())["fingerprint"]
        )["actor"]["model"]
        per_task: dict[str, list[int]] = {}
        endings: dict[str, int] = {}
        failed_endings: dict[str, int] = {}
        calls = 0
        for task, success, termination, live_calls in db.execute(
            "select task_id, success, termination, live_calls from runs where kind = 'clean'"
        ):
            per_task.setdefault(task, [0, 0])
            per_task[task][0] += int(success)
            per_task[task][1] += 1
            endings[termination] = endings.get(termination, 0) + 1
            if not success:
                failed_endings[termination] = failed_endings.get(termination, 0) + 1
            calls += int(live_calls or 0)
        seconds = sum(
            _seconds(s, e) for s, e in db.execute("select started_at, ended_at from sessions")
        )
    finally:
        db.close()
    judged = {t: (w, n) for t, (w, n) in per_task.items() if n >= MIN_RUNS_PER_TASK}
    passing = sorted(t for t, (w, n) in judged.items() if w / n >= CLEAN_PASS_RATE)
    runs = sum(n for _, n in per_task.values())
    passed = sum(w for w, _ in per_task.values())
    failed = runs - passed
    return {
        "name": name,
        "model": model,
        "runs": runs,
        "passed": passed,
        "per_task": {t: {"passed": w, "runs": n} for t, (w, n) in sorted(per_task.items())},
        "tasks_judged": len(judged),
        "tasks_passing": len(passing),
        "passing_tasks": passing,
        "endings": endings,
        "failed_runs": failed,
        "failed_by_unreadable_replies": failed_endings.get(FORMAT_ENDING, 0),
        "unreadable_share_of_runs": endings.get(FORMAT_ENDING, 0) / runs if runs else 0.0,
        "minutes": seconds / 60,
        "seconds_per_call": seconds / calls if calls else float("inf"),
        "main_run_hours": float(CALL_ESTIMATES["main"]) * seconds / calls / 3600
        if calls
        else float("nan"),
    }


def _rank(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Most passing tasks; ties: more clean runs passed, then fewer seconds per call (section 3, item 2)."""
    return sorted(
        rows, key=lambda r: (-r["tasks_passing"], -r["passed"], r["seconds_per_call"], r["name"])
    )


def apply_rule(
    rows: list[dict[str, Any]],
    did_not_run: list[str],
    serve_args: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Section 3 of ADR 0030 with its amendment 2, and the predictions T1 to T7, mechanically.

    Settings from another family are ranked first; Qwen3-14B-AWQ (the registered fallback, same family) is chosen only
    when no other-family setting reaches the minimum. ``serve_args`` are the arguments a setting really started with
    (the notebook writes them), else the first set the notebook tries.
    """
    serve_args = serve_args or {}
    by_name = {r["name"]: r for r in rows}
    other = _rank([r for r in rows if CANDIDATES[r["name"]][2] == "other"])
    out: dict[str, Any] = {
        "ranking": [r["name"] for r in _rank(rows)],
        "ranking_other_family": [r["name"] for r in other],
        "did_not_run": did_not_run,
    }
    chosen: dict[str, Any] | None = None
    if other and other[0]["tasks_passing"] >= MIN_PASSING_TASKS:
        chosen = other[0]
        out["verdict"] = (
            f"{chosen['name']}: {chosen['tasks_passing']} passing tasks, another family"
        )
    elif FALLBACK in by_name and by_name[FALLBACK]["tasks_passing"] >= MIN_PASSING_TASKS:
        chosen = by_name[FALLBACK]
        out["verdict"] = (
            f"no other-family setting reaches {MIN_PASSING_TASKS} passing tasks: the fallback "
            f"{FALLBACK} passes {chosen['tasks_passing']} (same family: a second size, not a second family)"
        )
    elif FALLBACK in by_name:
        out["verdict"] = (
            f"no setting reaches {MIN_PASSING_TASKS} passing tasks, the fallback included: "
            "no second actor, the trial table is the evidence (section 3, item 6)"
        )
    else:
        out["verdict"] = (
            f"no setting reaches {MIN_PASSING_TASKS} passing tasks: format re-run test, then the fallback "
            "(Qwen3-14B-AWQ with thinking, same family), then no second actor (section 3, items 4 to 6)"
        )
    if chosen is None:
        out["choice"] = None
    else:
        model, thinking, _family, alternatives = CANDIDATES[chosen["name"]]
        out["choice"] = {
            "name": chosen["name"],
            "model": model,
            "thinking": thinking,
            "serve_args": serve_args.get(chosen["name"], alternatives[0]),
            "tasks": chosen["passing_tasks"],
        }
    first = _rank([r for r in rows if r["name"] in ROUND_ONE])
    top_two = first[:2]
    unsuccessful = sum(r["failed_runs"] for r in top_two)
    unreadable = sum(r["failed_by_unreadable_replies"] for r in top_two)
    share = unreadable / unsuccessful if unsuccessful else 0.0
    out["format_rerun"] = {
        "top_two": [r["name"] for r in top_two],
        "unsuccessful_runs": unsuccessful,
        "lost_to_unreadable_replies": unreadable,
        "share": share,
        "allowed": share > 0.5,
        "setting": max(
            top_two,
            key=lambda r: (
                r["failed_by_unreadable_replies"] / r["failed_runs"] if r["failed_runs"] else 0.0
            ),
        )["name"]
        if top_two and share > 0.5
        else None,
        "used_by": [name for name in RERUN_OF if name in by_name],
    }
    out["predictions"] = _predictions(rows, did_not_run)
    return out


def _predictions(rows: list[dict[str, Any]], did_not_run: list[str]) -> dict[str, bool]:
    """T1 to T3 (section 4, round 1) and T4 to T7 (amendment 2, round 2), each only once its settings have a row."""
    by_name = {r["name"]: r for r in rows}
    first = [r for r in rows if r["name"] in ROUND_ONE]
    predictions: dict[str, bool] = {}
    if first or any(name in ROUND_ONE for name in did_not_run):
        predictions["T1 (at least one setting passes 4 or more tasks)"] = any(
            r["tasks_passing"] >= MIN_PASSING_TASKS for r in first
        )
        predictions[
            f"T2 (no setting passes as many tasks as Qwen3-8B, {QWEN_TRIAL_TASKS})"
        ] = not any(r["tasks_passing"] >= QWEN_TRIAL_TASKS for r in first)
        predictions[
            "T3 (a setting fails to start or loses more than half its runs to unreadable replies)"
        ] = any(name in ROUND_ONE for name in did_not_run) or any(
            r["unreadable_share_of_runs"] > 0.5 for r in first
        )
    if FALLBACK in by_name:
        predictions["T4 (Qwen3-14B-AWQ with thinking passes 4 or more tasks)"] = (
            by_name[FALLBACK]["tasks_passing"] >= MIN_PASSING_TASKS
        )
    second_other = [
        by_name[n] for n in ("glm4-9b", "r1-llama-8b-raw", "olmo3-7b-think-r2") if n in by_name
    ]
    if second_other:
        predictions["T5 (no other-family setting of round 2 passes 4 or more tasks)"] = not any(
            r["tasks_passing"] >= MIN_PASSING_TASKS for r in second_other
        )
    if "r1-llama-8b-raw" in by_name:
        predictions[
            "T6 (R1 without the reasoning parser loses fewer than half its runs to unreadable replies)"
        ] = by_name["r1-llama-8b-raw"]["unreadable_share_of_runs"] < 0.5
    if "olmo3-7b-think-r2" in by_name or "olmo3-7b-think-r2" in did_not_run:
        predictions["T7 (Olmo-3-7B-Think starts and finishes its 36 runs)"] = (
            "olmo3-7b-think-r2" in by_name and by_name["olmo3-7b-think-r2"]["runs"] >= 36
        )
    return predictions


def _attempted(directory: Path, name: str) -> bool:
    """Did the notebook try this setting? Its store exists, or it left a server log (round 1: one log, round 2: numbered)."""
    logs = [directory / f"vllm-{name}.log", *directory.glob(f"vllm-{name}-?.log")]
    return (directory / f"trial-{name}.sqlite").exists() or any(path.exists() for path in logs)


def _serve_arguments(directory: Path) -> dict[str, list[str]]:
    """The arguments each setting really started with (``serve-<name>.json``, written by the round-2 notebook)."""
    found: dict[str, list[str]] = {}
    for path in sorted(directory.glob("serve-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        found[str(record["name"])] = [str(a) for a in record["serve_args"]]
    return found


def trial(directory: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    did_not_run: list[str] = []
    for name in SETTINGS:
        if not _attempted(directory, name):
            continue  # a setting of another round: this folder has nothing of it
        path = directory / f"trial-{name}.sqlite"
        if not path.exists():
            did_not_run.append(name)
            continue
        try:
            row = trial_row(name, path)
        except (sqlite3.Error, KeyError):  # a store the run never filled
            did_not_run.append(name)
            continue
        if row["runs"] == 0:
            did_not_run.append(name)
        rows.append(row)
    rule = apply_rule([r for r in rows if r["runs"] > 0], did_not_run, _serve_arguments(directory))
    return {"rows": rows, "rule": rule}


def print_trial(found: dict[str, Any]) -> None:
    print(
        f"Model trial (gate: >= {CLEAN_PASS_RATE:.0%} of clean runs on a task judged on >= {MIN_RUNS_PER_TASK} runs)"
    )
    print(
        f"{'setting':<16}{'tasks passing':>14}{'runs passed':>12}{'unreadable':>12}{'minutes':>9}{'s/call':>8}{'main, h':>9}"
    )
    for r in found["rows"]:
        print(
            f"{r['name']:<16}{r['tasks_passing']:>8} of {r['tasks_judged']:<3}"
            f"{r['passed']:>6}/{r['runs']:<5}{r['unreadable_share_of_runs']:>11.0%}{r['minutes']:>9.0f}"
            f"{r['seconds_per_call']:>8.1f}{r['main_run_hours']:>9.0f}"
        )
    for r in found["rows"]:
        print(f"\n{r['name']} ({r['model']}): passing tasks {r['passing_tasks']}")
        print(
            f"   per task (passed/runs): { {t: f'{v["passed"]}/{v["runs"]}' for t, v in r['per_task'].items()} }"
        )
        print(f"   ended by: {r['endings']}")
    rule = found["rule"]
    print(
        "\nRule of ADR 0030, section 3 (with amendment 2: other families first, the fallback last):"
    )
    print("  ranking:", rule["ranking"], "| did not run:", rule["did_not_run"])
    print("  other families only:", rule["ranking_other_family"])
    print("  ", rule["verdict"])
    if rule["choice"]:
        choice = rule["choice"]
        print(
            "\nSettings cell of the FIRST notebook (farevo_second_actor.ipynb) for the first collection session:"
        )
        print('   PRESET = "main"')
        print(f"   MODEL = {choice['model']!r}")
        print(f"   THINKING = {choice['thinking']}")
        print(f"   SERVE_ARGS = {choice['serve_args']!r}")
        print(f"   TASKS = {choice['tasks']!r}")
        print("   FIRST_SESSION = True")
    fr = rule["format_rerun"]
    used = f"; used by {fr['used_by']}" if fr["used_by"] else ""
    print(
        f"  format re-run test (round 1, top two {fr['top_two']}): {fr['lost_to_unreadable_replies']} of "
        f"{fr['unsuccessful_runs']} unsuccessful runs ended by unreadable replies ({fr['share']:.0%}) -> "
        + (f"ONE re-run is allowed for {fr['setting']}{used}" if fr["allowed"] else "no re-run")
    )
    print("\nPredictions (section 4 of the record: T1 to T3; amendment 2: T4 to T7):")
    for text, held in rule["predictions"].items():
        print(f"   {'held' if held else 'did not hold'}: {text}")


def collection(path: Path) -> dict[str, Any]:
    db = _open(path)
    try:
        meta = dict(db.execute("select key, value from meta").fetchall())
        fingerprint = json.loads(meta["fingerprint"])
        out: dict[str, Any] = {
            "seed": fingerprint.get("seed"),
            "model": fingerprint["actor"]["model"],
            "model_revision": str(meta["model_revision"])[:12],
            "sessions": [
                {"id": i, "started_at": s, "ended_at": e}
                for i, s, e in db.execute(
                    "select id, started_at, ended_at from sessions order by id"
                )
            ],
            "jobs": {
                f"{kind}/{status}": n
                for kind, status, n in db.execute(
                    "select kind, status, count(*) from jobs group by kind, status order by kind, status"
                )
            },
            "jobs_with_error": db.execute(
                "select count(*) from jobs where error is not null"
            ).fetchone()[0],
            "jobs_tried_more_than_once": db.execute(
                "select count(*) from jobs where attempts > 1"
            ).fetchone()[0],
            "runs": dict(db.execute("select kind, count(*) from runs group by kind").fetchall()),
            "duplicate_run_ids": db.execute(
                "select count(*) from (select id from runs group by id having count(*) > 1)"
            ).fetchone()[0],
            "runs_ended_by_unreadable_replies": db.execute(
                "select count(*) from runs where termination = ?", (FORMAT_ENDING,)
            ).fetchone()[0],
        }
        out["planted_failures"] = db.execute(
            "select count(*) from runs where kind='fault' and applied=1 and success=0"
        ).fetchone()[0]
        out["planted_failures_with_restarts"] = db.execute(
            "select count(*) from (select distinct f.id from runs f join runs r on r.parent_run_id = f.id"
            " where f.kind='fault' and f.applied=1 and f.success=0 and r.kind='resume')"
        ).fetchone()[0]
        out["parents_with_restarted_failures"] = db.execute(
            "select count(distinct f.parent_run_id) from runs f join runs r on r.parent_run_id = f.id"
            " where f.kind='fault' and f.applied=1 and f.success=0 and r.kind='resume'"
        ).fetchone()[0]
        out["per_task"] = {
            task: {"clean": int(clean), "planted_failures": int(fails)}
            for task, clean, fails in db.execute(
                "select task_id, sum(kind='clean'), sum(kind='fault' and applied=1 and success=0)"
                " from runs group by task_id order by task_id"
            )
        }
    finally:
        db.close()
    out["next_sessions_go_to"] = (
        "the second actor"
        if out["parents_with_restarted_failures"] < PARENTS_FOR_SECOND_ACTOR
        else "the Qwen chain"
    )
    return out


def print_collection(found: dict[str, Any]) -> None:
    print(f"seed {found['seed']} | {found['model']} | model revision {found['model_revision']}")
    for s in found["sessions"]:
        print(f"  session {s['id']}: {s['started_at']} -> {s['ended_at']}")
    print("jobs:", found["jobs"])
    print(
        f"jobs with an error text: {found['jobs_with_error']} | tried more than once: {found['jobs_tried_more_than_once']}"
    )
    total = sum(found["runs"].values())
    print(
        "runs by kind:",
        found["runs"],
        "| duplicate run ids:",
        found["duplicate_run_ids"],
        f"| ended by unreadable replies: {found['runs_ended_by_unreadable_replies']} of {total}",
    )
    print(
        f"planted failures: {found['planted_failures']} | with at least one restart: "
        f"{found['planted_failures_with_restarts']} | from {found['parents_with_restarted_failures']} clean parent runs"
    )
    print("per task: clean runs / planted failures")
    for task, row in found["per_task"].items():
        print(f"   {task:<20} {row['clean']:>4} {row['planted_failures']:>4}")
    print(
        f"\nRegistered rule (ADR 0030, section 5): fewer than {PARENTS_FOR_SECOND_ACTOR} parent runs sends the next sessions to "
        f"the second actor, otherwise to the Qwen chain -> {found['next_sessions_go_to']}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", choices=("trial", "collection"))
    parser.add_argument(
        "path",
        type=Path,
        help="trial: a folder of trial-<name>.sqlite copies; collection: a store copy",
    )
    parser.add_argument("--json", type=Path, help="also write the result here")
    args = parser.parse_args()
    if args.mode == "trial":
        found = trial(args.path)
        print_trial(found)
    else:
        found = collection(args.path)
        print_collection(found)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(found, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
