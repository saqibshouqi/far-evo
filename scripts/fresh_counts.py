"""Engine-health COUNTS of the sealed fresh database, and the minimum detectable effect they imply (ADR 0027 rule 3, ADR 0028
amendment 2).

    python -I scripts/fresh_counts.py FRESH_STORE_COPY [--registered-parents 67]

It opens the file read-only and prints only counts: sessions, jobs by state, runs by kind, planted failures and how many of
them have a restart, the clean parent runs those come from, and per-task counts (to check the caps). It prints no success rate,
no failure rate and no statistic about how any policy or check behaves, and it never reads a run's steps, answer or score.
(A planted failure is counted by the engine's own flag; the count of failures is an engine-health number that ADR 0027 allows.)

The minimum detectable effect is the one registered in ADR 0028 amendment 2: 2.8 standard errors, which is about
1.5 * sqrt(67 / F) points for F fresh parent runs that have at least one restarted planted failure.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any

# 2.8 standard errors = 1.43 half-widths; the half-width on the recorded data was 1.07 points with 67 parent runs (ADR 0028).
RECORDED_PARENTS = 67
RECORDED_HALF_WIDTH = 1.07
HALF_WIDTHS_PER_MDE = 1.43


def minimum_detectable_effect(parents: int, recorded_parents: int = RECORDED_PARENTS) -> float:
    """The smallest true difference (in points of worst-case failure) the interval can separate from zero."""
    if parents <= 0:
        raise ValueError("needs at least one parent run")
    return HALF_WIDTHS_PER_MDE * RECORDED_HALF_WIDTH * math.sqrt(recorded_parents / parents)


def counts(path: Path) -> dict[str, Any]:
    db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        meta = dict(db.execute("select key, value from meta").fetchall())
        fingerprint = json.loads(meta["fingerprint"])
        out: dict[str, Any] = {
            "seed": fingerprint.get("seed"),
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
        return out
    finally:
        db.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("store", type=Path, help="a COPY of the fresh farevo.sqlite")
    parser.add_argument("--registered-parents", type=int, default=RECORDED_PARENTS)
    parser.add_argument("--json", type=Path, help="also write the counts here")
    args = parser.parse_args()
    found = counts(args.store)
    print(f"seed {found['seed']} | model revision {found['model_revision']}")
    for s in found["sessions"]:
        print(f"  session {s['id']}: {s['started_at']} -> {s['ended_at']}")
    print("jobs:", found["jobs"])
    print(
        f"jobs with an error text: {found['jobs_with_error']} | tried more than once: {found['jobs_tried_more_than_once']}"
    )
    print("runs by kind:", found["runs"], "| duplicate run ids:", found["duplicate_run_ids"])
    parents = int(found["parents_with_restarted_failures"])
    print(
        f"planted failures: {found['planted_failures']} | with at least one restart: "
        f"{found['planted_failures_with_restarts']} | from {parents} clean parent runs"
    )
    print("per task: clean runs / planted failures")
    for task, row in found["per_task"].items():
        print(f"   {task:<20} {row['clean']:>4} {row['planted_failures']:>4}")
    if parents > 0:
        mde = minimum_detectable_effect(parents, args.registered_parents)
        print(
            f"\nMinimum detectable effect for F = {parents} parent runs: about {mde:.1f} points "
            f"(1.43 x 1.07 x sqrt({args.registered_parents} / {parents}); ADR 0028 amendment 2). The predicted H1 effect is -1.2 points."
        )
        print(
            "H1 is under-powered (worded 'consistent with') if the predicted effect is below this number."
        )
    else:
        print("\nNo parent run has a restarted planted failure yet: no minimum detectable effect.")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(found, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
