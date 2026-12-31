"""The replication part: keep only the parents that were not in snapshot 1 (ADR 0027, amendment 1, rule 3).

    python -I scripts/replication_filter.py --store WORK/fresh.sqlite --exclude data/v2/snapshot1-clean-runs.txt \
        --steps WORK/steps.csv --outcomes WORK/outcomes.csv --aware WORK/reread-aware.csv

Snapshot 2 contains snapshot 1, so the two are not independent. This script rewrites the three tables that `farevo steps`,
`farevo outcomes` and `farevo reread-aware` made from the snapshot-2 store, so that every row rooted at a clean run listed in
`--exclude` (a parent of snapshot 1, with its planted-mistake runs, their restarts and the replicates of its clean run) is
dropped. What stays is exactly what the later parents produced. The originals are kept next to them as `*.all.csv`.

Rooting: a clean run is its own root; a planted-mistake run is rooted at its parent run; a restart is rooted at the run it
restarted from. A `root` row of the outcome table (a clean run used as a sample of "start again from the beginning") carries the
task and the replicate number instead of a run id, and the store maps that pair to the clean run.

Samples that two failed runs share because they reach the same state are listed once per failed run in the outcome table, so
dropping the rows of one failed run never takes a sample away from another.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sqlite3
import sys
from collections.abc import Callable
from pathlib import Path

RowFilter = Callable[[dict[str, int], list[str]], bool]


def load_roots(store: Path) -> tuple[dict[str, str], dict[tuple[str, int], str]]:
    """(run id -> the clean run it is rooted at, (task, replicate) -> the clean run)."""
    db = sqlite3.connect(f"file:{store.as_posix()}?mode=ro", uri=True)
    try:
        rows = db.execute("select id, kind, task_id, parent_run_id, replicate from runs").fetchall()
    finally:
        db.close()
    parent = {run_id: parent_id for run_id, _kind, _task, parent_id, _rep in rows}
    kind = {run_id: k for run_id, k, _task, _parent, _rep in rows}
    roots: dict[str, str] = {}
    for run_id in parent:
        node, hops = run_id, 0
        while kind.get(node) != "clean":
            nxt = parent.get(node)
            hops += 1
            if nxt is None or nxt not in kind or hops > 10:
                node = ""
                break
            node = nxt
        roots[run_id] = node
    clean_by_replicate: dict[tuple[str, int], str] = {}
    for run_id, k, task, _parent, rep in rows:
        if k == "clean":
            key = (task, int(rep or 0))
            if key in clean_by_replicate:
                raise SystemExit(
                    f"two clean runs of {task} share replicate {rep}: root rows cannot be matched"
                )
            clean_by_replicate[key] = run_id
    return roots, clean_by_replicate


def filter_csv(path: Path, keep_row: RowFilter, *, label: str) -> tuple[int, int]:
    """Rewrite ``path`` keeping the rows ``keep_row(header_index, row)`` accepts; the original becomes ``*.all.csv``."""
    original = path.with_name(path.stem + ".all.csv")
    if original.exists():
        raise SystemExit(f"{original} exists: this table was already filtered")
    shutil.copyfile(path, original)
    with original.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        header = next(reader)
        index = {name: i for i, name in enumerate(header)}
        rows = list(reader)
    kept = [row for row in rows if keep_row(index, row)]
    total = len(rows)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(kept)
    print(f"{label}: kept {len(kept)} of {total} rows")
    return len(kept), total


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--store", type=Path, required=True, help="the snapshot-2 store (a copy)")
    parser.add_argument(
        "--exclude", type=Path, required=True, help="the clean run ids of snapshot 1, one per line"
    )
    parser.add_argument("--steps", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--aware", type=Path, required=True)
    args = parser.parse_args()

    excluded = {
        line.strip()
        for line in args.exclude.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    roots, clean_by_replicate = load_roots(args.store)
    missing = sorted(i for i in excluded if roots.get(i) != i)
    if missing:
        print(
            f"{len(missing)} listed clean runs are not in the store (first: {missing[0]}): wrong store or wrong list"
        )
        return 2

    def in_snapshot1(run_id: str) -> bool:
        return roots.get(run_id, "") in excluded

    def keep_steps(ix: dict[str, int], row: list[str]) -> bool:
        return not in_snapshot1(row[ix["run_id"]])

    def keep_aware(ix: dict[str, int], row: list[str]) -> bool:
        return not in_snapshot1(row[ix["run_id"]])

    def keep_outcomes(ix: dict[str, int], row: list[str]) -> bool:
        if row[ix["table"]] == "root":
            clean = clean_by_replicate.get((row[ix["task_id"]], int(row[ix["replicate"]] or 0)), "")
            return clean not in excluded
        return not in_snapshot1(row[ix["source_run_id"]])

    filter_csv(args.steps, keep_steps, label="steps")
    filter_csv(args.outcomes, keep_outcomes, label="outcomes")
    filter_csv(args.aware, keep_aware, label="re-read verdicts")
    print(f"dropped every row rooted at one of {len(excluded)} clean runs of snapshot 1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
