"""The outcome table: what happened each time a failed run was resumed, one row per stored sample.

The simulator replays policies against this table, so it never opens the database. Two kinds of row:

* ``point``: a failed run (planted or natural) restarted before step ``boundary``, with or without the agent's memory
  refreshed. A resume point has one sample per repeat; restarts that reach the same state (same prompt, same world)
  share their samples, so two different failed runs can point at the same rows.
* ``root``: a clean run, which is also a sample of restarting from the beginning (the state is the same for every run
  of a task). A resume at boundary 0 therefore needs no row of its own.

Each row says whether the resumed run passed the task check, how many live model calls it made and how many permanent
steps (partly or wholly irreversible, as in study 1's recovery rules) it executed.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from far.recovery.selector import BLOCKING

from farevo.jobs import JobKind
from farevo.store import RunRow, Store

OUTCOME_COLUMNS = (
    "table",
    "task_id",
    "source_run_id",
    "source_kind",
    "boundary",
    "refresh",
    "rereads",
    "state_key",
    "replicate",
    "success",
    "live_calls",
    "blocking",
)
POINT, ROOT = "point", "root"


@dataclass(frozen=True)
class OutcomeRow:
    table: str  # "point" or "root"
    task_id: str
    source_run_id: str  # "" for a root row
    source_kind: str  # "fault" or "clean" for a point; "" for a root row
    boundary: int
    refresh: bool
    rereads: int  # read-only calls repeated to refresh the memory (a refreshed point only)
    state_key: str
    replicate: int
    success: bool
    live_calls: int
    blocking: int  # permanent steps the sample run executed itself

    def as_record(self) -> list[object]:
        return [
            self.table,
            self.task_id,
            self.source_run_id,
            self.source_kind,
            self.boundary,
            int(self.refresh),
            self.rereads,
            self.state_key,
            self.replicate,
            int(self.success),
            self.live_calls,
            self.blocking,
        ]


@dataclass(frozen=True)
class OutcomeTable:
    rows: tuple[OutcomeRow, ...]


def _permanent_steps(store: Store, run_id: str) -> int:
    return sum(1 for step in store.steps(run_id) if step.reversibility in BLOCKING)


def build_outcome_table(
    store: Store, *, progress: Callable[[int, int], None] | None = None
) -> OutcomeTable:
    """Read every stored sample. Needs only reading, so a frozen file can be opened with ``Store.open_readonly``."""
    runs = store.runs()
    by_id = {row.id: row for row in runs}
    samples: dict[str, list[RunRow]] = defaultdict(
        list
    )  # state key -> the resumed runs that started there
    for row in runs:
        if row.kind is JobKind.RESUME and row.state_key is not None:
            samples[row.state_key].append(row)
    permanent: dict[str, int] = {}

    def count(row: RunRow) -> int:
        if row.id not in permanent:
            permanent[row.id] = _permanent_steps(store, row.id)
        return permanent[row.id]

    out: list[OutcomeRow] = []
    for clean in (r for r in runs if r.kind is JobKind.CLEAN):
        out.append(
            OutcomeRow(
                ROOT,
                clean.task_id,
                "",
                "",
                0,
                False,
                0,
                clean.state_key or "",
                clean.replicate or 0,
                clean.success,
                clean.live_calls,
                count(clean),
            )
        )
    points = store.resume_points()
    for index, point in enumerate(points):
        if progress is not None and index % 200 == 0:
            progress(index, len(points))
        source = by_id[point.source_run_id]
        for sample in samples.get(point.state_key, []):
            out.append(
                OutcomeRow(
                    POINT,
                    source.task_id,
                    point.source_run_id,
                    source.kind.value,
                    point.boundary,
                    point.refresh,
                    point.rereads if point.refresh else 0,
                    point.state_key,
                    sample.replicate or 0,
                    sample.success,
                    sample.live_calls,
                    count(sample),
                )
            )
    return OutcomeTable(tuple(out))


def write_csv(table: OutcomeTable, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(OUTCOME_COLUMNS)
        for row in table.rows:
            writer.writerow(row.as_record())


def read_csv(path: Path) -> OutcomeTable:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != OUTCOME_COLUMNS:
            raise ValueError(f"{path.name} is not an outcome table (unexpected columns)")
        rows = tuple(
            OutcomeRow(
                table=r["table"],
                task_id=r["task_id"],
                source_run_id=r["source_run_id"],
                source_kind=r["source_kind"],
                boundary=int(r["boundary"]),
                refresh=r["refresh"] == "1",
                rereads=int(r["rereads"]),
                state_key=r["state_key"],
                replicate=int(r["replicate"]),
                success=r["success"] == "1",
                live_calls=int(r["live_calls"]),
                blocking=int(r["blocking"]),
            )
            for r in reader
        )
    return OutcomeTable(rows)
