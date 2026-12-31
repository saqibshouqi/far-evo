"""The campaign database: one SQLite file (standard library, no server), so it travels as a Kaggle output.

Everything about one finished run is written in one transaction, together with the jobs that follow from it. A stop at
any moment therefore leaves only complete records, and unfinished runs are simply run again.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import zlib
from collections.abc import Iterator, Mapping, Set
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from far.domain.common import utcnow
from far.domain.fault import FaultSpec, HistoryEdit
from far.domain.trajectory import Checkpoint, LlmCallRecord, StepRecord

from farevo.config import canonical_json
from farevo.jobs import SPEC_ADAPTER, Job, JobKind

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT NOT NULL, ended_at TEXT, info TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS jobs (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  id TEXT NOT NULL UNIQUE, kind TEXT NOT NULL, task_id TEXT NOT NULL,
  block INTEGER NOT NULL, stage INTEGER NOT NULL, state_key TEXT, replicate INTEGER,
  spec TEXT NOT NULL, seed INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0, error TEXT);
CREATE INDEX IF NOT EXISTS jobs_queue ON jobs (status, attempts, block, stage, seq);
CREATE INDEX IF NOT EXISTS jobs_key ON jobs (state_key);
CREATE TABLE IF NOT EXISTS runs (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  id TEXT NOT NULL UNIQUE, kind TEXT NOT NULL, task_id TEXT NOT NULL, task_version TEXT NOT NULL,
  seed INTEGER NOT NULL, parent_run_id TEXT, fork_step INTEGER, refresh INTEGER, fault_id TEXT, applied INTEGER,
  state_key TEXT, replicate INTEGER, termination TEXT NOT NULL, termination_detail TEXT, success INTEGER NOT NULL,
  failed_subgoals TEXT NOT NULL, final_answer TEXT, n_steps INTEGER NOT NULL, live_calls INTEGER NOT NULL,
  prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL, finished_at TEXT NOT NULL,
  session_id INTEGER);
CREATE INDEX IF NOT EXISTS runs_key ON runs (state_key);
CREATE TABLE IF NOT EXISTS steps (
  run_id TEXT NOT NULL, step_index INTEGER NOT NULL, record TEXT NOT NULL, PRIMARY KEY (run_id, step_index));
CREATE TABLE IF NOT EXISTS checkpoints (
  run_id TEXT NOT NULL, step_index INTEGER NOT NULL, record TEXT NOT NULL, PRIMARY KEY (run_id, step_index));
CREATE TABLE IF NOT EXISTS calls (
  run_id TEXT NOT NULL, step_index INTEGER NOT NULL, record BLOB NOT NULL, PRIMARY KEY (run_id, step_index));
CREATE TABLE IF NOT EXISTS faults (
  id TEXT PRIMARY KEY, parent_run_id TEXT NOT NULL, code TEXT NOT NULL, spec TEXT NOT NULL, notes TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS resume_points (
  source_run_id TEXT NOT NULL, boundary INTEGER NOT NULL, refresh INTEGER NOT NULL,
  state_key TEXT NOT NULL, rereads INTEGER NOT NULL, edits TEXT NOT NULL,
  PRIMARY KEY (source_run_id, boundary, refresh));
"""


class FingerprintMismatch(RuntimeError):
    """The store was made with different settings; mixing them would corrupt the data."""


@dataclass(frozen=True)
class RunRecord:
    """A finished run as the executor hands it over, before it is stored."""

    job: Job
    task_version: str
    termination: str
    success: bool
    n_steps: int  # total steps in the run's global numbering, including an inherited prefix
    steps: tuple[StepRecord, ...]  # this run's own steps only
    checkpoints: tuple[Checkpoint, ...]
    calls: tuple[LlmCallRecord, ...]
    parent_run_id: str | None = None
    fork_step: int | None = None  # fault: the injected step; resume: the boundary
    refresh: bool | None = None  # resume only
    fault_id: str | None = None
    applied: bool | None = None  # fault only: the planned edit changed the run
    termination_detail: str | None = None
    failed_subgoals: tuple[str, ...] = ()
    final_answer: str | None = None

    @property
    def live_calls(self) -> int:
        return sum(1 for s in self.steps if not s.llm.replayed)

    @property
    def prompt_tokens(self) -> int:
        return sum(s.llm.prompt_tokens for s in self.steps if not s.llm.replayed)

    @property
    def completion_tokens(self) -> int:
        return sum(s.llm.completion_tokens for s in self.steps if not s.llm.replayed)


@dataclass(frozen=True)
class RunRow:
    """A stored run's summary."""

    id: str
    kind: JobKind
    task_id: str
    task_version: str
    seed: int
    parent_run_id: str | None
    fork_step: int | None
    refresh: bool | None
    fault_id: str | None
    applied: bool | None
    state_key: str | None
    replicate: int | None
    termination: str
    termination_detail: str | None
    success: bool
    failed_subgoals: tuple[str, ...]
    final_answer: str | None
    n_steps: int
    live_calls: int
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True)
class ResumePointRow:
    """One way back into a failed run: restart before step ``boundary``, with or without a memory refresh."""

    source_run_id: str
    boundary: int
    refresh: bool
    state_key: str
    rereads: int  # read-only calls repeated to refresh the memory
    edits: tuple[HistoryEdit, ...]  # remembered observations the refresh replaced


class Store:
    def __init__(
        self, connection: sqlite3.Connection, path: Path, *, read_only: bool = False
    ) -> None:
        self._db = connection
        self.path = path
        self.read_only = read_only

    @classmethod
    def open(cls, path: Path) -> Store:
        path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path, isolation_level=None, timeout=60)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
        db.executescript(SCHEMA)
        store = cls(db, path)
        stored = store.meta_get("schema_version")
        if stored is None:
            store.meta_set("schema_version", str(SCHEMA_VERSION))
        elif stored != str(SCHEMA_VERSION):
            db.close()
            msg = f"{path} has store schema {stored}; this code writes schema {SCHEMA_VERSION}"
            raise FingerprintMismatch(msg)
        return store

    @classmethod
    def open_readonly(cls, path: Path) -> Store:
        """Open an existing store for reading only, so that analysis can never change it.

        No schema is created, nothing is checkpointed and, for a store left as one file (as ``close`` leaves it), no
        journal files are made next to it: the frozen data file stays byte for byte as it was.
        """
        if not path.is_file():
            msg = f"{path} does not exist"
            raise FileNotFoundError(msg)
        immutable = "" if path.with_name(path.name + "-wal").exists() else "&immutable=1"
        db = sqlite3.connect(
            f"{path.resolve().as_uri()}?mode=ro{immutable}",
            uri=True,
            isolation_level=None,
            timeout=60,
        )
        db.row_factory = sqlite3.Row
        store = cls(db, path, read_only=True)
        try:
            stored = store.meta_get("schema_version")
        except sqlite3.DatabaseError as error:
            db.close()
            msg = f"{path} is not a FAR-Evo store ({error})"
            raise FingerprintMismatch(msg) from error
        if stored != str(SCHEMA_VERSION):
            db.close()
            msg = f"{path} has store schema {stored}; this code reads schema {SCHEMA_VERSION}"
            raise FingerprintMismatch(msg)
        return store

    def close(self) -> None:
        if not self.read_only:
            self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")  # leave one self-contained file
        self._db.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """All or nothing. Nested use joins the outer transaction. Never ``await`` inside it."""
        if self._db.in_transaction:
            yield
            return
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    # -- meta, fingerprint, sessions -------------------------------------------------------------
    def meta_get(self, key: str) -> str | None:
        row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row["value"])

    def meta_set(self, key: str, value: str) -> None:
        self._db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))

    def bind(self, fingerprint: Mapping[str, Any]) -> None:
        """Record the settings on first use; afterwards refuse any run with different ones."""
        text = canonical_json(fingerprint)
        stored = self.meta_get("fingerprint")
        if stored is None:
            self.meta_set("fingerprint", text)
            self.meta_set("created_at", utcnow().isoformat())
            return
        if stored != text:
            old, new = json.loads(stored), json.loads(text)
            changed = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
            msg = (
                f"{self.path} was made with different settings ({', '.join(changed)}); "
                "use a new store file for this configuration"
            )
            raise FingerprintMismatch(msg)

    def fingerprint(self) -> dict[str, Any] | None:
        text = self.meta_get("fingerprint")
        return None if text is None else dict(json.loads(text))

    def start_session(self, info: Mapping[str, Any]) -> int:
        cursor = self._db.execute(
            "INSERT INTO sessions (started_at, info) VALUES (?, ?)",
            (utcnow().isoformat(), json.dumps(dict(info))),
        )
        return int(cursor.lastrowid or 0)

    def end_session(self, session_id: int, extra: Mapping[str, Any]) -> None:
        row = self._db.execute("SELECT info FROM sessions WHERE id = ?", (session_id,)).fetchone()
        info = {**json.loads(row["info"]), **extra} if row else dict(extra)
        self._db.execute(
            "UPDATE sessions SET ended_at = ?, info = ? WHERE id = ?",
            (utcnow().isoformat(), json.dumps(info), session_id),
        )

    def sessions(self) -> list[dict[str, Any]]:
        rows = self._db.execute("SELECT * FROM sessions ORDER BY id")
        return [
            {
                "id": r["id"],
                "started_at": r["started_at"],
                "ended_at": r["ended_at"],
                **json.loads(r["info"]),
            }
            for r in rows
        ]

    # -- jobs -------------------------------------------------------------------------------------
    def add_job(self, job: Job) -> bool:
        """Insert unless a job with this id exists. Returns whether it was new."""
        cursor = self._db.execute(
            "INSERT OR IGNORE INTO jobs (id, kind, task_id, block, stage, state_key, replicate, spec, seed) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                job.id,
                job.kind.value,
                job.task_id,
                job.block,
                job.stage,
                job.state_key,
                job.replicate,
                job.spec.model_dump_json(),
                job.seed,
            ),
        )
        return cursor.rowcount == 1

    @staticmethod
    def _job(row: sqlite3.Row) -> Job:
        return Job(
            id=row["id"],
            block=row["block"],
            seed=row["seed"],
            spec=SPEC_ADAPTER.validate_json(row["spec"]),
            state_key=row["state_key"],
        )

    def job(self, job_id: str) -> Job | None:
        row = self._db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return None if row is None else self._job(row)

    def next_job(self, exclude: Set[str] = frozenset()) -> Job | None:
        """The next pending job not in ``exclude``: fresh ones before retries, then block and stage order."""
        rows = self._db.execute(
            "SELECT * FROM jobs WHERE status = 'pending' ORDER BY attempts, block, stage, seq LIMIT ?",
            (len(exclude) + 1,),
        ).fetchall()
        return next((self._job(r) for r in rows if r["id"] not in exclude), None)

    def job_failed(self, job_id: str, error: str, *, max_attempts: int) -> bool:
        """Record a failed attempt. Returns True when the job is given up."""
        self._db.execute(
            "UPDATE jobs SET error = ?, status = CASE WHEN attempts + 1 >= ? THEN 'failed' ELSE 'pending' END, "
            "attempts = attempts + 1 WHERE id = ?",
            (error[:2000], max_attempts, job_id),
        )
        row = self._db.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return bool(row and row["status"] == "failed")

    def retry_failed_jobs(self) -> int:
        """Give every abandoned job fresh attempts (a new session is a fresh chance)."""
        cursor = self._db.execute(
            "UPDATE jobs SET status = 'pending', attempts = 0 WHERE status = 'failed'"
        )
        return cursor.rowcount

    def job_counts(self) -> dict[tuple[str, str], int]:
        rows = self._db.execute(
            "SELECT kind, status, COUNT(*) AS n FROM jobs GROUP BY kind, status"
        )
        return {(r["kind"], r["status"]): r["n"] for r in rows}

    def job_errors(self, limit: int = 5) -> list[tuple[str, str]]:
        rows = self._db.execute(
            "SELECT kind, error FROM jobs WHERE error IS NOT NULL ORDER BY seq DESC LIMIT ?",
            (limit,),
        )
        return [(r["kind"], r["error"]) for r in rows]

    def key_samples(self, state_key: str) -> tuple[int, int]:
        """(samples already planned or done for a state, the next unused replicate number)."""
        row = self._db.execute(
            "SELECT COUNT(*) AS n, COALESCE(MAX(replicate), -1) + 1 AS next FROM jobs WHERE state_key = ?",
            (state_key,),
        ).fetchone()
        return int(row["n"]), int(row["next"])

    # -- faults -----------------------------------------------------------------------------------
    def add_fault(self, spec: FaultSpec, notes: Mapping[str, Any]) -> None:
        self._db.execute(
            "INSERT OR IGNORE INTO faults (id, parent_run_id, code, spec, notes) VALUES (?, ?, ?, ?, ?)",
            (
                spec.id,
                spec.parent_trajectory_id,
                spec.code.value,
                spec.model_dump_json(),
                json.dumps(dict(notes)),
            ),
        )

    def fault(self, fault_id: str) -> FaultSpec:
        row = self._db.execute("SELECT spec FROM faults WHERE id = ?", (fault_id,)).fetchone()
        if row is None:
            msg = f"fault {fault_id} is not stored"
            raise KeyError(msg)
        return FaultSpec.model_validate_json(row["spec"])

    # -- runs -------------------------------------------------------------------------------------
    def save_run(self, record: RunRecord, *, session_id: int | None = None) -> None:
        """Write a finished run and mark its job done, all or nothing."""
        job = record.job
        run_id = job.id
        with self.transaction():
            self._db.execute(
                "INSERT INTO runs (id, kind, task_id, task_version, seed, parent_run_id, fork_step, refresh, "
                "fault_id, applied, state_key, replicate, termination, termination_detail, success, failed_subgoals, "
                "final_answer, n_steps, live_calls, prompt_tokens, completion_tokens, finished_at, session_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    job.kind.value,
                    job.task_id,
                    record.task_version,
                    job.seed,
                    record.parent_run_id,
                    record.fork_step,
                    record.refresh,
                    record.fault_id,
                    record.applied,
                    job.state_key,
                    job.replicate,
                    record.termination,
                    record.termination_detail,
                    record.success,
                    json.dumps(list(record.failed_subgoals)),
                    record.final_answer,
                    record.n_steps,
                    record.live_calls,
                    record.prompt_tokens,
                    record.completion_tokens,
                    utcnow().isoformat(),
                    session_id,
                ),
            )
            self._db.executemany(
                "INSERT INTO steps (run_id, step_index, record) VALUES (?, ?, ?)",
                [(run_id, s.step_index, s.model_dump_json()) for s in record.steps],
            )
            self._db.executemany(
                "INSERT INTO checkpoints (run_id, step_index, record) VALUES (?, ?, ?)",
                [(run_id, c.step_index, c.model_dump_json()) for c in record.checkpoints],
            )
            self._db.executemany(
                "INSERT INTO calls (run_id, step_index, record) VALUES (?, ?, ?)",
                [
                    (run_id, c.step_index, zlib.compress(c.model_dump_json().encode()))
                    for c in record.calls
                ],
            )
            self._db.execute(
                "UPDATE jobs SET status = 'done', error = NULL WHERE id = ?", (run_id,)
            )

    @staticmethod
    def _run(row: sqlite3.Row) -> RunRow:
        return RunRow(
            id=row["id"],
            kind=JobKind(row["kind"]),
            task_id=row["task_id"],
            task_version=row["task_version"],
            seed=row["seed"],
            parent_run_id=row["parent_run_id"],
            fork_step=row["fork_step"],
            refresh=None if row["refresh"] is None else bool(row["refresh"]),
            fault_id=row["fault_id"],
            applied=None if row["applied"] is None else bool(row["applied"]),
            state_key=row["state_key"],
            replicate=row["replicate"],
            termination=row["termination"],
            termination_detail=row["termination_detail"],
            success=bool(row["success"]),
            failed_subgoals=tuple(json.loads(row["failed_subgoals"])),
            final_answer=row["final_answer"],
            n_steps=row["n_steps"],
            live_calls=row["live_calls"],
            prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"],
        )

    def run(self, run_id: str) -> RunRow:
        row = self._db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            msg = f"run {run_id} is not stored"
            raise KeyError(msg)
        return self._run(row)

    def runs(self, kind: JobKind | None = None) -> list[RunRow]:
        """Stored runs in the order they finished."""
        if kind is None:
            rows = self._db.execute("SELECT * FROM runs ORDER BY seq")
        else:
            rows = self._db.execute("SELECT * FROM runs WHERE kind = ? ORDER BY seq", (kind.value,))
        return [self._run(r) for r in rows]

    def block_of(self, run_id: str) -> int:
        row = self._db.execute("SELECT block FROM jobs WHERE id = ?", (run_id,)).fetchone()
        return 0 if row is None else int(row["block"])

    def steps(self, run_id: str) -> list[StepRecord]:
        rows = self._db.execute(
            "SELECT record FROM steps WHERE run_id = ? ORDER BY step_index", (run_id,)
        )
        return [StepRecord.model_validate_json(r["record"]) for r in rows]

    def checkpoint(self, run_id: str, step_index: int) -> Checkpoint:
        row = self._db.execute(
            "SELECT record FROM checkpoints WHERE run_id = ? AND step_index = ?",
            (run_id, step_index),
        ).fetchone()
        if row is None:
            msg = f"run {run_id} holds no checkpoint for step {step_index}"
            raise KeyError(msg)
        return Checkpoint.model_validate_json(row["record"])

    def call(self, run_id: str, step_index: int) -> LlmCallRecord:
        row = self._db.execute(
            "SELECT record FROM calls WHERE run_id = ? AND step_index = ?", (run_id, step_index)
        ).fetchone()
        if row is None:
            msg = f"run {run_id} holds no model call for step {step_index}"
            raise KeyError(msg)
        return LlmCallRecord.model_validate_json(zlib.decompress(row["record"]))

    # -- resume points ----------------------------------------------------------------------------
    def add_resume_point(self, point: ResumePointRow) -> None:
        self._db.execute(
            "INSERT OR IGNORE INTO resume_points (source_run_id, boundary, refresh, state_key, rereads, edits) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                point.source_run_id,
                point.boundary,
                point.refresh,
                point.state_key,
                point.rereads,
                json.dumps([e.model_dump(mode="json") for e in point.edits]),
            ),
        )

    @staticmethod
    def _point(row: sqlite3.Row) -> ResumePointRow:
        return ResumePointRow(
            source_run_id=row["source_run_id"],
            boundary=row["boundary"],
            refresh=bool(row["refresh"]),
            state_key=row["state_key"],
            rereads=row["rereads"],
            edits=tuple(HistoryEdit.model_validate(e) for e in json.loads(row["edits"])),
        )

    def resume_point(self, source_run_id: str, boundary: int, refresh: bool) -> ResumePointRow:
        row = self._db.execute(
            "SELECT * FROM resume_points WHERE source_run_id = ? AND boundary = ? AND refresh = ?",
            (source_run_id, boundary, refresh),
        ).fetchone()
        if row is None:
            msg = f"no resume point for run {source_run_id} at step {boundary} (refresh={refresh})"
            raise KeyError(msg)
        return self._point(row)

    def resume_points(self) -> list[ResumePointRow]:
        rows = self._db.execute(
            "SELECT * FROM resume_points ORDER BY source_run_id, boundary, refresh"
        )
        return [self._point(r) for r in rows]

    def resume_points_of(self, source_run_id: str) -> list[ResumePointRow]:
        rows = self._db.execute(
            "SELECT * FROM resume_points WHERE source_run_id = ? ORDER BY boundary, refresh",
            (source_run_id,),
        )
        return [self._point(r) for r in rows]

    def resume_source_count(self, task_id: str, kind: JobKind) -> int:
        """How many failed runs of this task and kind (planted or natural) already have restarts."""
        row = self._db.execute(
            "SELECT COUNT(DISTINCT p.source_run_id) AS n FROM resume_points p "
            "JOIN runs r ON r.id = p.source_run_id WHERE r.task_id = ? AND r.kind = ?",
            (task_id, kind.value),
        ).fetchone()
        return int(row["n"])

    # -- export -----------------------------------------------------------------------------------
    def export(self, out: Path, *, prompts: bool = False) -> dict[str, int]:
        """Write the tables as JSON lines (and the settings and sessions as ``meta.json``)."""
        out.mkdir(parents=True, exist_ok=True)
        counts: dict[str, int] = {}

        def write(name: str, records: Iterator[dict[str, Any]]) -> None:
            count = 0
            with (out / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
            counts[name] = count

        def rows(table: str, order: str) -> Iterator[dict[str, Any]]:
            for row in self._db.execute(
                f"SELECT * FROM {table} ORDER BY {order}"
            ):  # names are constants below
                yield dict(row)

        def decoded(table: str, order: str, *fields: str) -> Iterator[dict[str, Any]]:
            for record in rows(table, order):
                for name in fields:
                    record[name] = json.loads(record[name])
                yield record

        write("jobs", decoded("jobs", "seq", "spec"))
        write("runs", decoded("runs", "seq", "failed_subgoals"))
        write(
            "steps",
            (
                {"run_id": r["run_id"], **json.loads(r["record"])}
                for r in rows("steps", "run_id, step_index")
            ),
        )
        write(
            "checkpoints",
            (
                {"run_id": r["run_id"], **json.loads(r["record"])}
                for r in rows("checkpoints", "run_id, step_index")
            ),
        )
        write("faults", decoded("faults", "id", "spec", "notes"))
        write(
            "resume_points", decoded("resume_points", "source_run_id, boundary, refresh", "edits")
        )
        if prompts:
            write(
                "calls",
                (
                    json.loads(zlib.decompress(r["record"]))
                    for r in rows("calls", "run_id, step_index")
                ),
            )
        meta = {"fingerprint": self.fingerprint(), "sessions": self.sessions()}
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return counts


def done_jobs(path: Path) -> int:
    """How many finished jobs a store file holds (0 for an unreadable file). Works on a copy, never in place."""
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / path.name
        for suffix in ("", "-wal", "-shm"):
            source = path.with_name(path.name + suffix)
            if source.exists():
                shutil.copyfile(source, copy.with_name(copy.name + suffix))
        try:
            db = sqlite3.connect(copy)
            try:
                row = db.execute("SELECT COUNT(*) FROM jobs WHERE status = 'done'").fetchone()
            finally:
                db.close()
        except sqlite3.Error:
            return 0
        return int(row[0])


def restore_latest(search_root: Path, target: Path) -> Path | None:
    """Copy the most advanced earlier store found under ``search_root`` to ``target`` (never overwrites ``target``)."""
    if target.exists():
        return None
    candidates = [p for p in search_root.rglob(target.name) if p.is_file()]
    if not candidates:
        return None
    best = max(candidates, key=done_jobs)
    target.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm"):
        source = best.with_name(best.name + suffix)
        if source.exists():
            shutil.copyfile(source, target.with_name(target.name + suffix))
    return best
