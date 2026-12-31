"""The database: one configuration per file, finished runs written whole or not at all, and safe to carry over."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from farevo.config import core_registry
from farevo.execute import Executor
from farevo.jobs import CleanSpec, Job, make_job
from farevo.llm import mock_provider
from farevo.store import FingerprintMismatch, RunRecord, Store, done_jobs, restore_latest
from helpers import mock_config, run_mock


def clean_job(rep: int, block: int = 0) -> Job:
    return make_job(CleanSpec(task_id="library_fines", rep=rep), block=block, seed=rep)


async def record_of(store: Store, job: Job) -> RunRecord:
    config = mock_config("mock-reference")
    return await Executor(store, config, mock_provider(core_registry()), core_registry()).execute(
        job
    )


def test_one_store_holds_one_configuration(store: Store) -> None:
    store.bind(mock_config().fingerprint())
    store.bind(mock_config(clean_reps=9).fingerprint())  # the plan is not part of it
    with pytest.raises(FingerprintMismatch, match="actor, seed"):
        store.bind(mock_config("mock-reference", seed=12).fingerprint())


def test_a_failed_transaction_leaves_nothing(store: Store) -> None:
    def add_then_fail() -> None:
        with store.transaction():
            store.add_job(clean_job(0))
            raise RuntimeError

    with pytest.raises(RuntimeError):
        add_then_fail()
    assert store.job_counts() == {}


async def test_a_run_is_saved_whole_or_not_at_all(store: Store) -> None:
    job = clean_job(0)
    store.add_job(job)
    record = await record_of(store, job)
    broken = replace(record, steps=(*record.steps, record.steps[0]))  # the same step twice
    with pytest.raises(sqlite3.IntegrityError):
        store.save_run(broken)
    assert store.runs() == [] and store.steps(job.id) == []
    assert store.job_counts() == {("clean", "pending"): 1}

    store.save_run(record)
    assert store.job_counts() == {("clean", "done"): 1}
    assert store.call(job.id, 0).messages == record.calls[0].messages  # stored compressed


def test_fresh_jobs_come_before_retries_and_low_blocks_first(store: Store) -> None:
    jobs = [clean_job(0, block=3), clean_job(1, block=1), clean_job(2, block=2)]
    for job in jobs:
        assert store.add_job(job) and not store.add_job(job)
    first = store.next_job()
    assert first is not None and first.id == jobs[1].id
    assert not store.job_failed(first.id, "busy", max_attempts=2)
    second = store.next_job()
    assert second is not None and second.id == jobs[2].id
    third = store.next_job({second.id})
    assert third is not None and third.id == jobs[0].id
    assert store.job_failed(first.id, "busy", max_attempts=2)
    assert store.retry_failed_jobs() == 1


def test_export_writes_every_table(finished: Store, tmp_path: Path) -> None:
    counts = finished.export(tmp_path, prompts=True)
    assert counts["runs"] == len(finished.runs()) and counts["calls"] > 0
    for name, count in counts.items():
        lines = (tmp_path / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == count
        assert all(isinstance(json.loads(line), dict) for line in lines[:5])
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["fingerprint"] == finished.fingerprint() and meta["sessions"]


def test_the_furthest_earlier_store_is_restored_and_nothing_overwritten(tmp_path: Path) -> None:
    attached = tmp_path / "input"
    for name, tasks in (("old", ("library_fines",)), ("new", ("library_fines", "grade_book"))):
        with Store.open(attached / name / "farevo.sqlite") as store:
            run_mock(store, mock_config("mock-reference", tasks=tasks, clean_reps=1))
    target = tmp_path / "working" / "farevo.sqlite"

    source = restore_latest(attached, target)
    assert source == attached / "new" / "farevo.sqlite"
    assert done_jobs(target) == done_jobs(source) > done_jobs(attached / "old" / "farevo.sqlite")
    assert restore_latest(attached, target) is None
    (tmp_path / "junk.sqlite").write_text("not a database", encoding="utf-8")
    assert done_jobs(tmp_path / "junk.sqlite") == 0


# -- reading a store without any chance of changing it ---------------------------------------------------------------
def test_a_store_opened_read_only_is_left_exactly_as_it_was(tmp_path: Path) -> None:
    path = tmp_path / "farevo.sqlite"
    with Store.open(path) as store:
        store.meta_set("note", "kept")
    before, stamp = path.read_bytes(), path.stat().st_mtime_ns
    with Store.open_readonly(path) as reader:
        assert reader.read_only and reader.meta_get("note") == "kept"
        with pytest.raises(sqlite3.OperationalError):
            reader.meta_set("note", "changed")
        with pytest.raises(sqlite3.OperationalError):
            reader.bind({"actor": "x"})
    assert path.read_bytes() == before and path.stat().st_mtime_ns == stamp
    assert [p.name for p in tmp_path.iterdir()] == ["farevo.sqlite"]  # no journal files left behind


def test_a_store_still_being_written_can_be_read(tmp_path: Path) -> None:
    path = tmp_path / "farevo.sqlite"
    with Store.open(path) as writer:
        writer.meta_set("note", "committed")
        with Store.open_readonly(path) as reader:
            assert reader.meta_get("note") == "committed"


def test_read_only_open_refuses_what_is_not_a_store(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Store.open_readonly(tmp_path / "missing.sqlite")
    text = tmp_path / "text.sqlite"
    text.write_bytes(b"this is not a database at all, just some text " * 20)
    with pytest.raises(FingerprintMismatch, match="not a FAR-Evo store"):
        Store.open_readonly(text)
    empty = tmp_path / "empty.sqlite"
    sqlite3.connect(empty).close()
    with pytest.raises(FingerprintMismatch, match="not a FAR-Evo store"):
        Store.open_readonly(empty)
    odd = tmp_path / "odd.sqlite"
    with Store.open(odd) as store:
        store.meta_set("schema_version", "99")
    with pytest.raises(FingerprintMismatch, match="schema 99"):
        Store.open_readonly(odd)
