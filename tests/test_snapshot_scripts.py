"""The scripts that prepare the interim and the final look at the sealed fresh runs (ADR 0027, amendment 1).

They live in ``scripts/`` (not in the package), so the tests load them by path. Everything here uses a made-up database and
made-up tables: no recorded or fresh run is read."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sqlite3
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def counts() -> ModuleType:
    return _load("fresh_counts")


@pytest.fixture(scope="module")
def cut() -> ModuleType:
    return _load("snapshot_cut")


@pytest.fixture(scope="module")
def replication() -> ModuleType:
    return _load("replication_filter")


# a made-up store: two clean runs of one task (A1, A2) and one of another (B1); A1 has a planted failure with two restarts,
# A2 has a planted failure with one restart, B1 failed on its own and has one restart
RUNS = [
    # id, kind, task, parent, replicate, applied, success
    ("a1", "clean", "task_a", None, 1, None, 1),
    ("a2", "clean", "task_a", None, 2, None, 1),
    ("b1", "clean", "task_b", None, 1, None, 0),
    ("f1", "fault", "task_a", "a1", None, 1, 0),
    ("f2", "fault", "task_a", "a2", None, 1, 0),
    ("r1", "resume", "task_a", "f1", 1, None, 1),
    ("r2", "resume", "task_a", "f1", 2, None, 0),
    ("r3", "resume", "task_a", "f2", 1, None, 1),
    ("r4", "resume", "task_b", "b1", 1, None, 1),
]


@pytest.fixture
def store(tmp_path: Path) -> Path:
    path = tmp_path / "fresh.sqlite"
    db = sqlite3.connect(path)
    db.execute("create table meta (key text primary key, value text not null)")
    db.executemany(
        "insert into meta values (?, ?)",
        [
            ("fingerprint", json.dumps({"seed": 5000011})),
            ("model_revision", "b968826d9c46dd6066d109eabc6255188de91218"),
        ],
    )
    db.execute(
        "create table sessions (id integer primary key, started_at text, ended_at text, info text)"
    )
    db.execute(
        "insert into sessions values (1, '2026-12-25T05:51:57+00:00', '2026-12-25T14:29:57+00:00', '{}')"
    )
    db.execute(
        "create table jobs (seq integer primary key, id text, kind text, task_id text, status text,"
        " attempts integer, error text)"
    )
    db.executemany(
        "insert into jobs (id, kind, task_id, status, attempts, error) values (?, ?, ?, ?, ?, ?)",
        [
            ("j1", "clean", "task_a", "done", 1, None),
            ("j2", "resume", "task_a", "pending", 0, None),
        ],
    )
    db.execute(
        "create table runs (id text unique, kind text, task_id text, parent_run_id text, replicate integer,"
        " applied integer, success integer)"
    )
    db.executemany("insert into runs values (?, ?, ?, ?, ?, ?, ?)", RUNS)
    db.commit()
    db.close()
    return path


def test_minimum_detectable_effect_matches_the_registered_numbers(counts: ModuleType) -> None:
    # ADR 0028 amendment 2: 2.3 points for F = 30, 1.9 for 45, 1.5 for 67
    assert counts.minimum_detectable_effect(30) == pytest.approx(2.3, abs=0.05)
    assert counts.minimum_detectable_effect(45) == pytest.approx(1.9, abs=0.05)
    assert counts.minimum_detectable_effect(67) == pytest.approx(1.5, abs=0.05)
    assert counts.minimum_detectable_effect(9) == pytest.approx(1.53 * math.sqrt(67 / 9), abs=0.01)
    with pytest.raises(ValueError, match="at least one parent"):
        counts.minimum_detectable_effect(0)


def test_counts_report_only_counts(counts: ModuleType, store: Path) -> None:
    found = counts.counts(store)
    assert found["seed"] == 5000011
    assert found["runs"] == {"clean": 3, "fault": 2, "resume": 4}
    assert found["planted_failures"] == 2
    assert found["planted_failures_with_restarts"] == 2
    assert found["parents_with_restarted_failures"] == 2  # a1 and a2
    assert found["per_task"]["task_a"] == {"clean": 2, "planted_failures": 2}
    assert found["duplicate_run_ids"] == 0
    # nothing about success or failure rates, scores or checks is in the output
    assert not {"success_rate", "failure_rate", "scores", "auc"} & set(found)


def test_counts_open_the_store_read_only(counts: ModuleType, store: Path) -> None:
    before = store.read_bytes()
    counts.counts(store)
    assert store.read_bytes() == before


def test_the_cut_lists_clean_runs_only_and_refuses_a_second_write(
    cut: ModuleType,
    store: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cut.clean_run_ids(store) == ["a1", "a2", "b1"]
    out = tmp_path / "snapshot1-clean-runs.txt"
    monkeypatch.setattr("sys.argv", ["snapshot_cut.py", str(store), "--out", str(out)])
    assert cut.main() == 0
    record = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["clean_runs"] == 3
    assert record["list_sha256"] == cut.sha256_of(out)
    assert out.read_text(encoding="utf-8") == "a1\na2\nb1\n"
    assert cut.main() == 2  # a list is written once
    assert "written once" in capsys.readouterr().out


def _write(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _read(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.reader(file))[1:]


def test_roots_follow_the_chain_to_the_clean_run(replication: ModuleType, store: Path) -> None:
    roots, clean_by_replicate = replication.load_roots(store)
    assert roots["a1"] == "a1"
    assert roots["f1"] == "a1"
    assert roots["r2"] == "a1"  # a restart of a planted failure of a1
    assert roots["r3"] == "a2"
    assert roots["r4"] == "b1"  # a restart of a natural failure
    assert clean_by_replicate[("task_a", 2)] == "a2"


def test_the_replication_part_keeps_only_the_later_parents(
    replication: ModuleType, store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = tmp_path / "steps.csv"
    outcomes = tmp_path / "outcomes.csv"
    aware = tmp_path / "reread-aware.csv"
    _write(
        steps,
        ["run_id", "task_id", "kind", "parent_run_id", "step"],
        [
            ["a1", "task_a", "clean", "", "0"],
            ["a2", "task_a", "clean", "", "0"],
            ["b1", "task_b", "clean", "", "0"],
            ["f1", "task_a", "fault", "a1", "0"],
            ["f2", "task_a", "fault", "a2", "0"],
            ["f2", "task_a", "fault", "a2", "1"],
        ],
    )
    _write(
        outcomes,
        ["table", "task_id", "source_run_id", "source_kind", "boundary", "replicate", "success"],
        [
            ["root", "task_a", "", "", "0", "1", "1"],  # the clean run a1
            ["root", "task_a", "", "", "0", "2", "1"],  # the clean run a2
            ["root", "task_b", "", "", "0", "1", "0"],  # the clean run b1
            ["point", "task_a", "f1", "fault", "3", "1", "1"],
            ["point", "task_a", "f1", "fault", "3", "2", "0"],
            ["point", "task_a", "f2", "fault", "3", "1", "1"],
            ["point", "task_b", "b1", "clean", "2", "1", "1"],
        ],
    )
    _write(
        aware,
        ["run_id", "step", "plain_alarm"],
        [["a1", "0", "0"], ["f2", "0", "1"], ["b1", "0", "0"]],
    )
    exclude = tmp_path / "snapshot1-clean-runs.txt"
    exclude.write_text(
        "a1\nb1\n", encoding="utf-8"
    )  # snapshot 1 had the runs a1 and b1; a2 came later
    monkeypatch.setattr(
        "sys.argv",
        [
            "replication_filter.py",
            "--store",
            str(store),
            "--exclude",
            str(exclude),
            "--steps",
            str(steps),
            "--outcomes",
            str(outcomes),
            "--aware",
            str(aware),
        ],
    )
    assert replication.main() == 0
    assert [r[0] for r in _read(steps)] == ["a2", "f2", "f2"]
    assert [(r[0], r[2], r[5]) for r in _read(outcomes)] == [
        ("root", "", "2"),
        ("point", "f2", "1"),
    ]
    assert [r[0] for r in _read(aware)] == ["f2"]
    # the originals are kept next to the filtered tables
    assert len(_read(tmp_path / "steps.all.csv")) == 6
    assert len(_read(tmp_path / "outcomes.all.csv")) == 7
    # a table is filtered once
    with pytest.raises(SystemExit, match="already filtered"):
        replication.filter_csv(steps, lambda _ix, _row: True, label="steps")


def test_a_list_with_a_run_that_is_not_in_the_store_is_refused(
    replication: ModuleType,
    store: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name, header in (
        ("steps.csv", ["run_id"]),
        ("outcomes.csv", ["table", "task_id", "source_run_id", "replicate"]),
        ("reread-aware.csv", ["run_id"]),
    ):
        _write(tmp_path / name, header, [])
    exclude = tmp_path / "list.txt"
    exclude.write_text("a1\nnot-a-run\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "replication_filter.py",
            "--store",
            str(store),
            "--exclude",
            str(exclude),
            "--steps",
            str(tmp_path / "steps.csv"),
            "--outcomes",
            str(tmp_path / "outcomes.csv"),
            "--aware",
            str(tmp_path / "reread-aware.csv"),
        ],
    )
    assert replication.main() == 2
    assert "wrong store or wrong list" in capsys.readouterr().out
