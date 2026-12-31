"""The ``steps`` and ``risk`` commands: end to end on the mock campaign, safe on a finished store, and optional."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from farevo.cli import main
from farevo.config import file_sha256
from farevo.steptable import FIXED_COLUMNS
from farevo.store import Store


@pytest.fixture(scope="module")
def finished_file(tmp_path_factory: pytest.TempPathFactory, finished: Store) -> Path:
    """The shared mock campaign as a closed single file, the way a finished Kaggle store arrives."""
    path = tmp_path_factory.mktemp("closed") / "farevo.sqlite"
    source, target = sqlite3.connect(finished.path), sqlite3.connect(path)
    source.backup(target)
    source.close()
    target.close()
    with Store.open(path):
        pass  # closing checkpoints the journal into the file
    return path


@pytest.fixture(scope="module")
def steps_csv(finished_file: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("steps") / "steps.csv"
    assert main(["steps", "--store", str(finished_file), "--out", str(path)]) == 0
    return path


def test_steps_writes_the_table_and_where_it_came_from(
    steps_csv: Path, finished_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    info = json.loads(steps_csv.with_suffix(".json").read_text(encoding="utf-8"))
    assert info["store"] == "farevo.sqlite" and info["store_sha256"] == file_sha256(finished_file)
    assert info["rows"] > info["own_rows"] > 100 and info["mistake_rows"] > 0
    assert info["clean_runs"] > 0 and info["planted_runs"] > 0 and len(info["features"]) == 32
    header = steps_csv.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert tuple(header[: len(FIXED_COLUMNS)]) == FIXED_COLUMNS
    assert len(info["farevo_code_hash"]) == 16


def test_steps_leaves_a_read_only_store_exactly_as_it_was(
    finished_file: Path, tmp_path: Path
) -> None:
    frozen = tmp_path / "frozen" / "farevo.sqlite"
    frozen.parent.mkdir()
    frozen.write_bytes(finished_file.read_bytes())
    frozen.chmod(stat.S_IREAD)  # as data/farevo-frozen.sqlite is kept
    before, stamp = frozen.read_bytes(), frozen.stat().st_mtime_ns
    try:
        assert main(["steps", "--store", str(frozen), "--out", str(tmp_path / "steps.csv")]) == 0
        assert frozen.read_bytes() == before and frozen.stat().st_mtime_ns == stamp
        assert [p.name for p in frozen.parent.iterdir()] == ["farevo.sqlite"]
    finally:
        frozen.chmod(stat.S_IWRITE | stat.S_IREAD)


def test_steps_on_a_missing_store_is_a_refusal_not_a_crash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(
            ["steps", "--store", str(tmp_path / "nothing.sqlite"), "--out", str(tmp_path / "s.csv")]
        )
        == 2
    )
    assert "REFUSED" in capsys.readouterr().out
    assert not (tmp_path / "nothing.sqlite").exists()  # asking did not create an empty store


def test_risk_runs_on_the_steps_of_a_mock_campaign(steps_csv: Path, tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    out = tmp_path / "risk"
    argv = ["risk", "--steps", str(steps_csv), "--out", str(out), "--no-tune", "--bootstrap", "30"]
    assert main([*argv, "--models", "position", "gbt"]) == 0
    results = json.loads((out / "risk-results.json").read_text(encoding="utf-8"))
    assert set(results["models"]) == {"position", "gbt"}
    assert (
        results["counts"]["pool_mistakes"] > 0
        and 0 <= results["models"]["gbt"]["auc"]["value"] <= 1
    )
    assert (out / "risk-report.md").read_text(encoding="utf-8").startswith("# FAR-Evo risk model")
    assert results["setup"]["steps_sha256"] == file_sha256(steps_csv)


def test_risk_refuses_bad_arguments_and_bad_files(
    steps_csv: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("sklearn")
    base = ["risk", "--steps", str(steps_csv), "--out", str(tmp_path / "r")]
    assert main([*base, "--folds", "3,x"]) == 2 and "--folds" in capsys.readouterr().out
    other = tmp_path / "other.csv"
    other.write_text("a,b\n1,2\n", encoding="utf-8")
    assert main(["risk", "--steps", str(other), "--out", str(tmp_path / "r")]) == 2
    assert "not a step table" in capsys.readouterr().out
    assert main(["risk", "--steps", str(tmp_path / "gone.csv"), "--out", str(tmp_path / "r")]) == 2
    assert not (tmp_path / "r").exists()  # nothing half-written


def test_risk_says_what_to_install_when_the_analysis_libraries_are_missing(
    steps_csv: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(
        sys.modules, "farevo.riskreport", None
    )  # as if scikit-learn could not be imported
    assert main(["risk", "--steps", str(steps_csv), "--out", str(tmp_path / "r")]) == 2
    assert "uv sync --extra analysis" in capsys.readouterr().out


def test_the_runner_never_imports_the_analysis_libraries() -> None:
    """Kaggle installs only the core dependencies, so importing the command line must not need scikit-learn."""
    code = (
        "import sys, farevo.cli\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in {'sklearn', 'scipy', 'joblib', 'pymoo', 'optuna'})\n"
        "assert not bad, bad\n"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env=os.environ,
    )
    assert done.returncode == 0, done.stderr
