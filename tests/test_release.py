"""The repository is what its documents say it is.

These tests read the repository only: no database, no model and no network. They run the verifier (``scripts/verify_release.py``:
code hash, registered files, manifests, links, sizes), check that the results page is exactly what the result files give, and
check that the numbers on the front page come from that results page.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def verify() -> ModuleType:
    return _load("verify_release")


def test_verifier_finds_nothing_wrong(
    verify: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    code = verify.main([])
    report = capsys.readouterr().out
    assert code == 0, report
    assert " 0 failed" in report, report
    assert "code hash" in report and "registered files" in report


def test_results_page_is_exactly_what_the_result_files_give(
    capsys: pytest.CaptureFixture[str],
) -> None:
    summary = _load("make_results_summary")
    code = summary.main(["--check"])
    assert code == 0, capsys.readouterr().out


def test_front_page_numbers_come_from_the_results_page() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    start, end = "<!-- headline:start -->", "<!-- headline:end -->"
    assert readme.count(start) == 1 and readme.count(end) == 1
    block = readme.split(start)[1].split(end)[0]
    results = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")

    numbers = re.findall(r"[+-]?\d+(?:\.\d+)?%?", block)
    measured = sorted({n for n in numbers if "." in n or "%" in n})
    assert len(measured) >= 15, "the headline block should carry its numbers"
    missing = [n for n in measured if n not in results]
    assert not missing, f"numbers on the front page that the results page does not hold: {missing}"


def test_every_decision_record_is_in_the_index() -> None:
    index = (ROOT / "docs" / "decisions" / "README.md").read_text(encoding="utf-8")
    records = sorted(p.name for p in (ROOT / "docs" / "decisions").glob("00*.md"))
    assert len(records) == 7
    assert [name for name in records if name not in index] == []


def test_every_documentation_page_is_in_the_index() -> None:
    index = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    pages = sorted(p.name for p in (ROOT / "docs").glob("*.md") if p.name != "README.md")
    assert len(pages) >= 11
    assert [name for name in pages if name not in index] == []


def test_data_folders_are_all_described() -> None:
    """``data/README.md`` and ``results/README.md`` name every top-level folder they hold."""
    for top in ("data", "results"):
        index = (ROOT / top / "README.md").read_text(encoding="utf-8")
        folders = sorted(p.name for p in (ROOT / top).iterdir() if p.is_dir())
        assert [name for name in folders if name not in index] == [], top
