"""Shared stores for the tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from farevo.store import Store
from helpers import mock_config, run_mock


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    with Store.open(tmp_path / "farevo.sqlite") as opened:
        yield opened


@pytest.fixture(scope="session")
def finished(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Store]:
    """One complete mock campaign, shared by tests that only read it."""
    with Store.open(tmp_path_factory.mktemp("finished") / "farevo.sqlite") as opened:
        run_mock(opened, mock_config())
        yield opened


@pytest.fixture(scope="session")
def reference(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Store]:
    """A campaign on one task whose agent always follows the plan, so only planted faults can make it fail."""
    with Store.open(tmp_path_factory.mktemp("reference") / "farevo.sqlite") as opened:
        run_mock(opened, mock_config("mock-reference", tasks=("library_fines",), clean_reps=1))
        yield opened
