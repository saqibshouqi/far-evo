"""H4 of ADR 0028: the frozen panel in other worlds, and the break-even people's rate."""

# The fixtures `frozen` and `fresh` come from test_freeze.py; a test that takes one as a parameter "redefines" the import.
# ruff: noqa: F811

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from farevo.cli import main
from farevo.freeze import read_record
from farevo.futures import ASSUMED_RANGES
from farevo.sensitivity import LEVELS, crossing, kendall, parse_worlds, report
from test_freeze import fresh, frozen  # noqa: F401  (fixtures: a campaign with a final search, its record, fresh runs)

pytest.importorskip("pymoo")
pytest.importorskip("optuna")
pytest.importorskip("sklearn")
pytest.importorskip("scipy")

MEASURED = {
    "second_hit": [0.30, 0.50],
    "second_false_alarm": [0.05, 0.12],
    "judge_exact": [0.40, 0.55],
    "human_resolves": [0.40, 1.0],
}


def write_world(path: Path) -> Path:
    path.write_text(json.dumps(MEASURED), encoding="utf-8")
    return path


def argv(frozen: dict[str, Path], world: Path, out: Path, *extra: str) -> list[str]:
    sha = read_record(frozen["record"])["sha256"]
    base = ["sensitivity", "--freeze", str(frozen["record"]), "--freeze-sha256", sha]
    base += ["--steps", str(frozen["steps"]), "--scores", str(frozen["scores"])]
    base += ["--outcomes", str(frozen["outcomes"]), "--aware", str(frozen["aware"])]
    base += ["--world", "assumed", "--world", f"measured={world}", "--out", str(out)]
    return [*base, *extra]


# -- the pieces ----------------------------------------------------------------------------------------------------------------
def test_worlds_are_assumed_or_named_files(tmp_path: Path) -> None:
    worlds = parse_worlds(["assumed", f"measured={write_world(tmp_path / 'w.json')}"])
    assert list(worlds) == ["assumed", "measured"]
    assert worlds["assumed"] == ASSUMED_RANGES
    assert worlds["measured"].second_hit == (0.30, 0.50)
    assert worlds["measured"].fault_frequency == ASSUMED_RANGES.fault_frequency  # left out: kept


@pytest.mark.parametrize(
    "specs",
    [
        ["assumed"],  # nothing to compare with
        ["assumed", "assumed"],  # listed twice
        ["assumed", "measured"],  # neither the word 'assumed' nor name=path
        ["assumed", "assumed=x.json"],  # the name 'assumed' is taken
        ["assumed", "gone=does-not-exist.json"],
    ],
)
def test_worlds_that_cannot_be_compared_are_refused(specs: list[str]) -> None:
    with pytest.raises(ValueError):
        parse_worlds(specs)


def test_kendall_is_one_for_the_same_order_and_minus_one_for_the_reverse() -> None:
    a = {"p": 1.0, "q": 2.0, "r": 3.0, "s": 4.0}
    assert kendall(a, {"p": 10.0, "q": 20.0, "r": 30.0, "s": 40.0}) == pytest.approx(1.0)
    assert kendall(a, {"p": 4.0, "q": 3.0, "r": 2.0, "s": 1.0}) == pytest.approx(-1.0)


def test_kendall_is_undefined_for_two_policies_or_for_no_spread() -> None:
    assert kendall({"p": 1.0, "q": 2.0}, {"p": 1.0, "q": 2.0}) is None
    assert kendall({"p": 1.0, "q": 2.0, "r": 3.0}, {"p": 5.0, "q": 5.0, "r": 5.0}) is None


def rows_of(diffs: list[float]) -> list[dict[str, object]]:
    levels = [i / (len(diffs) - 1) for i in range(len(diffs))]
    return [
        {"human_resolves": level, "difference": {"worst-case failure": d}}
        for level, d in zip(levels, diffs, strict=True)
    ]


def test_the_crossing_is_interpolated_between_the_two_levels_that_bracket_it() -> None:
    found = crossing(rows_of([-0.04, -0.02, 0.02]))  # levels 0, 0.5, 1
    assert found["level"] == pytest.approx(0.75)
    assert "worse" in found["note"]


def test_a_crossing_can_go_the_other_way() -> None:
    found = crossing(rows_of([0.03, 0.01, -0.01, -0.03]))  # levels 0, 1/3, 2/3, 1
    assert found["level"] == pytest.approx(0.5)
    assert "better" in found["note"]


def test_no_crossing_is_said_in_words() -> None:
    better = crossing(rows_of([-0.01, -0.02, -0.03]))
    worse = crossing(rows_of([0.01, 0.02, 0.03]))
    assert better["level"] is None and "better at every level" in better["note"]
    assert worse["level"] is None and "no better at any level" in worse["note"]


def test_the_default_levels_run_from_zero_to_one() -> None:
    assert LEVELS[0] == 0.0 and LEVELS[-1] == 1.0 and len(LEVELS) == 11


# -- end to end ----------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sensitivity(frozen: dict[str, Path]) -> Path:
    out = frozen["root"] / "sensitivity"
    world = write_world(frozen["root"] / "measured-world.json")
    assert main(argv(frozen, world, out, "--levels", "0", "0.5", "1")) == 0
    return out


def test_the_command_writes_the_results_and_a_report(sensitivity: Path) -> None:
    results = json.loads((sensitivity / "sensitivity.json").read_text(encoding="utf-8"))
    text = (sensitivity / "sensitivity.md").read_text(encoding="utf-8")
    assert results["reference"] == "assumed"
    assert set(results["panel"]) == {"assumed", "measured"}
    assert "frozen policy" in results["panel"]["assumed"]
    assert len(results["break_even"]["assumed"]["rows"]) == 3
    assert set(results["agreement"]["measured"]["tau"]) == {
        "worst-case failure",
        "mean failure",
        "cost",
        "harm",
    }
    assert "Kendall" in text and "Break-even" in text


def test_a_policy_is_scored_the_same_in_the_same_world(sensitivity: Path) -> None:
    """The reference world repeats the record's own scoring of the panel: nothing is re-chosen."""
    results = json.loads((sensitivity / "sensitivity.json").read_text(encoding="utf-8"))
    for row in results["break_even"]["assumed"]["rows"]:
        assert row["difference"]["worst-case failure"] == pytest.approx(
            row["evolved"]["worst-case failure"] - row["simple"]["worst-case failure"]
        )


def test_a_person_who_always_helps_cannot_make_a_policy_that_asks_less_often_worse(
    sensitivity: Path,
) -> None:
    """More help from a person never raises a policy's failure rate: along the levels, every policy's score is non-increasing."""
    results = json.loads((sensitivity / "sensitivity.json").read_text(encoding="utf-8"))
    rows = results["break_even"]["assumed"]["rows"]
    for who in ("evolved", "simple", "judge"):
        fails = [r[who]["worst-case failure"] for r in rows]
        assert all(b <= a + 1e-9 for a, b in itertools.pairwise(fails)), (who, fails)


def test_the_command_is_reproducible(frozen: dict[str, Path], sensitivity: Path) -> None:
    again = frozen["root"] / "sensitivity-again"
    world = frozen["root"] / "measured-world.json"
    assert main(argv(frozen, world, again, "--levels", "0", "0.5", "1")) == 0
    first = json.loads((sensitivity / "sensitivity.json").read_text(encoding="utf-8"))
    second = json.loads((again / "sensitivity.json").read_text(encoding="utf-8"))
    assert first == second


def test_it_refuses_tables_that_are_not_the_recorded_runs(
    frozen: dict[str, Path],
    fresh: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    other = {**frozen, "steps": fresh["steps"]}
    world = frozen["root"] / "measured-world.json"
    write_world(world)
    assert main(argv(other, world, frozen["root"] / "nope")) == 2
    assert "not the one the policy was frozen from" in capsys.readouterr().out
    assert not (frozen["root"] / "nope").exists()


def test_it_refuses_a_hash_that_was_not_written_down(
    frozen: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    world = write_world(frozen["root"] / "measured-world.json")
    bad = argv(frozen, world, frozen["root"] / "nope2")
    bad[bad.index("--freeze-sha256") + 1] = "0" * 64
    assert main(bad) == 2
    assert "REFUSED" in capsys.readouterr().out


def test_it_needs_two_worlds(frozen: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    sha = read_record(frozen["record"])["sha256"]
    args = ["sensitivity", "--freeze", str(frozen["record"]), "--freeze-sha256", sha]
    args += ["--steps", str(frozen["steps"]), "--scores", str(frozen["scores"])]
    args += ["--outcomes", str(frozen["outcomes"]), "--aware", str(frozen["aware"])]
    args += ["--world", "assumed", "--out", str(frozen["root"] / "nope3")]
    assert main(args) == 2
    assert "at least two worlds" in capsys.readouterr().out


def test_the_report_names_the_verdict_and_the_break_even(sensitivity: Path) -> None:
    results = json.loads((sensitivity / "sensitivity.json").read_text(encoding="utf-8"))
    text = report(results)
    assert "the verdict" in text
    for world in ("assumed", "measured"):
        assert f"* {world}:" in text
