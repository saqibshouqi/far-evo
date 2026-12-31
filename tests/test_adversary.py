"""Amendment 1g of ADR 0028: the worlds in which the frozen policy does worst (exploratory)."""

# The fixtures `frozen` and `fresh` come from test_freeze.py; a test that takes one as a parameter "redefines" the import.
# ruff: noqa: F811

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from farevo.adversary import (
    EVOLVED,
    PEOPLE,
    QUANTITIES,
    SIMPLE,
    box_of,
    evolve,
    latin_unit,
    prediction_8,
    quantiles,
    report,
    values_at,
)
from farevo.cli import main
from farevo.freeze import read_record
from farevo.futures import ASSUMED_RANGES
from farevo.sensitivity import parse_worlds
from test_freeze import fresh, frozen  # noqa: F401  (fixtures: a campaign with a final search, its record, fresh runs)

pytest.importorskip("pymoo")
pytest.importorskip("optuna")
pytest.importorskip("sklearn")
pytest.importorskip("scipy")

SMALL = ["--futures", "8", "--cloud", "12", "--generations", "2"]


def argv(frozen: dict[str, Path], out: Path, *extra: str, sha: str | None = None) -> list[str]:
    sha = sha or read_record(frozen["record"])["sha256"]
    base = ["adversary", "--freeze", str(frozen["record"]), "--freeze-sha256", sha]
    base += ["--steps", str(frozen["steps"]), "--scores", str(frozen["scores"])]
    base += ["--outcomes", str(frozen["outcomes"]), "--aware", str(frozen["aware"])]
    base += ["--world", "assumed", "--out", str(out)]
    return [*base, *SMALL, *extra]


# -- the pieces ----------------------------------------------------------------------------------------------------------------
def test_the_box_is_the_lowest_low_and_the_highest_high_of_every_quantity() -> None:
    measured = replace(ASSUMED_RANGES, second_hit=(0.30, 0.50), human_resolves=(0.40, 1.0))
    box = box_of({"assumed": ASSUMED_RANGES, "measured": measured})
    assert box.second_hit == (0.30, 0.95)
    assert box.human_resolves == (0.40, 1.0)
    assert box.fault_frequency == ASSUMED_RANGES.fault_frequency
    assert box_of({"assumed": ASSUMED_RANGES}) == ASSUMED_RANGES
    with pytest.raises(ValueError, match="at least one"):
        box_of({})


def test_a_point_sits_between_the_ends_and_the_fault_frequency_is_on_a_log_scale() -> None:
    low, high = values_at(ASSUMED_RANGES, [0.0] * 6), values_at(ASSUMED_RANGES, [1.0] * 6)
    middle = values_at(ASSUMED_RANGES, [0.5] * 6)
    for name in QUANTITIES:
        lo, hi = getattr(ASSUMED_RANGES, name)
        assert low[name] == pytest.approx(lo) and high[name] == pytest.approx(hi)
    lo, hi = ASSUMED_RANGES.fault_frequency
    assert middle["fault_frequency"] == pytest.approx(math.sqrt(lo * hi))  # the geometric middle
    lo, hi = ASSUMED_RANGES.second_hit
    assert middle["second_hit"] == pytest.approx((lo + hi) / 2)  # the others are linear
    with pytest.raises(ValueError, match="6 numbers"):
        values_at(ASSUMED_RANGES, [0.5] * 5)


def test_a_latin_hypercube_puts_one_point_in_every_bin_of_every_axis() -> None:
    units = latin_unit(10, 4, seed=3)
    assert units.shape == (10, 4) and units.min() >= 0.0 and units.max() < 1.0
    for axis in range(4):
        assert sorted(np.floor(units[:, axis] * 10).astype(int)) == list(range(10))
    assert np.array_equal(units, latin_unit(10, 4, seed=3))  # the seed fixes it


def test_the_evolution_strategy_finds_the_best_point_of_a_simple_function_either_way() -> None:
    target = np.array([0.8, 0.2, 0.5])

    def distance(u: np.ndarray) -> float:
        return float(np.sum((u - target) ** 2))

    nearest = evolve(distance, 3, seed=1, maximise=False, generations=40)
    assert np.allclose(nearest["unit"], target, atol=0.1)
    assert nearest["evaluations"] == 8 + 24 * 40 and len(nearest["trace"]) == 41
    assert nearest["trace"] == sorted(nearest["trace"], reverse=True)  # it never gets worse
    farthest = evolve(distance, 3, seed=1, maximise=True, generations=40)
    assert farthest["value"] > 1.2  # a corner of the cube is far away (the farthest is 1.53)
    assert farthest["trace"] == sorted(farthest["trace"])
    assert (
        evolve(distance, 3, seed=1, maximise=False, generations=40) == nearest
    )  # the seed fixes it


def test_with_no_generation_the_strategy_returns_the_best_of_its_first_parents() -> None:
    found = evolve(lambda u: float(u[0]), 2, seed=5, maximise=True, mu=6, generations=0)
    assert found["evaluations"] == 6 and found["trace"] == [found["value"]]
    assert found["value"] == pytest.approx(
        found["unit"][0]
    )  # the point it names is the point it scored


def test_the_evolution_strategy_refuses_nonsense_sizes() -> None:
    with pytest.raises(ValueError):
        evolve(lambda u: 0.0, 2, seed=0, maximise=True, mu=0)


def test_the_summary_of_a_list_of_numbers() -> None:
    q = quantiles([float(i) for i in range(101)])
    assert q["min"] == 0.0 and q["max"] == 100.0 and q["median"] == 50.0
    assert q["p05"] == pytest.approx(5.0) and q["p95"] == pytest.approx(95.0)


def test_prediction_8_holds_only_when_the_people_rate_moves_the_difference_most() -> None:
    rows = [{"quantity": PEOPLE, "swing": 0.03}, {"quantity": "second_hit", "swing": 0.01}]
    assert prediction_8(rows)["held"] is True
    assert prediction_8(rows[::-1])["held"] is False
    assert prediction_8(rows[::-1])["largest_swing"] == "second_hit"


def test_one_world_is_enough_for_the_box_but_not_for_a_comparison() -> None:
    assert list(parse_worlds(["assumed"], minimum=1)) == ["assumed"]
    with pytest.raises(ValueError, match="at least two"):
        parse_worlds(["assumed"])
    with pytest.raises(ValueError, match="at least 1 world"):
        parse_worlds([], minimum=1)


# -- the command ---------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def adversary_out(frozen: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("adversary")
    assert main(argv(frozen, out)) == 0
    return out


def test_the_command_writes_the_tornado_the_cloud_and_the_two_extreme_worlds(
    adversary_out: Path,
) -> None:
    results = json.loads((adversary_out / "adversary.json").read_text(encoding="utf-8"))
    assert results["metric"] == "mean failure" and results["futures_per_world"] == 8
    assert set(results["box"]) == set(QUANTITIES) and results["evaluations"] > 0
    swings = [row["swing"] for row in results["tornado"]]
    assert len(swings) == len(QUANTITIES) and swings == sorted(swings, reverse=True)
    cloud = results["cloud"]
    assert cloud["worlds"] == 12 and len(cloud["points"]) == 12
    assert 0 <= cloud["frozen_better"] <= 12
    assert cloud["frozen_better"] == sum(p["difference"] < 0 for p in cloud["points"])
    worst, best = results["extremes"]["worst"], results["extremes"]["best"]
    assert worst["value"] >= best["value"]
    for e in (worst, best):
        assert set(e["world"]) == set(QUANTITIES) and {EVOLVED, SIMPLE} <= set(e["rows"])
        for name, (low, high) in results["box"].items():
            assert low - 1e-9 <= e["world"][name] <= high + 1e-9  # inside the box
        assert e["value"] == pytest.approx(
            e["rows"][EVOLVED]["mean failure"] - e["rows"][SIMPLE]["mean failure"]
        )
    text = (adversary_out / "adversary.md").read_text(encoding="utf-8")
    assert "Prediction 8" in text and "Tornado" in text and report(results) == text


def test_the_command_is_repeatable_from_its_seed(
    frozen: dict[str, Path], adversary_out: Path, tmp_path: Path
) -> None:
    assert main(argv(frozen, tmp_path)) == 0
    same = (tmp_path / "adversary.json").read_text(encoding="utf-8")
    assert same == (adversary_out / "adversary.json").read_text(encoding="utf-8")
    assert main(argv(frozen, tmp_path / "other", "--seed", "30")) == 0
    other = (tmp_path / "other" / "adversary.json").read_text(encoding="utf-8")
    assert other != same


def test_the_command_refuses_a_wrong_hash_and_runs_that_are_not_the_recorded_ones(
    frozen: dict[str, Path],
    fresh: dict[str, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(argv(frozen, tmp_path / "a", sha="0" * 64)) == 2
    swapped = {**frozen, "steps": fresh["steps"]}
    assert main(argv(swapped, tmp_path / "b")) == 2
    assert "not the one the policy was frozen from" in capsys.readouterr().out
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()  # nothing was written
