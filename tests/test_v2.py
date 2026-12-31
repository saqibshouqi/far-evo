"""The v2 pieces of ADR 0028: random keys and the newer searches on five objectives, the baselines that may ask, the
write-aware verdicts and a small campaign, run and analysed end to end on the synthetic world."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from farevo.baselines import ASK_GRID, simple_candidates_ask, with_asking
from farevo.cli import main
from farevo.futures import build_world, draw_params
from farevo.policy import JUDGE_ROLLBACK, RESTART, SECOND_ON_PERMANENT
from farevo.protocol import simple_candidates, strongest_simple
from farevo.rereadaware import Look, Probe, aware_alarm, learn_links, unexplained
from farevo.search import (
    SEARCHES_V2,
    Evaluator,
    GeneSpace,
    KeySettings,
    Search,
    _decode,
    _encode,
    moead,
    nsga2_keys,
    nsga3,
    sms_emoa,
)
from farevo.sim import SimSettings, active_checks, score
from farevo.simdata import load_inputs
from simworld import make_scenario, two_fold_inputs, write_files

pytest.importorskip("pymoo")
pytest.importorskip("optuna")
pytest.importorskip("sklearn")


def world_for(seed: int = 3, futures: int = 10):  # type: ignore[no-untyped-def]
    _, _, scenario = make_scenario(seed, 0)
    return build_world(scenario, draw_params(futures, seed), seed + 1)


# -- random keys and the newer searches --------------------------------------------------------------------------------
def test_a_policy_survives_the_trip_through_random_keys() -> None:
    space = GeneSpace()
    rng = np.random.default_rng(1)
    for _ in range(60):
        policy = space.sample(rng)
        keys = _encode(space, policy)
        assert keys.shape == (len(space.free),) and ((keys >= 0) & (keys <= 1)).all()
        assert _decode(space, keys).genes() == pytest.approx(policy.genes())


def test_the_v2_evaluator_adds_the_worst_task_and_the_number_of_checks() -> None:
    world = world_for()
    evaluator = Evaluator(world, suite="v2")
    assert (
        evaluator.n_obj == 5 and evaluator.scale_floor[4] == 1.0 and evaluator.scale_floor[0] < 1.0
    )
    for policy in (RESTART, JUDGE_ROLLBACK, SECOND_ON_PERMANENT):
        objectives, violation = evaluator(policy)
        s = evaluator.full(policy)
        assert len(objectives) == 5 and violation == max(
            0.0, s.mean_ask - evaluator.settings.human_limit
        )
        assert objectives[3] == s.worst_task_fail and objectives[4] == float(active_checks(policy))
    assert evaluator(RESTART)[0][4] == 0.0 and evaluator(SECOND_ON_PERMANENT)[0][4] > 0.0
    assert Evaluator(world).n_obj == 3 and len(Evaluator(world)(RESTART)[0]) == 3


NEWER: list[tuple[str, Search]] = [
    ("nsga2rk", nsga2_keys),
    ("nsga3", nsga3),
    ("sms", sms_emoa),
    ("moead", moead),
]
SMALL = KeySettings(pop_size=20, partitions=3)


def test_the_campaign_knows_every_newer_search() -> None:
    assert {"nsga2", "random", "hill", "greedy", "nsga2rk", "nsga3", "sms", "moead"} <= set(
        SEARCHES_V2
    )


@pytest.mark.parametrize(("name", "run"), NEWER, ids=[n for n, _ in NEWER])
def test_every_newer_search_spends_its_budget_and_returns_a_clean_five_objective_front(
    name: str, run: Search
) -> None:
    world = world_for()
    evaluator = Evaluator(world, suite="v2")
    result = run(evaluator, GeneSpace(), 400, 1, SMALL)
    assert result.evaluations == 400, name  # what is counted is the budget
    assert 400 <= evaluator.evaluations <= 400 + 35, (
        name
    )  # a last generation may run past it; the extra is not kept
    assert len(result.policies) == len(result.objectives) > 0
    assert result.objectives.shape[1] == 5, name
    for policy, objectives in zip(result.policies, result.objectives, strict=True):
        again, violation = Evaluator(world, suite="v2")(policy)
        assert violation <= 1e-12, f"{name}: an infeasible policy is in the front"
        assert np.allclose(again, objectives)


@pytest.mark.parametrize(("name", "run"), NEWER, ids=[n for n, _ in NEWER])
def test_a_newer_search_is_reproducible_from_its_seed(name: str, run: Search) -> None:
    world = world_for(5)
    a = run(Evaluator(world, suite="v2"), GeneSpace(), 300, 7, SMALL)
    b = run(Evaluator(world, suite="v2"), GeneSpace(), 300, 7, SMALL)
    assert np.array_equal(a.objectives, b.objectives) and a.genes() == b.genes(), name


# -- baselines that may ask ----------------------------------------------------------------------------------------------
def test_every_simple_strategy_may_ask_at_every_level() -> None:
    assert ASK_GRID[0] == 0.0 and ASK_GRID[-1] == 0.4 and len(ASK_GRID) == 21
    plain, asking = simple_candidates(), simple_candidates_ask()
    assert set(asking) == set(plain)
    for name, policies in asking.items():
        assert len(policies) == len(plain[name]) * len(ASK_GRID), name
    sample = with_asking([RESTART])
    assert [p.human_threshold for p in sample] == list(ASK_GRID)
    assert all(
        replace(p, human_threshold=0.0) == RESTART for p in sample
    )  # nothing else about the strategy changes


def test_a_strategy_that_may_ask_is_never_worse_than_one_that_cannot() -> None:
    world = world_for(4, futures=20)
    settings = SimSettings()
    without = strongest_simple(world, settings)
    with_ask = strongest_simple(world, settings, simple_candidates_ask())
    assert (
        with_ask.score.cvar_fail <= without.score.cvar_fail + 1e-12
    )  # asking is added to the choices, not instead
    assert score(with_ask.policy, world, settings).mean_ask <= settings.human_limit + 1e-12


# -- the write-aware verdicts -----------------------------------------------------------------------------------------------
def look(entry: int, tool: str, writers: tuple[str, ...], changed: bool) -> Look:
    return Look(entry=entry, tool=tool, writers=frozenset(writers), changed=changed)


def test_a_write_explains_a_changed_memory_only_where_the_ordinary_runs_show_the_link() -> None:
    ordinary = {"a", "b", "c"}
    probes = [
        # the 'list' read changes after an 'add' write in two runs: linked
        Probe("a", "t", 3, (look(0, "list", ("add",), True),)),
        Probe("b", "t", 3, (look(0, "list", ("add",), True),)),
        # the 'get' read never changes after 'add': not linked
        Probe("a", "t", 4, (look(1, "get", ("add",), False),)),
        Probe("b", "t", 4, (look(1, "get", ("add",), False),)),
        # one case only: not enough to link, however clear
        Probe("c", "t", 5, (look(2, "find", ("remove",), True),)),
        # a planted run is not ordinary and teaches nothing
        Probe("planted", "t", 3, (look(0, "get", ("add",), True), look(0, "get", ("add",), True))),
    ]
    links = learn_links(probes, ordinary)
    assert links == {"t": {"list": frozenset({"add"})}}
    explained = Probe("x", "t", 9, (look(0, "list", ("add",), True),))
    assert unexplained(explained, links) == 0 and not aware_alarm(explained, links)
    other_write = Probe("x", "t", 9, (look(0, "list", ("remove",), True),))
    assert unexplained(other_write, links) == 1 and aware_alarm(other_write, links)
    no_write = Probe("x", "t", 9, (look(0, "list", (), True),))
    assert aware_alarm(
        no_write, links
    )  # nothing the agent did explains it: the world changed by itself
    quiet = Probe("x", "t", 9, (look(0, "list", ("add",), False),))
    assert not aware_alarm(quiet, links)


def test_the_write_aware_verdicts_replace_only_the_steps_they_name(tmp_path: Path) -> None:
    inputs, folds = two_fold_inputs()
    steps, scores, outcomes = write_files(inputs, folds, tmp_path)
    plain = load_inputs(steps, scores, outcomes)
    some = next(r for r in plain.runs.values() if r.reread.any())
    step = int(np.flatnonzero(some.reread)[0])
    replaced = load_inputs(steps, scores, outcomes, reread_override={(some.run_id, step): False})
    assert not replaced.runs[some.run_id].reread[step]
    assert plain.runs[some.run_id].reread[step]
    for run_id, run in plain.runs.items():
        expected = run.reread.copy()
        if run_id == some.run_id:
            expected[step] = False
        assert np.array_equal(replaced.runs[run_id].reread, expected)


# -- a small campaign, run and analysed ---------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def campaign(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("v2")
    inputs, folds = two_fold_inputs()
    steps, scores, outcomes = write_files(inputs, folds, root / "data")
    aware = root / "data" / "aware.csv"
    with aware.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["run_id", "step", "plain_alarm", "aware_alarm", "changed", "unexplained"])
        for run in inputs.runs.values():
            for s in range(run.n):
                keep = (
                    bool(run.reread[s]) and s % 2 == 0
                )  # the write-aware check drops about half of the alarms
                writer.writerow(
                    [run.run_id, s, int(run.reread[s]), int(keep), int(run.reread[s]), int(keep)]
                )
    out = root / "search2"
    argv = ["search2", "--steps", str(steps), "--scores", str(scores), "--outcomes", str(outcomes)]
    argv += ["--aware", str(aware), "--tuning", str(root / "no-tuning"), "--out", str(out)]
    argv += ["--cells", "abs-plain-v1", "qua-aware-v2", "--algorithms", "nsga2", "nsga3"]
    argv += ["--evaluations", "300", "--runs", "2", "--workers", "2"]
    assert main(argv) == 0
    return root, out


def test_a_campaign_runs_every_cell_algorithm_fold_and_run_once(
    campaign: tuple[Path, Path],
) -> None:
    _, out = campaign
    results = sorted((out / "runs").glob("*.json"))
    assert len(results) == 2 * 2 * 2 * 2  # folds x cells x algorithms x runs
    assert len({p.name for p in results}) == len(results)
    assert (
        not list(out.rglob("*.lock"))
        and not list(out.rglob("*.error"))
        and not list(out.rglob("*.part"))
    )
    one = json.loads((out / "runs" / "qua-aware-v2__nsga3-f1-r00.json").read_text(encoding="utf-8"))
    assert (
        one["n_obj"] == 5
        and one["evaluations"] <= 300 + 100
        and len(one["genes"]) == len(one["objectives"]) > 0
    )
    old = json.loads((out / "runs" / "abs-plain-v1__nsga2-f2-r01.json").read_text(encoding="utf-8"))
    assert old["n_obj"] == 3


def test_a_finished_campaign_is_not_run_again(campaign: tuple[Path, Path]) -> None:
    _, out = campaign
    before = {p.name: p.stat().st_mtime_ns for p in (out / "runs").glob("*.json")}
    saved = json.loads((out / "campaign.json").read_text(encoding="utf-8"))
    argv = [
        "search2",
        "--steps",
        saved["steps"],
        "--scores",
        saved["scores"],
        "--outcomes",
        saved["outcomes"],
    ]
    argv += ["--aware", saved["aware"], "--tuning", saved["tuning"], "--out", str(out)]
    argv += ["--cells", "abs-plain-v1", "qua-aware-v2", "--algorithms", "nsga2", "nsga3"]
    argv += ["--evaluations", "300", "--runs", "2", "--workers", "2"]
    assert main(argv) == 0
    assert {p.name: p.stat().st_mtime_ns for p in (out / "runs").glob("*.json")} == before


def test_the_cells_are_chosen_and_scored_and_compared_with_their_own_simple_strategy(
    campaign: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    root, out = campaign
    report = root / "report"
    assert (
        main(
            [
                "evaluate2",
                "--campaign",
                str(out),
                "--out",
                str(report),
                "--draws",
                "40",
                "--workers",
                "1",
            ]
        )
        == 0
    )
    results = json.loads((report / "cells.json").read_text(encoding="utf-8"))
    assert set(results["cells"]) == {"abs-plain-v1", "qua-aware-v2"} and set(results["folds"]) == {
        "1",
        "2",
    }
    for name, cell in results["cells"].items():
        assert cell["simple"].keys() == {"1", "2"}
        for rule in ("A", "B"):
            r = cell["rules"][rule]
            assert set(r["pooled"]) == {"evolved", "simple"} and set(
                r["per_task"]["evolved"]
            ) == set(r["per_task"]["simple"])
            diff = r["difference"]["worst-case failure"]
            assert diff["low"] <= diff["estimate"] <= diff["high"]
            assert set(r["damaged_tasks"]) <= set(r["per_task"]["evolved"])
            assert {f["n_checks"] for f in r["by_fold"].values()} <= set(range(0, 6)), name
            for fold in r["by_fold"].values():
                assert fold["eligible"] <= fold["candidates"]
    table = (report / "cells.txt").read_text(encoding="utf-8")
    assert "abs-plain-v1" in table and "qua-aware-v2" in table
    assert "REFUSED" not in capsys.readouterr().out


def test_a_cell_that_was_not_run_is_refused(
    campaign: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    root, out = campaign
    argv = [
        "evaluate2",
        "--campaign",
        str(out),
        "--out",
        str(root / "nope"),
        "--cells",
        "qua-plain-v2",
    ]
    assert main(argv) == 2
    assert "no results yet" in capsys.readouterr().out
