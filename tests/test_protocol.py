"""The evaluation protocol: folds and their worlds, the choice rule, pooling the folds, and the bootstrap."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import farevo.protocol as protocol
from farevo.policy import (
    JUDGE_ROLLBACK,
    NAMED_STRATEGIES,
    Policy,
    fixed_policy_grid,
    recovery_only_grid,
)
from farevo.protocol import (
    FLAT_SCORE,
    SEARCH_FUTURES,
    TEST_FUTURES,
    Interval,
    build_material,
    by_fault_code,
    by_task,
    choose,
    confirmed,
    pool,
    pooled_score,
    read_folds,
    replay_folds,
    resample_weights,
    stack,
    strongest_simple,
    with_degraded_scores,
)
from farevo.sim import Replay, Score, SimSettings, replay, score
from farevo.simdata import SimInputs
from simworld import two_fold_inputs

Built = tuple[SimInputs, dict[int, tuple[str, ...]], dict[int, protocol.Material]]


@pytest.fixture(scope="module")
def materials() -> Built:
    inputs, folds = two_fold_inputs()
    return inputs, folds, {f: build_material(inputs, folds, f) for f in folds}


# -- the worlds of a fold ---------------------------------------------------------------------------------------------------
def test_a_fold_searches_on_the_other_tasks_and_is_judged_on_its_own(materials: Built) -> None:
    _, folds, built = materials
    for fold, material in built.items():
        assert set(material.held_out) == set(folds[fold])
        assert not set(material.train) & set(material.held_out)
        assert set(material.search.scenario.tasks) == set(material.train)
        assert set(material.rescore.scenario.tasks) == set(material.train)
        assert set(material.test.scenario.tasks) == set(material.held_out)
        assert material.search.scenario.repeat_set == 0
        assert material.rescore.scenario.repeat_set == 1
        assert material.test.scenario.repeat_set == 1
        assert material.search.size == SEARCH_FUTURES and material.test.size == TEST_FUTURES
        assert material.rescore.size == protocol.RESCORE_FUTURES


def test_the_three_worlds_use_different_futures_and_the_folds_share_the_test_futures(
    materials: Built,
) -> None:
    _, _, built = materials
    a, b = built[1], built[2]
    assert not np.array_equal(
        a.search.params.fault_frequency[:40], a.rescore.params.fault_frequency[:40]
    )
    assert np.array_equal(a.test.params.fault_frequency, b.test.params.fault_frequency)
    assert not np.array_equal(a.search.params.fault_frequency, b.search.params.fault_frequency)


def test_the_rates_come_from_the_training_tasks_only(materials: Built) -> None:
    inputs, folds, built = materials
    flipped = tuple(
        replace(row, success=not row.success) if row.task_id in folds[1] else row
        for row in inputs.outcomes.rows
    )
    changed = replace(inputs, outcomes=replace(inputs.outcomes, rows=flipped))
    again = build_material(changed, folds, 1)
    assert again.rates == built[1].rates
    assert np.array_equal(again.search.scenario.p_eff, built[1].search.scenario.p_eff)
    assert np.array_equal(again.rescore.scenario.p_eff, built[1].rescore.scenario.p_eff)
    assert not np.array_equal(again.test.scenario.p_eff, built[1].test.scenario.p_eff)


def test_a_fold_that_leaves_nothing_to_search_on_is_refused() -> None:
    inputs, _ = two_fold_inputs()
    with pytest.raises(ValueError, match="leaves no task"):
        build_material(inputs, {1: inputs.tasks}, 1)


def test_the_folds_are_read_from_the_score_file(tmp_path: Path) -> None:
    path = tmp_path / "scores.csv"
    path.write_text(
        "run_id,step,task_id,fold\nr1,0,a,1\nr1,1,a,1\nr2,0,b,2\nr3,0,c,\nr4,0,d,1\n",
        encoding="utf-8",
    )
    assert read_folds(path) == {1: ("a", "d"), 2: ("b",)}


def test_degraded_scores_blend_the_model_with_position() -> None:
    inputs, _ = two_fold_inputs()
    blended, added = with_degraded_scores(
        inputs, {"half": 0.5, "model": 1.0, "position": 0.0, "flat": None}
    )
    assert "half_fold1" in added and "flat_fold2" in added
    run = next(iter(inputs.scores["gbt_fold1"]))
    model, position = inputs.scores["gbt_fold1"][run], inputs.scores["position_fold1"][run]
    assert np.allclose(blended.scores["half_fold1"][run], 0.5 * model + 0.5 * position)
    assert np.array_equal(blended.scores["model_fold1"][run], model)
    assert np.array_equal(blended.scores["position_fold1"][run], position)
    assert np.all(blended.scores["flat_fold1"][run] == FLAT_SCORE)
    assert set(added) <= set(blended.score_columns)
    assert "half_fold1" not in inputs.scores, "the original inputs are not changed"


# -- choosing a policy ----------------------------------------------------------------------------------------------------------
def fake_score(cvar: float, cost: float, harm: float, ask: float = 0.0) -> Score:
    zeros = np.zeros(3)
    return Score(cvar, cvar, cost, harm, ask, zeros, zeros, zeros, zeros)


class FakeWorld:
    pass


def with_table(monkeypatch: pytest.MonkeyPatch, table: dict[float, Score]) -> list[Policy]:
    """Policies are told apart by their cost weight; judge-guided rollback is 0.05."""
    monkeypatch.setattr(
        protocol, "score", lambda policy, world, settings: table[policy.cost_weight]
    )
    return [Policy(cost_weight=w) for w in table if w != 0.05]


def test_the_choice_is_the_lowest_failure_among_candidates_within_the_judges_cost_and_harm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = {
        0.05: fake_score(0.10, 12.0, 0.05),  # judge-guided rollback
        0.10: fake_score(0.07, 11.5, 0.04),  # better, cheaper
        0.20: fake_score(0.05, 12.5, 0.04),  # best failure but costs more
        0.30: fake_score(0.06, 12.0, 0.05),  # second best, within budget (equal is allowed)
        0.40: fake_score(0.02, 11.0, 0.06),  # more harm
        0.50: fake_score(0.01, 11.0, 0.04, ask=0.05),  # asks for too many people
    }
    candidates = with_table(monkeypatch, table)
    pick = choose(candidates, FakeWorld(), SimSettings())  # type: ignore[arg-type]
    assert pick.from_search and pick.policy.cost_weight == 0.30
    assert pick.eligible == 2 and pick.candidates == 5
    looser = choose(candidates, FakeWorld(), SimSettings(), cost_cap=1.1)  # type: ignore[arg-type]
    assert looser.policy.cost_weight == 0.20, (
        "the cost cap can be relaxed for the sensitivity analysis"
    )


def test_when_nothing_beats_the_judge_the_judge_is_chosen(monkeypatch: pytest.MonkeyPatch) -> None:
    table = {
        0.05: fake_score(0.10, 12.0, 0.05),
        0.10: fake_score(0.10, 11.0, 0.04),  # a tie in failure is not an improvement
        0.20: fake_score(0.01, 13.0, 0.04),  # too costly
    }
    pick = choose(with_table(monkeypatch, table), FakeWorld(), SimSettings())  # type: ignore[arg-type]
    assert not pick.from_search and pick.policy == JUDGE_ROLLBACK
    assert pick.score == pick.reference


def test_equal_failure_goes_to_the_cheaper_policy_and_duplicates_count_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = {
        0.05: fake_score(0.10, 12.0, 0.05),
        0.10: fake_score(0.05, 11.8, 0.05),
        0.20: fake_score(0.05, 11.5, 0.05),
    }
    candidates = [*with_table(monkeypatch, table), Policy(cost_weight=0.20)]
    pick = choose(candidates, FakeWorld(), SimSettings())  # type: ignore[arg-type]
    assert pick.policy.cost_weight == 0.20
    assert pick.candidates == 2


def test_the_strongest_simple_strategy_is_eligible_and_beats_every_other_eligible_one(
    materials: Built,
) -> None:
    _, _, built = materials
    world = built[1].rescore
    found = strongest_simple(world)
    reference = score(JUDGE_ROLLBACK, world)
    assert found.score.mean_cost <= reference.mean_cost + 1e-9
    assert found.score.mean_harm <= reference.mean_harm + 1e-9
    everything = [*NAMED_STRATEGIES.values(), *recovery_only_grid(), *fixed_policy_grid()]
    for policy in everything:
        s = score(policy, world)
        if protocol.eligible(s, reference, SimSettings()):
            assert found.score.cvar_fail <= s.cvar_fail + 1e-12
    assert found.name in {*NAMED_STRATEGIES, "recovery rule with no checks", "best fixed policy"}
    assert found.others[found.name] == found.score


def test_the_choice_never_does_worse_than_the_judge_on_the_world_it_is_chosen_on(
    materials: Built,
) -> None:
    _, _, built = materials
    world = built[2].rescore
    pick = choose([*recovery_only_grid(), *fixed_policy_grid()], world)
    assert pick.score.cvar_fail <= score(JUDGE_ROLLBACK, world).cvar_fail + 1e-12
    assert pick.score.objectives() == score(pick.policy, world).objectives()


# -- pooling -------------------------------------------------------------------------------------------------------------------------
def test_pooled_weights_sum_to_one_and_count_every_task_equally(materials: Built) -> None:
    _, _, built = materials
    worlds = {f: m.test for f, m in built.items()}
    pooled = pool(worlds)
    assert pooled.tasks == tuple(t for f in sorted(worlds) for t in worlds[f].scenario.tasks)
    assert np.allclose(pooled.weights.sum(axis=1), 1.0)
    per_task = np.array(
        [
            pooled.weights[:, pooled.task_of == t].sum(axis=1).mean()
            for t in range(len(pooled.tasks))
        ]
    )
    assert np.allclose(per_task, 1.0 / len(pooled.tasks))
    assert pooled.weights.shape == (TEST_FUTURES, sum(w.scenario.n_runs for w in worlds.values()))


def test_the_pooled_mean_is_the_mean_of_the_folds_weighted_by_their_tasks(materials: Built) -> None:
    _, _, built = materials
    worlds = {f: m.test for f, m in built.items()}
    pooled = pool(worlds)
    result = replay_folds({1: JUDGE_ROLLBACK, 2: JUDGE_ROLLBACK}, worlds)
    total = pooled_score(pooled, result)
    parts = {f: score(JUDGE_ROLLBACK, worlds[f]) for f in worlds}
    share = {f: len(worlds[f].scenario.tasks) / len(pooled.tasks) for f in worlds}
    for name in ("mean_fail", "mean_cost", "mean_harm", "mean_ask"):
        assert getattr(total, name) == pytest.approx(
            sum(share[f] * getattr(parts[f], name) for f in worlds)
        )
    # and the per-task view agrees with the pooled one
    tasks = by_task(pooled, result)
    assert np.mean([v["mean failure"] for v in tasks.values()]) == pytest.approx(total.mean_fail)
    assert np.mean([v["cost"] for v in tasks.values()]) == pytest.approx(total.mean_cost)


def test_folds_with_different_futures_cannot_be_pooled(materials: Built) -> None:
    _, _, built = materials
    other = replace(
        built[2].test,
        params=replace(
            built[2].test.params, fault_frequency=built[2].test.params.fault_frequency * 0.5
        ),
    )
    with pytest.raises(ValueError, match="share their futures"):
        pool({1: built[1].test, 2: other})


def test_stacking_keeps_each_fold_in_order(materials: Built) -> None:
    _, _, built = materials
    a, b = (replay(JUDGE_ROLLBACK, built[f].test) for f in (1, 2))
    both = stack({2: b, 1: a})
    assert np.array_equal(both.fail, np.hstack([a.fail, b.fail]))
    assert both.cost.shape[1] == a.cost.shape[1] + b.cost.shape[1]


def test_by_fault_code_covers_the_planted_runs_only(materials: Built) -> None:
    _, _, built = materials
    worlds = {f: m.test for f, m in built.items()}
    pooled = pool(worlds)
    result = replay_folds({1: JUDGE_ROLLBACK, 2: JUDGE_ROLLBACK}, worlds)
    codes = by_fault_code(pooled, result)
    assert set(codes) == {"R1"}
    assert codes["R1"]["runs"] == int(pooled.planted.sum())
    assert 0.0 <= codes["R1"]["mean failure"] <= codes["R1"]["worst-case failure"] <= 1.0


# -- the bootstrap ---------------------------------------------------------------------------------------------------------------------
def all_runs(pooled: protocol.Pooled, fail: bool) -> Replay:
    shape = pooled.weights.shape
    return Replay(
        fail=np.full(shape, fail),
        cost=np.full(shape, 10.0),
        harm=np.zeros(shape),
        ask=np.zeros(shape, dtype=bool),
        stop=np.zeros(shape, dtype=np.int64),
        back=np.full(shape, -1, dtype=np.int64),
    )


def test_resampled_weights_form_a_distribution_over_clean_and_planted_runs(
    materials: Built,
) -> None:
    _, _, built = materials
    pooled = pool({f: m.test for f, m in built.items()})
    clean, planted = resample_weights(pooled, 50, seed=1)
    assert np.allclose(clean.sum(axis=0), 1.0) and np.allclose(planted.sum(axis=0), 1.0)
    assert np.all(clean[pooled.planted] == 0.0) and np.all(planted[~pooled.planted] == 0.0)
    assert clean.std(axis=1).max() > 0, "the draws differ"
    again = resample_weights(pooled, 50, seed=1)
    assert np.array_equal(again[0], clean) and np.array_equal(again[1], planted)
    assert not np.array_equal(resample_weights(pooled, 50, seed=2)[0], clean)


def test_the_bootstrap_of_identical_and_of_opposite_policies(materials: Built) -> None:
    _, _, built = materials
    pooled = pool({f: m.test for f, m in built.items()})
    never, always = all_runs(pooled, False), all_runs(pooled, True)
    out = protocol.bootstrap_differences(
        pooled,
        {"never": never, "always": always, "also never": all_runs(pooled, False)},
        [("never", "also never"), ("always", "never")],
        draws=100,
        seed=3,
    )
    same = out[("never", "also never")]
    assert all(v == Interval(0.0, 0.0, 0.0) for v in same.values())
    opposite = out[("always", "never")]["worst-case failure"]
    assert opposite.estimate == pytest.approx(1.0) and opposite.low == pytest.approx(1.0)
    assert out[("always", "never")]["cost"] == Interval(0.0, 0.0, 0.0)


def test_bootstrap_estimates_are_the_pooled_differences_and_lie_in_their_intervals(
    materials: Built,
) -> None:
    _, _, built = materials
    worlds = {f: m.test for f, m in built.items()}
    pooled = pool(worlds)
    replays = {
        "judge": replay_folds({1: JUDGE_ROLLBACK, 2: JUDGE_ROLLBACK}, worlds),
        "restart": replay_folds({1: Policy(), 2: Policy()}, worlds),
    }
    out = protocol.bootstrap_differences(pooled, replays, [("judge", "restart")], draws=400, seed=4)
    point = {k: pooled_score(pooled, v) for k, v in replays.items()}
    got = out[("judge", "restart")]
    assert got["worst-case failure"].estimate == pytest.approx(
        point["judge"].cvar_fail - point["restart"].cvar_fail
    )
    assert got["cost"].estimate == pytest.approx(
        point["judge"].mean_cost - point["restart"].mean_cost
    )
    for interval in got.values():
        assert interval.low <= interval.high
    again = protocol.bootstrap_differences(
        pooled, replays, [("judge", "restart")], draws=400, seed=4
    )
    assert again == out


def test_the_confirmation_rule() -> None:
    def diffs(high: float, cost: float, harm: float) -> dict[str, Interval]:
        return {
            "worst-case failure": Interval(-0.02, -0.05, high),
            "mean failure": Interval(-0.01, -0.02, 0.0),
            "cost": Interval(cost, cost - 1, cost + 1),
            "harm": Interval(harm, harm - 0.1, harm + 0.1),
        }

    assert confirmed(diffs(-0.001, -0.5, 0.0))
    assert not confirmed(diffs(0.0, -0.5, 0.0)), "an interval that touches zero is not enough"
    assert not confirmed(diffs(-0.001, 0.3, 0.0)), "costlier"
    assert not confirmed(diffs(-0.001, -0.5, 0.01)), "more harm"


def test_without_resampling_the_bootstrap_formula_gives_the_pooled_score(materials: Built) -> None:
    """Every run drawn once, every task once: the four metrics must be exactly the pooled score's."""
    _, _, built = materials
    worlds = {f: m.test for f, m in built.items()}
    pooled = pool(worlds)
    n_tasks = len(pooled.tasks)
    clean = np.zeros((len(pooled.task_of), 1))
    planted = np.zeros((len(pooled.task_of), 1))
    for t in range(n_tasks):
        mine_clean = (pooled.task_of == t) & ~pooled.planted
        mine_planted = (pooled.task_of == t) & pooled.planted
        clean[mine_clean, 0] = 1.0 / (mine_clean.sum() * n_tasks)
        planted[mine_planted, 0] = 1.0 / (mine_planted.sum() * n_tasks)
    for policy in (
        JUDGE_ROLLBACK,
        Policy(),
        NAMED_STRATEGIES["second model before permanent actions"],
    ):
        result = replay_folds({1: policy, 2: policy}, worlds)
        expected = pooled_score(pooled, result)
        got = protocol._metrics(pooled, result, clean, planted, SimSettings().cvar_level)
        assert got["worst-case failure"][0] == pytest.approx(expected.cvar_fail)
        assert got["mean failure"][0] == pytest.approx(expected.mean_fail)
        assert got["cost"][0] == pytest.approx(expected.mean_cost)
        assert got["harm"][0] == pytest.approx(expected.mean_harm)
