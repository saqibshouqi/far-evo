"""The simulator: the array code against a plain loop that follows Algorithm 1 step by step, and the rules around it."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from farevo.checks import CheckKind
from farevo.futures import FutureRanges, build_world, draw_params
from farevo.policy import (
    CHECK_ORDER,
    JUDGE_ROLLBACK,
    ORACLE_ALL,
    ORACLE_ROLLBACK,
    Estimator,
    Fallback,
    Policy,
)
from farevo.sim import Replay, SimSettings, cvar, quantile_thresholds, replay, score
from farevo.simdata import BLOCKING_CLASSES, build_scenario, fit_rates
from simworld import make_inputs, make_scenario

SETTINGS = SimSettings()


def need_of(sc, r: int, c: int, policy: Policy, settings: SimSettings) -> float:  # type: ignore[no-untyped-def]
    """The risk an action of class ``c`` in run ``r`` needs before its check runs, worked out one number at a time."""
    if settings.threshold_mode == "absolute":
        return policy.risks[c]
    task, m = int(sc.task_of[r]), int(sc.ref_count[sc.task_of[r], c])
    if m == 0:
        return math.inf
    reference = sorted(float(x) for x in sc.ref_sorted[task, c, :m])
    return reference[min(math.floor(policy.risks[c] * m), m - 1)]


def reference_replay(policy: Policy, world, settings: SimSettings = SETTINGS) -> Replay:  # type: ignore[no-untyped-def]
    """Algorithm 1 for one (future, run) at a time, written for clarity and not for speed."""
    sc = world.scenario
    W, R = world.size, sc.n_runs
    hits = set(zip(world.hit_w.tolist(), world.hit_r.tolist(), world.hit_s.tolist(), strict=True))
    estimator = Estimator.JUDGE if policy.oracle_estimate else policy.estimator
    weight_risk, weight_judge = {
        Estimator.RISK: (1.0, 0.0),
        Estimator.JUDGE: (0.0, 1.0),
        Estimator.BOTH: (0.5, 0.5),
    }[estimator]
    r1 = sc.rates.r1
    r0 = sc.rates.r0_on if policy.refresh else sc.rates.r0_off
    rf = int(policy.refresh)
    fail = np.zeros((W, R), dtype=bool)
    cost = np.zeros((W, R))
    harm = np.zeros((W, R))
    ask = np.zeros((W, R), dtype=bool)
    stops = np.zeros((W, R), dtype=np.int64)
    back = np.full((W, R), -1, dtype=np.int64)

    def blocking(r: int, s: int) -> bool:
        return int(sc.cls[r, s]) in BLOCKING_CLASSES

    def resume(w: int, r: int, b: int, draw: float) -> tuple[bool, float, float]:
        recorded = sc.p_success[r, b, rf]
        p = sc.p_fallback[r, b, rf] if math.isnan(recorded) else recorded
        calls = sc.calls[r, b, rf]
        calls = sc.calls_fallback[r] if math.isnan(calls) else calls
        permanent = sc.harm_if_fail[r, b, rf]
        permanent = sc.harm_fallback[r] if math.isnan(permanent) else permanent
        spent = calls + (settings.reread_weight * sc.rereads_cost[r, b, rf] if rf else 0.0)
        return draw < p, float(spent), float(permanent)

    for w in range(W):
        for r in range(R):
            n, k = int(sc.n[r]), int(sc.k[r])
            planted_failed = bool(sc.planted[r] and not sc.success[r])
            total = 0.0
            stop = None
            if policy.oracle_alarm:
                stop = k if planted_failed else None
            else:
                for s in range(n):
                    c = int(sc.cls[r, s])
                    if c < 0 or not sc.has_action[r, s]:
                        continue
                    kind = policy.checks[c]
                    if kind is CheckKind.NONE or sc.risk[r, s] < need_of(
                        sc, r, c, policy, settings
                    ):
                        continue
                    if kind is CheckKind.RULE:
                        alarm = bool(sc.rule[r, s])
                    elif kind is CheckKind.REREAD:
                        total += settings.reread_weight * sc.rereads[r, s]
                        alarm = bool(sc.reread[r, s])
                    else:
                        total += settings.second_cost
                        alarm = (w, r, s) in hits
                    if alarm:
                        stop = s
                        break
            executed = n if stop is None else stop
            total += n if stop is None else stop + 1
            extra_harm = 0.0
            if planted_failed and executed > k:
                extra_harm += sum(blocking(r, s) for s in range(k, executed))
            stops[w, r] = executed
            needs = True
            if stop is None:
                if sc.success[r]:
                    needs = False
                elif world.miss_first[w, r]:
                    fail[w, r], needs = True, False
            if needs:
                t = executed
                last_blocking = [s for s in range(t) if blocking(r, s)]
                low = (last_blocking[-1] + 1) if last_blocking else 0
                high = min(t, n - 1)
                legal = high >= low
                if weight_judge and not policy.oracle_estimate:
                    total += settings.judge_cost
                happened = bool(sc.planted[r]) and k < t
                if policy.oracle_estimate:
                    named = k if happened else t
                else:
                    guess = math.floor(world.judge_pick[w, r] * max(t, 1))
                    named = k if (world.judge_hit[w, r] and happened) else guess
                best, best_b, best_rescue = -math.inf, -1, 0.0
                if legal:
                    risk_total = float(sc.risk[r, :t].sum())
                    for b in range(low, high + 1):
                        share = (
                            (float(sc.risk[r, b:t].sum()) / risk_total) if risk_total > 0 else 1.0
                        )
                        survive = weight_risk * share + weight_judge * (1.0 if b <= named else 0.0)
                        value = r0 + (r1 - r0) * survive - policy.cost_weight * (t - b) / max(t, 1)
                        if value > best + 1e-12:
                            best, best_b = value, b
                            best_rescue = r0 + (r1 - r0) * survive
                asked = (
                    best_rescue < policy.human_threshold if legal else policy.human_threshold > 0.0
                )
                ask[w, r] = asked
                if asked:
                    fail[w, r] = not world.human_ok[w, r]
                elif not legal:
                    fail[w, r] = True
                else:
                    back[w, r] = best_b
                    passed, spent, permanent = resume(w, r, best_b, world.draws[w, r, 0])
                    total += spent
                    if passed:
                        fail[w, r] = False
                    else:
                        extra_harm += permanent
                        fail[w, r] = True
                        if not world.miss_second[w, r]:
                            if policy.fallback is Fallback.RESTART and low == 0:
                                ok = world.draws[w, r, 1] < sc.p_root[r]
                                total += sc.calls_root[r]
                                if not ok:
                                    extra_harm += sc.harm_root[r]
                                fail[w, r] = not ok
                            elif policy.fallback is Fallback.BACK and best_b > low:
                                step = max(1, math.ceil((best_b - low) / 2))
                                passed2, spent2, permanent2 = resume(
                                    w, r, max(low, best_b - step), world.draws[w, r, 1]
                                )
                                total += spent2
                                if not passed2:
                                    extra_harm += permanent2
                                fail[w, r] = not passed2
            cost[w, r] = total
            harm[w, r] = extra_harm
    return Replay(fail=fail, cost=cost, harm=harm, ask=ask, stop=stops, back=back)


def random_policy(rng: np.random.Generator) -> Policy:
    return Policy(
        checks=tuple(CHECK_ORDER[i] for i in rng.integers(0, 4, 5)),
        risks=tuple(float(x) for x in rng.random(5) * rng.choice([0.2, 0.5, 1.0])),
        cost_weight=float(rng.choice([0.0, rng.random()])),
        human_threshold=float(rng.choice([0.0, rng.random() * 0.6])),
        refresh=bool(rng.integers(0, 2)),
        estimator=Estimator(int(rng.integers(0, 3))),
        fallback=Fallback(int(rng.integers(0, 3))),
        oracle_alarm=bool(rng.random() < 0.1),
        oracle_estimate=bool(rng.random() < 0.15),
    )


def world_of(seed: int, repeat_set: int = 0, futures: int = 12):  # type: ignore[no-untyped-def]
    _, _, scenario = make_scenario(seed, repeat_set)
    return build_world(scenario, draw_params(futures, seed + 100), seed + 200)


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("repeat_set", [0, 1])
def test_the_array_code_matches_a_plain_loop(seed: int, repeat_set: int) -> None:
    world = world_of(seed, repeat_set)
    rng = np.random.default_rng(seed)
    for _ in range(60):
        policy = random_policy(rng)
        fast, slow = replay(policy, world), reference_replay(policy, world)
        assert np.array_equal(fast.fail, slow.fail), policy.label()
        assert np.array_equal(fast.ask, slow.ask), policy.label()
        assert np.array_equal(fast.stop, slow.stop), policy.label()
        assert np.array_equal(fast.back, slow.back), policy.label()
        assert np.allclose(fast.cost, slow.cost), policy.label()
        assert np.allclose(fast.harm, slow.harm), policy.label()


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("repeat_set", [0, 1])
def test_budgeted_thresholds_match_a_plain_loop(seed: int, repeat_set: int) -> None:
    world = world_of(seed, repeat_set)
    settings = SimSettings(threshold_mode="quantile")
    rng = np.random.default_rng(seed + 50)
    for _ in range(60):
        policy = random_policy(rng)
        fast, slow = replay(policy, world, settings), reference_replay(policy, world, settings)
        assert np.array_equal(fast.fail, slow.fail), policy.label()
        assert np.array_equal(fast.stop, slow.stop), policy.label()
        assert np.allclose(fast.cost, slow.cost), policy.label()
        assert np.allclose(fast.harm, slow.harm), policy.label()


def test_a_quantile_level_checks_that_share_of_the_ordinary_actions() -> None:
    _, _, scenario = make_scenario(1, 0)
    for level in (0.0, 0.5, 0.9, 1.0):
        table = quantile_thresholds(scenario, (level,) * 5)
        for t in range(len(scenario.tasks)):
            for c in range(5):
                m = int(scenario.ref_count[t, c])
                if m == 0:
                    continue
                reference = scenario.ref_sorted[t, c, :m]
                checked = float((reference >= table[t, c]).mean())
                assert checked >= 1.0 - level - 1e-9  # ties can only add actions
                assert checked <= (1.0 - level) + 1.0 / m + 1e-9 or level == 1.0
                if level == 0.0:
                    assert checked == 1.0
    never = quantile_thresholds(scenario, (0.5,) * 5)
    assert np.all(np.isfinite(never))


def test_level_zero_in_quantile_mode_is_the_same_as_threshold_zero_in_absolute_mode() -> None:
    world = world_of(2, 0)
    policy = Policy(checks=(CheckKind.RULE,) * 5, risks=(0.0,) * 5)
    a = replay(policy, world, SimSettings())
    b = replay(policy, world, SimSettings(threshold_mode="quantile"))
    assert np.array_equal(a.stop, b.stop) and np.array_equal(a.fail, b.fail)


def test_the_worst_task_is_the_task_that_fails_most() -> None:
    world = world_of(1, 0)
    s = score(Policy(), world)
    sc = world.scenario
    fail = replay(Policy(), world).fail
    by_task = []
    for t in range(len(sc.tasks)):
        mine = sc.task_of == t
        by_task.append(
            (
                (world.weights[:, mine] * fail[:, mine]).sum(axis=1)
                / world.weights[:, mine].sum(axis=1)
            ).mean()
        )
    assert s.worst_task_fail == pytest.approx(max(by_task))
    assert s.worst_task_fail >= s.mean_fail - 1e-12
    assert len(s.objectives_v2()) == 5 and s.objectives_v2()[:3] == s.objectives()


def test_the_number_of_checks_counts_the_classes_that_have_one() -> None:
    world = world_of(1, 0)
    assert score(Policy(), world).n_checks == 0
    two = Policy(
        checks=(CheckKind.NONE, CheckKind.RULE, CheckKind.NONE, CheckKind.MODEL, CheckKind.NONE)
    )
    assert score(two, world).n_checks == 2


def test_no_check_and_no_rescue_gives_the_recorded_failure_rate() -> None:
    """With nothing that can fix a run, a run fails exactly when it was recorded to fail (misses included)."""
    _, _, scenario = make_scenario(5)
    hopeless = dataclasses.replace(scenario, p_eff=np.zeros_like(scenario.p_eff))
    world = build_world(hopeless, draw_params(20, 1), 2)
    result = replay(Policy(), world)
    assert np.array_equal(
        result.fail, np.broadcast_to(~scenario.success[None, :], result.fail.shape)
    )
    # and the weighted failure rate is the mixture of the clean runs' (none fail) and the planted runs'
    expected = np.zeros(world.size)
    for t in range(len(scenario.tasks)):
        mine = scenario.task_of == t
        planted = mine & scenario.planted
        expected += (
            world.params.fault_frequency * (~scenario.success[planted]).mean() / len(scenario.tasks)
        )
    assert np.allclose((world.weights * result.fail).sum(axis=1), expected)


def test_every_boundary_chosen_is_allowed() -> None:
    world = world_of(4)
    sc = world.scenario
    rng = np.random.default_rng(4)
    for _ in range(40):
        result = replay(random_policy(rng), world)
        for w, r in zip(*np.nonzero(result.back >= 0), strict=True):
            b, t = int(result.back[w, r]), int(result.stop[w, r])
            assert b <= min(t, int(sc.n[r]) - 1)
            assert not any(int(sc.cls[r, s]) in BLOCKING_CLASSES for s in range(b, t)), (
                "crossed a permanent step"
            )


def test_the_same_futures_and_seeds_give_the_same_scores() -> None:
    policy = random_policy(np.random.default_rng(9))
    a, b = world_of(6), world_of(6)
    assert score(policy, a).objectives() == score(policy, b).objectives()
    other = build_world(a.scenario, draw_params(12, 106), 207)
    assert score(policy, other).objectives() != score(policy, a).objectives()


def test_what_a_policy_does_without_judge_or_oracle_does_not_depend_on_where_the_mistake_is() -> (
    None
):
    """Rule, re-read and the risk model see the run as a live system does: the planted step must not move a decision."""
    world = world_of(7)
    sc = world.scenario
    shifted = dataclasses.replace(sc, k=np.where(sc.planted, (sc.k + 2) % sc.n, sc.k))
    moved = dataclasses.replace(world, scenario=shifted)
    policy = Policy(
        checks=(
            CheckKind.RULE,
            CheckKind.REREAD,
            CheckKind.REREAD,
            CheckKind.RULE,
            CheckKind.REREAD,
        ),
        risks=(0.05, 0.1, 0.1, 0.0, 0.0),
        cost_weight=0.1,
        estimator=Estimator.RISK,
        refresh=True,
        fallback=Fallback.BACK,
    )
    a, b = replay(policy, world), replay(policy, moved)
    assert np.array_equal(a.stop, b.stop) and np.array_equal(a.back, b.back)


def test_the_judge_and_second_model_do_use_the_mistake_step() -> None:
    """The opposite check: the test above would pass vacuously if k never mattered."""
    world = world_of(7)
    sc = world.scenario
    shifted = dataclasses.replace(sc, k=np.where(sc.planted, (sc.k + 2) % sc.n, sc.k))
    moved = dataclasses.replace(world, scenario=shifted)
    policy = Policy(estimator=Estimator.JUDGE, cost_weight=0.05)
    assert not np.array_equal(replay(policy, world).back, replay(policy, moved).back)


def test_a_search_cannot_see_held_out_outcomes() -> None:
    """Changing a held-out task's resume samples changes nothing the training side is built from."""
    inputs, names = make_inputs(8)
    train, held = names[:2], names[2:]
    before = fit_rates(inputs, train, 0)
    scenario = build_scenario(inputs, train, repeat_set=0, score_column="gbt_fold1", rates=before)
    flipped = tuple(
        dataclasses.replace(row, success=not row.success) if row.task_id in held else row
        for row in inputs.outcomes.rows
    )
    changed = dataclasses.replace(
        inputs, outcomes=dataclasses.replace(inputs.outcomes, rows=flipped)
    )
    assert fit_rates(changed, train, 0) == before
    again = build_scenario(changed, train, repeat_set=0, score_column="gbt_fold1", rates=before)
    for name in ("p_eff", "calls_eff", "harm_eff", "p_root", "win_share"):
        assert np.array_equal(getattr(scenario, name), getattr(again, name)), name
    # and the other repeat set is not what a search on set 0 is built from
    other = tuple(
        dataclasses.replace(row, success=not row.success) if row.replicate % 2 == 1 else row
        for row in inputs.outcomes.rows
    )
    swapped = dataclasses.replace(inputs, outcomes=dataclasses.replace(inputs.outcomes, rows=other))
    assert fit_rates(swapped, train, 0) == before
    same = build_scenario(swapped, train, repeat_set=0, score_column="gbt_fold1", rates=before)
    assert np.array_equal(scenario.p_eff, same.p_eff)


def test_a_clean_prefix_sample_is_shared_by_the_parent_and_all_its_planted_runs() -> None:
    inputs, names = make_inputs(3, tasks=1, parents=1, children=4)
    scenario = build_scenario(
        inputs, names, repeat_set=0, score_column="gbt_fold1", rates=fit_rates(inputs, names, 0)
    )
    parent = next(i for i, rid in enumerate(scenario.run_ids) if "clean" in rid)
    for i, rid in enumerate(scenario.run_ids):
        run = inputs.runs[rid]
        if not run.planted:
            continue
        for b in range(1, run.k + 1):
            a, p = scenario.p_success[i, b, 0], scenario.p_success[parent, b, 0]
            assert np.isnan(a) == np.isnan(p)
            if not np.isnan(a):
                assert a == p, "a state before the mistake is the parent's state"


def test_cvar_is_the_mean_of_the_worst_tenth() -> None:
    values = np.arange(40, dtype=float)
    assert cvar(values, 0.9) == pytest.approx(np.mean([39, 38, 37, 36]))
    assert cvar(np.array([0.2, 0.9, 0.5]), 0.9) == pytest.approx(0.9)  # at least one future
    assert cvar(np.full(10, 0.3), 0.9) == pytest.approx(0.3)


def test_futures_cover_their_ranges_evenly_and_weights_sum_to_one() -> None:
    n = 40
    ranges = FutureRanges()
    params = draw_params(n, 3, ranges)
    for name, (lo, hi) in {
        "second_hit": ranges.second_hit,
        "second_false_alarm": ranges.second_false_alarm,
        "judge_exact": ranges.judge_exact,
        "task_check_miss": ranges.task_check_miss,
        "human_resolves": ranges.human_resolves,
    }.items():
        values = getattr(params, name)
        assert values.min() >= lo and values.max() <= hi, name
        assert sorted(np.floor((values - lo) / (hi - lo) * n).astype(int)) == list(range(n)), name
    low, high = ranges.fault_frequency
    bins = np.floor(
        (np.log(params.fault_frequency) - math.log(low)) / (math.log(high) - math.log(low)) * n
    )
    assert sorted(bins.astype(int)) == list(range(n))
    world = world_of(2, futures=n)
    assert np.allclose(world.weights.sum(axis=1), 1.0)
    assert draw_params(n, 3).fault_frequency.tolist() == params.fault_frequency.tolist()


def test_the_oracle_never_does_worse_than_having_no_information() -> None:
    """Knowing the mistake can only help on average: a sanity check on the bounds, not on any policy."""
    _, _, scenario = make_scenario(11, tasks=3, parents=6, children=4)
    world = build_world(scenario, draw_params(40, 5), 6)
    judge = score(JUDGE_ROLLBACK, world).cvar_fail
    assert score(ORACLE_ROLLBACK, world).cvar_fail <= judge + 0.02
    assert score(ORACLE_ALL, world).cvar_fail <= judge + 1e-9


def test_a_person_is_asked_only_when_the_chance_of_rescue_is_below_the_threshold() -> None:
    """An oracle that can go back to before the mistake has exactly ``r1`` as its chance: not below a threshold of r1."""
    world = world_of(12)
    sc = world.scenario
    chance = sc.rates.r0_off + (
        sc.rates.r1 - sc.rates.r0_off
    )  # what the rule computes, to the last bit
    at_the_threshold = Policy(
        estimator=Estimator.JUDGE, oracle_estimate=True, cost_weight=0.05, human_threshold=chance
    )
    result = replay(at_the_threshold, world)
    before_the_mistake = (result.back >= 0) & (result.back <= sc.k[None, :]) & sc.planted[None, :]
    assert before_the_mistake.any()
    assert not result.ask[before_the_mistake].any()
    just_above = at_the_threshold.with_(human_threshold=min(1.0, chance + 1e-6))
    asked = replay(just_above, world).ask
    assert asked.sum() > result.ask.sum(), "a threshold just above the chance asks about those runs"
