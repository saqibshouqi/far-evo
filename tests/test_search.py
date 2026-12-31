"""The searches, their archive, and the indicators that compare them."""

from __future__ import annotations

import numpy as np
import pytest

from farevo.checks import CheckKind
from farevo.futures import build_world, draw_params
from farevo.indicators import (
    holm,
    hypervolume,
    igd_plus,
    non_dominated,
    rank_sum_p,
    reference_point,
    vargha_delaney_a12,
)
from farevo.policy import (
    GENE_NAMES,
    JUDGE_ROLLBACK,
    RESTART,
    SECOND_ON_PERMANENT,
    Estimator,
    Fallback,
    Policy,
    check_assignments,
)
from farevo.search import (
    Archive,
    Evaluator,
    GeneSpace,
    NsgaSettings,
    evaluate_all,
    greedy_search,
    hill_climbing,
    nsga2,
    random_search,
    stage_one_space,
    stage_two_space,
)
from simworld import make_scenario


def world_for(seed: int = 3, futures: int = 10):  # type: ignore[no-untyped-def]
    _, _, scenario = make_scenario(seed, 0)
    return build_world(scenario, draw_params(futures, seed), seed + 1)


# -- the archive ---------------------------------------------------------------------------------------------------------------
def test_the_archive_keeps_only_feasible_non_dominated_points() -> None:
    archive, p = Archive(), Policy()
    assert archive.add(p, (0.2, 10.0, 0.1), 0.0, 1)
    assert not archive.add(p, (0.3, 11.0, 0.2), 0.0, 2), "dominated"
    assert not archive.add(p, (0.2, 10.0, 0.1), 0.0, 3), "equal"
    assert not archive.add(p, (0.0, 0.0, 0.0), 0.5, 4), "infeasible"
    assert archive.add(p, (0.1, 12.0, 0.1), 0.0, 5), "a trade-off"
    assert len(archive.policies) == 2
    assert archive.add(p, (0.05, 9.0, 0.05), 0.0, 6), "dominates both"
    assert archive.matrix().tolist() == [[0.05, 9.0, 0.05]]
    assert archive.found_at == [6]


# -- the space ------------------------------------------------------------------------------------------------------------------
def test_random_policies_respect_the_space_and_the_pinned_genes() -> None:
    base = Policy(cost_weight=0.33, refresh=True)
    space = GeneSpace(base=base, free=GENE_NAMES[:10], checks=(0, 1, 2))
    rng = np.random.default_rng(1)
    for _ in range(100):
        policy = space.sample(rng)
        assert space.allows(policy)
        assert policy.cost_weight == 0.33 and policy.refresh
        assert all(c is not CheckKind.MODEL for c in policy.checks)
        assert all(0.0 <= r <= 1.0 for r in policy.risks)
        moved = space.mutate(policy, rng)
        assert space.allows(moved)
        changed = [
            n for n, a, b in zip(GENE_NAMES, policy.genes(), moved.genes(), strict=True) if a != b
        ]
        assert len(changed) <= 1


def test_seeds_that_do_not_fit_the_space_are_not_allowed() -> None:
    measured_only = GeneSpace(checks=(0, 1, 2), estimators=(0,))
    assert measured_only.allows(RESTART)
    assert not measured_only.allows(JUDGE_ROLLBACK)  # needs a judge
    assert not measured_only.allows(SECOND_ON_PERMANENT)  # needs a second model
    two_stage = stage_one_space(JUDGE_ROLLBACK)
    assert two_stage.allows(JUDGE_ROLLBACK) and not two_stage.allows(RESTART)


def test_the_two_stages_split_the_genes() -> None:
    chosen = Policy(
        checks=(CheckKind.RULE,) * 5,
        risks=(0.1,) * 5,
        cost_weight=0.2,
        estimator=Estimator.BOTH,
        fallback=Fallback.BACK,
    )
    one, two = stage_one_space(chosen), stage_two_space(chosen)
    assert set(one.free) | set(two.free) == set(GENE_NAMES) and not set(one.free) & set(two.free)
    rng = np.random.default_rng(2)
    for _ in range(30):
        a, b = one.sample(rng), two.sample(rng)
        assert (a.cost_weight, a.estimator, a.fallback) == (0.2, Estimator.BOTH, Fallback.BACK)
        assert (b.checks, b.risks) == (chosen.checks, chosen.risks)


# -- the searches ----------------------------------------------------------------------------------------------------------------
SEARCHES = [
    ("random", random_search),
    ("hill", lambda ev, sp, n, s: hill_climbing(ev, sp, n, s, patience=20)),
    ("greedy", greedy_search),
    ("nsga2", lambda ev, sp, n, s: nsga2(ev, sp, n, s, NsgaSettings(pop_size=20))),
]


@pytest.mark.parametrize(("name", "run"), SEARCHES, ids=[n for n, _ in SEARCHES])
def test_every_search_spends_its_budget_and_returns_a_clean_front(name: str, run) -> None:  # type: ignore[no-untyped-def]
    world = world_for()
    evaluator = Evaluator(world)
    result = run(evaluator, GeneSpace(), 400, 1)
    assert result.evaluations == evaluator.evaluations == 400, name
    assert len(result.policies) == len(result.objectives) > 0
    assert non_dominated(result.objectives).all(), "the front contains a dominated policy"
    for policy, objectives in zip(result.policies, result.objectives, strict=True):
        again, violation = Evaluator(world)(policy)
        assert violation <= 1e-12, "an infeasible policy is in the front"
        assert np.allclose(again, objectives)
    assert result.trace[-1][0] == 400
    sizes = [len(snapshot) for _, snapshot in result.trace]
    assert all(s > 0 for s in sizes)


@pytest.mark.parametrize(("name", "run"), SEARCHES, ids=[n for n, _ in SEARCHES])
def test_no_search_does_worse_than_the_simple_strategies_it_starts_from(name: str, run) -> None:  # type: ignore[no-untyped-def]
    world = world_for(4)
    result = run(Evaluator(world), GeneSpace(), 400, 2)
    for strategy in (RESTART, JUDGE_ROLLBACK, SECOND_ON_PERMANENT):
        objectives, violation = Evaluator(world)(strategy)
        if violation > 0:
            continue
        assert np.any(np.all(result.objectives <= np.array(objectives) + 1e-12, axis=1)), name


@pytest.mark.parametrize(("name", "run"), SEARCHES, ids=[n for n, _ in SEARCHES])
def test_a_search_is_reproducible_from_its_seed(name: str, run) -> None:  # type: ignore[no-untyped-def]
    world = world_for(5)
    a = run(Evaluator(world), GeneSpace(), 300, 7)
    b = run(Evaluator(world), GeneSpace(), 300, 7)
    assert np.array_equal(a.objectives, b.objectives), name
    assert a.genes() == b.genes()


def test_searches_with_different_seeds_explore_differently() -> None:
    world = world_for(6)
    a = random_search(Evaluator(world), GeneSpace(), 300, 1)
    b = random_search(Evaluator(world), GeneSpace(), 300, 2)
    assert a.genes() != b.genes()


def test_a_restricted_search_never_leaves_its_space() -> None:
    world = world_for(7)
    space = GeneSpace(checks=(0, 1, 2), estimators=(0,))
    results = {
        "random": random_search(Evaluator(world), space, 300, 3),
        "hill": hill_climbing(Evaluator(world), space, 300, 3),
        "greedy": greedy_search(Evaluator(world), space, 300, 3),
        "nsga2": nsga2(Evaluator(world), space, 300, 3, NsgaSettings(pop_size=20)),
    }
    for name, result in results.items():
        for policy in result.policies:
            assert space.allows(policy), name
            assert policy.estimator is Estimator.RISK
            assert CheckKind.MODEL not in policy.checks


def test_the_mean_failure_objective_replaces_the_worst_case_one() -> None:
    world = world_for(8)
    cvar_objectives, _ = Evaluator(world)(JUDGE_ROLLBACK)
    mean_objectives, _ = Evaluator(world, objective="mean")(JUDGE_ROLLBACK)
    full = Evaluator(world).full(JUDGE_ROLLBACK)
    assert cvar_objectives[0] == pytest.approx(full.cvar_fail)
    assert mean_objectives[0] == pytest.approx(full.mean_fail)
    assert mean_objectives[1:] == cvar_objectives[1:]
    with pytest.raises(ValueError, match="cvar"):
        Evaluator(world, objective="median")


def test_a_fixed_list_is_evaluated_once_each() -> None:
    world = world_for(9)
    evaluator = Evaluator(world)
    result = evaluate_all(evaluator, check_assignments(0.0)[:64])
    assert evaluator.evaluations == result.evaluations == 64
    assert non_dominated(result.objectives).all()


# -- the indicators ----------------------------------------------------------------------------------------------------------------
def test_hypervolume_of_known_fronts() -> None:
    ref = np.array([1.0, 1.0, 1.0])
    assert hypervolume(np.array([[0.5, 0.5, 0.5]]), ref) == pytest.approx(0.125)
    two = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]])
    assert hypervolume(two, ref) == pytest.approx(0.25 + 0.25 - 0.125)
    assert hypervolume(np.vstack([two, [[0.6, 0.6, 0.6]]]), ref) == pytest.approx(0.375)
    assert hypervolume(np.array([[1.2, 0.1, 0.1]]), ref) == 0.0, "outside the reference point"
    assert hypervolume(np.empty((0, 3)), ref) == 0.0


def test_the_reference_point_is_a_tenth_beyond_the_worst_value() -> None:
    fronts = [np.array([[0.1, 10.0, 0.0], [0.3, 12.0, 0.2]]), np.array([[0.2, 20.0, 0.1]])]
    assert reference_point(fronts) == pytest.approx([0.33, 22.0, 0.22])


def test_igd_plus_counts_only_where_the_front_is_worse() -> None:
    reference = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.0]])
    assert igd_plus(reference, reference) == 0.0
    better = reference - 0.1
    assert igd_plus(better, reference) == 0.0, (
        "a front that dominates the reference has no distance to it"
    )
    worse = reference + 0.5
    assert igd_plus(worse, reference) > 0.0
    assert igd_plus(np.empty((0, 3)), reference) == float("inf")
    assert igd_plus(worse, reference) > igd_plus(reference + 0.1, reference)


def test_non_dominated_mask() -> None:
    points = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [0.5, 3.0, 1.0], [1.0, 1.0, 1.0]])
    assert non_dominated(points).tolist() == [True, False, True, True]


def test_the_two_statistics_and_the_correction() -> None:
    assert vargha_delaney_a12([5, 6, 7], [1, 2, 3]) == 1.0
    assert vargha_delaney_a12([1, 2, 3], [5, 6, 7]) == 0.0
    assert vargha_delaney_a12([1, 2], [1, 2]) == 0.5
    assert rank_sum_p([1, 1, 1], [1, 1, 1]) == 1.0
    assert rank_sum_p(list(range(20)), list(range(30, 50))) < 0.001
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5]) == [0.5]
    assert all(0.0 <= p <= 1.0 for p in holm([0.4, 0.9, 0.6, 0.001]))
