"""The Bayesian-optimisation comparator (Optuna's multi-objective TPE) next to the other searches (ADR 0028, amendment 1d)."""

from __future__ import annotations

import numpy as np
import pytest

from farevo.futures import build_world, draw_params
from farevo.search import SEARCHES_V2, Evaluator, GeneSpace, _seeds, tpe_search
from simworld import make_scenario

pytest.importorskip("pymoo")
pytest.importorskip("optuna")

BEFORE = ["nsga2", "random", "hill", "greedy", "nsga2rk", "nsga3", "sms", "moead"]


def world_for(seed: int = 3, futures: int = 10):  # type: ignore[no-untyped-def]
    _, _, scenario = make_scenario(seed, 0)
    return build_world(scenario, draw_params(futures, seed), seed + 1)


def test_tpe_is_registered_last_so_no_other_algorithm_changes_index() -> None:
    names = list(SEARCHES_V2)
    assert names[: len(BEFORE)] == BEFORE
    assert names[-1] == "tpe"


def test_tpe_spends_its_budget_and_returns_a_clean_five_objective_front() -> None:
    world = world_for()
    evaluator = Evaluator(world, suite="v2")
    result = tpe_search(evaluator, GeneSpace(), 120, 1)
    assert result.evaluations == 120 and evaluator.evaluations == 120  # exactly the budget
    assert len(result.policies) == len(result.objectives) > 0
    assert result.objectives.shape[1] == 5
    for policy, objectives in zip(result.policies, result.objectives, strict=True):
        again, violation = Evaluator(world, suite="v2")(policy)
        assert violation <= 1e-12, "an infeasible policy is in the front"
        assert np.allclose(again, objectives)


def test_tpe_is_reproducible_from_its_seed() -> None:
    world = world_for(5)
    a = tpe_search(Evaluator(world, suite="v2"), GeneSpace(), 80, 7)
    b = tpe_search(Evaluator(world, suite="v2"), GeneSpace(), 80, 7)
    assert np.array_equal(a.objectives, b.objectives) and a.genes() == b.genes()


def test_tpe_starts_from_the_simple_strategies_so_it_is_no_worse_than_current_practice() -> None:
    world = world_for(4)
    result = tpe_search(Evaluator(world, suite="v2"), GeneSpace(), 60, 3)
    reference = Evaluator(world, suite="v2")
    for seed_policy in _seeds(GeneSpace()):
        objectives, violation = reference(seed_policy)
        if violation > 1e-12:
            continue  # an infeasible seed never enters a front
        assert any(np.all(row <= np.asarray(objectives) + 1e-12) for row in result.objectives), (
            seed_policy.label()
        )


def test_the_trace_records_how_the_front_grew() -> None:
    result = tpe_search(Evaluator(world_for(), suite="v2"), GeneSpace(), 100, 2, every=25)
    assert [spent for spent, _ in result.trace] == [25, 50, 75, 100]


def test_a_search_of_few_genes_leaves_the_others_as_the_base_policy_has_them() -> None:
    from farevo.policy import RESTART  # noqa: PLC0415

    space = GeneSpace(base=RESTART, free=("risk_R", "risk_C"))
    result = tpe_search(Evaluator(world_for(), suite="v2"), space, 40, 5)
    genes_of_base = RESTART.genes()
    names = list(space._genes(RESTART))
    pinned = [i for i, n in enumerate(names) if n not in space.free]
    for policy in result.policies:
        assert [policy.genes()[i] for i in pinned] == [genes_of_base[i] for i in pinned]
