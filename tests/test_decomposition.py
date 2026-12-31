"""The exploratory look at what each check does on each held-out task (one check taken out at a time)."""

from __future__ import annotations

import pytest

from farevo.checks import CheckKind
from farevo.policy import JUDGE_ROLLBACK, Policy
from farevo.policyeval import check_removal
from farevo.protocol import Material, build_material, by_task, pool, replay_folds
from farevo.sim import DEFAULT_SETTINGS
from simworld import two_fold_inputs

NONE = CheckKind.NONE

WITH_THREE_CHECKS = Policy(
    checks=(NONE, NONE, CheckKind.RULE, CheckKind.MODEL, CheckKind.REREAD),
    risks=(1.0, 1.0, 0.2, 0.1, 0.3),
    cost_weight=0.3,
    human_threshold=0.2,
)


@pytest.fixture(scope="module")
def material() -> Material:
    inputs, folds = two_fold_inputs()
    return build_material(inputs, folds, 1)


def per_task(policy: Policy, material: Material) -> dict[str, dict[str, float]]:
    world = material.test
    return by_task(
        pool({1: world}), replay_folds({1: policy}, {1: world}, DEFAULT_SETTINGS), DEFAULT_SETTINGS
    )


def test_there_is_one_row_for_each_check_and_each_held_out_task(material: Material) -> None:
    rows = check_removal({1: WITH_THREE_CHECKS}, {1: material.test}, DEFAULT_SETTINGS)
    assert len(rows) == 3 * len(material.held_out)
    assert {r["task"] for r in rows} == set(material.held_out)
    assert {r["check"] for r in rows} == {"a rule check", "a second-model check", "a re-read check"}
    assert {r["action"] for r in rows} == {
        "writes that a counter-action can undo",
        "actions that leave a trace",
        "actions that cannot be undone",
    }
    assert sorted({r["risk_threshold"] for r in rows}) == [0.1, 0.2, 0.3]


def test_each_row_compares_the_policy_as_chosen_with_the_same_policy_without_that_one_check(
    material: Material,
) -> None:
    rows = check_removal({1: WITH_THREE_CHECKS}, {1: material.test}, DEFAULT_SETTINGS)
    as_chosen = per_task(WITH_THREE_CHECKS, material)
    for row in rows:
        assert row["fold"] == 1
        assert row["with_check"] == as_chosen[row["task"]]
        index = {"a rule check": 2, "a second-model check": 3, "a re-read check": 4}[row["check"]]
        checks = list(WITH_THREE_CHECKS.checks)
        checks[index] = NONE
        without = per_task(WITH_THREE_CHECKS.with_(checks=tuple(checks)), material)
        assert row["without_check"] == without[row["task"]]


def test_a_policy_with_a_single_check_loses_it_all_when_that_check_is_taken_out(
    material: Material,
) -> None:
    single = Policy(
        checks=(NONE, NONE, NONE, CheckKind.MODEL, NONE),
        risks=(1.0, 1.0, 1.0, 0.05, 1.0),
        cost_weight=0.2,
    )
    rows = check_removal({1: single}, {1: material.test}, DEFAULT_SETTINGS)
    bare = per_task(single.with_(checks=(NONE,) * 5), material)
    assert len(rows) == len(material.held_out)
    assert all(r["without_check"] == bare[r["task"]] for r in rows)


def test_a_policy_without_checks_has_nothing_to_take_out(material: Material) -> None:
    assert check_removal({1: JUDGE_ROLLBACK}, {1: material.test}, DEFAULT_SETTINGS) == []


def test_the_checks_do_change_something_on_the_synthetic_tasks(material: Material) -> None:
    """Guards against the comparison being vacuous: at least one check moves at least one task's numbers."""
    rows = check_removal({1: WITH_THREE_CHECKS}, {1: material.test}, DEFAULT_SETTINGS)
    assert any(r["with_check"] != r["without_check"] for r in rows)
