"""The rules that turn the numbers into a verdict on predictions 2 and 5 of ADR 0026.

Both rules were rewritten after the first real run, because the first versions would have called the predictions "held" for
reasons that do not mean what the predictions say (see ADR 0026, "Changes after the first real run"). These tests pin the
rewritten rules, including the numbers of that first run.
"""

from __future__ import annotations

import pytest

from farevo.policyeval import HELD, MISSED, PARTLY, UNJUDGED, judge_checks, judge_position


def counts(none: int, rule: int, reread: int, model: int) -> dict[str, int]:
    return {"none": none, "rule": rule, "reread": reread, "model": model}


def test_the_first_real_runs_chosen_policies_are_only_partly_what_was_predicted() -> None:
    verdict, words = judge_checks(counts(none=4, rule=10, reread=4, model=2))
    assert verdict == PARTLY, "second-model checks are rare, but 16 of 20 slots hold a check"
    assert "16 of 20 check slots" in words
    assert "2 of them a second-model check" in words


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (
            counts(none=15, rule=3, reread=2, model=0),
            HELD,
        ),  # five checks in all, none by a second model
        (counts(none=20, rule=0, reread=0, model=0), HELD),  # no checks at all
        (
            counts(none=10, rule=5, reread=4, model=1),
            HELD,
        ),  # exactly half of the slots, one second-model check in ten
        (counts(none=9, rule=5, reread=5, model=1), PARTLY),  # one slot more than half hold a check
        (
            counts(none=12, rule=3, reread=0, model=5),
            PARTLY,
        ),  # few checks, but most of them by a second model
        (
            counts(none=2, rule=6, reread=2, model=10),
            MISSED,
        ),  # many checks, most of them by a second model
    ],
)
def test_checks_are_judged_on_both_how_many_there_are_and_how_many_use_a_second_model(
    given: dict[str, int], expected: str
) -> None:
    assert judge_checks(given)[0] == expected


def test_the_advantage_that_does_not_shrink_with_position_only_scores_is_a_miss() -> None:
    # the numbers of the first real run: -0.0191 with the risk model, -0.0188 with position alone
    verdict, words = judge_position(-0.0191, -0.0188, re_evolved=-0.032)
    assert verdict == MISSED
    assert "-0.019 with the risk model" in words and "-0.019 with position-only" in words
    assert "-0.032 when the policy is evolved on position-only scores (A2)" in words


@pytest.mark.parametrize(
    ("full", "position", "expected"),
    [
        (-0.02, +0.01, HELD),  # the advantage turned into a loss
        (-0.02, 0.0, HELD),  # and a tie
        (-0.02, -0.009, HELD),  # less than half is left
        (-0.02, -0.010, HELD),  # exactly half is left: it has halved
        (-0.02, -0.011, MISSED),  # more than half is left
        (-0.02, -0.03, MISSED),  # position alone does better than the learned scores
        (+0.01, -0.02, UNJUDGED),  # there was no advantage with the learned scores to lose
        (0.0, 0.0, UNJUDGED),
    ],
)
def test_the_advantage_has_gone_when_it_is_gone_or_has_halved(
    full: float, position: float, expected: str
) -> None:
    assert judge_position(full, position, re_evolved=None)[0] == expected


def test_the_a2_sentence_is_left_out_when_there_is_no_a2() -> None:
    assert "A2" not in judge_position(-0.02, -0.02, re_evolved=None)[1]
