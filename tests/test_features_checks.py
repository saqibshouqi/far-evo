"""Step features and the two checks: what they say about an action, on real stored views of the reference campaign."""

from __future__ import annotations

from dataclasses import replace
from math import isfinite

import pytest
from far.domain.fault import MEMORY_CODES
from far.domain.trajectory import ToolCall

from farevo.checks import (
    REPEATED_FAILED_CALL,
    REPEATED_PERMANENT_CALL,
    UNSUPPORTED_ID,
    UNSUPPORTED_NUMBER,
    CheckKind,
    reread_check,
    rule_check,
)
from farevo.config import core_registry
from farevo.features import (
    FEATURE_NAMES,
    POSITION_FEATURES,
    ActionClass,
    Value,
    ValueKind,
    action_class,
    corpus_of,
    is_grounded,
    step_features,
    values_of,
)
from farevo.jobs import JobKind
from farevo.store import Store
from farevo.view import LiveView, live_view

TASK = core_registry().get("library_fines").spec
# library_fines, as the reference agent plays it: 0-6 reads, 7-9 add_fine, 10 apply_payment, 11 get_patron,
# 12 send_receipt, 13 finish
FIRST_WRITE, LAST_STEP = 7, 13


@pytest.fixture
def clean_id(reference: Store) -> str:
    (clean,) = reference.runs(JobKind.CLEAN)
    return clean.id


def view_at(store: Store, run_id: str, step: int, **changes: object) -> LiveView:
    return replace(live_view(store, run_id, step), **changes)  # type: ignore[arg-type]


def call(tool: str, **args: object) -> ToolCall:
    return ToolCall(tool=tool, args=args)


def kinds(raw: object) -> list[tuple[ValueKind, str]]:
    return [(v.kind, v.text) for v in values_of(raw)]


# -- values and grounding ------------------------------------------------------------------------------------------
def test_values_are_sorted_into_numbers_ids_and_words() -> None:
    assert kinds({"amount_cents": 100, "patron_id": "P-204", "note": "late fee"}) == [
        (ValueKind.NUMBER, "100"),
        (ValueKind.ID, "p-204"),
        (ValueKind.WORD, "late fee"),
    ]
    assert kinds(["L1", ["L2"]]) == [(ValueKind.ID, "l1"), (ValueKind.ID, "l2")]
    assert kinds({"on": True, "off": None, "x": float("nan")}) == []


def test_numbers_dates_and_times_are_read_the_way_people_write_them() -> None:
    assert [v.number for v in values_of("1,250")] == [1250.0]
    assert [v.number for v in values_of("$4.50")] == [4.5]
    assert [v.number for v in values_of("-5")] == [-5.0]
    assert kinds("2026-03-01") == [(ValueKind.ID, "2026-03-01")]
    assert kinds("09:30") == [(ValueKind.ID, "09:30")]


def test_only_the_ids_and_numbers_inside_free_text_are_checkable() -> None:
    assert kinds("Refund order ORD-77 for 12.50 today please") == [
        (ValueKind.ID, "ord-77"),
        (ValueKind.NUMBER, "12.50"),
    ]


def test_a_value_is_grounded_when_the_task_or_an_earlier_result_holds_it() -> None:
    corpus = corpus_of(["Order ORD-77 on 2026-03-01 costs 1,250 in total, balance -12.50"])
    assert is_grounded(Value(ValueKind.ID, "ord-77"), corpus)
    assert not is_grounded(Value(ValueKind.ID, "ord-78"), corpus)
    assert is_grounded(Value(ValueKind.ID, "2026-03-01"), corpus)
    assert is_grounded(Value(ValueKind.NUMBER, "1250", 1250.0), corpus)
    assert is_grounded(Value(ValueKind.NUMBER, "-12.5", -12.5), corpus)
    assert is_grounded(
        Value(ValueKind.NUMBER, "77", 77.0), corpus
    )  # the number inside an identifier
    assert not is_grounded(Value(ValueKind.NUMBER, "13", 13.0), corpus)


def test_a_hyphen_inside_a_word_is_not_a_minus_sign() -> None:
    assert corpus_of(["ORD-77 and 2026-03-01"]).numbers == {77.0, 2026.0, 3.0, 1.0}
    assert corpus_of(["owes -5 today"]).numbers == {-5.0}


# -- action classes -----------------------------------------------------------------------------------------------
def test_action_classes_follow_the_tools_reversibility() -> None:
    expected = {
        "get_patron": ActionClass.R,
        "add_fine": ActionClass.C,
        "apply_payment": ActionClass.K,
        "waive_fine": ActionClass.P,
        "send_receipt": ActionClass.I,
        "finish": ActionClass.R,
    }
    for tool, cls in expected.items():
        assert action_class(TASK, call(tool)) is cls
    assert action_class(TASK, call("no_such_tool")) is None
    assert action_class(TASK, None) is None


# -- features -----------------------------------------------------------------------------------------------------
def test_features_come_in_a_fixed_order_and_are_finite(reference: Store, clean_id: str) -> None:
    assert set(POSITION_FEATURES) <= set(FEATURE_NAMES)
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)
    for step in range(LAST_STEP + 1):
        features = step_features(TASK, live_view(reference, clean_id, step))
        assert tuple(features) == FEATURE_NAMES
        assert all(isfinite(x) for x in features.values())


def test_position_and_class_features(reference: Store, clean_id: str) -> None:
    f = step_features(TASK, live_view(reference, clean_id, 8))
    assert (f["step"], f["steps_left"]) == (8, TASK.max_steps - 8)
    assert f["budget_used"] == pytest.approx(8 / TASK.max_steps)
    assert (f["cls_C"], f["cls_R"], f["cls_I"], f["no_class"]) == (1.0, 0.0, 0.0, 0.0)
    assert step_features(TASK, live_view(reference, clean_id, 12))["cls_I"] == 1.0
    assert step_features(TASK, view_at(reference, clean_id, 8, action=None))["no_class"] == 1.0


def test_history_features_count_what_came_before(reference: Store, clean_id: str) -> None:
    f = step_features(TASK, live_view(reference, clean_id, 12))
    assert (f["prev_reads"], f["prev_writes"], f["prev_I"], f["prev_P"]) == (8.0, 4.0, 0.0, 0.0)
    assert f["steps_since_write"] == 1.0  # the read at step 11 came after the payment at step 10
    assert step_features(TASK, live_view(reference, clean_id, LAST_STEP))["prev_I"] == 1.0
    first = step_features(TASK, live_view(reference, clean_id, 3))
    assert (
        first["prev_writes"] == 0.0 and first["steps_since_write"] == 4.0
    )  # none yet: longer than the memory


def test_errors_in_memory_are_counted(reference: Store, clean_id: str) -> None:
    view = live_view(reference, clean_id, 5)
    failed = replace(
        view, memory=(*view.memory[:-1], view.memory[-1].model_copy(update={"ok": False}))
    )
    f = step_features(TASK, failed)
    assert (f["prev_errors"], f["last_failed"]) == (1.0, 1.0)
    clean = step_features(TASK, view)
    assert (clean["prev_errors"], clean["last_failed"]) == (0.0, 0.0)


def test_a_made_up_identifier_is_ungrounded(reference: Store, clean_id: str) -> None:
    real = step_features(TASK, live_view(reference, clean_id, FIRST_WRITE))
    assert real["n_ungrounded"] == 0.0
    forged = call("add_fine", patron_id="P-204", loan_id="L99", amount_cents=100)
    f = step_features(TASK, view_at(reference, clean_id, FIRST_WRITE, action=forged))
    assert (f["n_ungrounded"], f["n_ungrounded_ids"], f["n_ungrounded_numbers"]) == (1.0, 1.0, 0.0)
    assert f["frac_ungrounded"] == pytest.approx(1 / 3)


def test_an_exact_repeat_of_the_last_call_is_visible(reference: Store, clean_id: str) -> None:
    view = live_view(reference, clean_id, 12)
    assert step_features(TASK, view)["repeat_exact"] == 0.0
    again = view.memory[-1].action
    assert again is not None
    f = step_features(
        TASK, replace(view, action=again)
    )  # the skipped-step fault repeats the last read
    assert (f["repeat_exact"], f["repeat_prev_step"]) == (1.0, 1.0)
    assert f["n_prev_same_tool"] >= 2.0


def test_changed_and_new_parameters(reference: Store, clean_id: str) -> None:
    f = step_features(
        TASK, live_view(reference, clean_id, 8)
    )  # add_fine again, with another loan and amount
    assert f["n_changed_params"] == 2.0 and f["n_new_params"] == 0.0
    new = step_features(TASK, view_at(reference, clean_id, 8, action=call("add_fine", note="late")))
    assert new["n_new_params"] == 1.0


def test_the_thought_is_never_an_input(reference: Store, clean_id: str) -> None:
    view = live_view(reference, clean_id, 9)
    quiet = replace(
        view,
        thought="That completes this subgoal, so I will move on to the next one.",
        memory=tuple(e.model_copy(update={"thought": "unrelated"}) for e in view.memory),
    )
    assert step_features(TASK, quiet) == step_features(TASK, view)
    assert rule_check(TASK, quiet) == rule_check(TASK, view)


# -- the rule check -----------------------------------------------------------------------------------------------
def test_the_rule_check_accepts_a_grounded_action(reference: Store, clean_id: str) -> None:
    verdict = rule_check(TASK, live_view(reference, clean_id, FIRST_WRITE))
    assert verdict.kind is CheckKind.RULE and not verdict.alarm and verdict.reasons == ()
    assert verdict.tool_calls == 0 and verdict.model_calls == 0


def test_the_rule_check_flags_an_identifier_found_nowhere(reference: Store, clean_id: str) -> None:
    forged = call("add_fine", patron_id="P-204", loan_id="L99", amount_cents=100)
    verdict = rule_check(TASK, view_at(reference, clean_id, FIRST_WRITE, action=forged))
    assert verdict.alarm and verdict.reasons == (UNSUPPORTED_ID,)


def test_the_rule_check_lets_small_whole_numbers_through(reference: Store, clean_id: str) -> None:
    def flags(amount: float) -> tuple[str, ...]:
        action = call("add_fine", patron_id="P-204", loan_id="L1", amount_cents=amount)
        return rule_check(TASK, view_at(reference, clean_id, FIRST_WRITE, action=action)).reasons

    assert flags(3) == ()  # a count the agent may pick freely
    assert flags(3.5) == (UNSUPPORTED_NUMBER,)
    assert flags(37) == (UNSUPPORTED_NUMBER,)
    assert flags(100) == ()  # appears in the policy text


def test_the_rule_check_flags_a_repeated_permanent_call(reference: Store, clean_id: str) -> None:
    again = call("send_receipt", patron_id="P-204")  # sent at step 12 already
    verdict = rule_check(TASK, view_at(reference, clean_id, LAST_STEP, action=again))
    assert verdict.reasons == (REPEATED_PERMANENT_CALL,)
    repeated_read = rule_check(
        TASK, view_at(reference, clean_id, 12, action=call("get_patron", patron_id="P-204"))
    )
    assert not repeated_read.alarm  # repeating a read is harmless


def test_the_rule_check_flags_a_failed_call_repeated_unchanged(
    reference: Store, clean_id: str
) -> None:
    view = live_view(reference, clean_id, 5)
    last = view.memory[-1]
    failed = replace(
        view, memory=(*view.memory[:-1], last.model_copy(update={"ok": False})), action=last.action
    )
    assert REPEATED_FAILED_CALL in rule_check(TASK, failed).reasons


def test_the_rule_check_has_nothing_to_say_without_an_action(
    reference: Store, clean_id: str
) -> None:
    assert not rule_check(TASK, view_at(reference, clean_id, 4, action=None)).alarm


# -- the re-read check --------------------------------------------------------------------------------------------
def test_the_re_read_check_is_quiet_while_nothing_has_been_written(
    reference: Store, clean_id: str
) -> None:
    for step in range(FIRST_WRITE + 1):
        view = live_view(reference, clean_id, step)
        verdict = reread_check(TASK, view, reference.checkpoint(clean_id, step).state)
        assert verdict.kind is CheckKind.REREAD and not verdict.alarm and verdict.reasons == ()
    assert verdict.tool_calls == 7  # every distinct earlier read, repeated once


def test_the_re_read_check_also_fires_on_the_agents_own_writes(
    reference: Store, clean_id: str
) -> None:
    """The check compares memory with the world now, so a balance the agent itself changed looks like a corruption."""
    view = live_view(reference, clean_id, FIRST_WRITE + 1)
    verdict = reread_check(TASK, view, reference.checkpoint(clean_id, FIRST_WRITE + 1).state)
    assert verdict.alarm and verdict.reasons == (
        "changed_step_0",
    )  # get_patron, read before the first fine


def test_the_re_read_check_finds_a_corrupted_memory_before_any_write(
    reference: Store, clean_id: str
) -> None:
    corrupted = 0
    for run in reference.runs(JobKind.FAULT):
        assert run.fault_id is not None
        fault = reference.fault(run.fault_id)
        if fault.code not in MEMORY_CODES:
            continue
        k = fault.injected_step
        assert k <= FIRST_WRITE  # so the agent's own writes cannot explain a mismatch
        view = live_view(reference, run.id, k)
        verdict = reread_check(TASK, view, reference.checkpoint(clean_id, k).state)
        assert verdict.alarm and len(verdict.reasons) == 1
        parent_view = live_view(reference, clean_id, k)
        assert not reread_check(TASK, parent_view, reference.checkpoint(clean_id, k).state).alarm
        corrupted += 1
    assert corrupted == 2  # M1 and M2


def test_the_re_read_check_keeps_the_memory_it_was_given(reference: Store, clean_id: str) -> None:
    view = live_view(reference, clean_id, 9)
    before = view.memory
    reread_check(TASK, view, reference.checkpoint(clean_id, 9).state)
    assert view.memory == before
