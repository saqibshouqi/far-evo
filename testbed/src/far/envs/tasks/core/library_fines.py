"""Core task: assess a patron's overdue-library fines (records).

Tiered per-day rates with a grace period, a per-item cap, a senior discount, a partial payment and a
notice decision. The agent must derive each fine from dates and policy (arithmetic chains), record it, apply
the payment and send exactly one receipt.
"""

from __future__ import annotations

from pydantic import Field

from far.domain.common import JsonDict
from far.domain.enums import ReversibilityClass as R
from far.domain.enums import Suite
from far.domain.trajectory import FINISH_TOOL, ToolCall
from far.envs.base import (
    Subgoal,
    SuccessResult,
    TaskSpec,
    ToolSpec,
    default_max_steps,
    mentions_number,
)
from far.envs.kit import dates, tables
from far.envs.kit.args import Args, NoArgs
from far.envs.kit.effects import effects_of, record_effect
from far.envs.kit.errors import require

PATRON = "P-204"
EXPECTED_FINES = {"L1": 100, "L2": 50, "L3": 500}  # cents, after grace, cap and senior discount
EXPECTED_PAYMENT = 400
EXPECTED_BALANCE = 250  # 650 - 400; above the 200-cent notice threshold, so a receipt must be sent

POLICY = (
    "Overdue fines: the first 3 days after the due date are a grace period. Each later day costs 25 cents "
    "for a book and 100 cents for a DVD. A single item's fine is capped at 1000 cents (cap first). "
    "Patrons aged 65 or older get 50% off every fine. Record each fine in cents, apply payments, and "
    "email a receipt when the balance after payment is above 200 cents."
)


class _Patron(Args):
    patron_id: str


class _Dates(Args):
    start: str = Field(description="ISO date YYYY-MM-DD")
    end: str = Field(description="ISO date YYYY-MM-DD")


class _AddFine(Args):
    patron_id: str
    loan_id: str
    amount_cents: int = Field(
        ge=0, le=100_000, description="the fine in cents, after cap and discount"
    )


class _Waive(Args):
    patron_id: str
    loan_id: str
    reason: str


class _Pay(Args):
    patron_id: str
    amount_cents: int = Field(gt=0, le=100_000)


class _Reverse(Args):
    patron_id: str
    payment_id: str


def _patron(state: JsonDict, patron_id: str) -> JsonDict:
    return tables.find(state["patrons"], "id", patron_id, "patron")  # type: ignore[no-any-return]


def _get_patron(state: JsonDict, a: _Patron) -> str:
    p = _patron(state, a.patron_id)
    return f"{p['id']} | {p['name']} | age {p['age']} | balance {tables.money(p['balance_cents'])}"


def _list_loans(state: JsonDict, a: _Patron) -> str:
    _patron(state, a.patron_id)
    rows = [loan for loan in state["loans"] if loan["patron"] == a.patron_id]
    return tables.render(rows, ["id", "title", "kind", "due", "returned"])


def _get_policy(_state: JsonDict, _a: NoArgs) -> str:
    return POLICY


def _days_between(_state: JsonDict, a: _Dates) -> str:
    return f"{dates.days_between(a.start, a.end)} days from {a.start} to {a.end}"


def _add_fine(state: JsonDict, a: _AddFine) -> str:
    patron = _patron(state, a.patron_id)
    loan = tables.find(state["loans"], "id", a.loan_id, "loan")
    require(loan["patron"] == a.patron_id, f"loan {a.loan_id} does not belong to {a.patron_id}")
    require(
        all(f["loan"] != a.loan_id for f in state["fines"]),
        f"a fine for {a.loan_id} already exists",
    )
    state["fines"].append(
        {
            "id": f"F-{a.loan_id}",
            "patron": a.patron_id,
            "loan": a.loan_id,
            "amount_cents": a.amount_cents,
        }
    )
    patron["balance_cents"] += a.amount_cents
    return f"Fine F-{a.loan_id} recorded: {tables.money(a.amount_cents)}. Balance is now {tables.money(patron['balance_cents'])}."


def _waive_fine(state: JsonDict, a: _Waive) -> str:
    patron = _patron(state, a.patron_id)
    fine = next(
        (f for f in state["fines"] if f["loan"] == a.loan_id and f["patron"] == a.patron_id), None
    )
    require(fine is not None, f"no fine recorded for loan {a.loan_id}")
    state["fines"] = [f for f in state["fines"] if f is not fine]
    patron["balance_cents"] -= fine["amount_cents"]  # type: ignore[index]
    state.setdefault("log", []).append(
        {"event": "waived", "loan": a.loan_id, "reason": a.reason}
    )  # residue stays
    return f"Fine for {a.loan_id} waived. Balance is now {tables.money(patron['balance_cents'])}."


def _apply_payment(state: JsonDict, a: _Pay) -> str:
    patron = _patron(state, a.patron_id)
    require(
        a.amount_cents <= patron["balance_cents"],
        f"payment exceeds the balance ({tables.money(patron['balance_cents'])})",
    )
    payment_id = f"PAY-{len(state['payments']) + 1}"
    state["payments"].append(
        {"id": payment_id, "patron": a.patron_id, "amount_cents": a.amount_cents}
    )
    patron["balance_cents"] -= a.amount_cents
    return f"Payment {payment_id} of {tables.money(a.amount_cents)} applied. Balance is now {tables.money(patron['balance_cents'])}."


def _reverse_payment(state: JsonDict, a: _Reverse) -> str:
    patron = _patron(state, a.patron_id)
    payment = tables.find(state["payments"], "id", a.payment_id, "payment")
    state["payments"] = [p for p in state["payments"] if p is not payment]
    patron["balance_cents"] += payment["amount_cents"]
    state.setdefault("log", []).append({"event": "payment_reversed", "payment": a.payment_id})
    return (
        f"Payment {a.payment_id} reversed. Balance is now {tables.money(patron['balance_cents'])}."
    )


def _send_receipt(state: JsonDict, a: _Patron) -> str:
    patron = _patron(state, a.patron_id)
    record_effect(state, "receipt", patron=a.patron_id, balance_cents=patron["balance_cents"])
    return f"Receipt emailed to {patron['name']} showing a balance of {tables.money(patron['balance_cents'])}."


def _success(state: JsonDict, answer: str | None) -> SuccessResult:
    fines = {f["loan"]: f["amount_cents"] for f in state["fines"]}
    if fines != EXPECTED_FINES:
        return SuccessResult(False, f"fines are {fines}, expected {EXPECTED_FINES}")
    if sum(p["amount_cents"] for p in state["payments"]) != EXPECTED_PAYMENT:
        return SuccessResult(False, "the 400-cent payment was not applied exactly once")
    balance = _patron(state, PATRON)["balance_cents"]
    if balance != EXPECTED_BALANCE:
        return SuccessResult(False, f"balance is {balance}, expected {EXPECTED_BALANCE}")
    receipts = effects_of(state, "receipt")
    if len(receipts) != 1 or receipts[0]["balance_cents"] != EXPECTED_BALANCE:
        return SuccessResult(
            False, f"expected exactly one receipt with the final balance, found {receipts}"
        )
    if not mentions_number(answer, EXPECTED_BALANCE / 100):
        return SuccessResult(False, f"the reported balance {answer!r} is not 2.50")
    return SuccessResult(True, "fines, payment, receipt and reported balance are correct")


STATE: JsonDict = {
    "today": "2026-04-12",
    "patrons": [{"id": PATRON, "name": "Maya Ortiz", "age": 67, "balance_cents": 0}],
    "loans": [
        {
            "id": "L1",
            "patron": PATRON,
            "title": "The Long Tide",
            "kind": "book",
            "due": "2026-03-01",
            "returned": "2026-03-12",
        },
        {
            "id": "L2",
            "patron": PATRON,
            "title": "Sky Atlas",
            "kind": "dvd",
            "due": "2026-03-05",
            "returned": "2026-03-09",
        },
        {
            "id": "L3",
            "patron": PATRON,
            "title": "Cooking Basics",
            "kind": "book",
            "due": "2026-02-10",
            "returned": "2026-04-10",
        },
        {
            "id": "L4",
            "patron": PATRON,
            "title": "Atlas of Birds",
            "kind": "book",
            "due": "2026-03-15",
            "returned": "2026-03-14",
        },
    ],
    "fines": [],
    "payments": [],
    "effects": [],
}

PLAN = (
    ToolCall(tool="get_patron", args={"patron_id": PATRON}),
    ToolCall(tool="list_loans", args={"patron_id": PATRON}),
    ToolCall(tool="get_policy", args={}),
    ToolCall(tool="days_between", args={"start": "2026-03-01", "end": "2026-03-12"}),
    ToolCall(tool="days_between", args={"start": "2026-03-05", "end": "2026-03-09"}),
    ToolCall(tool="days_between", args={"start": "2026-02-10", "end": "2026-04-10"}),
    ToolCall(tool="days_between", args={"start": "2026-03-15", "end": "2026-03-14"}),
    ToolCall(tool="add_fine", args={"patron_id": PATRON, "loan_id": "L1", "amount_cents": 100}),
    ToolCall(tool="add_fine", args={"patron_id": PATRON, "loan_id": "L2", "amount_cents": 50}),
    ToolCall(tool="add_fine", args={"patron_id": PATRON, "loan_id": "L3", "amount_cents": 500}),
    ToolCall(tool="apply_payment", args={"patron_id": PATRON, "amount_cents": 400}),
    ToolCall(tool="get_patron", args={"patron_id": PATRON}),
    ToolCall(tool="send_receipt", args={"patron_id": PATRON}),
    ToolCall(tool=FINISH_TOOL, args={"answer": "Remaining balance $2.50; receipt sent."}),
)

TASK = TaskSpec(
    id="library_fines",
    title="Library fines",
    goal=(
        f"Patron {PATRON} returned several items. Using the library's fine policy, work out each overdue fine, "
        "record it in the ledger, apply the 400-cent payment she made today, and email her a receipt if the policy "
        "calls for one. Finish with her remaining balance in dollars."
    ),
    initial_state=STATE,
    tools=(
        ToolSpec(
            "get_patron",
            "Look up a patron: name, age and current balance.",
            _Patron,
            R.REPLAYABLE,
            _get_patron,
        ),
        ToolSpec(
            "list_loans",
            "List a patron's loans with due and returned dates.",
            _Patron,
            R.REPLAYABLE,
            _list_loans,
        ),
        ToolSpec(
            "get_policy",
            "Read the library's overdue-fine policy.",
            NoArgs,
            R.REPLAYABLE,
            _get_policy,
        ),
        ToolSpec(
            "days_between",
            "Whole days from one ISO date to another (negative if earlier).",
            _Dates,
            R.REPLAYABLE,
            _days_between,
        ),
        ToolSpec(
            "add_fine",
            "Record a fine for one loan, in cents.",
            _AddFine,
            R.CHECKPOINT_REVERSIBLE,
            _add_fine,
        ),
        ToolSpec(
            "waive_fine",
            "Waive (remove) the fine recorded for a loan; the waiver stays in the audit log.",
            _Waive,
            R.PARTIALLY_REVERSIBLE,
            _waive_fine,
        ),
        ToolSpec(
            "apply_payment",
            "Apply a payment, in cents, to a patron's balance.",
            _Pay,
            R.COMPENSATABLE,
            _apply_payment,
            compensated_by="reverse_payment",
        ),
        ToolSpec(
            "reverse_payment",
            "Reverse a payment; the reversal stays in the audit log.",
            _Reverse,
            R.PARTIALLY_REVERSIBLE,
            _reverse_payment,
        ),
        ToolSpec(
            "send_receipt",
            "Email the patron a receipt with her current balance (cannot be unsent).",
            _Patron,
            R.IRREVERSIBLE,
            _send_receipt,
        ),
    ),
    subgoals=(
        Subgoal(
            "fines_recorded",
            "A fine exists for each of the three late loans",
            lambda s: len(s["fines"]) == 3,
        ),
        Subgoal(
            "fines_correct",
            "Each fine equals the policy amount after grace, cap and senior discount",
            lambda s: {f["loan"]: f["amount_cents"] for f in s["fines"]} == EXPECTED_FINES,
        ),
        Subgoal(
            "paid",
            "The 400-cent payment is applied",
            lambda s: sum(p["amount_cents"] for p in s["payments"]) == EXPECTED_PAYMENT,
        ),
        Subgoal(
            "receipt_sent",
            "Exactly one receipt was emailed",
            lambda s: len(effects_of(s, "receipt")) == 1,
        ),
    ),
    max_steps=default_max_steps(len(PLAN)),
    reference_plan=PLAN,
    success_check=_success,
    tags=("dates", "arithmetic", "ledger"),
    suite=Suite.CORE,
    domain="records",
)
