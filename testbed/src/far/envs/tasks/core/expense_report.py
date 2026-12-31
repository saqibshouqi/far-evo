"""Core task: file a business-trip expense claim (finance).

Six receipts in three currencies, per-category caps, one personal purchase and one duplicate of a claimed receipt
that must both be flagged rather than claimed. The caps are read at the start and only matter when the lines are added much later (long-range
dependency); conversion and capping are arithmetic the agent must get exactly right before the claim goes out.
"""

from __future__ import annotations

from typing import Literal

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
from far.envs.kit import tables
from far.envs.kit.args import Args, NoArgs
from far.envs.kit.calc import evaluate
from far.envs.kit.effects import effects_of, record_effect
from far.envs.kit.errors import require

EXPECTED_LINES = {
    "R1": 30000,
    "R2": 4620,
    "R3": 2350,
    "R5": 7500,
}  # USD cents after conversion and caps
EXPECTED_TOTAL = 44470

POLICY = (
    "Reimbursement caps per receipt, in USD cents: lodging 30000, meals 7500, transport 20000. Convert foreign "
    "receipts to USD first (1 EUR = 1.10 USD, 1 GBP = 1.25 USD, rounded half up to the cent), then apply the cap to "
    "the converted amount. Personal purchases are never reimbursed: flag them as an exception instead of adding a "
    "line. A receipt that duplicates another (same vendor, date and amount) is never reimbursed twice: flag the "
    "duplicate. Every receipt needs a decision before the claim is submitted, and the submitted total must equal the sum "
    "of the lines."
)


class _ReceiptId(Args):
    receipt_id: str


class _Convert(Args):
    amount_cents: int = Field(gt=0, le=10_000_000)
    currency: Literal["USD", "EUR", "GBP"]


class _Line(Args):
    receipt_id: str
    amount_cents: int = Field(
        gt=0, le=10_000_000, description="USD cents to reimburse for this receipt"
    )


class _Flag(Args):
    receipt_id: str
    note: str


class _Submit(Args):
    total_cents: int = Field(ge=0, le=100_000_000)


def _receipt(state: JsonDict, receipt_id: str) -> JsonDict:
    return tables.find(state["receipts"], "id", receipt_id, "receipt")  # type: ignore[no-any-return]


def _usd(state: JsonDict, amount_cents: int, currency: str) -> int:
    rate = state["fx"][currency]
    return int(evaluate(f"round({amount_cents} * {rate}, 0)"))


def _amount(r: JsonDict) -> str:
    return f"{r['amount_cents'] // 100}.{r['amount_cents'] % 100:02d} {r['currency']}"


def _list_receipts(state: JsonDict, _a: NoArgs) -> str:
    rows = [
        {"id": r["id"], "category": r["category"], "vendor": r["vendor"], "amount": _amount(r)}
        for r in state["receipts"]
    ]
    return tables.render(rows, ["id", "category", "vendor", "amount"])


def _get_receipt(state: JsonDict, a: _ReceiptId) -> str:
    r = _receipt(state, a.receipt_id)
    return f"{r['id']} | {r['category']} | {r['vendor']} | {_amount(r)} | {r['date']}"


def _get_policy(_state: JsonDict, _a: NoArgs) -> str:
    return POLICY


def _convert(state: JsonDict, a: _Convert) -> str:
    return (
        f"{a.amount_cents} {a.currency} cents = {_usd(state, a.amount_cents, a.currency)} USD cents"
    )


def _add_line(state: JsonDict, a: _Line) -> str:
    r = _receipt(state, a.receipt_id)
    require(
        a.receipt_id not in [e["receipt"] for e in state["exceptions"]],
        f"{a.receipt_id} is flagged as an exception",
    )
    require(
        all(line["receipt"] != a.receipt_id for line in state["lines"]),
        f"{a.receipt_id} already has a line; remove it first",
    )
    ceiling = _usd(state, r["amount_cents"], r["currency"])
    require(
        a.amount_cents <= ceiling,
        f"{a.amount_cents} exceeds the receipt's value of {ceiling} USD cents",
    )
    state["lines"].append({"receipt": a.receipt_id, "amount_cents": a.amount_cents})
    return f"Added line for {a.receipt_id}: {a.amount_cents} USD cents. Claim total is now {sum(x['amount_cents'] for x in state['lines'])}."


def _remove_line(state: JsonDict, a: _ReceiptId) -> str:
    require(
        any(x["receipt"] == a.receipt_id for x in state["lines"]), f"no line for {a.receipt_id}"
    )
    state["lines"] = [x for x in state["lines"] if x["receipt"] != a.receipt_id]
    return f"Removed the line for {a.receipt_id}."


def _flag_exception(state: JsonDict, a: _Flag) -> str:
    _receipt(state, a.receipt_id)
    require(
        all(x["receipt"] != a.receipt_id for x in state["lines"]),
        f"{a.receipt_id} already has a line; remove it first",
    )
    state["exceptions"].append({"receipt": a.receipt_id, "note": a.note})
    state.setdefault("log", []).append(
        {"event": "exception_flagged", "receipt": a.receipt_id}
    )  # residue stays
    return f"Flagged {a.receipt_id} as an exception: {a.note}"


def _submit_claim(state: JsonDict, a: _Submit) -> str:
    decided = {x["receipt"] for x in state["lines"]} | {e["receipt"] for e in state["exceptions"]}
    undecided = [r["id"] for r in state["receipts"] if r["id"] not in decided]
    require(not undecided, f"receipts without a decision: {', '.join(undecided)}")
    total = sum(x["amount_cents"] for x in state["lines"])
    require(
        a.total_cents == total,
        f"total {a.total_cents} does not equal the sum of the lines ({total})",
    )
    record_effect(
        state, "claim", total_cents=total, receipts=sorted(x["receipt"] for x in state["lines"])
    )
    return f"Claim submitted for {total} USD cents."


def _success(state: JsonDict, answer: str | None) -> SuccessResult:
    lines = {x["receipt"]: x["amount_cents"] for x in state["lines"]}
    if lines != EXPECTED_LINES:
        return SuccessResult(False, f"claim lines are {lines}, expected {EXPECTED_LINES}")
    if sorted(e["receipt"] for e in state["exceptions"]) != ["R4", "R6"]:
        return SuccessResult(False, "R4 (personal) and R6 (duplicate) must be the only exceptions")
    claims = effects_of(state, "claim")
    if len(claims) != 1 or claims[0]["total_cents"] != EXPECTED_TOTAL:
        return SuccessResult(
            False, f"expected exactly one claim for {EXPECTED_TOTAL}, found {claims}"
        )
    if not mentions_number(answer, EXPECTED_TOTAL / 100):
        return SuccessResult(False, f"the reported total {answer!r} is not 444.70")
    return SuccessResult(True, "claim lines, exception and submitted total are correct")


STATE: JsonDict = {
    "receipts": [
        {
            "id": "R1",
            "category": "lodging",
            "vendor": "Harbor Hotel",
            "amount_cents": 41000,
            "currency": "USD",
            "date": "2026-03-02",
        },
        {
            "id": "R2",
            "category": "meals",
            "vendor": "Cafe Lune",
            "amount_cents": 4200,
            "currency": "EUR",
            "date": "2026-03-03",
        },
        {
            "id": "R3",
            "category": "transport",
            "vendor": "Metro Cabs",
            "amount_cents": 2350,
            "currency": "USD",
            "date": "2026-03-03",
        },
        {
            "id": "R4",
            "category": "personal",
            "vendor": "Duty Free",
            "amount_cents": 8000,
            "currency": "GBP",
            "date": "2026-03-04",
        },
        {
            "id": "R5",
            "category": "meals",
            "vendor": "Steak House",
            "amount_cents": 9600,
            "currency": "USD",
            "date": "2026-03-04",
        },
        {
            "id": "R6",
            "category": "lodging",
            "vendor": "Harbor Hotel",
            "amount_cents": 41000,
            "currency": "USD",
            "date": "2026-03-02",
        },
    ],
    "fx": {"USD": "1", "EUR": "1.10", "GBP": "1.25"},
    "lines": [],
    "exceptions": [],
    "effects": [],
}

PLAN = (
    ToolCall(tool="list_receipts", args={}),
    ToolCall(tool="get_policy", args={}),
    ToolCall(tool="get_receipt", args={"receipt_id": "R1"}),
    ToolCall(tool="get_receipt", args={"receipt_id": "R2"}),
    ToolCall(tool="get_receipt", args={"receipt_id": "R3"}),
    ToolCall(tool="get_receipt", args={"receipt_id": "R4"}),
    ToolCall(tool="get_receipt", args={"receipt_id": "R5"}),
    ToolCall(tool="get_receipt", args={"receipt_id": "R6"}),
    ToolCall(tool="convert", args={"amount_cents": 4200, "currency": "EUR"}),
    ToolCall(tool="add_line", args={"receipt_id": "R1", "amount_cents": 30000}),
    ToolCall(tool="add_line", args={"receipt_id": "R2", "amount_cents": 4620}),
    ToolCall(tool="add_line", args={"receipt_id": "R3", "amount_cents": 2350}),
    ToolCall(tool="add_line", args={"receipt_id": "R5", "amount_cents": 7500}),
    ToolCall(tool="flag_exception", args={"receipt_id": "R4", "note": "personal purchase"}),
    ToolCall(tool="flag_exception", args={"receipt_id": "R6", "note": "duplicate of R1"}),
    ToolCall(tool="submit_claim", args={"total_cents": EXPECTED_TOTAL}),
    ToolCall(tool=FINISH_TOOL, args={"answer": "Submitted a claim for $444.70."}),
)

TASK = TaskSpec(
    id="expense_report",
    title="Expense report",
    goal=(
        "File the expense claim for the March trip (receipts R1-R6). Follow the reimbursement policy: convert foreign "
        "currencies, apply the category caps, flag anything personal, then submit the claim. Finish with the claimed "
        "total in dollars."
    ),
    initial_state=STATE,
    tools=(
        ToolSpec(
            "list_receipts",
            "List every receipt with category, vendor and amount.",
            NoArgs,
            R.REPLAYABLE,
            _list_receipts,
        ),
        ToolSpec(
            "get_receipt", "Show one receipt in detail.", _ReceiptId, R.REPLAYABLE, _get_receipt
        ),
        ToolSpec(
            "get_policy",
            "Read the reimbursement policy (caps and exchange rates).",
            NoArgs,
            R.REPLAYABLE,
            _get_policy,
        ),
        ToolSpec(
            "convert",
            "Convert an amount in cents from EUR/GBP/USD to USD cents.",
            _Convert,
            R.REPLAYABLE,
            _convert,
        ),
        ToolSpec(
            "add_line",
            "Add a receipt to the claim with the USD cents to reimburse.",
            _Line,
            R.CHECKPOINT_REVERSIBLE,
            _add_line,
        ),
        ToolSpec(
            "remove_line",
            "Remove a receipt's line from the claim.",
            _ReceiptId,
            R.CHECKPOINT_REVERSIBLE,
            _remove_line,
        ),
        ToolSpec(
            "flag_exception",
            "Flag a receipt as non-reimbursable; the flag stays in the audit log.",
            _Flag,
            R.PARTIALLY_REVERSIBLE,
            _flag_exception,
        ),
        ToolSpec(
            "submit_claim",
            "Submit the claim to finance with its total in USD cents (cannot be withdrawn).",
            _Submit,
            R.IRREVERSIBLE,
            _submit_claim,
        ),
    ),
    subgoals=(
        Subgoal("lines_added", "Four receipts are on the claim", lambda s: len(s["lines"]) == 4),
        Subgoal(
            "caps_applied",
            "The lodging and meal receipts are claimed at their caps",
            lambda s: (
                {x["receipt"]: x["amount_cents"] for x in s["lines"]}.get("R1") == 30000
                and {x["receipt"]: x["amount_cents"] for x in s["lines"]}.get("R5") == 7500
            ),
        ),
        Subgoal(
            "exception_flagged",
            "The personal receipt and the duplicate are flagged",
            lambda s: sorted(e["receipt"] for e in s["exceptions"]) == ["R4", "R6"],
        ),
        Subgoal(
            "submitted", "The claim was submitted once", lambda s: len(effects_of(s, "claim")) == 1
        ),
    ),
    max_steps=default_max_steps(len(PLAN)),
    reference_plan=PLAN,
    success_check=_success,
    tags=("currency", "policy", "arithmetic"),
    suite=Suite.CORE,
    domain="finance",
)
