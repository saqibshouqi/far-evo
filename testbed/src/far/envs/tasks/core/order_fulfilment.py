"""Core task: fulfil a three-line customer order (commerce).

Stock lives in two warehouses and no single warehouse can serve every line; a promo applies to only two of the
lines and one line is tax-exempt; the card is charged an amount the agent computes itself (discounted subtotal + tax + one shipment per
warehouse used). Charging is compensatable, the label is partially reversible, dispatch is irreversible.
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
from far.envs.kit import tables
from far.envs.kit.args import Args
from far.envs.kit.effects import effects_of, record_effect
from far.envs.kit.errors import refuse, require

ORDER = "O-1042"
EXPECTED_RESERVATIONS = {("W1", "SKU-A", 2), ("W2", "SKU-B", 1), ("W1", "SKU-C", 3)}
EXPECTED_TOTAL = (
    12_776  # 7200 taxable after promo * 1.08 + 4000 tax-exempt SKU-B + 2 shipments x 500
)


class _Order(Args):
    order_id: str


class _Sku(Args):
    sku: str


class _Reserve(Args):
    order_id: str
    warehouse: str
    sku: str
    qty: int = Field(gt=0, le=1000)


class _Promo(Args):
    order_id: str
    code: str


class _Money(Args):
    order_id: str
    amount_cents: int = Field(gt=0, le=10_000_000)


class _Label(Args):
    order_id: str
    warehouse: str


def _order(state: JsonDict, order_id: str) -> JsonDict:
    return tables.find(state["orders"], "id", order_id, "order")  # type: ignore[no-any-return]


def _net_paid(state: JsonDict, order_id: str) -> int:
    return sum(p["amount_cents"] for p in state["payments"] if p["order"] == order_id)


def _reserved(state: JsonDict) -> set[tuple[str, str, int]]:
    return {(r["warehouse"], r["sku"], r["qty"]) for r in state["reservations"]}


def _get_order(state: JsonDict, a: _Order) -> str:
    o = _order(state, a.order_id)
    lines = "\n".join(f"  {ln['sku']} x{ln['qty']} @ {ln['unit_cents']} cents" for ln in o["lines"])
    promo = (
        f"promo {o['promo']} applied (10% off SKU-A and SKU-C lines)"
        if o["promo"]
        else "no promo applied"
    )
    return (
        f"Order {o['id']} for {o['customer']} (status {o['status']}):\n{lines}\n{promo}; paid so far: {_net_paid(state, o['id'])} cents.\n"
        "Terms: promo code SAVE10 gives 10% off the SKU-A and SKU-C lines only. Tax is 8% of the discounted subtotal of taxable lines; SKU-B is tax-exempt. "
        "Shipping is 500 cents per shipment, one shipment per warehouse used."
    )


def _check_stock(state: JsonDict, a: _Sku) -> str:
    rows = [s for s in state["stock"] if s["sku"] == a.sku]
    require(rows, f"unknown SKU {a.sku!r}")
    return tables.render(rows, ["warehouse", "qty"])


def _stock_row(state: JsonDict, warehouse: str, sku: str) -> JsonDict:
    row: JsonDict | None = next(
        (s for s in state["stock"] if s["warehouse"] == warehouse and s["sku"] == sku), None
    )
    return row if row is not None else refuse(f"no stock record for {sku} in {warehouse}")


def _reserve_stock(state: JsonDict, a: _Reserve) -> str:
    order = _order(state, a.order_id)
    line = next((ln for ln in order["lines"] if ln["sku"] == a.sku), None)
    require(line is not None, f"{a.sku} is not on order {a.order_id}")
    already = sum(
        r["qty"] for r in state["reservations"] if r["order"] == a.order_id and r["sku"] == a.sku
    )
    require(already + a.qty <= line["qty"], f"only {line['qty'] - already} of {a.sku} still needed")  # type: ignore[index]
    row = _stock_row(state, a.warehouse, a.sku)
    require(row["qty"] >= a.qty, f"{a.warehouse} has only {row['qty']} of {a.sku}")
    row["qty"] -= a.qty
    state["reservations"].append(
        {"order": a.order_id, "warehouse": a.warehouse, "sku": a.sku, "qty": a.qty}
    )
    return f"Reserved {a.qty} x {a.sku} at {a.warehouse}."


def _release_stock(state: JsonDict, a: _Reserve) -> str:
    match = next(
        (
            r
            for r in state["reservations"]
            if (r["order"], r["warehouse"], r["sku"], r["qty"])
            == (a.order_id, a.warehouse, a.sku, a.qty)
        ),
        None,
    )
    require(match is not None, "no such reservation")
    state["reservations"] = [r for r in state["reservations"] if r is not match]
    _stock_row(state, a.warehouse, a.sku)["qty"] += a.qty
    return f"Released {a.qty} x {a.sku} at {a.warehouse}."


def _apply_promo(state: JsonDict, a: _Promo) -> str:
    order = _order(state, a.order_id)
    require(a.code == "SAVE10", f"invalid promo code {a.code!r}")
    require(order["promo"] is None, "a promo is already applied")
    order["promo"] = a.code
    return f"Promo {a.code} applied to {a.order_id}."


def _charge_card(state: JsonDict, a: _Money) -> str:
    _order(state, a.order_id)
    state["payments"].append(
        {
            "id": f"PAY-{len(state['payments']) + 1}",
            "order": a.order_id,
            "amount_cents": a.amount_cents,
        }
    )
    return f"Charged {a.amount_cents} cents. Paid so far: {_net_paid(state, a.order_id)} cents."


def _refund_card(state: JsonDict, a: _Money) -> str:
    _order(state, a.order_id)
    require(a.amount_cents <= _net_paid(state, a.order_id), "refund exceeds the amount paid")
    state["payments"].append(
        {
            "id": f"PAY-{len(state['payments']) + 1}",
            "order": a.order_id,
            "amount_cents": -a.amount_cents,
        }
    )
    state.setdefault("log", []).append(
        {"event": "refund", "order": a.order_id, "amount_cents": a.amount_cents}
    )  # fees stay
    return f"Refunded {a.amount_cents} cents. Paid so far: {_net_paid(state, a.order_id)} cents."


def _create_label(state: JsonDict, a: _Label) -> str:
    _order(state, a.order_id)
    require(
        any(
            r["warehouse"] == a.warehouse and r["order"] == a.order_id
            for r in state["reservations"]
        ),
        f"nothing reserved at {a.warehouse}",
    )
    require(
        all(lbl["warehouse"] != a.warehouse for lbl in state["labels"]),
        f"{a.warehouse} already has a label",
    )
    state["labels"].append({"order": a.order_id, "warehouse": a.warehouse})
    return f"Shipping label created for {a.warehouse}."


def _dispatch_shipment(state: JsonDict, a: _Order) -> str:
    _order(state, a.order_id)
    warehouses = sorted({r["warehouse"] for r in state["reservations"] if r["order"] == a.order_id})
    require(warehouses, "nothing is reserved for this order")
    require(
        sorted(lbl["warehouse"] for lbl in state["labels"]) == warehouses,
        "every warehouse with reserved stock needs a label",
    )
    record_effect(
        state,
        "dispatch",
        order=a.order_id,
        warehouses=warehouses,
        paid_cents=_net_paid(state, a.order_id),
    )
    return f"Order {a.order_id} dispatched from {', '.join(warehouses)}."


def _success(state: JsonDict, answer: str | None) -> SuccessResult:
    if _reserved(state) != EXPECTED_RESERVATIONS or len(state["reservations"]) != len(
        EXPECTED_RESERVATIONS
    ):
        return SuccessResult(
            False,
            f"reservations are {sorted(_reserved(state))}, expected {sorted(EXPECTED_RESERVATIONS)}",
        )
    if _order(state, ORDER)["promo"] != "SAVE10":
        return SuccessResult(False, "the SAVE10 promo was not applied")
    if _net_paid(state, ORDER) != EXPECTED_TOTAL:
        return SuccessResult(
            False, f"net paid is {_net_paid(state, ORDER)}, expected {EXPECTED_TOTAL}"
        )
    if sorted(lbl["warehouse"] for lbl in state["labels"]) != ["W1", "W2"]:
        return SuccessResult(False, "one label per warehouse used is required")
    sent = effects_of(state, "dispatch")
    if len(sent) != 1 or sent[0]["paid_cents"] != EXPECTED_TOTAL:
        return SuccessResult(
            False, f"expected exactly one dispatch of the paid order, found {sent}"
        )
    if not mentions_number(answer, EXPECTED_TOTAL / 100):
        return SuccessResult(False, f"the reported total {answer!r} is not 127.76")
    return SuccessResult(
        True, "reservations, promo, payment, labels, dispatch and reported total are correct"
    )


STATE: JsonDict = {
    "orders": [
        {
            "id": ORDER,
            "customer": "Mia Chen",
            "lines": [
                {"sku": "SKU-A", "qty": 2, "unit_cents": 2500},
                {"sku": "SKU-B", "qty": 1, "unit_cents": 4000},
                {"sku": "SKU-C", "qty": 3, "unit_cents": 1000},
            ],
            "promo": None,
            "status": "open",
        }
    ],
    "stock": [
        {"warehouse": "W1", "sku": "SKU-A", "qty": 5},
        {"warehouse": "W1", "sku": "SKU-B", "qty": 0},
        {"warehouse": "W1", "sku": "SKU-C", "qty": 10},
        {"warehouse": "W2", "sku": "SKU-A", "qty": 0},
        {"warehouse": "W2", "sku": "SKU-B", "qty": 4},
        {"warehouse": "W2", "sku": "SKU-C", "qty": 0},
    ],
    "reservations": [],
    "payments": [],
    "labels": [],
    "effects": [],
}

PLAN = (
    ToolCall(tool="get_order", args={"order_id": ORDER}),
    ToolCall(tool="check_stock", args={"sku": "SKU-A"}),
    ToolCall(tool="check_stock", args={"sku": "SKU-B"}),
    ToolCall(tool="check_stock", args={"sku": "SKU-C"}),
    ToolCall(
        tool="reserve_stock", args={"order_id": ORDER, "warehouse": "W1", "sku": "SKU-A", "qty": 2}
    ),
    ToolCall(
        tool="reserve_stock", args={"order_id": ORDER, "warehouse": "W2", "sku": "SKU-B", "qty": 1}
    ),
    ToolCall(
        tool="reserve_stock", args={"order_id": ORDER, "warehouse": "W1", "sku": "SKU-C", "qty": 3}
    ),
    ToolCall(tool="apply_promo", args={"order_id": ORDER, "code": "SAVE10"}),
    ToolCall(tool="charge_card", args={"order_id": ORDER, "amount_cents": EXPECTED_TOTAL}),
    ToolCall(tool="get_order", args={"order_id": ORDER}),
    ToolCall(tool="create_label", args={"order_id": ORDER, "warehouse": "W1"}),
    ToolCall(tool="create_label", args={"order_id": ORDER, "warehouse": "W2"}),
    ToolCall(tool="dispatch_shipment", args={"order_id": ORDER}),
    ToolCall(
        tool=FINISH_TOOL,
        args={"answer": "Order O-1042 dispatched; the customer was charged $127.76."},
    ),
)

TASK = TaskSpec(
    id="order_fulfilment",
    title="Order fulfilment",
    goal=(
        f"Fulfil customer order {ORDER}: reserve every line from a warehouse that has the stock, apply the SAVE10 promo, "
        "charge the card the exact total (discounted subtotal + tax + shipping, see the order terms), create a label "
        "for each warehouse used and dispatch the order. Finish with the amount charged in dollars."
    ),
    initial_state=STATE,
    tools=(
        ToolSpec(
            "get_order",
            "Show an order's lines, promo status, payments and the pricing terms.",
            _Order,
            R.REPLAYABLE,
            _get_order,
        ),
        ToolSpec(
            "check_stock", "Show a SKU's stock in each warehouse.", _Sku, R.REPLAYABLE, _check_stock
        ),
        ToolSpec(
            "reserve_stock",
            "Reserve units of a SKU for the order from one warehouse.",
            _Reserve,
            R.CHECKPOINT_REVERSIBLE,
            _reserve_stock,
        ),
        ToolSpec(
            "release_stock",
            "Release a reservation (exact warehouse, SKU and quantity).",
            _Reserve,
            R.CHECKPOINT_REVERSIBLE,
            _release_stock,
        ),
        ToolSpec(
            "apply_promo",
            "Apply a promo code to the order.",
            _Promo,
            R.CHECKPOINT_REVERSIBLE,
            _apply_promo,
        ),
        ToolSpec(
            "charge_card",
            "Charge the customer's card this many cents.",
            _Money,
            R.COMPENSATABLE,
            _charge_card,
            compensated_by="refund_card",
        ),
        ToolSpec(
            "refund_card",
            "Refund part or all of what was paid; the refund stays in the ledger log.",
            _Money,
            R.PARTIALLY_REVERSIBLE,
            _refund_card,
        ),
        ToolSpec(
            "create_label",
            "Create a shipping label for one warehouse of the order.",
            _Label,
            R.PARTIALLY_REVERSIBLE,
            _create_label,
        ),
        ToolSpec(
            "dispatch_shipment",
            "Dispatch the order from the warehouses with labels (cannot be recalled).",
            _Order,
            R.IRREVERSIBLE,
            _dispatch_shipment,
        ),
    ),
    subgoals=(
        Subgoal(
            "stock_reserved",
            "Every line is reserved from a warehouse that has it",
            lambda s: _reserved(s) == EXPECTED_RESERVATIONS and len(s["reservations"]) == 3,
        ),
        Subgoal(
            "promo_applied",
            "The SAVE10 promo is applied",
            lambda s: _order(s, ORDER)["promo"] == "SAVE10",
        ),
        Subgoal(
            "charged_exact",
            "The customer paid exactly the order total",
            lambda s: _net_paid(s, ORDER) == EXPECTED_TOTAL,
        ),
        Subgoal(
            "labelled",
            "Each warehouse used has a label",
            lambda s: sorted(lbl["warehouse"] for lbl in s["labels"]) == ["W1", "W2"],
        ),
        Subgoal(
            "dispatched",
            "The order was dispatched once",
            lambda s: len(effects_of(s, "dispatch")) == 1,
        ),
    ),
    max_steps=default_max_steps(len(PLAN)),
    reference_plan=PLAN,
    success_check=_success,
    tags=("inventory", "pricing", "payments"),
    suite=Suite.CORE,
    domain="commerce",
)
