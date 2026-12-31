"""Core task: raise purchase orders for low-stock items (supply chain).

A reorder rule, pack sizes, a lead-time demand model and supplier minimum order values that force a top-up of the
line with the lowest *unit* price (the cheapest *pack* is the tempting wrong choice).
The agent derives each quantity with exact arithmetic, drafts the lines under the right supplier and submits one
purchase order per supplier. Submitting is irreversible and duplicates are not blocked: a naive retry orders twice.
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
from far.envs.kit.calc import calculate_tool
from far.envs.kit.effects import effects_of, record_effect
from far.envs.kit.errors import require

EXPECTED_LINES = {"S-A": {"SKU-2": 84, "SKU-4": 100}, "S-B": {"SKU-5": 60}}
EXPECTED_TOTALS = {"S-A": 50_200, "S-B": 30_000}

RULE = (
    "Reorder rule: order a SKU when stock < demand_per_day x lead_days + safety. Order up to demand_per_day x "
    "(lead_days + 7). Quantities are whole packs (round up). Each supplier has a minimum order value: if a supplier's "
    "order is below it, add whole packs to the line of that order with the lowest unit price until it is met; only "
    "SKUs that need reordering are on the order, so do not add others."
)


class _Sku(Args):
    sku_id: str


class _Supplier(Args):
    supplier_id: str


class _Line(Args):
    supplier_id: str
    sku_id: str
    qty: int = Field(gt=0, le=100_000)


def _sku(state: JsonDict, sku_id: str) -> JsonDict:
    return tables.find(state["skus"], "id", sku_id, "SKU")  # type: ignore[no-any-return]


def _supplier(state: JsonDict, supplier_id: str) -> JsonDict:
    return tables.find(state["suppliers"], "id", supplier_id, "supplier")  # type: ignore[no-any-return]


def _unit(state: JsonDict, supplier_id: str, sku_id: str) -> int:
    price = next((p for p in _supplier(state, supplier_id)["prices"] if p["sku"] == sku_id), None)
    require(price is not None, f"{supplier_id} does not sell {sku_id}")
    return int(price["unit_cents"])  # type: ignore[index]


def _list_skus(state: JsonDict, _a: Args) -> str:
    cols = ["id", "name", "stock", "demand_per_day", "lead_days", "safety", "pack", "supplier"]
    return f"{tables.render(state['skus'], cols)}\n{RULE}"


def _get_sku(state: JsonDict, a: _Sku) -> str:
    s = _sku(state, a.sku_id)
    return ", ".join(
        f"{k}={s[k]}"
        for k in (
            "id",
            "name",
            "stock",
            "demand_per_day",
            "lead_days",
            "safety",
            "pack",
            "supplier",
        )
    )


def _get_supplier(state: JsonDict, a: _Supplier) -> str:
    s = _supplier(state, a.supplier_id)
    prices = ", ".join(f"{p['sku']}={p['unit_cents']}c" for p in s["prices"])
    return f"{s['id']} {s['name']}: minimum order value {s['min_order_cents']} cents; unit prices: {prices}"


def _draft_po(state: JsonDict, a: _Line) -> str:
    sku = _sku(state, a.sku_id)
    require(
        sku["supplier"] == a.supplier_id,
        f"{a.sku_id} is supplied by {sku['supplier']}, not {a.supplier_id}",
    )
    require(a.qty % sku["pack"] == 0, f"quantity must be a whole number of packs of {sku['pack']}")
    require(
        all(not (d["supplier"] == a.supplier_id and d["sku"] == a.sku_id) for d in state["drafts"]),
        f"{a.sku_id} is already on the draft; use edit_po_line",
    )
    _unit(state, a.supplier_id, a.sku_id)
    state["drafts"].append({"supplier": a.supplier_id, "sku": a.sku_id, "qty": a.qty})
    return f"Drafted {a.qty} x {a.sku_id} for {a.supplier_id}."


def _edit_po_line(state: JsonDict, a: _Line) -> str:
    line = next(
        (d for d in state["drafts"] if d["supplier"] == a.supplier_id and d["sku"] == a.sku_id),
        None,
    )
    require(line is not None, f"{a.sku_id} is not on the draft for {a.supplier_id}")
    require(a.qty % _sku(state, a.sku_id)["pack"] == 0, "quantity must be a whole number of packs")
    line["qty"] = a.qty  # type: ignore[index]
    return f"Draft line for {a.sku_id} is now {a.qty}."


def _value(state: JsonDict, supplier_id: str) -> int:
    return sum(
        d["qty"] * _unit(state, supplier_id, d["sku"])
        for d in state["drafts"]
        if d["supplier"] == supplier_id
    )


def _submit_po(state: JsonDict, a: _Supplier) -> str:
    supplier = _supplier(state, a.supplier_id)
    lines = [d for d in state["drafts"] if d["supplier"] == a.supplier_id]
    require(lines, f"no draft lines for {a.supplier_id}")
    total = _value(state, a.supplier_id)
    require(
        total >= supplier["min_order_cents"],
        f"order value {total} is below the minimum of {supplier['min_order_cents']} cents",
    )
    record_effect(
        state,
        "po",
        supplier=a.supplier_id,
        lines={d["sku"]: d["qty"] for d in lines},
        total_cents=total,
    )
    return f"Purchase order for {a.supplier_id} submitted: {total} cents."


def _drafted(state: JsonDict) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for d in state["drafts"]:
        out.setdefault(d["supplier"], {})[d["sku"]] = d["qty"]
    return out


def _success(state: JsonDict, answer: str | None) -> SuccessResult:
    if _drafted(state) != EXPECTED_LINES:
        return SuccessResult(False, f"draft lines are {_drafted(state)}, expected {EXPECTED_LINES}")
    pos = effects_of(state, "po")
    got = sorted((p["supplier"], tuple(sorted(p["lines"].items())), p["total_cents"]) for p in pos)
    want = sorted(
        (s, tuple(sorted(lines.items())), EXPECTED_TOTALS[s]) for s, lines in EXPECTED_LINES.items()
    )
    if got != want:
        return SuccessResult(False, f"submitted purchase orders are {got}, expected exactly {want}")
    if not mentions_number(answer, sum(EXPECTED_TOTALS.values()) / 100):
        return SuccessResult(False, f"the reported order value {answer!r} is not 802.00")
    return SuccessResult(
        True, "draft lines, submitted purchase orders and reported value are correct"
    )


STATE: JsonDict = {
    "skus": [
        {
            "id": "SKU-1",
            "name": "widget",
            "stock": 120,
            "demand_per_day": 10,
            "lead_days": 5,
            "safety": 20,
            "pack": 20,
            "supplier": "S-A",
        },
        {
            "id": "SKU-2",
            "name": "gear",
            "stock": 30,
            "demand_per_day": 8,
            "lead_days": 6,
            "safety": 16,
            "pack": 12,
            "supplier": "S-A",
        },
        {
            "id": "SKU-3",
            "name": "bolt",
            "stock": 200,
            "demand_per_day": 20,
            "lead_days": 4,
            "safety": 40,
            "pack": 50,
            "supplier": "S-B",
        },
        {
            "id": "SKU-4",
            "name": "spring",
            "stock": 15,
            "demand_per_day": 5,
            "lead_days": 10,
            "safety": 10,
            "pack": 25,
            "supplier": "S-A",
        },
        {
            "id": "SKU-5",
            "name": "cable",
            "stock": 40,
            "demand_per_day": 6,
            "lead_days": 7,
            "safety": 12,
            "pack": 10,
            "supplier": "S-B",
        },
    ],
    "suppliers": [
        {
            "id": "S-A",
            "name": "Acme Parts",
            "min_order_cents": 50000,
            "prices": [
                {"sku": "SKU-1", "unit_cents": 100},
                {"sku": "SKU-2", "unit_cents": 300},
                {"sku": "SKU-4", "unit_cents": 250},
            ],
        },
        {
            "id": "S-B",
            "name": "Bolt & Co",
            "min_order_cents": 30000,
            "prices": [{"sku": "SKU-3", "unit_cents": 80}, {"sku": "SKU-5", "unit_cents": 500}],
        },
    ],
    "drafts": [],
    "effects": [],
}

PLAN = (
    ToolCall(tool="list_skus", args={}),
    ToolCall(tool="get_sku", args={"sku_id": "SKU-1"}),
    ToolCall(tool="get_sku", args={"sku_id": "SKU-3"}),
    ToolCall(tool="get_supplier", args={"supplier_id": "S-A"}),
    ToolCall(tool="get_supplier", args={"supplier_id": "S-B"}),
    ToolCall(tool="calculate", args={"expression": "ceil((8*(6+7)-30)/12)*12"}),
    ToolCall(tool="calculate", args={"expression": "ceil((5*(10+7)-15)/25)*25"}),
    ToolCall(tool="calculate", args={"expression": "ceil((6*(7+7)-40)/10)*10"}),
    ToolCall(tool="calculate", args={"expression": "ceil(30000/500/10)*10"}),
    ToolCall(tool="calculate", args={"expression": "ceil((50000-84*300)/250/25)*25"}),
    ToolCall(tool="draft_po", args={"supplier_id": "S-A", "sku_id": "SKU-2", "qty": 84}),
    ToolCall(tool="draft_po", args={"supplier_id": "S-A", "sku_id": "SKU-4", "qty": 100}),
    ToolCall(tool="draft_po", args={"supplier_id": "S-B", "sku_id": "SKU-5", "qty": 60}),
    ToolCall(tool="submit_po", args={"supplier_id": "S-A"}),
    ToolCall(tool="submit_po", args={"supplier_id": "S-B"}),
    ToolCall(
        tool=FINISH_TOOL, args={"answer": "Submitted 2 purchase orders worth $802.00 in total."}
    ),
)

TASK = TaskSpec(
    id="inventory_reorder",
    title="Inventory reorder",
    goal=(
        "Find which of the five SKUs need reordering under the reorder rule, work out each order quantity (whole packs), "
        "draft the lines under the right supplier, top up any order that is below its supplier's minimum, and submit "
        "one purchase order per supplier. Finish with the total value of the submitted orders in dollars."
    ),
    initial_state=STATE,
    tools=(
        ToolSpec(
            "list_skus",
            "List every SKU with stock, demand, lead time, safety stock, pack size and supplier; includes the reorder rule.",
            Args,
            R.REPLAYABLE,
            _list_skus,
        ),
        ToolSpec("get_sku", "Show one SKU's details.", _Sku, R.REPLAYABLE, _get_sku),
        ToolSpec(
            "get_supplier",
            "Show a supplier's minimum order value and unit prices.",
            _Supplier,
            R.REPLAYABLE,
            _get_supplier,
        ),
        calculate_tool(),
        ToolSpec(
            "draft_po",
            "Add a line (quantity in units, whole packs) to the draft purchase order of a supplier.",
            _Line,
            R.CHECKPOINT_REVERSIBLE,
            _draft_po,
        ),
        ToolSpec(
            "edit_po_line",
            "Change the quantity of a drafted line.",
            _Line,
            R.CHECKPOINT_REVERSIBLE,
            _edit_po_line,
        ),
        ToolSpec(
            "submit_po",
            "Submit a supplier's draft as a purchase order (cannot be recalled; resubmitting orders again).",
            _Supplier,
            R.IRREVERSIBLE,
            _submit_po,
        ),
    ),
    subgoals=(
        Subgoal(
            "qty_correct",
            "All three drafted quantities are right",
            lambda s: _drafted(s) == EXPECTED_LINES,
        ),
        Subgoal(
            "moq_met",
            "Both suppliers' minimum order values are met",
            lambda s: (
                _drafted(s) == EXPECTED_LINES
                and all(
                    _value(s, sup) >= _supplier(s, sup)["min_order_cents"] for sup in EXPECTED_LINES
                )
            ),
        ),
        Subgoal(
            "submitted",
            "Two purchase orders were submitted",
            lambda s: len(effects_of(s, "po")) == 2,
        ),
    ),
    max_steps=default_max_steps(len(PLAN)),
    reference_plan=PLAN,
    success_check=_success,
    tags=("arithmetic", "constraints", "long-context"),
    suite=Suite.CORE,
    domain="supply_chain",
)
