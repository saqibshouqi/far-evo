"""Trivial task 2: update a small key-value inventory, then report an aggregate."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from far.domain.common import JsonDict
from far.domain.enums import ReversibilityClass as R
from far.domain.enums import Suite
from far.domain.trajectory import FINISH_TOOL, ToolCall
from far.envs.base import Subgoal, SuccessResult, TaskSpec, ToolError, ToolSpec, extract_number

EXPECTED_INVENTORY = {"apple": 1, "pear": 14, "plum": 0}


class _NoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Item(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item: str


class _ItemQty(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item: str
    qty: int = Field(gt=0)


def _list(state: JsonDict, _args: _NoArgs) -> str:
    return ", ".join(f"{k}: {v}" for k, v in sorted(state["inventory"].items()))


def _get(state: JsonDict, args: _Item) -> str:
    if args.item not in state["inventory"]:
        msg = f"no such item '{args.item}'"
        raise ToolError(msg)
    return f"{args.item}: {state['inventory'][args.item]}"


def _add(state: JsonDict, args: _ItemQty) -> str:
    if args.item not in state["inventory"]:
        msg = f"no such item '{args.item}'"
        raise ToolError(msg)
    state["inventory"][args.item] += args.qty
    return f"{args.item} is now {state['inventory'][args.item]}."


def _remove(state: JsonDict, args: _ItemQty) -> str:
    have = state["inventory"].get(args.item)
    if have is None:
        msg = f"no such item '{args.item}'"
        raise ToolError(msg)
    if have < args.qty:
        msg = f"cannot remove {args.qty} {args.item}: only {have} in stock"
        raise ToolError(msg)
    state["inventory"][args.item] = have - args.qty
    return f"{args.item} is now {state['inventory'][args.item]}."


def _success(state: JsonDict, answer: str | None) -> SuccessResult:
    if state["inventory"] != EXPECTED_INVENTORY:
        return SuccessResult(
            False, f"inventory is {state['inventory']}, expected {EXPECTED_INVENTORY}"
        )
    if extract_number(answer) != sum(EXPECTED_INVENTORY.values()):
        return SuccessResult(
            False, f"final answer {answer!r} is not {sum(EXPECTED_INVENTORY.values())}"
        )
    return SuccessResult(True, "inventory and reported total are correct")


TASK = TaskSpec(
    id="inventory_update",
    title="Inventory update",
    goal=(
        "A shipment of 12 pears has arrived and customers ordered 4 apples. Update the inventory "
        "accordingly, then finish with the total number of items now in stock."
    ),
    initial_state={"inventory": {"apple": 5, "pear": 2, "plum": 0}},
    tools=(
        ToolSpec(
            "list_items", "List every item with its stock level.", _NoArgs, R.REPLAYABLE, _list
        ),
        ToolSpec("get_stock", "Get the stock level of one item.", _Item, R.REPLAYABLE, _get),
        ToolSpec(
            "add_stock", "Increase an item's stock by qty.", _ItemQty, R.CHECKPOINT_REVERSIBLE, _add
        ),
        ToolSpec(
            "remove_stock",
            "Decrease an item's stock by qty.",
            _ItemQty,
            R.CHECKPOINT_REVERSIBLE,
            _remove,
        ),
    ),
    subgoals=(
        Subgoal("pears_restocked", "Pear stock is 14", lambda s: s["inventory"]["pear"] == 14),
        Subgoal("apples_sold", "Apple stock is 1", lambda s: s["inventory"]["apple"] == 1),
    ),
    max_steps=12,
    reference_plan=(
        ToolCall(tool="add_stock", args={"item": "pear", "qty": 12}),
        ToolCall(tool="remove_stock", args={"item": "apple", "qty": 4}),
        ToolCall(tool="list_items", args={}),
        ToolCall(tool=FINISH_TOOL, args={"answer": "15"}),
    ),
    success_check=_success,
    tags=("trivial", "state-update"),
    suite=Suite.SMOKE,
)
