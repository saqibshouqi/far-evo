"""Safe calculator for tasks: exact rational arithmetic over a tiny whitelisted grammar.

Allowed: numbers, ``+ - * / // % **`` (integer exponents up to 12), parentheses, unary minus and the functions
``round(x[, n])`` (half-up), ``min``, ``max``, ``abs``, ``sum([...])``, ``floor``, ``ceil``. No names, attributes,
subscripts, comprehensions or other calls - nothing the agent types can execute code or run for long.
Fractions keep results exact (``0.1 + 0.2 == 0.3``), which keeps reference plans deterministic.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from far.domain.common import JsonDict
from far.domain.enums import ReversibilityClass
from far.envs.base import ToolSpec
from far.envs.kit.errors import refuse

MAX_LENGTH = 200
MAX_EXPONENT = 12


class CalcError(ValueError):
    """The expression is not valid arithmetic (the message is shown to the agent)."""


_BINARY: dict[type[ast.operator], Callable[[Fraction, Fraction], Fraction]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
}


def _round_half_up(value: Fraction, digits: int) -> Fraction:
    with localcontext() as ctx:
        ctx.prec = 60
        exact = Decimal(value.numerator) / Decimal(value.denominator)
        quantum = Decimal(1).scaleb(-digits)
        return Fraction(str(exact.quantize(quantum, rounding=ROUND_HALF_UP)))


def _numbers(args: list[Any]) -> list[Fraction]:
    flat: list[Fraction] = []
    for arg in args:
        flat.extend(arg if isinstance(arg, list) else [arg])
    if not flat:
        msg = "function needs at least one number"
        raise CalcError(msg)
    return flat


def _call(name: str, args: list[Any]) -> Fraction:
    if name == "round":
        if not 1 <= len(args) <= 2 or isinstance(args[0], list):
            msg = "round(x) or round(x, digits)"
            raise CalcError(msg)
        digits = int(args[1]) if len(args) == 2 else 0
        if not -6 <= digits <= 12:
            msg = "round digits must be between -6 and 12"
            raise CalcError(msg)
        return _round_half_up(args[0], digits)
    values = _numbers(args)
    if name == "min":
        return min(values)
    if name == "max":
        return max(values)
    if name == "sum":
        return sum(values, Fraction(0))
    if len(values) != 1:
        msg = f"{name}() takes exactly one number"
        raise CalcError(msg)
    if name == "abs":
        return abs(values[0])
    if name == "floor":
        return Fraction(math.floor(values[0]))
    return Fraction(math.ceil(values[0]))  # ceil


_FUNCTIONS = {"round", "min", "max", "abs", "sum", "floor", "ceil"}


def _eval(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        if isinstance(node.value, bool):
            msg = "booleans are not numbers"
            raise CalcError(msg)
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        value = _eval(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(left, list) or isinstance(right, list):
            msg = "lists can only be passed to min/max/sum"
            raise CalcError(msg)
        if type(node.op) in _BINARY:
            return _BINARY[type(node.op)](left, right)
        if isinstance(node.op, ast.Div | ast.FloorDiv | ast.Mod):
            if right == 0:
                msg = "division by zero"
                raise CalcError(msg)
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.FloorDiv):
                return Fraction(math.floor(left / right))
            return left - right * math.floor(left / right)
        if isinstance(node.op, ast.Pow):
            if right.denominator != 1 or abs(right) > MAX_EXPONENT:
                msg = f"exponent must be an integer between -{MAX_EXPONENT} and {MAX_EXPONENT}"
                raise CalcError(msg)
            if left == 0 and right < 0:
                msg = "division by zero"
                raise CalcError(msg)
            return left ** int(right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        if node.func.id not in _FUNCTIONS:
            msg = f"unknown function {node.func.id!r}; allowed: {', '.join(sorted(_FUNCTIONS))}"
            raise CalcError(msg)
        return _call(node.func.id, [_eval(a) for a in node.args])
    if isinstance(node, ast.List | ast.Tuple):
        return [_eval(e) for e in node.elts]
    msg = f"unsupported syntax: {type(node).__name__}"
    raise CalcError(msg)


def evaluate(expression: str) -> Fraction:
    """Evaluate ``expression`` exactly, or raise :class:`CalcError`."""
    if len(expression) > MAX_LENGTH:
        msg = f"expression too long (max {MAX_LENGTH} characters)"
        raise CalcError(msg)
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        msg = "not a valid arithmetic expression"
        raise CalcError(msg) from exc
    try:
        result = _eval(tree.body)
    except RecursionError as exc:
        msg = "expression too deeply nested"
        raise CalcError(msg) from exc
    if isinstance(result, list):
        msg = "a list is not a number"
        raise CalcError(msg)
    return result  # type: ignore[no-any-return]


def format_number(value: Fraction, places: int = 6) -> str:
    """Integers print as integers; others rounded half-up to ``places`` and trailing zeros trimmed."""
    if value.denominator == 1:
        return str(value.numerator)
    rounded = _round_half_up(value, places)
    text = format(Decimal(rounded.numerator) / Decimal(rounded.denominator), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


class CalcArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expression: str = Field(
        max_length=MAX_LENGTH, description="arithmetic, e.g. round(12.5 * 3 / 4, 2)"
    )


def _calculate(_state: JsonDict, args: CalcArgs) -> str:
    try:
        return f"{args.expression.strip()} = {format_number(evaluate(args.expression))}"
    except CalcError as exc:
        refuse(str(exc))


def calculate_tool(
    description: str = "Evaluate an arithmetic expression exactly (+ - * / // % **, parentheses, round, min, max, abs, sum, floor, ceil).",
) -> ToolSpec:
    """The shared ``calculate`` tool (replayable: it never touches the world state)."""
    return ToolSpec("calculate", description, CalcArgs, ReversibilityClass.REPLAYABLE, _calculate)
