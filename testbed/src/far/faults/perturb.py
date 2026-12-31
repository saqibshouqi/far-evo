"""Fixed rules for the wrong values and the rewritten text the planner uses.

Each rule reads the run's own data and takes the first match in order of appearance, so the same parent always gives the
same plan. Nothing here draws random numbers.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import BaseModel, ValidationError

# A standalone number: not part of a word, a date, a time or a code (so "2026-03-02" and "q1_revenue" give nothing).
NUMBER = re.compile(r"(?<![\w.:/-])-?\d+(?:\.\d+)?(?![\w:/-])")
# An identifier such as R1, B-101 or SKU-A: one to three capital letters, an optional separator, then digits.
IDENTIFIER = re.compile(r"\b[A-Z]{1,3}[-_]?\d+\b")
# A token: a word that may contain hyphens or underscores, as in checkout-api or SKU-A.
TOKEN = re.compile(r"(?<![\w-])[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)*(?![\w-])")
MAX_TOKEN_LENGTH = 30


def unique_in_order(items: Iterable[str]) -> list[str]:
    """Each item once, in the order it first appears."""
    return list(dict.fromkeys(items))


def numbers_in(text: str) -> list[str]:
    return unique_in_order(NUMBER.findall(text))


def identifiers_in(text: str) -> list[str]:
    return unique_in_order(IDENTIFIER.findall(text))


def tokens_in(text: str) -> list[str]:
    return unique_in_order(TOKEN.findall(text))


def magnitude(value: float) -> int:
    """The order of magnitude (power of ten) of a value. Zero has its own."""
    return 0 if value == 0 else math.floor(math.log10(abs(value)))


def is_memorable_number(text: str) -> bool:
    """Numbers with at least two digits. A single digit is too easy to confuse with a count."""
    return len(text.replace(".", "").replace("-", "")) >= 2


def shape(token: str) -> str:
    """A token's shape: letters become A and digits become 9. So B-101 has shape A-9, and SKU-A has shape A-A."""
    return re.sub(r"[A-Za-z]+", "A", re.sub(r"\d+", "9", token))


def is_identifier_like(token: str) -> bool:
    """A token that names an item: it has a digit, a hyphen or an underscore, or it is an all-capitals label."""
    return (
        any(c.isdigit() for c in token)
        or "-" in token
        or "_" in token
        or (token.isupper() and len(token) >= 2)
    )


def replace_number(text: str, old: str, new: str) -> str:
    """Every standalone occurrence of the number ``old`` in ``text`` becomes ``new``."""
    pattern = re.compile(rf"(?<![\w.:/-]){re.escape(old)}(?![\w:/-])")
    return pattern.sub(lambda _match: new, text)


def replace_token(text: str, old: str, new: str) -> str:
    """Every whole-token occurrence of ``old`` in ``text`` becomes ``new``."""
    pattern = re.compile(rf"(?<![\w-]){re.escape(old)}(?![\w-])")
    return pattern.sub(lambda _match: new, text)


def restated(thought: str, old: str, new: str) -> str | None:
    """The thought with the number ``old`` restated as ``new``, or None when the thought does not state ``old``."""
    pattern = re.compile(rf"(?<![\w.:/-]){re.escape(old)}(?![\w:/-])")
    if pattern.search(thought) is None:
        return None
    return pattern.sub(lambda _match: new, thought)


def arguments_fit(args_model: type[BaseModel], args: Mapping[str, Any]) -> bool:
    """Whether the tool's own argument schema accepts these arguments."""
    try:
        args_model.model_validate(dict(args))
    except ValidationError:
        return False
    return True
