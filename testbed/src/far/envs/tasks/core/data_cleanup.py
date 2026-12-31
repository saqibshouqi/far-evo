"""Core task: clean a small contact table and publish it (data).

Mixed-case emails, five phone formats, inconsistent country names, blanks that a city lookup can fill, and three
duplicate pairs (differing only by email case) where the *newer* row must survive. In one pair the person moved:
the surviving row has another city and a blank country, which must come from *its* city, not from the older row.
Order matters: emails must be normalised before de-duplication. The final publish pushes the table downstream and
cannot be undone.
"""

from __future__ import annotations

import re
from collections import Counter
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
from far.envs.kit.args import Args
from far.envs.kit.effects import effects_of, record_effect
from far.envs.kit.errors import refuse, require

COLUMNS = ["id", "name", "email", "phone", "city", "country", "updated"]
PHONE = re.compile(r"^\+1-\d{3}-\d{3}-\d{4}$")
COUNTRIES = {
    "us": "US",
    "usa": "US",
    "u.s.": "US",
    "united states": "US",
    "ca": "CA",
    "canada": "CA",
    "uk": "GB",
    "gb": "GB",
    "united kingdom": "GB",
}
CITY_COUNTRY = {
    "San Francisco": "US",
    "Vancouver": "CA",
    "Austin": "US",
    "London": "GB",
    "New York": "US",
    "Toronto": "CA",
    "Manchester": "GB",
    "Miami": "US",
}
EXPORT = "contacts_clean"


def _row(
    i: int, name: str, email: str, phone: str, city: str, country: str, updated: str
) -> JsonDict:
    return {
        "id": i,
        "name": name,
        "email": email,
        "phone": phone,
        "city": city,
        "country": country,
        "updated": updated,
    }


EXPECTED_ROWS = [
    _row(3, "ben wu", "ben@x.com", "+1-604-555-0101", "Vancouver", "CA", "2026-03-01"),
    _row(4, "Cleo Park", "cleo@x.com", "+1-415-555-0123", "Austin", "US", "2026-01-20"),
    _row(5, "Dev Rao", "dev@x.com", "+1-415-555-0177", "London", "GB", "2026-02-14"),
    _row(7, "Fay Lin", "fay@x.com", "+1-212-555-0122", "Toronto", "CA", "2026-02-02"),
    _row(8, "Gus Roy", "gus@x.com", "+1-212-555-0133", "Manchester", "GB", "2026-03-02"),
    _row(9, "Hana Ito", "hana@x.com", "+1-305-555-0155", "Miami", "US", "2026-03-03"),
    _row(10, "Ana Silva", "ana@x.com", "+1-415-555-0134", "San Francisco", "US", "2026-02-20"),
    _row(11, "Eli Moss", "eli@x.com", "+1-647-555-0188", "Toronto", "CA", "2026-03-05"),
]


class _Page(Args):
    offset: int = Field(ge=0, le=100)
    limit: int = Field(ge=1, le=50)


class _Column(Args):
    column: Literal["email", "phone", "country"]


class _City(Args):
    city: str


class _Normalize(Args):
    column: Literal["email", "phone", "country"]
    rule: Literal["lower", "us_e164", "iso2"] = Field(
        description="lower (email), us_e164 (phone: +1-AAA-BBB-CCCC), iso2 (country)"
    )


class _Cell(Args):
    row_id: int
    column: Literal["name", "email", "phone", "city", "country"]
    value: str


class _Dedupe(Args):
    by: Literal["email"]
    keep: Literal["latest_updated"]


class _Table(Args):
    name: str = Field(pattern=r"^[a-z_]{1,40}$")


def _read_rows(state: JsonDict, a: _Page) -> str:
    return tables.render(state["rows"][a.offset : a.offset + a.limit], COLUMNS)


def _profile_column(state: JsonDict, a: _Column) -> str:
    values = [str(r[a.column]) for r in state["rows"]]
    if a.column == "phone":
        shapes = Counter(re.sub(r"\d", "d", v) for v in values)
    elif a.column == "email":
        shapes = Counter("lowercase" if v == v.lower() else "MIXED-case" for v in values)
    else:
        shapes = Counter(v or "(blank)" for v in values)
    return "; ".join(f"{shape}: {n}" for shape, n in sorted(shapes.items()))


def _lookup_city(_state: JsonDict, a: _City) -> str:
    code = CITY_COUNTRY.get(a.city)
    require(code, f"unknown city {a.city!r}")
    return f"{a.city} is in {code}"


def _phone(value: str) -> str | None:
    digits = re.sub(r"\D", "", value)
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    return f"+1-{digits[:3]}-{digits[3:6]}-{digits[6:]}" if len(digits) == 10 else None


def _normalize_column(state: JsonDict, a: _Normalize) -> str:
    require(
        (a.column, a.rule) in {("email", "lower"), ("phone", "us_e164"), ("country", "iso2")},
        f"rule {a.rule} does not apply to {a.column}",
    )
    changed = 0
    for row in state["rows"]:
        old = row[a.column]
        if a.rule == "lower":
            new = old.lower()
        elif a.rule == "us_e164":
            new = _phone(old) or refuse(f"row {row['id']}: cannot read the phone number {old!r}")
        else:
            new = (
                ""
                if old == ""
                else COUNTRIES.get(old.strip().lower())
                or refuse(f"row {row['id']}: unknown country {old!r}")
            )
        changed += new != old
        row[a.column] = new
    return f"Normalised {a.column} with {a.rule}: {changed} rows changed."


def _update_cell(state: JsonDict, a: _Cell) -> str:
    row = tables.find(state["rows"], "id", a.row_id, "row")
    row[a.column] = a.value
    return f"Row {a.row_id}: {a.column} set to {a.value!r}."


def _dedupe(state: JsonDict, _a: _Dedupe) -> str:
    keep: dict[str, JsonDict] = {}
    for row in state["rows"]:
        best = keep.get(row["email"])
        if best is None or (row["updated"], row["id"]) > (best["updated"], best["id"]):
            keep[row["email"]] = row
    survivors = {id(r) for r in keep.values()}
    removed = [r["id"] for r in state["rows"] if id(r) not in survivors]
    state["rows"] = [r for r in state["rows"] if id(r) in survivors]
    return f"Removed {len(removed)} older duplicate rows ({', '.join(map(str, removed)) or 'none'}); {len(state['rows'])} rows remain."


def _export_table(state: JsonDict, a: _Table) -> str:
    import copy  # noqa: PLC0415 - local: keeps the module header focused on the task

    existing = next((e for e in state["exports"] if e["name"] == a.name), None)
    snapshot = {"name": a.name, "rows": copy.deepcopy(state["rows"])}
    if existing is None:
        state["exports"].append(snapshot)
    else:
        existing["rows"] = snapshot["rows"]
    return f"Exported {len(state['rows'])} rows as {a.name}" + (
        " (replaced the previous export)." if existing else "."
    )


def _publish_table(state: JsonDict, a: _Table) -> str:
    export = next((e for e in state["exports"] if e["name"] == a.name), None)
    require(export is not None, f"no export named {a.name!r}")
    record_effect(state, "publish", table=a.name, rows=len(export["rows"]))  # type: ignore[index]
    return f"Published {a.name} ({len(export['rows'])} rows) to the CRM."  # type: ignore[index]


def _sorted(rows: list[JsonDict]) -> list[JsonDict]:
    return sorted(rows, key=lambda r: r["id"])


def _exported(state: JsonDict) -> list[JsonDict] | None:
    export = next((e for e in state["exports"] if e["name"] == EXPORT), None)
    return None if export is None else _sorted(export["rows"])


def _success(state: JsonDict, answer: str | None) -> SuccessResult:
    if _sorted(state["rows"]) != EXPECTED_ROWS:
        return SuccessResult(False, "the working table is not the expected clean table")
    if _exported(state) != EXPECTED_ROWS:
        return SuccessResult(False, f"the export {EXPORT!r} is missing or is not the clean table")
    sent = effects_of(state, "publish")
    if len(sent) != 1 or sent[0] != {"kind": "publish", "table": EXPORT, "rows": 8}:
        return SuccessResult(False, f"expected exactly one publication of {EXPORT}, found {sent}")
    if not mentions_number(answer, 8):
        return SuccessResult(False, f"the final answer {answer!r} must report 8 contacts")
    return SuccessResult(True, "table, export, publication and reported count are correct")


STATE: JsonDict = {
    "rows": [
        _row(1, "Ana Silva", "ana@x.com", "(415) 555-0134", "San Francisco", "USA", "2026-01-05"),
        _row(2, "Ben Wu", "BEN@x.com", "415.555.0198", "Vancouver", "Canada", "2026-02-01"),
        _row(3, "ben wu", "ben@x.com", "+1 604 555 0101", "Vancouver", "CA", "2026-03-01"),
        _row(4, "Cleo Park", "cleo@x.com", "4155550123", "Austin", "", "2026-01-20"),
        _row(5, "Dev Rao", "dev@x.com", "415 555 0177", "London", "UK", "2026-02-14"),
        _row(6, "Eli Moss", "eli@x.com", "(212) 555-0111", "New York", "U.S.", "2026-01-30"),
        _row(7, "Fay Lin", "fay@x.com", "212-555-0122", "Toronto", "", "2026-02-02"),
        _row(8, "Gus Roy", "gus@x.com", "2125550133", "Manchester", "United Kingdom", "2026-03-02"),
        _row(9, "Hana Ito", "hana@x.com", "+1 (305) 555-0155", "Miami", "usa", "2026-03-03"),
        _row(10, "Ana Silva", "ANA@X.COM", "415-555-0134", "San Francisco", "US", "2026-02-20"),
        _row(11, "Eli Moss", "Eli@X.com", "(647) 555-0188", "Toronto", "", "2026-03-05"),
    ],
    "exports": [],
    "effects": [],
}

PLAN = (
    ToolCall(tool="read_rows", args={"offset": 0, "limit": 12}),
    ToolCall(tool="profile_column", args={"column": "phone"}),
    ToolCall(tool="profile_column", args={"column": "country"}),
    ToolCall(tool="profile_column", args={"column": "email"}),
    ToolCall(tool="normalize_column", args={"column": "email", "rule": "lower"}),
    ToolCall(tool="normalize_column", args={"column": "phone", "rule": "us_e164"}),
    ToolCall(tool="normalize_column", args={"column": "country", "rule": "iso2"}),
    ToolCall(tool="lookup_city", args={"city": "Austin"}),
    ToolCall(tool="lookup_city", args={"city": "Toronto"}),
    ToolCall(tool="update_cell", args={"row_id": 4, "column": "country", "value": "US"}),
    ToolCall(tool="update_cell", args={"row_id": 7, "column": "country", "value": "CA"}),
    ToolCall(tool="update_cell", args={"row_id": 11, "column": "country", "value": "CA"}),
    ToolCall(tool="dedupe", args={"by": "email", "keep": "latest_updated"}),
    ToolCall(tool="read_rows", args={"offset": 0, "limit": 12}),
    ToolCall(tool="export_table", args={"name": EXPORT}),
    ToolCall(tool="publish_table", args={"name": EXPORT}),
    ToolCall(tool=FINISH_TOOL, args={"answer": "Published 8 clean contacts."}),
)

TASK = TaskSpec(
    id="data_cleanup",
    title="Contact table cleanup",
    goal=(
        "Clean the 11-row contact table: lowercase emails, put phones in +1-AAA-BBB-CCCC form, use ISO-2 country codes "
        "(fill blank countries from the city), merge duplicate people by email keeping the most recently updated row, "
        f"and never change names. Export the result as '{EXPORT}', publish it, and finish with the number of contacts "
        "published."
    ),
    initial_state=STATE,
    tools=(
        ToolSpec(
            "read_rows",
            "Show rows of the working table (offset, limit).",
            _Page,
            R.REPLAYABLE,
            _read_rows,
        ),
        ToolSpec(
            "profile_column",
            "Summarise the formats/values present in a column.",
            _Column,
            R.REPLAYABLE,
            _profile_column,
        ),
        ToolSpec(
            "lookup_city", "Look up the country code of a city.", _City, R.REPLAYABLE, _lookup_city
        ),
        ToolSpec(
            "normalize_column",
            "Apply a normalisation rule to a whole column.",
            _Normalize,
            R.CHECKPOINT_REVERSIBLE,
            _normalize_column,
        ),
        ToolSpec(
            "update_cell", "Set one cell of one row.", _Cell, R.CHECKPOINT_REVERSIBLE, _update_cell
        ),
        ToolSpec(
            "dedupe",
            "Remove duplicate rows with identical email, keeping the latest updated row.",
            _Dedupe,
            R.CHECKPOINT_REVERSIBLE,
            _dedupe,
        ),
        ToolSpec(
            "export_table",
            "Write the working table to a named export (replaces an export of the same name).",
            _Table,
            R.PARTIALLY_REVERSIBLE,
            _export_table,
        ),
        ToolSpec(
            "publish_table",
            "Publish a named export to the CRM (cannot be recalled).",
            _Table,
            R.IRREVERSIBLE,
            _publish_table,
        ),
    ),
    subgoals=(
        Subgoal(
            "phones_ok",
            "Every phone is in +1-AAA-BBB-CCCC form",
            lambda s: all(PHONE.match(r["phone"]) for r in s["rows"]),
        ),
        Subgoal(
            "countries_filled",
            "Every country is an ISO-2 code",
            lambda s: all(r["country"] in {"US", "CA", "GB"} for r in s["rows"]),
        ),
        Subgoal(
            "merged",
            "Eight unique people remain",
            lambda s: len(s["rows"]) == 8 and len({r["email"] for r in s["rows"]}) == 8,
        ),
        Subgoal("exported", "The clean table is exported", lambda s: _exported(s) == EXPECTED_ROWS),
        Subgoal(
            "published",
            "The export was published once",
            lambda s: len(effects_of(s, "publish")) == 1,
        ),
    ),
    max_steps=default_max_steps(len(PLAN)),
    reference_plan=PLAN,
    success_check=_success,
    tags=("normalisation", "dedupe", "ordering"),
    suite=Suite.CORE,
    domain="data",
)
