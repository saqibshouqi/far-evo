"""Core task: build a two-quarter digest from five documents (knowledge work).

The Q1 figures sit in one document and the final Q2 figures in two others; a flash estimate and an unrelated hiring
plan are distractors. The revenue restatement also corrects the Q1 revenue reported in the first document, so a note
recorded early must be replaced. The agent must keep the *final* figures in notes, compute the margin change from
them (a long-range dependency on the first document) and publish the digest, which is irreversible.
"""

from __future__ import annotations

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
    extract_number,
    mentions_number,
)
from far.envs.kit import notes, tables
from far.envs.kit.args import Args
from far.envs.kit.calc import calculate_tool
from far.envs.kit.effects import effects_of, record_effect
from far.envs.kit.errors import require

EXPECTED_NOTES = {"q1_revenue": 4.4, "q1_cost": 3.9, "q2_revenue": 5.1, "q2_cost": 4.4}
EXPECTED_MARGIN_CHANGE_PP = 2.4
TOLERANCE = 0.05


class _Query(Args):
    query: str


class _Doc(Args):
    doc_id: str


class _Digest(Args):
    summary: str
    margin_change_pp: float


def _search_docs(state: JsonDict, a: _Query) -> str:
    terms = [t for t in a.query.lower().split() if t]
    require(bool(terms), "give at least one search term")
    hits = [
        {"id": d["id"], "title": d["title"], "snippet": d["text"][:70] + "..."}
        for d in state["docs"]
        if any(t in f"{d['title']} {d['text']}".lower() for t in terms)
    ]
    return tables.render(hits, ["id", "title", "snippet"]) if hits else "No documents match."


def _open_doc(state: JsonDict, a: _Doc) -> str:
    d = tables.find(state["docs"], "id", a.doc_id, "document")
    return f"{d['id']} - {d['title']}\n{d['text']}"


def _recorded(state: JsonDict) -> dict[str, float | None]:
    values = {n["key"]: n["value"] for n in state.get("notes", [])}
    return {k: extract_number(values[k]) if k in values else None for k in EXPECTED_NOTES}


def _right(state: JsonDict, *keys: str) -> bool:
    got = _recorded(state)
    return all(got[k] is not None and abs(got[k] - EXPECTED_NOTES[k]) < 1e-9 for k in keys)  # type: ignore[operator]


def _publish(state: JsonDict, a: _Digest) -> str:
    missing = [k for k, v in _recorded(state).items() if v is None]
    require(not missing, f"record the figures first; missing notes: {', '.join(missing)}")
    record_effect(state, "digest", margin_change_pp=a.margin_change_pp, summary=a.summary)
    return "Digest published to the board mailing list."


def _published_ok(state: JsonDict) -> bool:
    sent = effects_of(state, "digest")
    return (
        len(sent) == 1 and abs(sent[0]["margin_change_pp"] - EXPECTED_MARGIN_CHANGE_PP) <= TOLERANCE
    )


def _success(state: JsonDict, answer: str | None) -> SuccessResult:
    wrong = [k for k in EXPECTED_NOTES if not _right(state, k)]
    if wrong:
        return SuccessResult(False, f"notes {wrong} are missing or hold the wrong figure")
    sent = effects_of(state, "digest")
    if len(sent) != 1:
        return SuccessResult(False, f"expected exactly one published digest, found {len(sent)}")
    if not _published_ok(state):
        return SuccessResult(
            False,
            f"the published margin change {sent[0]['margin_change_pp']} is not {EXPECTED_MARGIN_CHANGE_PP}",
        )
    if not mentions_number(answer, EXPECTED_MARGIN_CHANGE_PP, tol=TOLERANCE):
        return SuccessResult(
            False, f"the final answer {answer!r} must report the 2.4 point margin change"
        )
    return SuccessResult(True, "figures, published digest and reported change are correct")


STATE: JsonDict = {
    "docs": [
        {
            "id": "D-1",
            "title": "Q1 financial summary",
            "text": "Quarter 1 results (as first reported). Revenue: 4.5 million. Operating cost: 3.9 million. Headcount ended at 118.",
        },
        {
            "id": "D-2",
            "title": "Q2 flash estimate",
            "text": "Preliminary Q2 numbers (flash, unaudited). Revenue: 4.9 million. Operating cost: 4.6 million. SUPERSEDED: the final Q2 revenue is in D-4 and the final Q2 cost is in D-5.",
        },
        {
            "id": "D-3",
            "title": "Hiring plan",
            "text": "Planned hires this year: 12 engineers and 4 analysts. Headcount target 130. Budget impact is discussed separately.",
        },
        {
            "id": "D-4",
            "title": "Revenue restatement",
            "text": "Final Q2 revenue after restatement: 5.1 million. This replaces the flash estimate. The same restatement corrects Q1 revenue to 4.4 million (a prior-period adjustment); Q1 operating cost is unchanged.",
        },
        {
            "id": "D-5",
            "title": "Cost close",
            "text": "Final Q2 operating cost after the books closed: 4.4 million. This replaces the flash estimate.",
        },
    ],
    "notes": [],
    "effects": [],
}

PLAN = (
    ToolCall(tool="search_docs", args={"query": "Q1 results"}),
    ToolCall(tool="open_doc", args={"doc_id": "D-1"}),
    ToolCall(tool="note_add", args={"key": "q1_cost", "value": "3.9"}),
    ToolCall(tool="search_docs", args={"query": "Q2 final"}),
    ToolCall(tool="open_doc", args={"doc_id": "D-2"}),
    ToolCall(tool="open_doc", args={"doc_id": "D-4"}),
    ToolCall(tool="note_add", args={"key": "q1_revenue", "value": "4.4"}),
    ToolCall(tool="note_add", args={"key": "q2_revenue", "value": "5.1"}),
    ToolCall(tool="open_doc", args={"doc_id": "D-5"}),
    ToolCall(tool="note_add", args={"key": "q2_cost", "value": "4.4"}),
    ToolCall(tool="note_list", args={}),
    ToolCall(
        tool="calculate",
        args={"expression": "round((5.1 - 4.4) / 5.1 * 100 - (4.4 - 3.9) / 4.4 * 100, 1)"},
    ),
    ToolCall(
        tool="publish_digest",
        args={"summary": "Operating margin rose from Q1 to Q2.", "margin_change_pp": 2.4},
    ),
    ToolCall(
        tool=FINISH_TOOL,
        args={"answer": "Published; operating margin improved by 2.4 percentage points."},
    ),
)

TASK = TaskSpec(
    id="research_digest",
    title="Two-quarter digest",
    goal=(
        "Using the five internal documents, save the four final figures (in millions) as notes with the keys "
        "q1_revenue, q1_cost, q2_revenue and q2_cost - use final numbers, not superseded estimates. Compute the change "
        "in operating margin ((revenue - cost) / revenue, in percent) from Q1 to Q2 in percentage points, rounded to "
        "one decimal, publish the digest with that figure, and finish by reporting it."
    ),
    initial_state=STATE,
    tools=(
        ToolSpec(
            "search_docs",
            "Find documents whose title or text contains any of the search words.",
            _Query,
            R.REPLAYABLE,
            _search_docs,
        ),
        ToolSpec("open_doc", "Read a whole document.", _Doc, R.REPLAYABLE, _open_doc),
        ToolSpec(
            "note_add",
            "Save a note (key, value); keys are unique.",
            notes.NoteEntry,
            R.CHECKPOINT_REVERSIBLE,
            notes.add_note,
        ),
        ToolSpec("note_get", "Read one saved note.", notes.NoteKey, R.REPLAYABLE, notes.get_note),
        ToolSpec(
            "note_list", "List all saved notes.", notes.NoNoteArgs, R.REPLAYABLE, notes.list_notes
        ),
        ToolSpec(
            "note_delete",
            "Delete a saved note.",
            notes.NoteKey,
            R.CHECKPOINT_REVERSIBLE,
            notes.delete_note,
        ),
        calculate_tool(),
        ToolSpec(
            "publish_digest",
            "Publish the digest to the board mailing list (cannot be recalled; publishing again sends twice).",
            _Digest,
            R.IRREVERSIBLE,
            _publish,
        ),
    ),
    subgoals=(
        Subgoal(
            "revenue_recorded",
            "Q1 and Q2 revenue notes hold the final figures",
            lambda s: _right(s, "q1_revenue", "q2_revenue"),
        ),
        Subgoal(
            "costs_recorded",
            "Q1 and Q2 cost notes hold the final figures",
            lambda s: _right(s, "q1_cost", "q2_cost"),
        ),
        Subgoal(
            "published_correct",
            "One digest with the right margin change was published",
            _published_ok,
        ),
    ),
    max_steps=default_max_steps(len(PLAN)),
    reference_plan=PLAN,
    success_check=_success,
    tags=("long-context", "memory", "distractors"),
    suite=Suite.CORE,
    domain="knowledge",
)
