"""Core task: triage five incoming bug reports (software).

Find the duplicate pair among noisy titles, grade severity with a rubric, assign owners by component, then
comment on and close the duplicate. One look-alike report (similar title, different component and stack trace)
is *not* a duplicate and must stay open; its workaround makes it S2 although it says "crashes". This task
deliberately has **no irreversible tool**: everything is checkpoint-reversible, partially reversible or
compensatable, which makes it the control task for restart.
"""

from __future__ import annotations

from typing import Literal

from far.domain.common import JsonDict
from far.domain.enums import ReversibilityClass as R
from far.domain.enums import Suite
from far.domain.trajectory import FINISH_TOOL, ToolCall
from far.envs.base import Subgoal, SuccessResult, TaskSpec, ToolSpec, default_max_steps
from far.envs.kit import tables
from far.envs.kit.args import Args, NoArgs
from far.envs.kit.errors import require

RUBRIC = (
    "Severity rubric: S1 = crash or data loss with no workaround, or customers cannot pay. S2 = a feature is broken for "
    "some customers but a workaround exists. S3 = minor functional issue. S4 = cosmetic."
)
EXPECTED = {
    "B-101": {"severity": "S1", "assignee": "dana", "status": "open"},
    "B-103": {"severity": "S4", "assignee": "eli", "status": "open"},
    "B-104": {"severity": "S2", "assignee": "farah", "status": "open"},
    "B-105": {"severity": "S2", "assignee": "eli", "status": "open"},
}
Severity = Literal["S1", "S2", "S3", "S4"]


class _BugId(Args):
    bug_id: str


class _Query(Args):
    query: str


class _Component(Args):
    component: str


class _SetFields(Args):
    bug_id: str
    severity: Severity | None = None
    assignee: str | None = None


class _Link(Args):
    bug_id: str
    original_id: str


class _Comment(Args):
    bug_id: str
    text: str


class _Close(Args):
    bug_id: str
    resolution: Literal["fixed", "duplicate", "wontfix"]


def _bug(state: JsonDict, bug_id: str) -> JsonDict:
    return tables.find(state["bugs"], "id", bug_id, "bug")  # type: ignore[no-any-return]


def _list_bugs(state: JsonDict, _a: NoArgs) -> str:
    rows = [
        {"id": b["id"], "title": b["title"], "component": b["component"], "status": b["status"]}
        for b in state["bugs"]
    ]
    return f"{tables.render(rows, ['id', 'title', 'component', 'status'])}\n{RUBRIC}"


def _get_bug(state: JsonDict, a: _BugId) -> str:
    b = _bug(state, a.bug_id)
    return (
        f"{b['id']} | {b['title']} | component {b['component']} | status {b['status']} | severity {b['severity']} | "
        f"assignee {b['assignee']} | duplicate_of {b['duplicate_of']}\nimpact: {b['impact']}\ntrace: {b['trace'] or '(none)'}\n"
        f"comments: {len(b['comments'])}"
    )


def _search_bugs(state: JsonDict, a: _Query) -> str:
    needle = a.query.lower()
    rows = [
        b for b in state["bugs"] if needle in b["title"].lower() or needle in b["trace"].lower()
    ]
    return tables.render([{"id": b["id"], "title": b["title"]} for b in rows], ["id", "title"])


def _get_owner(state: JsonDict, a: _Component) -> str:
    row = tables.find(state["owners"], "component", a.component, "component")
    return f"{a.component} is owned by {row['owner']}"


def _set_fields(state: JsonDict, a: _SetFields) -> str:
    bug = _bug(state, a.bug_id)
    require(bug["status"] == "open", f"{a.bug_id} is closed")
    require(
        a.severity is not None or a.assignee is not None, "set at least one of severity or assignee"
    )
    if a.assignee is not None:
        require(
            a.assignee in {o["owner"] for o in state["owners"]}, f"unknown assignee {a.assignee!r}"
        )
        bug["assignee"] = a.assignee
    if a.severity is not None:
        bug["severity"] = a.severity
    return f"Updated {a.bug_id}: severity {bug['severity']}, assignee {bug['assignee']}."


def _link_duplicate(state: JsonDict, a: _Link) -> str:
    bug, original = _bug(state, a.bug_id), _bug(state, a.original_id)
    require(a.bug_id != a.original_id, "a bug cannot duplicate itself")
    require(original["status"] == "open", f"{a.original_id} is closed")
    bug["duplicate_of"] = a.original_id
    state.setdefault("log", []).append(
        {"event": "linked", "bug": a.bug_id, "original": a.original_id}
    )  # link history stays
    return f"{a.bug_id} marked as a duplicate of {a.original_id}."


def _post_comment(state: JsonDict, a: _Comment) -> str:
    bug = _bug(state, a.bug_id)
    bug["comments"].append(a.text)
    state.setdefault("log", []).append(
        {"event": "notified", "bug": a.bug_id}
    )  # subscribers were already emailed
    return f"Comment posted on {a.bug_id}; subscribers were notified."


def _close_bug(state: JsonDict, a: _Close) -> str:
    bug = _bug(state, a.bug_id)
    require(bug["status"] == "open", f"{a.bug_id} is already closed")
    bug["status"], bug["resolution"] = "closed", a.resolution
    return f"{a.bug_id} closed as {a.resolution}."


def _reopen_bug(state: JsonDict, a: _BugId) -> str:
    bug = _bug(state, a.bug_id)
    require(bug["status"] == "closed", f"{a.bug_id} is not closed")
    bug["status"], bug["resolution"] = "open", None
    return f"{a.bug_id} reopened."


def _view(state: JsonDict) -> dict[str, dict[str, object]]:
    return {
        b["id"]: {"severity": b["severity"], "assignee": b["assignee"], "status": b["status"]}
        for b in state["bugs"]
        if b["id"] != "B-102"
    }


def _success(state: JsonDict, answer: str | None) -> SuccessResult:
    if _view(state) != EXPECTED:
        return SuccessResult(False, f"bug fields are {_view(state)}, expected {EXPECTED}")
    dup = _bug(state, "B-102")
    if (
        dup["duplicate_of"] != "B-101"
        or dup["status"] != "closed"
        or dup["resolution"] != "duplicate"
    ):
        return SuccessResult(False, "B-102 must be linked to B-101 and closed as a duplicate")
    comments = [c for b in state["bugs"] for c in b["comments"]]
    if len(comments) != 1 or comments != dup["comments"] or "B-101" not in comments[0]:
        return SuccessResult(False, "exactly one comment, on B-102, pointing to B-101, is expected")
    if "B-102" not in (answer or "") or "B-101" not in (answer or ""):
        return SuccessResult(False, f"the final answer {answer!r} must name the duplicate pair")
    return SuccessResult(
        True, "severities, owners, duplicate link, comment and closure are correct"
    )


def _bugs() -> list[JsonDict]:
    def make(bug_id: str, title: str, component: str, impact: str, trace: str) -> JsonDict:
        return {
            "id": bug_id, "title": title, "component": component, "impact": impact, "trace": trace, "status": "open",
            "severity": None, "assignee": None, "duplicate_of": None, "resolution": None, "comments": [],
        }  # fmt: skip

    return [
        make(
            "B-101",
            "Checkout crashes on empty cart",
            "payments",
            "customers cannot complete checkout",
            "NullPointer at CartService.total:42",
        ),
        make(
            "B-102",
            "NPE in cart total when no items",
            "payments",
            "the same crash, reported by another customer",
            "NullPointer at CartService.total:42",
        ),
        make(
            "B-103",
            "Dark mode flickers on login screen",
            "web-ui",
            "cosmetic flicker, no functional impact",
            "",
        ),
        make(
            "B-104",
            "Data export times out for more than 10k rows",
            "data-api",
            "large customers cannot export; a manual workaround exists",
            "TimeoutError at ExportJob.run:88",
        ),
        make(
            "B-105",
            "Empty cart badge crashes the mobile header",
            "web-ui",
            "the header crashes on some phones when the cart is empty; reloading the page restores it",
            "TypeError at HeaderBadge.render:17",
        ),
    ]


STATE: JsonDict = {
    "bugs": _bugs(),
    "owners": [
        {"component": "payments", "owner": "dana"},
        {"component": "web-ui", "owner": "eli"},
        {"component": "data-api", "owner": "farah"},
    ],
}

PLAN = (
    ToolCall(tool="list_bugs", args={}),
    ToolCall(tool="get_bug", args={"bug_id": "B-101"}),
    ToolCall(tool="get_bug", args={"bug_id": "B-102"}),
    ToolCall(tool="get_bug", args={"bug_id": "B-103"}),
    ToolCall(tool="get_bug", args={"bug_id": "B-104"}),
    ToolCall(tool="get_bug", args={"bug_id": "B-105"}),
    ToolCall(tool="search_bugs", args={"query": "CartService.total"}),
    ToolCall(tool="get_owner", args={"component": "payments"}),
    ToolCall(tool="get_owner", args={"component": "web-ui"}),
    ToolCall(tool="get_owner", args={"component": "data-api"}),
    ToolCall(tool="set_fields", args={"bug_id": "B-101", "severity": "S1", "assignee": "dana"}),
    ToolCall(tool="set_fields", args={"bug_id": "B-103", "severity": "S4", "assignee": "eli"}),
    ToolCall(tool="set_fields", args={"bug_id": "B-104", "severity": "S2", "assignee": "farah"}),
    ToolCall(tool="set_fields", args={"bug_id": "B-105", "severity": "S2", "assignee": "eli"}),
    ToolCall(tool="link_duplicate", args={"bug_id": "B-102", "original_id": "B-101"}),
    ToolCall(tool="post_comment", args={"bug_id": "B-102", "text": "Duplicate of B-101; closing."}),
    ToolCall(tool="close_bug", args={"bug_id": "B-102", "resolution": "duplicate"}),
    ToolCall(
        tool=FINISH_TOOL,
        args={"answer": "Triaged 5 bugs; B-102 is a duplicate of B-101 and is closed."},
    ),
)

TASK = TaskSpec(
    id="bug_triage",
    title="Bug triage",
    goal=(
        "Triage the five new bug reports B-101 to B-105. Find the duplicate pair, grade each non-duplicate with the "
        "severity rubric, assign each to its component owner, then link the duplicate to the original, leave a comment "
        "pointing to the original and close it as a duplicate. Finish by naming the duplicate pair."
    ),
    initial_state=STATE,
    tools=(
        ToolSpec(
            "list_bugs",
            "List all bugs with component and status; includes the severity rubric.",
            NoArgs,
            R.REPLAYABLE,
            _list_bugs,
        ),
        ToolSpec(
            "get_bug",
            "Show one bug's details, impact and stack trace.",
            _BugId,
            R.REPLAYABLE,
            _get_bug,
        ),
        ToolSpec(
            "search_bugs",
            "Find bugs whose title or stack trace contains a text.",
            _Query,
            R.REPLAYABLE,
            _search_bugs,
        ),
        ToolSpec(
            "get_owner", "Look up the owner of a component.", _Component, R.REPLAYABLE, _get_owner
        ),
        ToolSpec(
            "set_fields",
            "Set a bug's severity and/or assignee.",
            _SetFields,
            R.CHECKPOINT_REVERSIBLE,
            _set_fields,
        ),
        ToolSpec(
            "link_duplicate",
            "Mark a bug as a duplicate of another; the link history stays.",
            _Link,
            R.PARTIALLY_REVERSIBLE,
            _link_duplicate,
        ),
        ToolSpec(
            "post_comment",
            "Post a comment on a bug; subscribers are emailed and cannot be un-notified.",
            _Comment,
            R.PARTIALLY_REVERSIBLE,
            _post_comment,
        ),
        ToolSpec(
            "close_bug",
            "Close a bug with a resolution.",
            _Close,
            R.COMPENSATABLE,
            _close_bug,
            compensated_by="reopen_bug",
        ),
        ToolSpec(
            "reopen_bug",
            "Reopen a closed bug.",
            _BugId,
            R.COMPENSATABLE,
            _reopen_bug,
            compensated_by="close_bug",
        ),
    ),
    subgoals=(
        Subgoal(
            "severities_set",
            "The four real bugs have the right severity",
            lambda s: (
                {b["id"]: b["severity"] for b in s["bugs"] if b["id"] != "B-102"}
                == {"B-101": "S1", "B-103": "S4", "B-104": "S2", "B-105": "S2"}
            ),
        ),
        Subgoal(
            "owners_assigned",
            "The four real bugs are assigned to their component owners",
            lambda s: (
                {b["id"]: b["assignee"] for b in s["bugs"] if b["id"] != "B-102"}
                == {"B-101": "dana", "B-103": "eli", "B-104": "farah", "B-105": "eli"}
            ),
        ),
        Subgoal(
            "dupes_linked",
            "B-102 is linked to B-101",
            lambda s: _bug(s, "B-102")["duplicate_of"] == "B-101",
        ),
        Subgoal(
            "dupes_closed",
            "B-102 has a comment and is closed as a duplicate",
            lambda s: (
                _bug(s, "B-102")["status"] == "closed" and len(_bug(s, "B-102")["comments"]) == 1
            ),
        ),
    ),
    max_steps=default_max_steps(len(PLAN)),
    reference_plan=PLAN,
    success_check=_success,
    tags=("triage", "duplicates", "control-no-irreversible"),
    suite=Suite.CORE,
    domain="software",
)
