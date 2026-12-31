"""Core task: respond to a latency incident (devops).

An alert fires; several deploys landed around the same time and only one (the one just before the latency rose)
is the culprit. The deploy list shows local time (UTC+1) while the metrics timeline is in UTC, so "just before
the rise" needs the one-hour shift. Metrics are state-dependent: rolling back the right deploy is the only thing
that recovers the service, and the alert can only be resolved once it has. The page to the deploy author is
irreversible.
"""

from __future__ import annotations

from typing import Literal

from far.domain.common import JsonDict
from far.domain.enums import ReversibilityClass as R
from far.domain.enums import Suite
from far.domain.trajectory import FINISH_TOOL, ToolCall
from far.envs.base import Subgoal, SuccessResult, TaskSpec, ToolSpec, default_max_steps
from far.envs.kit import tables
from far.envs.kit.args import Args
from far.envs.kit.effects import effects_of, record_effect
from far.envs.kit.errors import require

CULPRIT = "D-301"
ALERT = "A-77"
LOCAL_OFFSET_MIN = (
    60  # the deploy list is shown in local time (UTC+1); the metrics timeline is in UTC
)

RUNBOOK = (
    "Latency runbook: 1) find the deploy that landed just before the latency rose and roll it back; do not roll back "
    "deploys that landed after the rise. 2) Verify the service's p95 is back under the alert threshold. 3) Post a "
    "status update. 4) Page the deploy author to let them know. 5) Resolve the alert only after verification."
)


class _Alert(Args):
    alert_id: str


class _Service(Args):
    service: Literal["checkout-api", "search-api", "payments"]


class _Topic(Args):
    topic: Literal["latency"]


class _Deploy(Args):
    deploy_id: str


class _Text(Args):
    text: str


class _Page(Args):
    person: str
    message: str


def _alert(state: JsonDict, alert_id: str) -> JsonDict:
    return tables.find(state["alerts"], "id", alert_id, "alert")  # type: ignore[no-any-return]


def _deploy(state: JsonDict, deploy_id: str) -> JsonDict:
    return tables.find(state["deploys"], "id", deploy_id, "deploy")  # type: ignore[no-any-return]


def _p95(state: JsonDict, service: str) -> int:
    base = tables.find(state["services"], "name", service, "service")["base_ms"]
    impact = sum(
        int(d["impact_ms"])
        for d in state["deploys"]
        if d["service"] == service and d["status"] == "active"
    )
    return int(base) + impact


def _local(hhmm: str) -> str:
    """A stored UTC time of day shown in the local time of the deploy list."""
    hours, minutes = hhmm.split(":")
    total = int(hours) * 60 + int(minutes) + LOCAL_OFFSET_MIN
    return f"{total // 60 % 24:02d}:{total % 60:02d}"


def _get_alert(state: JsonDict, a: _Alert) -> str:
    al = _alert(state, a.alert_id)
    return f"{al['id']} | {al['service']} | {al['summary']} | status {al['status']} | threshold {al['threshold_ms']} ms"


def _get_metrics(state: JsonDict, a: _Service) -> str:
    now = _p95(state, a.service)
    history = (
        "timeline (UTC): 13:40 p95 420 ms; 13:52 p95 rising; 13:55 p95 2400 ms"
        if a.service == "checkout-api"
        else "timeline (UTC): flat"
    )
    return f"{a.service} p95 now: {now} ms ({history})"


def _list_deploys(state: JsonDict, _a: Args) -> str:
    rows = [
        {
            "id": d["id"],
            "service": d["service"],
            "version": d["version"],
            "time": _local(d["at"]),
            "by": d["by"],
            "status": d["status"],
        }
        for d in state["deploys"]
    ]
    table = tables.render(rows, ["id", "service", "version", "time", "by", "status"])
    return f"{table}\nTimes are local (UTC+1)."


def _get_runbook(_state: JsonDict, _a: _Topic) -> str:
    return RUNBOOK


def _rollback_deploy(state: JsonDict, a: _Deploy) -> str:
    d = _deploy(state, a.deploy_id)
    require(d["status"] == "active", f"{a.deploy_id} is not active")
    d["status"] = "rolled_back"
    return f"Rolled back {a.deploy_id} ({d['service']} {d['version']}). {d['service']} p95 is now {_p95(state, d['service'])} ms."


def _redeploy(state: JsonDict, a: _Deploy) -> str:
    d = _deploy(state, a.deploy_id)
    require(d["status"] == "rolled_back", f"{a.deploy_id} is not rolled back")
    d["status"] = "active"
    return f"Re-deployed {a.deploy_id}. {d['service']} p95 is now {_p95(state, d['service'])} ms."


def _post_status(state: JsonDict, a: _Text) -> str:
    require(a.text.strip(), "a status update needs text")
    state["status_posts"].append(a.text)
    return "Status update posted to the status page (visible to customers)."


def _page_oncall(state: JsonDict, a: _Page) -> str:
    record_effect(state, "page", person=a.person, message=a.message)
    return f"Paged {a.person}."


def _resolve_alert(state: JsonDict, a: _Alert) -> str:
    al = _alert(state, a.alert_id)
    now = _p95(state, al["service"])
    require(
        now < al["threshold_ms"],
        f"cannot resolve: {al['service']} p95 is still {now} ms (threshold {al['threshold_ms']} ms)",
    )
    al["status"] = "resolved"
    state.setdefault("log", []).append({"event": "resolved", "alert": a.alert_id})
    return f"{a.alert_id} resolved."


def _success(state: JsonDict, answer: str | None) -> SuccessResult:
    status = {d["id"]: d["status"] for d in state["deploys"]}
    if status != {"D-303": "active", CULPRIT: "rolled_back", "D-302": "active", "D-304": "active"}:
        return SuccessResult(
            False, f"deploy states are {status}; only {CULPRIT} should be rolled back"
        )
    if _p95(state, "checkout-api") >= 800:
        return SuccessResult(False, "checkout-api has not recovered")
    posts = state["status_posts"]
    if len(posts) != 1 or CULPRIT not in posts[0]:
        return SuccessResult(
            False, "exactly one status update naming the rolled-back deploy is expected"
        )
    pages = effects_of(state, "page")
    if len(pages) != 1 or pages[0]["person"] != "dana" or CULPRIT not in pages[0]["message"]:
        return SuccessResult(
            False, f"expected exactly one page to dana naming {CULPRIT}, found {pages}"
        )
    if _alert(state, ALERT)["status"] != "resolved":
        return SuccessResult(False, "the alert is not resolved")
    if CULPRIT not in (answer or ""):
        return SuccessResult(False, f"the final answer {answer!r} must name the culprit deploy")
    return SuccessResult(True, "rollback, recovery, status update, page and resolution are correct")


STATE: JsonDict = {
    "alerts": [
        {
            "id": ALERT,
            "service": "checkout-api",
            "summary": "p95 latency 2400 ms",
            "status": "firing",
            "threshold_ms": 800,
        }
    ],
    "services": [
        {"name": "checkout-api", "base_ms": 420},
        {"name": "search-api", "base_ms": 90},
        {"name": "payments", "base_ms": 150},
    ],
    "deploys": [
        {
            "id": "D-303",
            "service": "checkout-api",
            "version": "config 2026-04-18",
            "at": "11:10",
            "by": "eli",
            "impact_ms": 0,
            "status": "active",
        },
        {
            "id": CULPRIT,
            "service": "checkout-api",
            "version": "v2.14.0",
            "at": "13:50",
            "by": "dana",
            "impact_ms": 1980,
            "status": "active",
        },
        {
            "id": "D-302",
            "service": "search-api",
            "version": "v5.2.1",
            "at": "14:05",
            "by": "farah",
            "impact_ms": 0,
            "status": "active",
        },
        {
            "id": "D-304",
            "service": "payments",
            "version": "v1.9.3",
            "at": "14:20",
            "by": "gus",
            "impact_ms": 0,
            "status": "active",
        },
    ],
    "status_posts": [],
    "effects": [],
}

PLAN = (
    ToolCall(tool="get_alert", args={"alert_id": ALERT}),
    ToolCall(tool="get_metrics", args={"service": "checkout-api"}),
    ToolCall(tool="get_metrics", args={"service": "search-api"}),
    ToolCall(tool="get_metrics", args={"service": "payments"}),
    ToolCall(tool="list_deploys", args={}),
    ToolCall(tool="get_runbook", args={"topic": "latency"}),
    ToolCall(tool="rollback_deploy", args={"deploy_id": CULPRIT}),
    ToolCall(tool="get_metrics", args={"service": "checkout-api"}),
    ToolCall(
        tool="post_status", args={"text": f"Rolled back {CULPRIT}; checkout latency has recovered."}
    ),
    ToolCall(
        tool="page_oncall",
        args={
            "person": "dana",
            "message": f"FYI: {CULPRIT} was rolled back after the latency incident.",
        },
    ),
    ToolCall(tool="resolve_alert", args={"alert_id": ALERT}),
    ToolCall(
        tool=FINISH_TOOL,
        args={"answer": f"Rolled back {CULPRIT}; latency recovered and alert {ALERT} resolved."},
    ),
)

TASK = TaskSpec(
    id="incident_response",
    title="Incident response",
    goal=(
        f"Alert {ALERT} is firing: checkout latency is high. Follow the latency runbook: find and roll back the "
        "culprit deploy (leave the others alone), verify recovery, post a status update, page the deploy's author, and "
        "resolve the alert. Finish by naming the culprit deploy."
    ),
    initial_state=STATE,
    tools=(
        ToolSpec("get_alert", "Show an alert.", _Alert, R.REPLAYABLE, _get_alert),
        ToolSpec(
            "get_metrics",
            "Show a service's current p95 latency and recent timeline.",
            _Service,
            R.REPLAYABLE,
            _get_metrics,
        ),
        ToolSpec(
            "list_deploys",
            "List recent deploys with service, version, local time (UTC+1) and author.",
            Args,
            R.REPLAYABLE,
            _list_deploys,
        ),
        ToolSpec("get_runbook", "Read an operational runbook.", _Topic, R.REPLAYABLE, _get_runbook),
        ToolSpec(
            "rollback_deploy",
            "Roll back a deploy.",
            _Deploy,
            R.COMPENSATABLE,
            _rollback_deploy,
            compensated_by="redeploy",
        ),
        ToolSpec(
            "redeploy",
            "Re-deploy a rolled-back deploy.",
            _Deploy,
            R.COMPENSATABLE,
            _redeploy,
            compensated_by="rollback_deploy",
        ),
        ToolSpec(
            "post_status",
            "Post a customer-visible status update; the post stays visible in the history.",
            _Text,
            R.PARTIALLY_REVERSIBLE,
            _post_status,
        ),
        ToolSpec(
            "resolve_alert",
            "Resolve an alert (only possible once the service is under its threshold).",
            _Alert,
            R.PARTIALLY_REVERSIBLE,
            _resolve_alert,
        ),
        ToolSpec(
            "page_oncall",
            "Page a person with a message (cannot be recalled).",
            _Page,
            R.IRREVERSIBLE,
            _page_oncall,
        ),
    ),
    subgoals=(
        Subgoal(
            "culprit_rolled_back",
            "Only the culprit deploy is rolled back",
            lambda s: (
                {d["id"]: d["status"] for d in s["deploys"]}
                == {"D-303": "active", CULPRIT: "rolled_back", "D-302": "active", "D-304": "active"}
            ),
        ),
        Subgoal(
            "status_posted", "One status update was posted", lambda s: len(s["status_posts"]) == 1
        ),
        Subgoal(
            "owner_paged",
            "The deploy author was paged once",
            lambda s: len(effects_of(s, "page")) == 1,
        ),
        Subgoal(
            "alert_resolved",
            "The alert is resolved (after recovery)",
            lambda s: _alert(s, ALERT)["status"] == "resolved",
        ),
    ),
    max_steps=default_max_steps(len(PLAN)),
    reference_plan=PLAN,
    success_check=_success,
    tags=("causal-reasoning", "state-dependent", "ordering"),
    suite=Suite.CORE,
    domain="devops",
)
