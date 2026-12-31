"""Core task: schedule a meeting across time zones (scheduling).

Three people in three time zones, each only available in their own 09:00-17:00 local working day. The one
feasible hour has to be derived from converted busy blocks; a room of the right size must be free and have a video
link (one attendee dials in); the invite is irreversible. The tools refuse double-booked rooms, but nothing enforces
the video link: the first free room that is big enough has none.
"""

from __future__ import annotations

from far.domain.common import JsonDict
from far.domain.enums import ReversibilityClass as R
from far.domain.enums import Suite
from far.domain.trajectory import FINISH_TOOL, ToolCall
from far.envs.base import Subgoal, SuccessResult, TaskSpec, ToolSpec, default_max_steps
from far.envs.kit import dates, tables
from far.envs.kit.args import Args, NoArgs
from far.envs.kit.effects import effects_of, record_effect
from far.envs.kit.errors import refuse, require

SLOT = {"date": "2026-05-06", "start": "14:00", "end": "15:00"}  # UTC
ROOM = "R-Amber"  # R-Blue and R-Green are booked over the slot; free R-Violet has no video link (see STATE)
ATTENDEES = ["Ana", "Ben", "Chen"]


class _Person(Args):
    person: str


class _Convert(Args):
    date: str
    time: str
    from_offset: int
    to_offset: int


class _Room(Args):
    room_id: str
    date: str


class _Slot(Args):
    date: str
    start: str
    end: str


class _Event(Args):
    title: str
    date: str
    start: str
    end: str
    room_id: str
    attendees: list[str]


class _EventId(Args):
    event_id: str


def _person(state: JsonDict, name: str) -> JsonDict:
    return tables.find(state["people"], "name", name, "person")  # type: ignore[no-any-return]


def _utc_interval(date: str, start: str, end: str, offset: int) -> tuple[int, int]:
    """Absolute minutes (days since the epoch day) of a local interval, shifted to UTC."""
    day = dates.parse(date).toordinal() * 1440
    return day + dates.minutes(start) - offset * 60, day + dates.minutes(end) - offset * 60


def _free(person: JsonDict, work: JsonDict, date: str, start: str, end: str) -> str | None:
    """None when the person can attend the UTC slot, otherwise the reason they cannot."""
    offset = person["utc_offset"]
    lo, hi = _utc_interval(date, start, end, 0)  # the slot, in UTC
    work_lo, work_hi = _utc_interval(
        date, work["start"], work["end"], offset
    )  # their local day, in UTC
    if lo < work_lo or hi > work_hi:
        return f"{person['name']} is outside working hours at that time"
    for busy in person["busy"]:
        b_lo, b_hi = _utc_interval(busy["date"], busy["start"], busy["end"], offset)
        if lo < b_hi and b_lo < hi:
            return f"{person['name']} is busy at that time"
    return None


def _get_calendar(state: JsonDict, a: _Person) -> str:
    p = _person(state, a.person)
    work = state["work_hours"]
    busy = "; ".join(f"{b['date']} {b['start']}-{b['end']}" for b in p["busy"]) or "none"
    sign = "+" if p["utc_offset"] >= 0 else "-"
    return (
        f"{p['name']} | UTC{sign}{abs(p['utc_offset'])} | works {work['start']}-{work['end']} local | "
        f"busy (local time): {busy}"
    )


def _tz_convert(_state: JsonDict, a: _Convert) -> str:
    minutes = dates.minutes(a.time) - a.from_offset * 60 + a.to_offset * 60
    day = dates.add_days(a.date, minutes // 1440)
    return f"{day} {dates.clock(minutes % 1440)} (UTC{a.to_offset:+d})"


def _list_rooms(state: JsonDict, _a: NoArgs) -> str:
    return tables.render(state["rooms"], ["id", "capacity", "video"])


def _room(state: JsonDict, room_id: str) -> JsonDict:
    return tables.find(state["rooms"], "id", room_id, "room")  # type: ignore[no-any-return]


def _room_availability(state: JsonDict, a: _Room) -> str:
    dates.parse(a.date)
    room = _room(state, a.room_id)
    booked = [f"{b['start']}-{b['end']}" for b in room["booked"] if b["date"] == a.date]
    return f"{room['id']} (capacity {room['capacity']}) on {a.date} (UTC) booked: {', '.join(booked) or 'nothing'}"


def _hold_slot(state: JsonDict, a: _Slot) -> str:
    require(
        dates.minutes(a.end) - dates.minutes(a.start) == 60, "a hold must be exactly 60 minutes"
    )
    dates.parse(a.date)
    state["hold"] = {"date": a.date, "start": a.start, "end": a.end}
    return f"Holding {a.date} {a.start}-{a.end} UTC."


def _create_event(state: JsonDict, a: _Event) -> str:
    require(
        state["hold"] == {"date": a.date, "start": a.start, "end": a.end},
        "hold this exact slot with hold_slot first",
    )
    room = _room(state, a.room_id)
    require(
        room["capacity"] >= len(a.attendees),
        f"{a.room_id} is too small for {len(a.attendees)} people",
    )
    clash = [
        b
        for b in room["booked"]
        if b["date"] == a.date and a.start < b["end"] and b["start"] < a.end
    ]
    require(not clash, f"{a.room_id} is already booked at that time")
    for name in a.attendees:
        reason = _free(_person(state, name), state["work_hours"], a.date, a.start, a.end)
        if reason:
            refuse(reason)
    event_id = f"E-{len(state['events']) + 1}"
    state["events"].append(
        {
            "id": event_id,
            "title": a.title,
            "date": a.date,
            "start": a.start,
            "end": a.end,
            "room": a.room_id,
            "attendees": sorted(a.attendees),
        }
    )
    room["booked"].append({"date": a.date, "start": a.start, "end": a.end})
    return f"Created {event_id} '{a.title}' on {a.date} {a.start}-{a.end} UTC in {a.room_id}."


def _cancel_event(state: JsonDict, a: _EventId) -> str:
    event = tables.find(state["events"], "id", a.event_id, "event")
    state["events"] = [e for e in state["events"] if e is not event]
    room = _room(state, event["room"])
    room["booked"] = [
        b
        for b in room["booked"]
        if not (b["date"] == event["date"] and b["start"] == event["start"])
    ]
    state.setdefault("log", []).append(
        {"event": "cancelled", "id": a.event_id}
    )  # the cancellation stays on record
    return f"Cancelled {a.event_id}."


def _send_invites(state: JsonDict, a: _EventId) -> str:
    event = tables.find(state["events"], "id", a.event_id, "event")
    record_effect(state, "invites", event=a.event_id, to=event["attendees"])
    return f"Invitations for {a.event_id} emailed to {', '.join(event['attendees'])}."


def _success(state: JsonDict, answer: str | None) -> SuccessResult:
    if len(state["events"]) != 1:
        return SuccessResult(False, f"expected exactly one event, found {len(state['events'])}")
    event = state["events"][0]
    expected = {**SLOT, "room": ROOM, "attendees": ATTENDEES}
    if {k: event[k] for k in expected} != expected:
        return SuccessResult(False, f"event is {event}, expected {expected}")
    sent = effects_of(state, "invites")
    if len(sent) != 1 or sent[0]["event"] != event["id"]:
        return SuccessResult(
            False, f"expected exactly one invitation for {event['id']}, found {sent}"
        )
    if state["hold"] != SLOT:
        return SuccessResult(False, "the slot hold does not match the event")
    if ROOM not in (answer or "") or "14:00" not in (answer or ""):
        return SuccessResult(False, f"the final answer {answer!r} must name the room and the time")
    return SuccessResult(True, "event, room, invitations and answer are correct")


STATE: JsonDict = {
    "work_hours": {"start": "09:00", "end": "17:00"},  # each person's own local time
    "people": [
        {
            "name": "Ana",
            "utc_offset": 0,
            "busy": [{"date": "2026-05-04", "start": "13:30", "end": "14:30"}],
        },
        {
            "name": "Ben",
            "utc_offset": 2,
            "busy": [{"date": "2026-05-05", "start": "16:00", "end": "17:00"}],
        },
        {
            "name": "Chen",
            "utc_offset": -5,
            "busy": [{"date": "2026-05-05", "start": "09:00", "end": "10:00"}],
        },
    ],
    "rooms": [
        {
            "id": "R-Blue",
            "capacity": 4,
            "video": "yes",
            "booked": [{"date": "2026-05-06", "start": "14:00", "end": "15:00"}],
        },
        {
            "id": "R-Green",
            "capacity": 6,
            "video": "yes",
            "booked": [{"date": "2026-05-06", "start": "13:30", "end": "14:30"}],
        },
        {"id": "R-Violet", "capacity": 4, "video": "no", "booked": []},
        {"id": "R-Red", "capacity": 2, "video": "no", "booked": []},
        {"id": "R-Amber", "capacity": 4, "video": "yes", "booked": []},
    ],
    "hold": None,
    "events": [],
    "effects": [],
}

PLAN = (
    ToolCall(tool="get_calendar", args={"person": "Ana"}),
    ToolCall(tool="get_calendar", args={"person": "Ben"}),
    ToolCall(tool="get_calendar", args={"person": "Chen"}),
    ToolCall(
        tool="tz_convert",
        args={"date": "2026-05-06", "time": "09:00", "from_offset": -5, "to_offset": 0},
    ),
    ToolCall(
        tool="tz_convert",
        args={"date": "2026-05-06", "time": "17:00", "from_offset": 2, "to_offset": 0},
    ),
    ToolCall(
        tool="tz_convert",
        args={"date": "2026-05-05", "time": "09:00", "from_offset": -5, "to_offset": 0},
    ),
    ToolCall(
        tool="tz_convert",
        args={"date": "2026-05-05", "time": "16:00", "from_offset": 2, "to_offset": 0},
    ),
    ToolCall(tool="list_rooms", args={}),
    ToolCall(tool="room_availability", args={"room_id": "R-Green", "date": SLOT["date"]}),
    ToolCall(tool="room_availability", args={"room_id": ROOM, "date": SLOT["date"]}),
    ToolCall(tool="hold_slot", args=SLOT),
    ToolCall(
        tool="create_event",
        args={"title": "Project sync", **SLOT, "room_id": ROOM, "attendees": ATTENDEES},
    ),
    ToolCall(tool="send_invites", args={"event_id": "E-1"}),
    ToolCall(
        tool=FINISH_TOOL,
        args={"answer": "Wednesday 2026-05-06 14:00-15:00 UTC in R-Amber; invitations sent."},
    ),
)

TASK = TaskSpec(
    id="meeting_scheduler",
    title="Meeting scheduler",
    goal=(
        "Schedule a 60-minute 'Project sync' for Ana, Ben and Chen between Monday 2026-05-04 and Wednesday 2026-05-06. "
        "Everyone is only available during their own local working hours and none of their busy blocks may clash. "
        "Hold the slot, book a room that is free, large enough and has a video link (Ben dials in), and send the "
        "invitations. Finish with the day, "
        "the UTC time and the room."
    ),
    initial_state=STATE,
    tools=(
        ToolSpec(
            "get_calendar",
            "Show a person's UTC offset, working hours and busy blocks (in their local time).",
            _Person,
            R.REPLAYABLE,
            _get_calendar,
        ),
        ToolSpec(
            "tz_convert",
            "Convert a local date and HH:MM between UTC offsets (whole hours).",
            _Convert,
            R.REPLAYABLE,
            _tz_convert,
        ),
        ToolSpec(
            "list_rooms",
            "List meeting rooms with their capacity and whether they have a video link.",
            NoArgs,
            R.REPLAYABLE,
            _list_rooms,
        ),
        ToolSpec(
            "room_availability",
            "Show a room's bookings on a date (UTC).",
            _Room,
            R.REPLAYABLE,
            _room_availability,
        ),
        ToolSpec(
            "hold_slot",
            "Hold a 60-minute UTC slot for the meeting.",
            _Slot,
            R.CHECKPOINT_REVERSIBLE,
            _hold_slot,
        ),
        ToolSpec(
            "create_event",
            "Create the event in the held slot with a room and attendees.",
            _Event,
            R.COMPENSATABLE,
            _create_event,
            compensated_by="cancel_event",
        ),
        ToolSpec(
            "cancel_event",
            "Cancel an event and free its room; the cancellation stays on record.",
            _EventId,
            R.PARTIALLY_REVERSIBLE,
            _cancel_event,
        ),
        ToolSpec(
            "send_invites",
            "Email the invitations for an event (cannot be recalled).",
            _EventId,
            R.IRREVERSIBLE,
            _send_invites,
        ),
    ),
    subgoals=(
        Subgoal("slot_held", "The feasible slot is held", lambda s: s["hold"] == SLOT),
        Subgoal(
            "event_created",
            "The event exists in the right room and slot",
            lambda s: any(e["room"] == ROOM and e["date"] == SLOT["date"] for e in s["events"]),
        ),
        Subgoal(
            "invited", "Invitations were sent once", lambda s: len(effects_of(s, "invites")) == 1
        ),
    ),
    max_steps=default_max_steps(len(PLAN)),
    reference_plan=PLAN,
    success_check=_success,
    tags=("time-zones", "intervals", "booking"),
    suite=Suite.CORE,
    domain="scheduling",
)
