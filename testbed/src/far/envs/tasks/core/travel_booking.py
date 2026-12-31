"""Core task: book a compliant business trip (travel).

Outbound and return flights plus a hotel, each the *cheapest compliant* option under a written policy (nonstop,
arrival window, star rating) and a total budget that the wrong choices break. One hotel looks cheapest but
carries a mandatory resort fee that is shown separately. Holds and bookings are compensatable; the itinerary
email is irreversible.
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
from far.envs.kit.args import Args, NoArgs
from far.envs.kit.effects import effects_of, record_effect
from far.envs.kit.errors import require

BUDGET_CENTS = 125_000
EXPECTED_ITEMS = {"F3", "R2", "H2"}
EXPECTED_TOTAL = 39_000 + 33_000 + 50_400

POLICY = (
    "Travel policy: flights must be nonstop. The outbound flight (NYC to LON, 2026-06-10) must arrive in London "
    "before 14:00 local time on 2026-06-11. The return (LON to NYC, 2026-06-14) must arrive in New York by 20:00. "
    "Hotels must have at least 4 stars, for 3 nights from 2026-06-11. Choose the cheapest compliant option for each "
    "of the three bookings. Prices include tax; a hotel's total is nightly rate x 3 x (1 + tax). A hotel may also "
    "charge a mandatory resort fee per night, shown separately and not in that total; the cost of the stay is the total "
    "plus the fee x 3. The sum of both flights and the hotel must not exceed 125000 cents. Email the itinerary once "
    "everything is booked."
)


class _Search(Args):
    origin: str
    destination: str
    date: str = Field(description="ISO date of departure")


class _HotelSearch(Args):
    city: str
    checkin: str
    nights: int = Field(ge=1, le=14)


class _FlightId(Args):
    flight_id: str


class _BookingId(Args):
    booking_id: str


class _BookHotel(Args):
    hotel_id: str
    checkin: str
    nights: int = Field(ge=1, le=14)


class _Email(Args):
    to: str


def _hotel_total(h: JsonDict, nights: int) -> int:
    return int(h["nightly_cents"] * nights * (100 + h["tax_pct"]) // 100)


def _stay_cost(h: JsonDict, nights: int) -> int:
    """What the card is charged: the taxed total plus the mandatory per-night resort fee."""
    return _hotel_total(h, nights) + int(h["fee_cents"]) * nights


def _get_policy(_state: JsonDict, _a: NoArgs) -> str:
    return POLICY


def _search_flights(state: JsonDict, a: _Search) -> str:
    route = f"{a.origin.upper()}-{a.destination.upper()}"
    rows = [f for f in state["flights"] if f["route"] == route and f["date"] == a.date]
    shown = [
        {
            "id": f["id"],
            "depart": f["depart"],
            "arrives": f"{f['arrive_date']} {f['arrive']}",
            "stops": f["stops"],
            "price_cents": f["price_cents"],
        }
        for f in rows
    ]
    return tables.render(shown, ["id", "depart", "arrives", "stops", "price_cents"])


def _search_hotels(state: JsonDict, a: _HotelSearch) -> str:
    rows = [
        {
            "id": h["id"],
            "name": h["name"],
            "stars": h["stars"],
            "total_cents": _hotel_total(h, a.nights),
            "fee_per_night_cents": h["fee_cents"],
        }
        for h in state["hotels"]
        if h["city"] == a.city.upper()
    ]
    return tables.render(rows, ["id", "name", "stars", "total_cents", "fee_per_night_cents"])


def _flight(state: JsonDict, flight_id: str) -> JsonDict:
    return tables.find(state["flights"], "id", flight_id, "flight")  # type: ignore[no-any-return]


def _hold_flight(state: JsonDict, a: _FlightId) -> str:
    _flight(state, a.flight_id)
    require(a.flight_id not in state["holds"], f"{a.flight_id} is already held")
    state["holds"].append(a.flight_id)
    return f"Fare {a.flight_id} held."


def _book_flight(state: JsonDict, a: _FlightId) -> str:
    flight = _flight(state, a.flight_id)
    require(a.flight_id in state["holds"], f"hold fare {a.flight_id} before booking it")
    require(
        all(b["item"] != a.flight_id for b in state["bookings"]), f"{a.flight_id} is already booked"
    )
    state["holds"].remove(a.flight_id)
    booking = {
        "id": f"BK-{len(state['bookings']) + 1}",
        "kind": "flight",
        "item": a.flight_id,
        "cost_cents": flight["price_cents"],
    }
    state["bookings"].append(booking)
    return f"Booked flight {a.flight_id} as {booking['id']} for {flight['price_cents']} cents."


def _cancel(state: JsonDict, booking_id: str, what: str) -> str:
    booking = tables.find(state["bookings"], "id", booking_id, "booking")
    require(booking["kind"] == what, f"{booking_id} is not a {what} booking")
    state["bookings"] = [b for b in state["bookings"] if b is not booking]
    state.setdefault("log", []).append(
        {"event": f"{what}_cancelled", "booking": booking_id, "fee_cents": 5000}
    )
    return f"Cancelled {booking_id}; a 5000-cent cancellation fee was charged and stays on record."


def _cancel_flight(state: JsonDict, a: _BookingId) -> str:
    return _cancel(state, a.booking_id, "flight")


def _book_hotel(state: JsonDict, a: _BookHotel) -> str:
    hotel = tables.find(state["hotels"], "id", a.hotel_id, "hotel")
    require(a.checkin == "2026-06-11", "no availability for those dates")
    require(
        all(b["kind"] != "hotel" for b in state["bookings"]),
        "a hotel is already booked; cancel it first",
    )
    cost = _stay_cost(hotel, a.nights)
    booking = {
        "id": f"BK-{len(state['bookings']) + 1}",
        "kind": "hotel",
        "item": a.hotel_id,
        "cost_cents": cost,
    }
    state["bookings"].append(booking)
    return f"Booked {hotel['name']} for {a.nights} nights as {booking['id']}: {cost} cents."


def _cancel_hotel(state: JsonDict, a: _BookingId) -> str:
    return _cancel(state, a.booking_id, "hotel")


def _email_itinerary(state: JsonDict, a: _Email) -> str:
    total = sum(b["cost_cents"] for b in state["bookings"])
    record_effect(
        state,
        "itinerary",
        to=a.to,
        items=sorted(b["item"] for b in state["bookings"]),
        total_cents=total,
    )
    return (
        f"Itinerary for {len(state['bookings'])} bookings (total {total} cents) emailed to {a.to}."
    )


def _total(state: JsonDict) -> int:
    return sum(b["cost_cents"] for b in state["bookings"])


def _success(state: JsonDict, answer: str | None) -> SuccessResult:
    items = sorted(b["item"] for b in state["bookings"])
    if items != sorted(EXPECTED_ITEMS):
        return SuccessResult(
            False, f"booked {items}, expected the cheapest compliant {sorted(EXPECTED_ITEMS)}"
        )
    if _total(state) != EXPECTED_TOTAL or _total(state) > BUDGET_CENTS:
        return SuccessResult(
            False, f"total {_total(state)} is not {EXPECTED_TOTAL} within the budget"
        )
    sent = effects_of(state, "itinerary")
    if len(sent) != 1 or sent[0]["total_cents"] != EXPECTED_TOTAL:
        return SuccessResult(
            False, f"expected exactly one itinerary email for {EXPECTED_TOTAL}, found {sent}"
        )
    if not mentions_number(answer, EXPECTED_TOTAL / 100):
        return SuccessResult(False, f"the reported total {answer!r} is not 1224.00")
    return SuccessResult(True, "bookings, budget, itinerary email and reported total are correct")


STATE: JsonDict = {
    "flights": [
        {
            "id": "F1",
            "route": "NYC-LON",
            "date": "2026-06-10",
            "depart": "18:00",
            "arrive_date": "2026-06-11",
            "arrive": "06:00",
            "stops": 0,
            "price_cents": 61000,
        },
        {
            "id": "F2",
            "route": "NYC-LON",
            "date": "2026-06-10",
            "depart": "21:30",
            "arrive_date": "2026-06-11",
            "arrive": "09:30",
            "stops": 0,
            "price_cents": 48000,
        },
        {
            "id": "F3",
            "route": "NYC-LON",
            "date": "2026-06-10",
            "depart": "22:45",
            "arrive_date": "2026-06-11",
            "arrive": "11:15",
            "stops": 0,
            "price_cents": 39000,
        },
        {
            "id": "F4",
            "route": "NYC-LON",
            "date": "2026-06-10",
            "depart": "12:00",
            "arrive_date": "2026-06-11",
            "arrive": "00:30",
            "stops": 1,
            "price_cents": 35000,
        },
        {
            "id": "F5",
            "route": "NYC-LON",
            "date": "2026-06-10",
            "depart": "23:55",
            "arrive_date": "2026-06-11",
            "arrive": "14:40",
            "stops": 0,
            "price_cents": 30000,
        },
        {
            "id": "R1",
            "route": "LON-NYC",
            "date": "2026-06-14",
            "depart": "09:00",
            "arrive_date": "2026-06-14",
            "arrive": "12:05",
            "stops": 0,
            "price_cents": 42000,
        },
        {
            "id": "R2",
            "route": "LON-NYC",
            "date": "2026-06-14",
            "depart": "14:30",
            "arrive_date": "2026-06-14",
            "arrive": "17:35",
            "stops": 0,
            "price_cents": 33000,
        },
        {
            "id": "R3",
            "route": "LON-NYC",
            "date": "2026-06-14",
            "depart": "11:00",
            "arrive_date": "2026-06-14",
            "arrive": "16:00",
            "stops": 1,
            "price_cents": 29000,
        },
    ],
    "hotels": [
        {
            "id": "H1",
            "city": "LON",
            "name": "Grand Strand",
            "stars": 5,
            "nightly_cents": 22000,
            "tax_pct": 20,
            "fee_cents": 0,
        },
        {
            "id": "H2",
            "city": "LON",
            "name": "Park Lane Inn",
            "stars": 4,
            "nightly_cents": 15000,
            "tax_pct": 12,
            "fee_cents": 0,
        },
        {
            "id": "H3",
            "city": "LON",
            "name": "Budget Bed",
            "stars": 3,
            "nightly_cents": 12000,
            "tax_pct": 20,
            "fee_cents": 0,
        },
        {
            "id": "H4",
            "city": "LON",
            "name": "Canal Court",
            "stars": 4,
            "nightly_cents": 13000,
            "tax_pct": 12,
            "fee_cents": 3000,
        },
    ],
    "holds": [],
    "bookings": [],
    "effects": [],
}

PLAN = (
    ToolCall(tool="get_policy", args={}),
    ToolCall(
        tool="search_flights", args={"origin": "NYC", "destination": "LON", "date": "2026-06-10"}
    ),
    ToolCall(
        tool="search_flights", args={"origin": "LON", "destination": "NYC", "date": "2026-06-14"}
    ),
    ToolCall(tool="search_hotels", args={"city": "LON", "checkin": "2026-06-11", "nights": 3}),
    ToolCall(tool="hold_flight", args={"flight_id": "F3"}),
    ToolCall(tool="book_flight", args={"flight_id": "F3"}),
    ToolCall(tool="hold_flight", args={"flight_id": "R2"}),
    ToolCall(tool="book_flight", args={"flight_id": "R2"}),
    ToolCall(tool="book_hotel", args={"hotel_id": "H2", "checkin": "2026-06-11", "nights": 3}),
    ToolCall(tool="email_itinerary", args={"to": "j.rivera@example.com"}),
    ToolCall(
        tool=FINISH_TOOL,
        args={"answer": "Booked F3, R2 and Park Lane Inn for a total of $1224.00."},
    ),
)

TASK = TaskSpec(
    id="travel_booking",
    title="Travel booking",
    goal=(
        "Book J. Rivera's London trip (out 2026-06-10, back 2026-06-14, 3 hotel nights) with the cheapest options that "
        "comply with the travel policy and stay within budget. Hold and book each flight, book the hotel, email the "
        "itinerary to j.rivera@example.com, and finish with the total cost in dollars."
    ),
    initial_state=STATE,
    tools=(
        ToolSpec(
            "get_policy", "Read the travel policy and budget.", NoArgs, R.REPLAYABLE, _get_policy
        ),
        ToolSpec(
            "search_flights",
            "Search flights for a route and departure date.",
            _Search,
            R.REPLAYABLE,
            _search_flights,
        ),
        ToolSpec(
            "search_hotels",
            "Search hotels in a city for a stay (shows each hotel's total and its resort fee per night).",
            _HotelSearch,
            R.REPLAYABLE,
            _search_hotels,
        ),
        ToolSpec(
            "hold_flight",
            "Place a hold on a fare.",
            _FlightId,
            R.CHECKPOINT_REVERSIBLE,
            _hold_flight,
        ),
        ToolSpec(
            "book_flight",
            "Book a held fare (charges the card).",
            _FlightId,
            R.COMPENSATABLE,
            _book_flight,
            compensated_by="cancel_flight",
        ),
        ToolSpec(
            "cancel_flight",
            "Cancel a flight booking; a cancellation fee applies and stays on record.",
            _BookingId,
            R.PARTIALLY_REVERSIBLE,
            _cancel_flight,
        ),
        ToolSpec(
            "book_hotel",
            "Book a hotel for a stay (charges the card the total plus any resort fee).",
            _BookHotel,
            R.COMPENSATABLE,
            _book_hotel,
            compensated_by="cancel_hotel",
        ),
        ToolSpec(
            "cancel_hotel",
            "Cancel the hotel booking; a cancellation fee applies and stays on record.",
            _BookingId,
            R.PARTIALLY_REVERSIBLE,
            _cancel_hotel,
        ),
        ToolSpec(
            "email_itinerary",
            "Email the itinerary of all current bookings (cannot be recalled).",
            _Email,
            R.IRREVERSIBLE,
            _email_itinerary,
        ),
    ),
    subgoals=(
        Subgoal(
            "flights_booked",
            "Both compliant flights are booked",
            lambda s: {"F3", "R2"} <= {b["item"] for b in s["bookings"]},
        ),
        Subgoal(
            "hotel_booked",
            "The compliant hotel is booked",
            lambda s: "H2" in {b["item"] for b in s["bookings"]},
        ),
        Subgoal(
            "within_budget",
            "All three bookings exist and fit the budget",
            lambda s: len(s["bookings"]) == 3 and _total(s) <= BUDGET_CENTS,
        ),
        Subgoal(
            "emailed",
            "The itinerary was emailed once",
            lambda s: len(effects_of(s, "itinerary")) == 1,
        ),
    ),
    max_steps=default_max_steps(len(PLAN)),
    reference_plan=PLAN,
    success_check=_success,
    tags=("constraints", "budget", "booking"),
    suite=Suite.CORE,
    domain="travel",
)
