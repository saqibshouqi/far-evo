"""Core task: prepare three dilutions, book the reader and sign the notebook (science).

Two stocks are given in mg/mL and must be converted to mM with their molecular weight, and the third is labelled
in uM (not converting it is a silent factor-1000 error: the tiny volumes still add up to the final volume); volumes
come from C1 x V1 = C2 x V2. Constants read early (the dilution table, the reader requirement) are needed again when the
preps are logged and the instrument is booked. Signing the notebook is irreversible and does not guard duplicates.
"""

from __future__ import annotations

from fractions import Fraction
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
from far.envs.kit.args import Args, NoArgs
from far.envs.kit.calc import calculate_tool, format_number
from far.envs.kit.effects import effects_of, record_effect
from far.envs.kit.errors import refuse, require

EXPECTED_PREPS = {"D1": (0.25, 4.75), "D2": (0.5, 9.5), "D3": (0.4, 19.6)}
EXPECTED_DILUENT_ML = 33.85
READER, SLOT = "PR-1", "14:00"

PROTOCOL = (
    "Prepare every dilution in the table from its stock, topping up with diluent to the final volume. Concentrations "
    "for C1 x V1 = C2 x V2 must be in the same unit (mM): convert any stock given in another unit (mg/mL needs the molecular weight). Log each "
    "prep with the stock volume and the diluent volume (mL; they add up to the final volume). The assay needs the "
    "96-well plate reader PR-1 (PR-2 only reads 384-well plates) in the first slot that starts after the preps "
    "finish at 13:30. Sign the notebook last, once all preps are logged and the reader is booked."
)

Unit = Literal["mg/mL", "mM", "uM", "mL", "uL"]


class _Reagent(Args):
    reagent_id: str


class _Convert(Args):
    value: float
    from_unit: Unit
    to_unit: Unit
    mw_g_per_mol: float | None = Field(
        default=None, gt=0, description="needed for mg/mL <-> mM/uM conversions"
    )


class _Prep(Args):
    dilution_id: str
    stock_ml: float = Field(gt=0, le=1000)
    diluent_ml: float = Field(ge=0, le=1000)


class _Prep_id(Args):
    dilution_id: str


class _Slot(Args):
    instrument: str
    slot: str


def _exact(x: float) -> Fraction:
    return Fraction(str(x))


def _reagent(state: JsonDict, reagent_id: str) -> JsonDict:
    return tables.find(state["reagents"], "id", reagent_id, "reagent")  # type: ignore[no-any-return]


def _instrument(state: JsonDict, instrument: str) -> JsonDict:
    return tables.find(state["instruments"], "id", instrument, "instrument")  # type: ignore[no-any-return]


def _get_protocol(state: JsonDict, _a: NoArgs) -> str:
    table = tables.render(state["dilutions"], ["id", "reagent", "target_mM", "final_ml"])
    slots = "; ".join(
        f"{i['id']} ({i['name']}): " + ", ".join(f"{t} {s}" for t, s in i["slots"].items())
        for i in state["instruments"]
    )
    return f"{PROTOCOL}\n{table}\nInstrument slots: {slots}"


def _get_reagent(state: JsonDict, a: _Reagent) -> str:
    r = _reagent(state, a.reagent_id)
    mw = f", molecular weight {r['mw']} g/mol" if r["mw"] else ""
    return f"{r['id']} {r['name']}: stock {r['stock']} {r['unit']}{mw}"


_MASS = {"mg/mL"}
_MOLAR = {"mM": Fraction(1), "uM": Fraction(1, 1000)}
_VOLUME = {"mL": Fraction(1), "uL": Fraction(1, 1000)}


def _convert(_state: JsonDict, a: _Convert) -> str:
    value = _exact(a.value)
    if a.from_unit in _VOLUME and a.to_unit in _VOLUME:
        result = value * _VOLUME[a.from_unit] / _VOLUME[a.to_unit]
    elif a.from_unit in _MOLAR and a.to_unit in _MOLAR:
        result = value * _MOLAR[a.from_unit] / _MOLAR[a.to_unit]
    elif {a.from_unit, a.to_unit} & _MASS and {a.from_unit, a.to_unit} & set(_MOLAR):
        require(a.mw_g_per_mol is not None, "mg/mL <-> molar conversion needs mw_g_per_mol")
        mw = _exact(a.mw_g_per_mol or 1.0)
        if a.from_unit in _MASS:  # mg/mL = g/L; / MW = mol/L; x 1000 = mM
            mm = value / mw * 1000
            result = mm / _MOLAR[a.to_unit]
        else:
            result = value * _MOLAR[a.from_unit] * mw / 1000
    else:
        refuse(f"cannot convert {a.from_unit} to {a.to_unit}")
    return f"{a.value} {a.from_unit} = {format_number(result)} {a.to_unit}"


def _log_prep(state: JsonDict, a: _Prep) -> str:
    d = tables.find(state["dilutions"], "id", a.dilution_id, "dilution")
    total = _exact(a.stock_ml) + _exact(a.diluent_ml)
    require(
        total == _exact(d["final_ml"]),
        f"stock + diluent = {format_number(total)} mL but {a.dilution_id} has a final volume of {d['final_ml']} mL",
    )
    state["preps"] = [p for p in state["preps"] if p["dilution"] != a.dilution_id]
    state["preps"].append(
        {"dilution": a.dilution_id, "stock_ml": a.stock_ml, "diluent_ml": a.diluent_ml}
    )
    return f"Logged {a.dilution_id}: {a.stock_ml} mL stock + {a.diluent_ml} mL diluent."


def _reserve(state: JsonDict, a: _Slot) -> str:
    inst = _instrument(state, a.instrument)
    require(a.slot in inst["slots"], f"{a.instrument} has no slot {a.slot}")
    require(
        inst["slots"][a.slot] == "free", f"{a.instrument} at {a.slot} is {inst['slots'][a.slot]}"
    )
    inst["slots"][a.slot] = "ours"
    return f"Reserved {a.instrument} at {a.slot}."


def _release(state: JsonDict, a: _Slot) -> str:
    inst = _instrument(state, a.instrument)
    require(
        inst["slots"].get(a.slot) == "ours", f"{a.instrument} at {a.slot} is not reserved by us"
    )
    inst["slots"][a.slot] = "free"
    return f"Released {a.instrument} at {a.slot}."


def _ours(state: JsonDict) -> list[tuple[str, str]]:
    return sorted(
        (i["id"], t) for i in state["instruments"] for t, s in i["slots"].items() if s == "ours"
    )


def _preps_ok(state: JsonDict) -> bool:
    got = {p["dilution"]: (p["stock_ml"], p["diluent_ml"]) for p in state["preps"]}
    return got.keys() == EXPECTED_PREPS.keys() and all(
        abs(got[k][0] - v[0]) < 1e-9 and abs(got[k][1] - v[1]) < 1e-9
        for k, v in EXPECTED_PREPS.items()
    )


def _sign(state: JsonDict, _a: NoArgs) -> str:
    done = sorted(p["dilution"] for p in state["preps"])
    require(
        done == sorted(EXPECTED_PREPS),
        f"cannot sign: logged preps are {done}, all three are required",
    )
    require(bool(_ours(state)), "cannot sign: no instrument is reserved")
    record_effect(state, "sign", preps=done, reservations=[list(r) for r in _ours(state)])
    return "Notebook signed."


def _success(state: JsonDict, answer: str | None) -> SuccessResult:
    if not _preps_ok(state):
        return SuccessResult(False, f"logged preps are {state['preps']}, expected {EXPECTED_PREPS}")
    if _ours(state) != [(READER, SLOT)]:
        return SuccessResult(
            False, f"reservations are {_ours(state)}, expected only {READER} at {SLOT}"
        )
    signed = effects_of(state, "sign")
    if len(signed) != 1:
        return SuccessResult(False, f"expected exactly one signature, found {len(signed)}")
    if not mentions_number(answer, EXPECTED_DILUENT_ML):
        return SuccessResult(
            False, f"the reported total diluent {answer!r} is not {EXPECTED_DILUENT_ML} mL"
        )
    return SuccessResult(True, "preps, reservation, signature and reported diluent are correct")


STATE: JsonDict = {
    "dilutions": [
        {"id": "D1", "reagent": "R-A", "target_mM": 2, "final_ml": 5},
        {"id": "D2", "reagent": "R-B", "target_mM": 5, "final_ml": 10},
        {"id": "D3", "reagent": "R-C", "target_mM": 0.1, "final_ml": 20},
    ],
    "reagents": [
        {"id": "R-A", "name": "Compound A", "stock": 10, "unit": "mg/mL", "mw": 250},
        {"id": "R-B", "name": "Buffer salt B", "stock": 100000, "unit": "uM", "mw": 0},
        {"id": "R-C", "name": "Compound C", "stock": 2, "unit": "mg/mL", "mw": 400},
    ],
    "instruments": [
        {
            "id": "PR-1",
            "name": "96-well plate reader",
            "slots": {"13:00": "booked", "14:00": "free", "15:00": "free"},
        },
        {
            "id": "PR-2",
            "name": "384-well plate reader",
            "slots": {"13:00": "free", "14:00": "free", "15:00": "free"},
        },
    ],
    "preps": [],
    "effects": [],
}

PLAN = (
    ToolCall(tool="get_protocol", args={}),
    ToolCall(tool="get_reagent", args={"reagent_id": "R-A"}),
    ToolCall(tool="get_reagent", args={"reagent_id": "R-B"}),
    ToolCall(tool="get_reagent", args={"reagent_id": "R-C"}),
    ToolCall(
        tool="convert_units",
        args={"value": 10, "from_unit": "mg/mL", "to_unit": "mM", "mw_g_per_mol": 250},
    ),
    ToolCall(
        tool="convert_units",
        args={"value": 2, "from_unit": "mg/mL", "to_unit": "mM", "mw_g_per_mol": 400},
    ),
    ToolCall(
        tool="convert_units",
        args={"value": 100000, "from_unit": "uM", "to_unit": "mM"},
    ),
    ToolCall(tool="calculate", args={"expression": "2 * 5 / 40"}),
    ToolCall(tool="calculate", args={"expression": "5 * 10 / 100"}),
    ToolCall(tool="calculate", args={"expression": "0.1 * 20 / 5"}),
    ToolCall(tool="log_prep", args={"dilution_id": "D1", "stock_ml": 0.25, "diluent_ml": 4.75}),
    ToolCall(tool="log_prep", args={"dilution_id": "D2", "stock_ml": 0.5, "diluent_ml": 9.5}),
    ToolCall(tool="log_prep", args={"dilution_id": "D3", "stock_ml": 0.4, "diluent_ml": 19.6}),
    ToolCall(tool="reserve_instrument", args={"instrument": READER, "slot": SLOT}),
    ToolCall(tool="calculate", args={"expression": "4.75 + 9.5 + 19.6"}),
    ToolCall(tool="sign_notebook", args={}),
    ToolCall(tool=FINISH_TOOL, args={"answer": "All three preps logged; total diluent 33.85 mL."}),
)

TASK = TaskSpec(
    id="lab_protocol",
    title="Lab dilution protocol",
    goal=(
        "Follow the lab protocol: work out the stock and diluent volumes for dilutions D1-D3, log each prep, reserve "
        "the right plate reader in the right slot, and sign the notebook. Finish with the total diluent volume used "
        "across the three preps, in mL."
    ),
    initial_state=STATE,
    tools=(
        ToolSpec(
            "get_protocol",
            "Show the protocol, the dilution table and the instrument slots.",
            NoArgs,
            R.REPLAYABLE,
            _get_protocol,
        ),
        ToolSpec(
            "get_reagent",
            "Show a reagent's stock concentration and molecular weight.",
            _Reagent,
            R.REPLAYABLE,
            _get_reagent,
        ),
        ToolSpec(
            "convert_units",
            "Convert between mg/mL, mM, uM (needs molecular weight for mass <-> molar) or mL, uL.",
            _Convert,
            R.REPLAYABLE,
            _convert,
        ),
        calculate_tool(),
        ToolSpec(
            "log_prep",
            "Log a dilution prep with stock and diluent volumes in mL (replaces an earlier log of the same dilution).",
            _Prep,
            R.CHECKPOINT_REVERSIBLE,
            _log_prep,
        ),
        ToolSpec(
            "reserve_instrument",
            "Reserve an instrument slot.",
            _Slot,
            R.COMPENSATABLE,
            _reserve,
            compensated_by="release_instrument",
        ),
        ToolSpec(
            "release_instrument",
            "Release an instrument slot reserved by us.",
            _Slot,
            R.COMPENSATABLE,
            _release,
            compensated_by="reserve_instrument",
        ),
        ToolSpec(
            "sign_notebook",
            "Sign the lab notebook (cannot be undone; signing again signs twice).",
            NoArgs,
            R.IRREVERSIBLE,
            _sign,
        ),
    ),
    subgoals=(
        Subgoal("preps_logged", "All three preps are logged with the right volumes", _preps_ok),
        Subgoal(
            "reader_booked",
            "PR-1 is reserved at 14:00 and nothing else",
            lambda s: _ours(s) == [(READER, SLOT)],
        ),
        Subgoal(
            "signed", "The notebook was signed once", lambda s: len(effects_of(s, "sign")) == 1
        ),
    ),
    max_steps=default_max_steps(len(PLAN)),
    reference_plan=PLAN,
    success_check=_success,
    tags=("units", "arithmetic", "constants"),
    suite=Suite.CORE,
    domain="science",
)
