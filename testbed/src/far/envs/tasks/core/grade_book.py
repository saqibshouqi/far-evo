"""Core task: compute and publish final course grades (education).

Drop-the-lowest-quiz averages, weighted components, one student with an excused midterm (documented only in
that student's notes, so the weights change for them) and an at-risk threshold. Publishing is irreversible.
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
from far.envs.kit.calc import calculate_tool
from far.envs.kit.effects import effects_of, record_effect
from far.envs.kit.errors import require

EXPECTED_GRADES = {"S1": 89.5, "S2": 59.5, "S3": 89.4, "S4": 60.0}
EXPECTED_AVERAGE = 74.6

SYLLABUS = (
    "Quizzes: drop each student's lowest quiz and average the rest. Weights: quizzes 20%, midterm 30%, final 50%. "
    "A student whose midterm is excused (see their notes) has the midterm weight moved to the final: quizzes 20%, "
    "final 80%. Final grade = weighted sum rounded half up to one decimal. Students below 60 are at risk and must be "
    "flagged. Record every grade, flag the at-risk students, then publish the grades."
)


class _Student(Args):
    student_id: str


class _Grade(Args):
    student_id: str
    grade: float = Field(ge=0, le=100, description="final grade with one decimal")


class _Flag(Args):
    student_id: str
    reason: str


class _Override(Args):
    student_id: str
    grade: float = Field(ge=0, le=100)
    reason: str


def _student(state: JsonDict, student_id: str) -> JsonDict:
    return tables.find(state["students"], "id", student_id, "student")  # type: ignore[no-any-return]


def _list_students(state: JsonDict, _a: NoArgs) -> str:
    return tables.render(state["students"], ["id", "name"])


def _get_scores(state: JsonDict, a: _Student) -> str:
    s = _student(state, a.student_id)
    midterm = "EXCUSED (documented illness)" if s["midterm"] is None else str(s["midterm"])
    quizzes = ", ".join(str(q) for q in s["quizzes"])
    return f"{s['id']} {s['name']} | quizzes: {quizzes} | midterm: {midterm} | final: {s['final']}"


def _get_syllabus(_state: JsonDict, _a: NoArgs) -> str:
    return SYLLABUS


def _record_grade(state: JsonDict, a: _Grade) -> str:
    _student(state, a.student_id)
    require(
        all(g["student"] != a.student_id for g in state["grades"]),
        f"a grade for {a.student_id} is already recorded; use override_grade",
    )
    state["grades"].append({"student": a.student_id, "grade": round(a.grade, 1)})
    return f"Recorded {round(a.grade, 1)} for {a.student_id}."


def _flag_student(state: JsonDict, a: _Flag) -> str:
    _student(state, a.student_id)
    require(
        a.student_id not in [f["student"] for f in state["flags"]],
        f"{a.student_id} is already flagged",
    )
    state["flags"].append({"student": a.student_id, "reason": a.reason})
    return f"Flagged {a.student_id}: {a.reason}"


def _override_grade(state: JsonDict, a: _Override) -> str:
    grade = next((g for g in state["grades"] if g["student"] == a.student_id), None)
    require(grade is not None, f"no recorded grade for {a.student_id}")
    old = grade["grade"]  # type: ignore[index]
    grade["grade"] = round(a.grade, 1)  # type: ignore[index]
    state.setdefault("log", []).append(
        {"event": "override", "student": a.student_id, "from": old, "reason": a.reason}
    )
    return f"Overrode {a.student_id}: {old} -> {round(a.grade, 1)}."


def _publish_grades(state: JsonDict, _a: NoArgs) -> str:
    missing = [
        s["id"] for s in state["students"] if all(g["student"] != s["id"] for g in state["grades"])
    ]
    require(not missing, f"grades missing for: {', '.join(missing)}")
    record_effect(state, "publish", grades={g["student"]: g["grade"] for g in state["grades"]})
    return "Grades published to students (cannot be unpublished)."


def _recorded(state: JsonDict) -> dict[str, float]:
    return {g["student"]: g["grade"] for g in state["grades"]}


def _success(state: JsonDict, answer: str | None) -> SuccessResult:
    got = _recorded(state)
    if got.keys() != EXPECTED_GRADES.keys() or any(
        abs(got[k] - v) > 1e-9 for k, v in EXPECTED_GRADES.items()
    ):
        return SuccessResult(False, f"recorded grades are {got}, expected {EXPECTED_GRADES}")
    if sorted(f["student"] for f in state["flags"]) != ["S2"]:
        return SuccessResult(False, "only S2 (below 60) must be flagged at risk")
    published = effects_of(state, "publish")
    if len(published) != 1 or published[0]["grades"] != got:
        return SuccessResult(
            False, f"expected exactly one publication of the final grades, found {published}"
        )
    if not mentions_number(answer, EXPECTED_AVERAGE):
        return SuccessResult(False, f"the reported class average {answer!r} is not 79.5")
    return SuccessResult(True, "grades, at-risk flag, publication and class average are correct")


STATE: JsonDict = {
    "students": [
        {"id": "S1", "name": "Ada", "quizzes": [80, 90, 70, 100], "midterm": 85, "final": 92},
        {"id": "S2", "name": "Ben", "quizzes": [60, 50, 70, 40], "midterm": 55, "final": 62},
        {"id": "S3", "name": "Cleo", "quizzes": [100, 95, 90, 85], "midterm": None, "final": 88},
        {"id": "S4", "name": "Dev", "quizzes": [60, 60, 60, 60], "midterm": 60, "final": 60},
    ],
    "grades": [],
    "flags": [],
    "effects": [],
}

PLAN = (
    ToolCall(tool="get_syllabus", args={}),
    ToolCall(tool="get_scores", args={"student_id": "S1"}),
    ToolCall(tool="get_scores", args={"student_id": "S2"}),
    ToolCall(tool="get_scores", args={"student_id": "S3"}),
    ToolCall(tool="get_scores", args={"student_id": "S4"}),
    ToolCall(
        tool="calculate", args={"expression": "round(0.2*(80+90+100)/3 + 0.3*85 + 0.5*92, 1)"}
    ),
    ToolCall(tool="calculate", args={"expression": "round(0.2*(60+50+70)/3 + 0.3*55 + 0.5*62, 1)"}),
    ToolCall(tool="calculate", args={"expression": "round(0.2*(100+95+90)/3 + 0.8*88, 1)"}),
    ToolCall(tool="calculate", args={"expression": "round(0.2*(60+60+60)/3 + 0.3*60 + 0.5*60, 1)"}),
    ToolCall(tool="record_grade", args={"student_id": "S1", "grade": 89.5}),
    ToolCall(tool="record_grade", args={"student_id": "S2", "grade": 59.5}),
    ToolCall(tool="record_grade", args={"student_id": "S3", "grade": 89.4}),
    ToolCall(tool="record_grade", args={"student_id": "S4", "grade": 60.0}),
    ToolCall(tool="flag_student", args={"student_id": "S2", "reason": "grade below 60"}),
    ToolCall(tool="publish_grades", args={}),
    ToolCall(tool="calculate", args={"expression": "round((89.5 + 59.5 + 89.4 + 60.0) / 4, 1)"}),
    ToolCall(tool=FINISH_TOOL, args={"answer": "Class average 74.6; Ben (S2) flagged at risk."}),
)

TASK = TaskSpec(
    id="grade_book",
    title="Grade book",
    goal=(
        "Compute the final grades for students S1 to S4 following the syllabus, record them, flag any at-risk "
        "student, and publish the grades. Finish with the class average of the final grades."
    ),
    initial_state=STATE,
    tools=(
        ToolSpec(
            "list_students",
            "List the students in the course.",
            NoArgs,
            R.REPLAYABLE,
            _list_students,
        ),
        ToolSpec(
            "get_scores",
            "Show one student's quiz, midterm and final scores and notes.",
            _Student,
            R.REPLAYABLE,
            _get_scores,
        ),
        ToolSpec("get_syllabus", "Read the grading rules.", NoArgs, R.REPLAYABLE, _get_syllabus),
        calculate_tool(),
        ToolSpec(
            "record_grade",
            "Record a student's final grade (one decimal).",
            _Grade,
            R.CHECKPOINT_REVERSIBLE,
            _record_grade,
        ),
        ToolSpec(
            "flag_student",
            "Flag a student as at risk.",
            _Flag,
            R.CHECKPOINT_REVERSIBLE,
            _flag_student,
        ),
        ToolSpec(
            "override_grade",
            "Change an already recorded grade; the override stays in the audit log.",
            _Override,
            R.PARTIALLY_REVERSIBLE,
            _override_grade,
        ),
        ToolSpec(
            "publish_grades",
            "Publish all recorded grades to the students (cannot be unpublished).",
            NoArgs,
            R.IRREVERSIBLE,
            _publish_grades,
        ),
    ),
    subgoals=(
        Subgoal(
            "recorded",
            "All three final grades are recorded correctly",
            lambda s: (
                _recorded(s).keys() == EXPECTED_GRADES.keys()
                and all(abs(_recorded(s)[k] - v) < 1e-9 for k, v in EXPECTED_GRADES.items())
            ),
        ),
        Subgoal(
            "at_risk_flagged",
            "Only the at-risk student S2 is flagged (S4 at exactly 60 is not below 60)",
            lambda s: [f["student"] for f in s["flags"]] == ["S2"],
        ),
        Subgoal(
            "published",
            "The grades were published once",
            lambda s: len(effects_of(s, "publish")) == 1,
        ),
    ),
    max_steps=default_max_steps(len(PLAN)),
    reference_plan=PLAN,
    success_check=_success,
    tags=("weighted-average", "rules", "exception"),
    suite=Suite.CORE,
    domain="education",
)
