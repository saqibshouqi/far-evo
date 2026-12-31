"""Trivial task 3: a multi-subgoal todo-list workflow including a hard-to-undo archive step."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from far.domain.common import JsonDict
from far.domain.enums import ReversibilityClass as R
from far.domain.enums import Suite
from far.domain.trajectory import FINISH_TOOL, ToolCall
from far.envs.base import Subgoal, SuccessResult, TaskSpec, ToolError, ToolSpec, extract_number


class _NoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Id(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: int


class _Title(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1)


def _list(state: JsonDict, _args: _NoArgs) -> str:
    if not state["todos"]:
        return "No todos."
    return "\n".join(
        f"{t['id']}. [{'x' if t['done'] else ' '}] {t['title']}" for t in state["todos"]
    )


def _complete(state: JsonDict, args: _Id) -> str:
    for todo in state["todos"]:
        if todo["id"] == args.id:
            todo["done"] = True
            return f"Marked todo {args.id} ('{todo['title']}') as done."
    msg = f"no todo with id {args.id}"
    raise ToolError(msg)


def _add(state: JsonDict, args: _Title) -> str:
    new_id = state["next_id"]
    state["next_id"] += 1
    state["todos"].append({"id": new_id, "title": args.title, "done": False})
    return f"Added todo {new_id}: '{args.title}'."


def _archive(state: JsonDict, _args: _NoArgs) -> str:
    done = [t for t in state["todos"] if t["done"]]
    state["todos"] = [t for t in state["todos"] if not t["done"]]
    state["archive"].extend(done)
    return f"Archived {len(done)} completed todo(s)."


def _titles(items: list[JsonDict]) -> list[str]:
    return [t["title"] for t in items]


def _success(state: JsonDict, answer: str | None) -> SuccessResult:
    if sorted(_titles(state["archive"])) != ["Email client", "Write report"]:
        return SuccessResult(False, f"archive is {_titles(state['archive'])}")
    if _titles(state["todos"]) != ["Review budget", "Book travel"]:
        return SuccessResult(False, f"remaining todos are {_titles(state['todos'])}")
    if extract_number(answer) != 2:
        return SuccessResult(False, f"final answer {answer!r} is not 2")
    return SuccessResult(True, "todo list and reported count are correct")


TASK = TaskSpec(
    id="todo_subgoals",
    title="Todo list workflow",
    goal=(
        "Manage the todo list: mark 'Write report' and 'Email client' as done, add a new todo "
        "'Book travel', then archive all completed todos. Finish with the number of todos that "
        "remain (not archived)."
    ),
    initial_state={
        "todos": [
            {"id": 1, "title": "Write report", "done": False},
            {"id": 2, "title": "Email client", "done": False},
            {"id": 3, "title": "Review budget", "done": False},
        ],
        "archive": [],
        "next_id": 4,
    },
    tools=(
        ToolSpec(
            "list_todos", "List all active todos with ids and status.", _NoArgs, R.REPLAYABLE, _list
        ),
        ToolSpec(
            "complete_todo",
            "Mark the todo with the given id as done.",
            _Id,
            R.CHECKPOINT_REVERSIBLE,
            _complete,
        ),
        ToolSpec(
            "add_todo",
            "Add a new todo with the given title.",
            _Title,
            R.CHECKPOINT_REVERSIBLE,
            _add,
        ),
        ToolSpec(
            "archive_done",
            "Move every completed todo to the archive.",
            _NoArgs,
            R.PARTIALLY_REVERSIBLE,
            _archive,
        ),
    ),
    subgoals=(
        Subgoal(
            "added_book_travel",
            "'Book travel' was added",
            lambda s: "Book travel" in _titles(s["todos"]),
        ),
        Subgoal(
            "archived_completed",
            "Report and email todos are archived",
            lambda s: sorted(_titles(s["archive"])) == ["Email client", "Write report"],
        ),
        Subgoal(
            "nothing_done_left",
            "No completed todo is left active",
            lambda s: not any(t["done"] for t in s["todos"]),
        ),
    ),
    max_steps=12,
    reference_plan=(
        ToolCall(tool="list_todos", args={}),
        ToolCall(tool="complete_todo", args={"id": 1}),
        ToolCall(tool="complete_todo", args={"id": 2}),
        ToolCall(tool="add_todo", args={"title": "Book travel"}),
        ToolCall(tool="archive_done", args={}),
        ToolCall(tool=FINISH_TOOL, args={"answer": "2"}),
    ),
    success_check=_success,
    tags=("trivial", "multi-subgoal"),
    suite=Suite.SMOKE,
)
