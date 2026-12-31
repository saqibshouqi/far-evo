"""The step table: one row per step of every clean and planted run, with its features, its check verdicts and its label.

It is the input of the risk model and, later, of the simulator that replays policies. Every run has all of its steps
(0 to n-1): a planted run's first steps are copies of its parent's, marked ``own = False``, so a run can be read as one
sequence. Fit and score on ``own`` rows only, or the parent's steps count once per planted mistake.

A row's features and verdicts are computed from the live view alone (see ``farevo.features`` and ``farevo.checks``). The
label (``mistake``: this step is the planted mistake) comes from the fault record and is kept apart from them.
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from far.envs.registry import TaskRegistry

from farevo.checks import reread_check, rule_check
from farevo.config import core_registry
from farevo.features import FEATURE_NAMES, action_class, step_features
from farevo.jobs import JobKind
from farevo.resume import holder_run
from farevo.store import RunRow, Store
from farevo.view import live_view

FIXED_COLUMNS = (
    "run_id",
    "task_id",
    "kind",
    "parent_run_id",
    "fault_code",
    "step",
    "own",
    "has_action",
    "action_class",
    "mistake",
    "post_mistake",
    "run_success",
    "run_steps",
    "rule_alarm",
    "rule_reasons",
    "reread_alarm",
    "reread_calls",
    "reread_changed",
)
FEATURE_PREFIX = "f_"


@dataclass(frozen=True)
class StepRow:
    run_id: str
    task_id: str
    kind: str  # "clean" or "fault"
    parent_run_id: str  # "" for a clean run
    fault_code: str  # "" for a clean run
    step: int
    own: bool  # the run stored this step itself; False for a copy of the parent's step
    has_action: bool  # the reply held an action (otherwise it could not be the mistake)
    action_class: str  # R, C, K, P or I; "" without an action or with an unknown tool
    mistake: bool  # this is the planted mistake's step
    post_mistake: bool  # a step after the planted mistake
    run_success: bool
    run_steps: int
    rule_alarm: bool
    rule_reasons: str  # reason codes joined by "|"
    reread_alarm: bool
    reread_calls: int  # read-only calls repeated by the re-read check
    reread_changed: int  # remembered observations that no longer matched
    features: tuple[float, ...]


@dataclass(frozen=True)
class StepTable:
    rows: tuple[StepRow, ...]
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def by_run(self) -> dict[str, list[int]]:
        """Each run's row indices in step order."""
        order: dict[str, list[int]] = {}
        for index, row in enumerate(self.rows):
            order.setdefault(row.run_id, []).append(index)
        for indices in order.values():
            indices.sort(key=lambda i: self.rows[i].step)
        return order


@dataclass(frozen=True)
class StepInputs:
    """Everything the models and the simulator may know about a step: read from the live view, never from a fault."""

    has_action: bool
    action_class: str
    features: tuple[float, ...]
    rule_alarm: bool
    rule_reasons: str
    reread_alarm: bool
    reread_calls: int
    reread_changed: int


def step_inputs(store: Store, registry: TaskRegistry, run_id: str, step: int) -> StepInputs:
    """The features and check verdicts for one step of one run."""
    task = registry.get(store.run(run_id).task_id).spec
    view = live_view(store, run_id, step)
    rule = rule_check(task, view)
    world = store.checkpoint(holder_run(store, run_id, step), step).state
    reread = reread_check(task, view, world)
    cls = action_class(task, view.action)
    return StepInputs(
        has_action=view.action is not None,
        action_class="" if cls is None else cls.value,
        features=tuple(step_features(task, view).values()),
        rule_alarm=rule.alarm,
        rule_reasons="|".join(rule.reasons),
        reread_alarm=reread.alarm,
        reread_calls=reread.tool_calls,
        reread_changed=len(reread.reasons),
    )


def build_step_table(
    store: Store,
    registry: TaskRegistry | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> StepTable:
    """Every step of every clean run and every planted run (whose edit was applied), read through the live view."""
    registry = registry or core_registry()
    clean = {run.id: run for run in store.runs(JobKind.CLEAN)}
    planted = [run for run in store.runs(JobKind.FAULT) if run.applied]
    cache: dict[tuple[str, int], StepInputs] = {}

    def computed(run: RunRow, step: int) -> StepInputs:
        if (run.id, step) not in cache:
            cache[(run.id, step)] = step_inputs(store, registry, run.id, step)
        return cache[(run.id, step)]

    rows: list[StepRow] = []
    ordered = [*clean.values(), *planted]
    for done, run in enumerate(ordered):
        fault = store.fault(run.fault_id) if run.fault_id and run.applied else None
        for step in range(run.n_steps):
            own = fault is None or run.fork_step is None or step >= run.fork_step
            source = run if own else clean[run.parent_run_id or ""]
            c = computed(source, step)
            rows.append(
                StepRow(
                    run_id=run.id,
                    task_id=run.task_id,
                    kind=run.kind.value,
                    parent_run_id=run.parent_run_id or "",
                    fault_code="" if fault is None else fault.code.value,
                    step=step,
                    own=own,
                    has_action=c.has_action,
                    action_class=c.action_class,
                    mistake=fault is not None and step == fault.injected_step,
                    post_mistake=fault is not None and step > fault.injected_step,
                    run_success=run.success,
                    run_steps=run.n_steps,
                    rule_alarm=c.rule_alarm,
                    rule_reasons=c.rule_reasons,
                    reread_alarm=c.reread_alarm,
                    reread_calls=c.reread_calls,
                    reread_changed=c.reread_changed,
                    features=c.features,
                )
            )
        if progress is not None:
            progress(done + 1, len(ordered))
    return StepTable(tuple(rows))


# -- files ---------------------------------------------------------------------------------------------------------
def _flag(value: bool) -> str:
    return "1" if value else "0"


def write_csv(table: StepTable, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow([*FIXED_COLUMNS, *(FEATURE_PREFIX + n for n in table.feature_names)])
        for r in table.rows:
            writer.writerow(
                [
                    r.run_id,
                    r.task_id,
                    r.kind,
                    r.parent_run_id,
                    r.fault_code,
                    r.step,
                    _flag(r.own),
                    _flag(r.has_action),
                    r.action_class,
                    _flag(r.mistake),
                    _flag(r.post_mistake),
                    _flag(r.run_success),
                    r.run_steps,
                    _flag(r.rule_alarm),
                    r.rule_reasons,
                    _flag(r.reread_alarm),
                    r.reread_calls,
                    r.reread_changed,
                    *(repr(x) for x in r.features),
                ]
            )


def read_csv(path: Path) -> StepTable:
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        if tuple(header[: len(FIXED_COLUMNS)]) != FIXED_COLUMNS:
            msg = f"{path} is not a step table (unexpected columns)"
            raise ValueError(msg)
        names = tuple(h.removeprefix(FEATURE_PREFIX) for h in header[len(FIXED_COLUMNS) :])
        rows = [
            StepRow(
                run_id=c[0],
                task_id=c[1],
                kind=c[2],
                parent_run_id=c[3],
                fault_code=c[4],
                step=int(c[5]),
                own=c[6] == "1",
                has_action=c[7] == "1",
                action_class=c[8],
                mistake=c[9] == "1",
                post_mistake=c[10] == "1",
                run_success=c[11] == "1",
                run_steps=int(c[12]),
                rule_alarm=c[13] == "1",
                rule_reasons=c[14],
                reread_alarm=c[15] == "1",
                reread_calls=int(c[16]),
                reread_changed=int(c[17]),
                features=tuple(float(x) for x in c[len(FIXED_COLUMNS) :]),
            )
            for c in reader
        ]
    return StepTable(tuple(rows), names)
