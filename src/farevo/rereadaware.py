"""The write-aware re-read check (ADR 0028).

The re-read check of ADR 0025 repeats the agent's earlier read-only calls on the world as it is now and raises an alarm when
an answer no longer matches the agent's memory. That catches a corrupted memory, and it also fires when the agent's own
write changed what a read returns: phase 2 measured no false alarm before the agent's first write and a false alarm on about
half the steps after one. Evolved policies that used the check paid for it on unseen tasks (ADR 0026).

The write-aware check keeps the alarm for a change that nothing the agent has done since the read can explain. What can
explain a change is learned, task by task, from the task's ordinary runs: a read tool ``R`` is **linked** to a write tool
``W`` when, in those runs, a memory made by ``R`` had changed in at least half of the cases where a ``W`` was done after the
read (with at least two such cases). A change in a memory made by ``R`` is explained when a tool linked to ``R`` has been done
since. Nothing here uses a label: the links come from ordinary runs, and an alarm needs only the live view and the world.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from far.domain.common import JsonDict
from far.domain.enums import ReversibilityClass
from far.domain.trajectory import ToolCall, ToolResult
from far.envs.base import TaskSpec
from far.envs.registry import TaskRegistry
from far.envs.world import DictWorldEnv

from farevo.config import canonical_json, core_registry
from farevo.jobs import JobKind
from farevo.resume import holder_run
from farevo.store import Store
from farevo.view import LiveView, live_view

MIN_CASES = 2
MIN_RATE = 0.5
COLUMNS = ("run_id", "step", "plain_alarm", "aware_alarm", "changed", "unexplained")

type Links = Mapping[
    str, Mapping[str, frozenset[str]]
]  # task -> read tool -> write tools that explain a change


@dataclass(frozen=True)
class Look:
    """One memory the check repeated at one step."""

    entry: int  # the step the memory is about
    tool: str  # the read tool that made it
    writers: frozenset[str]  # write tools done after that step and before this one
    changed: bool  # the world now answers differently


@dataclass(frozen=True)
class Probe:
    """Everything the re-read check saw at one step."""

    run_id: str
    task_id: str
    step: int
    looks: tuple[Look, ...]

    @property
    def changed(self) -> int:
        return sum(look.changed for look in self.looks)


def _kind(task: TaskSpec, action: ToolCall | None) -> bool | None:
    """True for a read-only call, False for any other, None where the tool is unknown."""
    tool = None if action is None else task.tool(action.tool)
    return None if tool is None else tool.reversibility is ReversibilityClass.REPLAYABLE


def probe_view(task: TaskSpec, view: LiveView, world: JsonDict) -> Probe:
    """Repeat the successful read-only calls of the agent's memory on ``world`` (as ``refresh_memory`` does) and keep, for each,
    whether it changed and which writes were done since."""
    env = DictWorldEnv(replace(task, initial_state=world))
    results: dict[str, ToolResult] = {}
    looks: list[Look] = []
    for entry in view.memory:
        if not entry.ok or entry.action is None or _kind(task, entry.action) is not True:
            continue
        key = canonical_json(entry.action.model_dump(mode="json"))
        if key not in results:
            results[key] = env.step_sync(entry.action)
        result = results[key]
        if not result.ok:  # a call that now fails keeps the old memory, as in ``refresh_memory``
            continue
        writers = frozenset(
            later.action.tool
            for later in view.memory
            if later.step_index > entry.step_index
            and later.ok
            and later.action is not None
            and _kind(task, later.action) is False
        )
        looks.append(
            Look(entry.step_index, entry.action.tool, writers, result.output != entry.observation)
        )
    return Probe("", view.task_id, view.step_index, tuple(looks))


def probe_store(
    store: Store,
    registry: TaskRegistry | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[Probe]:
    """A probe for every step of every clean run and every planted run (whose edit was applied), as the step table has them."""
    registry = registry or core_registry()
    clean = {run.id: run for run in store.runs(JobKind.CLEAN)}
    planted = [run for run in store.runs(JobKind.FAULT) if run.applied]
    cache: dict[tuple[str, int], Probe] = {}
    out: list[Probe] = []
    ordered = [*clean.values(), *planted]
    for done, run in enumerate(ordered):
        fault = store.fault(run.fault_id) if run.fault_id and run.applied else None
        task = registry.get(run.task_id).spec
        for step in range(run.n_steps):
            own = fault is None or run.fork_step is None or step >= run.fork_step
            source = run if own else clean[run.parent_run_id or ""]
            key = (source.id, step)
            if key not in cache:
                view = live_view(store, source.id, step)
                world = store.checkpoint(holder_run(store, source.id, step), step).state
                cache[key] = probe_view(task, view, world)
            out.append(replace(cache[key], run_id=run.id))
        if progress is not None:
            progress(done + 1, len(ordered))
    return out


# -- learning what explains a change -----------------------------------------------------------------------------------------
def learn_links(
    probes: Iterable[Probe],
    ordinary: set[str],
    *,
    min_cases: int = MIN_CASES,
    min_rate: float = MIN_RATE,
) -> dict[str, dict[str, frozenset[str]]]:
    """For each task, which write tools explain a change in a memory made by each read tool, from the runs in ``ordinary``.

    A case is one memory of one run together with one write tool done after it; it counts as changed if the memory had
    changed by any later step of the run."""
    cases: dict[tuple[str, str, str, int, str], bool] = {}
    for probe in probes:
        if probe.run_id not in ordinary:
            continue
        for look in probe.looks:
            for writer in look.writers:
                key = (probe.task_id, probe.run_id, look.tool, look.entry, writer)
                cases[key] = cases.get(key, False) or look.changed
    tally: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0])
    for (task, _run, tool, _entry, writer), did_change in cases.items():
        cell = tally[(task, tool, writer)]
        cell[0] += int(did_change)
        cell[1] += 1
    links: dict[str, dict[str, set[str]]] = {}
    for (task, tool, writer), (changed, total) in sorted(tally.items()):
        if total >= min_cases and changed / total >= min_rate:
            links.setdefault(task, {}).setdefault(tool, set()).add(writer)
    return {
        task: {tool: frozenset(writers) for tool, writers in per.items()}
        for task, per in links.items()
    }


def unexplained(probe: Probe, links: Links) -> int:
    """How many changed memories nothing the agent did since explains."""
    mine = links.get(probe.task_id, {})
    return sum(
        look.changed and not (look.writers & mine.get(look.tool, frozenset()))
        for look in probe.looks
    )


def aware_alarm(probe: Probe, links: Links) -> bool:
    return unexplained(probe, links) > 0


# -- files ---------------------------------------------------------------------------------------------------------------------
def links_to_json(links: Links) -> dict[str, dict[str, list[str]]]:
    return {
        task: {tool: sorted(writers) for tool, writers in sorted(per.items())}
        for task, per in sorted(links.items())
    }


def links_from_json(
    data: Mapping[str, Mapping[str, Iterable[str]]],
) -> dict[str, dict[str, frozenset[str]]]:
    return {
        task: {tool: frozenset(writers) for tool, writers in per.items()}
        for task, per in data.items()
    }


def write_csv(probes: Iterable[Probe], links: Links, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(COLUMNS)
        for p in probes:
            writer.writerow(
                [
                    p.run_id,
                    p.step,
                    int(p.changed > 0),
                    int(aware_alarm(p, links)),
                    p.changed,
                    unexplained(p, links),
                ]
            )


def read_override(path: Path) -> dict[tuple[str, int], bool]:
    """The write-aware verdict at every (run, step) the file names, ready for ``load_inputs(reread_override=...)``."""
    with path.open(newline="", encoding="utf-8") as file:
        return {
            (r["run_id"], int(r["step"])): r["aware_alarm"] == "1" for r in csv.DictReader(file)
        }


def write_links(links: Links, path: Path, extra: Mapping[str, object] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "min_cases": MIN_CASES,
                "min_rate": MIN_RATE,
                **(extra or {}),
                "links": links_to_json(links),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def read_links(path: Path) -> dict[str, dict[str, frozenset[str]]]:
    return links_from_json(json.loads(path.read_text(encoding="utf-8"))["links"])
