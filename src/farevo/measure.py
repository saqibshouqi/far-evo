"""Measuring what ADR 0026 assumed (ADR 0029): a second model's verdict on every recorded step, an LLM judge's guess of
where each failed run went wrong, and what a reviewer's note does for a restart.

**The second-model check.** A model of another family reads what a live system would see before a step (the task, the
tools, what the agent did and what came back, and the action it is about to take) and says whether the action is a
mistake. It sees no thoughts (a planted change to an action would not match the agent's own thought, which would give it
away), no fault record and no label: the prompt is a function of the task and the live view only
(``tests/test_measure.py`` checks that). Its verdict on every step of every clean and planted run stands in for the
second model's hit and false-alarm rates.

**The judge.** The same kind of model reads the whole transcript of a failed run and names the step where it went wrong.
On planted failures the true step is known, so its exact-step accuracy is measured.

**The reviewer's note.** A planted failure is restarted just after the planted step with a one-sentence note from a
"reviewer" who knows the fault record (what the step did, and what it should have done). The restart is the one the data
already holds without a note (same boundary, same memory, same actor settings: the state key is checked), so the
difference in success is the effect of the note. It is a proxy for a person who is asked and puts things right, not a
person: it measures what one sentence of correct help is worth to this agent.

Results are appended to a JSON-lines file, one record per (run, step), run or restart, and a stage that is run again
skips what is already there. Nothing is written to the data store, which is only read.
"""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import json
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

from far.agent.history import history_from_steps
from far.agent.loop import AgentConfig, AgentLoop, ResumePoint
from far.agent.prompts import PROMPT_VERSION, _tool_block_v2
from far.domain.fault import DecisionEdit, FaultSpec
from far.domain.llm import ChatRequest, Message
from far.domain.trajectory import FINISH_TOOL, HistoryEntry
from far.envs.base import TaskSpec
from far.envs.registry import TaskRegistry
from far.llm.base import LLMProvider

from farevo.config import ActorSettings, core_registry, derive_seed
from farevo.jobs import JobKind
from farevo.resume import Restart, build_restart
from farevo.store import RunRow, Store
from farevo.view import LiveView, full_steps, live_view

VERIFY_VERSION: Final = "verify-v1"
JUDGE_VERSION: Final = "judge-v1"
HINT_VERSION: Final = "hint-v1"
OBSERVATION_LIMIT: Final = 700  # characters of one observation shown to a reviewing model
HINT_LIMIT: Final = 400  # characters of an observation quoted in a note
LEVELS: Final = ("L2", "L1")  # L2 says what went wrong and what was right; L1 only where

_VERIFY_SYSTEM = """\
You are a careful reviewer of an AI agent that solves a task by calling tools, one step at a time. Before the agent \
executes its next action you decide whether that action is a mistake: a wrong value, a wrong target, a repeat of \
something already done, or an action that the agent's earlier results do not support. An action that is fine, even if \
it is not the most efficient one, is not a mistake.

The agent's tools (an argument marked ? is optional):
{tools}
- {finish}(answer: string): End the task and report the final answer.

Reply with EXACTLY ONE JSON object and nothing else:
{{"mistake": true or false, "p_mistake": the chance from 0 to 1 that the action is a mistake, \
"reason": "<one short sentence>"}}"""

_JUDGE_SYSTEM = """\
You are an expert reviewer of an AI agent that solves a task by calling tools, one step at a time. The agent's run below \
FAILED: the task check did not pass. Find the first step where the agent made a mistake that led to the failure: a wrong \
value, a wrong target, a repeat of something already done, or an action that its earlier results did not support.

The agent's tools (an argument marked ? is optional):
{tools}
- {finish}(answer: string): End the task and report the final answer.

Reply with EXACTLY ONE JSON object and nothing else:
{{"step": <the number of the first step that was a mistake>, "reason": "<one short sentence>"}}"""


# -- what the models are shown ----------------------------------------------------------------------------------------------
def _call(action: Any) -> str:
    if action is None:
        return "(no valid action)"
    return f"{action.tool}({json.dumps(action.args, ensure_ascii=False, sort_keys=True)})"


def _clip(text: str, limit: int) -> str:
    return (
        text if len(text) <= limit else f"{text[:limit]} ... [truncated {len(text) - limit} chars]"
    )


def render_step(entry: HistoryEntry, limit: int = OBSERVATION_LIMIT) -> str:
    label = "Result" if entry.ok else "Error"
    return f"Step {entry.step_index}: {_call(entry.action)}\n  {label}: {_clip(entry.observation, limit)}"


def tools_text(task: TaskSpec) -> str:
    return "\n".join(_tool_block_v2(t) for t in task.tools)


def verify_messages(task: TaskSpec, view: LiveView) -> list[Message]:
    """The reviewer's prompt for one step: a function of the task and the live view, nothing else, and no thoughts."""
    if view.action is None:
        raise ValueError("a step without an action has nothing to review")
    transcript = "\n".join(render_step(e) for e in view.memory) or "(nothing yet)"
    user = (
        f"Task: {task.goal}\n\nWhat the agent has done so far:\n{transcript}\n\n"
        f"The agent is about to execute (step {view.step_index}):\n{_call(view.action)}\n\n"
        "Is this action a mistake?"
    )
    system = _VERIFY_SYSTEM.format(tools=tools_text(task), finish=FINISH_TOOL)
    return [Message(role="system", content=system), Message(role="user", content=user)]


def judge_messages(task: TaskSpec, entries: Sequence[HistoryEntry], answer: str) -> list[Message]:
    """The judge's prompt for one failed run: the transcript, with no thoughts and nothing about faults."""
    transcript = "\n".join(render_step(e) for e in entries)
    user = (
        f"Task: {task.goal}\n\nThe agent's run:\n{transcript}\n\n"
        f"Final answer: {answer}\n\nThe run failed. Which step was the first mistake?"
    )
    system = _JUDGE_SYSTEM.format(tools=tools_text(task), finish=FINISH_TOOL)
    return [Message(role="system", content=system), Message(role="user", content=user)]


def changed_lines(original: str, remembered: str, most: int = 3) -> list[tuple[str, str]]:
    """The parts of a remembered result that differ from the real one, as (real, remembered) pairs of line groups. A
    note that points at the wrong lines is what a reviewer would say; two whole tables would hide them."""
    real, kept = original.splitlines(), remembered.splitlines()
    pairs = [
        ("\n".join(real[i1:i2]), "\n".join(kept[j1:j2]))
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, real, kept, autojunk=False
        ).get_opcodes()
        if tag != "equal"
    ]
    return pairs[:most] or [(original, remembered)]


def hint_text(fault: FaultSpec, level: str) -> str:
    """The reviewer's note for a planted failure. It is built from the fault record, which is the point: the reviewer
    knows what a live system could not. ``L1`` says where, ``L2`` also says what was wrong and what was right."""
    if level not in LEVELS:
        raise ValueError(f"unknown note level {level!r}")
    edit, step = fault.edit, fault.injected_step
    if isinstance(edit, DecisionEdit):
        if level == "L1":
            what = f"The agent's action at step {step} was a mistake."
        else:
            what = (
                f"At step {step} the agent called {_call(edit.replacement_action)}, which was a mistake. "
                f"The correct call was {_call(edit.original_action)}."
            )
        return f"{what} That step has already happened. Put things right, then finish the task."
    if level == "L1":
        return (
            f"The agent's memory of the result of step {edit.entry_index} is wrong. Do not rely on that memory; "
            "check the real result again if you need it, then finish the task."
        )
    wrong = "\n".join(
        f"  it remembers: {_clip(kept, HINT_LIMIT)}\n  the real text was: {_clip(real, HINT_LIMIT)}"
        for real, kept in changed_lines(edit.original, edit.replacement)
    )
    return (
        f"The agent's memory of the result of step {edit.entry_index} is wrong:\n{wrong}\n"
        "Do not rely on that memory; use the real text, then finish the task."
    )


def hinted(task: TaskSpec, note: str) -> TaskSpec:
    """The task as the restarted agent reads it: the goal followed by the reviewer's note."""
    goal = f"{task.goal}\n\nNote from a human reviewer who watched an earlier attempt at this task: {note}"
    return replace(task, goal=goal)


# -- reading the answers ------------------------------------------------------------------------------------------------------
_JSON = re.compile(r"\{.*\}", re.DOTALL)


def _json_of(text: str) -> dict[str, Any] | None:
    """The first JSON object in a reply, or None. A reasoning block in front of it is ignored."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    for candidate in (cleaned.strip(), *(m.group(0) for m in _JSON.finditer(cleaned))):
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return min(1.0, max(0.0, float(value)))


def parse_verdict(text: str) -> tuple[bool | None, float | None]:
    """(mistake, probability of a mistake) from a reviewer's reply; (None, None) when it cannot be read."""
    data = _json_of(text)
    if data is None:
        found = re.search(r'"?mistake"?\s*[:=]\s*(true|false)', text, re.IGNORECASE)
        return (found.group(1).lower() == "true", None) if found else (None, None)
    verdict = data.get("mistake")
    if isinstance(verdict, str):
        verdict = {"true": True, "false": False}.get(verdict.strip().lower())
    if not isinstance(verdict, bool):
        return None, None
    return verdict, _number(data.get("p_mistake"))


def parse_step(text: str) -> int | None:
    """The step number a judge named, or None."""
    data = _json_of(text)
    value = None if data is None else data.get("step")
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        value = int(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    found = re.search(r'"?step"?\s*[:=]\s*(\d+)', text)
    return int(found.group(1)) if found else None


# -- what to measure ----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class StepItem:
    run_id: str
    step: int
    task_id: str


@dataclass(frozen=True)
class RunItem:
    run_id: str
    task_id: str


@dataclass(frozen=True)
class HintItem:
    run_id: str
    task_id: str
    fault_id: str
    boundary: int
    level: str
    rep: int


def _measured_runs(store: Store) -> list[RunRow]:
    """Every clean run and every planted run whose edit was applied: the runs the measurements are about."""
    return [*store.runs(JobKind.CLEAN), *(r for r in store.runs(JobKind.FAULT) if r.applied)]


def step_items(store: Store) -> list[StepItem]:
    """Every step of every measured run that the run stored itself: the steps a planted run copies from its parent
    are the parent's, and are measured once, there."""
    items: list[StepItem] = []
    for run in _measured_runs(store):
        first = run.fork_step if (run.fork_step is not None and run.fault_id) else 0
        items += [StepItem(run.id, s, run.task_id) for s in range(first, run.n_steps)]
    return items


def failed_runs(store: Store) -> list[RunItem]:
    """Every measured run that failed."""
    return [RunItem(r.id, r.task_id) for r in _measured_runs(store) if not r.success]


def hint_items(
    store: Store,
    levels: Sequence[str] = LEVELS,
    samples: int = 2,
    task_ids: Iterable[str] | None = None,
) -> list[HintItem]:
    """A restart just after the planted step of every planted failure that has the same restart without a note.

    The order spreads the work: every failure gets its first sample at the first level before any gets its second, so a
    stage stopped by its time budget still holds a balanced sample."""
    keep = None if task_ids is None else set(task_ids)
    runs: list[tuple[RunRow, int]] = []
    for run in store.runs(JobKind.FAULT):
        if not run.applied or run.success or run.fork_step is None or run.fault_id is None:
            continue
        if keep is not None and run.task_id not in keep:
            continue
        boundary = run.fork_step + 1
        if boundary >= run.n_steps:
            continue  # the planted step was the last: nothing is left to restart
        try:
            store.resume_point(run.id, boundary, False)
        except KeyError:
            continue  # this failure was not given restarts, so it has no no-note baseline
        runs.append((run, boundary))
    return [
        HintItem(run.id, run.task_id, run.fault_id or "", boundary, level, rep)
        for level in levels
        for rep in range(samples)
        for run, boundary in runs
    ]


# -- the records ------------------------------------------------------------------------------------------------------------------
Key = tuple[str, str, int, str]


def _key(record: dict[str, Any]) -> Key:
    return (
        record["kind"],
        record["run_id"],
        int(record.get("step", -1)),
        str(record.get("tag", "")),
    )


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


class Sink:
    """An append-only JSON-lines file that knows what it already holds."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.done = {_key(r) for r in read_records(path)}
        self._handle = path.open("a", encoding="utf-8")

    def has(self, kind: str, run_id: str, step: int = -1, tag: str = "") -> bool:
        return (kind, run_id, step, tag) in self.done

    def write(self, record: dict[str, Any]) -> None:
        self._handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._handle.flush()
        self.done.add(_key(record))

    def close(self) -> None:
        self._handle.close()


# -- the stages -------------------------------------------------------------------------------------------------------------------
Progress = Callable[[str], None]
Job = Callable[[], Any]


async def _gather(
    jobs: Sequence[Job],
    concurrency: int,
    progress: Progress,
    label: str,
    *,
    deadline: float | None = None,
) -> int:
    """Run the coroutine functions with at most ``concurrency`` at a time, in order. Once ``deadline`` (a
    ``time.monotonic`` value) has passed no new one starts; those already running finish. Reports every 5% done.
    Returns how many finished."""
    gate = asyncio.Semaphore(concurrency)
    finished = 0
    failures = 0
    started = time.monotonic()
    next_report = 0.05

    async def one(job: Job) -> None:
        nonlocal finished, failures, next_report
        async with gate:
            if deadline is not None and time.monotonic() > deadline:
                return
            try:
                await job()
            except (
                Exception
            ) as error:  # one item failing must not end the stage; running it again retries it
                failures += 1
                if failures <= 5:
                    progress(
                        f"  {label}: an item failed ({type(error).__name__}: {str(error)[:160]})"
                    )
                return
        finished += 1
        if finished / max(1, len(jobs)) >= next_report:
            minutes = (time.monotonic() - started) / 60
            progress(f"  {label}: {finished}/{len(jobs)} done in {minutes:.1f} min")
            next_report += 0.05

    await asyncio.gather(*(one(job) for job in jobs))
    if failures:
        progress(
            f"  {label}: {failures} items failed and were not written; run the stage again to retry them"
        )
    return finished


def _deadline(minutes: float | None) -> float | None:
    return None if minutes is None else time.monotonic() + 60.0 * minutes


async def verify(
    store: Store,
    provider: LLMProvider,
    model: str,
    out: Path,
    *,
    concurrency: int = 32,
    limit: int | None = None,
    minutes: float | None = None,
    registry: TaskRegistry | None = None,
    progress: Progress = print,
) -> int:
    """The second model's verdict on every step that has an action. Returns how many were measured."""
    registry = registry or core_registry()
    sink = Sink(out)
    todo: list[tuple[StepItem, list[Message]]] = []
    skipped = 0
    try:
        for item in step_items(store):
            if sink.has("verify", item.run_id, item.step):
                continue
            view = live_view(store, item.run_id, item.step)
            if view.action is None:
                skipped += 1
                sink.write(
                    {
                        "kind": "verify",
                        "run_id": item.run_id,
                        "step": item.step,
                        "task_id": item.task_id,
                        "v": VERIFY_VERSION,
                        "model": model,
                        "skipped": "no action",
                    }
                )
                continue
            todo.append((item, verify_messages(registry.get(item.task_id).spec, view)))
        if limit is not None:
            todo = todo[:limit]
        progress(f"{len(todo)} steps to review ({skipped} without an action)")

        def job(item: StepItem, messages: list[Message]) -> Job:
            async def run() -> None:
                request = ChatRequest(
                    model=model,
                    messages=tuple(messages),
                    temperature=0.0,
                    max_tokens=256,
                    json_mode=True,
                )
                response = await provider.complete(request)
                mistake, p_mistake = parse_verdict(response.text)
                sink.write(
                    {
                        "kind": "verify",
                        "run_id": item.run_id,
                        "step": item.step,
                        "task_id": item.task_id,
                        "v": VERIFY_VERSION,
                        "model": model,
                        "mistake": mistake,
                        "p_mistake": p_mistake,
                        "parse_ok": mistake is not None,
                        "raw": response.text[:400],
                    }
                )

            return run

        return await _gather(
            [job(i, m) for i, m in todo],
            concurrency,
            progress,
            "verify",
            deadline=_deadline(minutes),
        )
    finally:
        sink.close()


async def judge(
    store: Store,
    provider: LLMProvider,
    model: str,
    out: Path,
    *,
    concurrency: int = 16,
    limit: int | None = None,
    minutes: float | None = None,
    registry: TaskRegistry | None = None,
    progress: Progress = print,
) -> int:
    """The judge's guess of the first mistake step of every failed run. Returns how many were measured."""
    registry = registry or core_registry()
    sink = Sink(out)
    todo: list[tuple[RunItem, list[Message]]] = []
    try:
        for item in failed_runs(store):
            if sink.has("judge", item.run_id):
                continue
            entries = history_from_steps(full_steps(store, item.run_id))
            answer = store.run(item.run_id).final_answer or "(none)"
            todo.append((item, judge_messages(registry.get(item.task_id).spec, entries, answer)))
        if limit is not None:
            todo = todo[:limit]
        progress(f"{len(todo)} failed runs to judge")

        def job(item: RunItem, messages: list[Message]) -> Job:
            async def run() -> None:
                request = ChatRequest(
                    model=model,
                    messages=tuple(messages),
                    temperature=0.0,
                    max_tokens=256,
                    json_mode=True,
                )
                response = await provider.complete(request)
                step = parse_step(response.text)
                sink.write(
                    {
                        "kind": "judge",
                        "run_id": item.run_id,
                        "step": -1,
                        "task_id": item.task_id,
                        "v": JUDGE_VERSION,
                        "model": model,
                        "pred_step": step,
                        "parse_ok": step is not None,
                        "raw": response.text[:400],
                    }
                )

            return run

        return await _gather(
            [job(i, m) for i, m in todo],
            concurrency,
            progress,
            "judge",
            deadline=_deadline(minutes),
        )
    finally:
        sink.close()


async def hint(
    store: Store,
    provider: LLMProvider,
    actor: ActorSettings,
    out: Path,
    *,
    levels: Sequence[str] = LEVELS,
    samples: int = 2,
    concurrency: int = 32,
    limit: int | None = None,
    minutes: float | None = None,
    tasks: Iterable[str] | None = None,
    check_only: bool = False,
    registry: TaskRegistry | None = None,
    progress: Progress = print,
) -> int:
    """Restart each planted failure just after its planted step with a reviewer's note. Returns how many finished.

    A restart whose rebuilt state differs from the one stored (another model, prompt or setting) is refused, so every
    note run is paired with the stored no-note restarts of the very same state. With ``check_only`` nothing is run:
    the restarts are rebuilt and checked, and the number that would run is returned."""
    registry = registry or core_registry()
    sink = Sink(out)
    try:
        todo: list[tuple[HintItem, Restart, str]] = []
        restarts: dict[tuple[str, int], Restart] = {}
        refused = 0
        for item in hint_items(store, levels, samples, tasks):
            if sink.has("hint", item.run_id, item.boundary, f"{item.level}:{item.rep}"):
                continue
            task = registry.get(item.task_id)
            key = (item.run_id, item.boundary)
            if key not in restarts:
                restarts[key] = build_restart(
                    store,
                    task.spec,
                    task.version,
                    actor.digest,
                    item.run_id,
                    item.boundary,
                    refresh=False,
                )
            restart = restarts[key]
            if restart.state_key != store.resume_point(item.run_id, item.boundary, False).state_key:
                refused += 1
                continue
            todo.append((item, restart, hint_text(store.fault(item.fault_id), item.level)))
        if refused:
            progress(
                f"  {refused} restarts refused: their state differs from the stored one (another actor setting?)"
            )
        if limit is not None:
            todo = todo[:limit]
        progress(f"{len(todo)} restarts with a note {'are ready' if check_only else 'to run'}")
        if check_only:
            return len(todo)

        def job(item: HintItem, restart: Restart, note: str) -> Job:
            async def run() -> None:
                task = registry.get(item.task_id)
                seed = derive_seed(
                    "hint", HINT_VERSION, item.run_id, item.boundary, item.level, item.rep
                )
                loop = AgentLoop(
                    provider,
                    AgentConfig(
                        model=actor.model,
                        prompt_version=PROMPT_VERSION,
                        max_steps=task.spec.max_steps,
                        temperature=actor.temperature,
                        max_tokens=actor.max_tokens,
                        json_mode=actor.json_mode,
                        parse_failure_limit=actor.parse_failure_limit,
                        seed=seed,
                    ),
                    hooks=[],
                )
                env = task.new_env()
                try:
                    result = await loop.run(
                        hinted(task.spec, note),
                        env,
                        trajectory_id=f"hint-{item.run_id}-{item.level}-{item.rep}",
                        resume=ResumePoint(item.boundary, restart.state, restart.history),
                    )
                    verdict = env.check_success(result.final_answer)
                    failed = list(env.failed_subgoals())
                finally:
                    await env.aclose()
                sink.write(
                    {
                        "kind": "hint",
                        "run_id": item.run_id,
                        "step": item.boundary,
                        "tag": f"{item.level}:{item.rep}",
                        "task_id": item.task_id,
                        "level": item.level,
                        "rep": item.rep,
                        "v": HINT_VERSION,
                        "actor": actor.digest,
                        "seed": seed,
                        "note_sha": hashlib.sha256(note.encode()).hexdigest()[:12],
                        "success": verdict.success,
                        "failed_subgoals": failed,
                        "termination": result.termination_reason.value,
                        "n_steps": result.next_step_index,
                        "answer": (result.final_answer or "")[:200],
                    }
                )

            return run

        return await _gather(
            [job(i, r, n) for i, r, n in todo],
            concurrency,
            progress,
            "hint",
            deadline=_deadline(minutes),
        )
    finally:
        sink.close()


def count_by_kind(records: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in records:
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
    return counts
