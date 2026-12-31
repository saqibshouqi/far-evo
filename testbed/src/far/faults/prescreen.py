"""Open-loop pre-screen: does a decision fault change the task's own check, and does the environment accept it?

The parent's actions are replayed in a fresh copy of the task, with the edit applied at its step. No model is called, so a
screen costs nothing. The later actions stay the parent's. That is an approximation: a real fork's model may react
differently, and the labeler records what actually happened.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from far.domain.trajectory import FINISH_TOOL, StepRecord, ToolCall
from far.envs.base import TaskSpec
from far.envs.world import DictWorldEnv


@dataclass(frozen=True)
class Screen:
    potent: bool  # the task's own check fails after the edit
    accepted: bool  # the environment accepted the injected call (silent); False means it refused it (loud)


def screen(
    task: TaskSpec, steps: Sequence[StepRecord], index: int, replacement: ToolCall
) -> Screen:
    env = DictWorldEnv(task)
    answer: str | None = None
    accepted = True
    for position, step in enumerate(steps):
        action = step.executed_action
        if action is None:
            continue
        if position == index:
            action = replacement
        if action.tool == FINISH_TOOL:
            answer = str(action.args.get("answer", ""))
            continue
        result = env.step_sync(action)
        if position == index:
            accepted = result.ok
    return Screen(potent=not env.check_success(answer).success, accepted=accepted)
