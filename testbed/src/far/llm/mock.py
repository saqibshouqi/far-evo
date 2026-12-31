"""Deterministic provider for tests, CI and the offline demo: replays each task's reference plan.

The model name selects a behaviour (see :mod:`far.llm.flaky`): ``mock-reference`` (default), ``mock-flaky-<pct>``,
``mock-garbled`` and ``mock-stuck``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Collection, Mapping, Sequence

from far.domain.llm import ChatRequest, ChatResponse, ModelInfo, Usage
from far.domain.trajectory import FINISH_TOOL, ToolCall
from far.llm.errors import TransientError
from far.llm.flaky import (
    GARBAGE_TEXT,
    KNOWN_MODELS,
    REFERENCE_MODEL,
    Defect,
    parse_behaviour,
    perturbed_reply,
    plan_defect,
    reply_text,
)

MOCK_MODEL = REFERENCE_MODEL


class MockProvider:
    """Returns ``plan[step_index]`` for ``metadata['task_id']``.

    Numbering is global (not per run), so it works unchanged when the loop resumes from a checkpoint.
    ``fail_at`` raises a transient error at that step; ``garbage_at`` returns unparseable text.
    ``mutating`` maps task id -> indices of plan steps that change the world (where flaky models inject defects).
    """

    id = "mock"

    def __init__(
        self,
        plans: Mapping[str, Sequence[ToolCall]],
        *,
        mutating: Mapping[str, Sequence[int]] | None = None,
        fail_at: int | None = None,
        garbage_at: Collection[int] = (),
        delay_s: float = 0.0,
    ) -> None:
        self._plans = plans
        self._mutating = mutating or {}
        self._fail_at = fail_at
        self._garbage_at = set(garbage_at)
        self._delay_s = delay_s
        self.calls = 0

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.calls += 1
        if self._delay_s:
            await asyncio.sleep(self._delay_s)
        task_id = str(request.metadata.get("task_id", ""))
        index = int(request.metadata.get("step_index", 0))
        if index == self._fail_at:
            msg = f"mock failure injected at step {index}"
            raise TransientError(msg)
        behaviour = parse_behaviour(request.model)
        plan = self._plans.get(task_id, ())
        if index in self._garbage_at or behaviour.kind == "garbled":
            text = GARBAGE_TEXT
        elif behaviour.kind == "stuck" and plan:
            text = reply_text("Trying the first thing again.", plan[0])
        else:
            defect: Defect | None = None
            if behaviour.kind == "flaky":
                defect = plan_defect(
                    request.seed, task_id, behaviour.rate, self._mutating.get(task_id, ())
                )
            if defect is not None and defect.step == index:
                bad = perturbed_reply(plan, index, defect)
                text = bad if isinstance(bad, str) else reply_text("Doing the next thing.", bad)
            else:
                call = (
                    plan[index]
                    if index < len(plan)
                    else ToolCall(tool=FINISH_TOOL, args={"answer": ""})
                )
                text = reply_text(f"Following the reference plan (step {index}).", call)
        prompt_tokens = sum(len(m.content) for m in request.messages) // 4
        return ChatResponse(
            text=text,
            model_served=request.model if request.model in KNOWN_MODELS else MOCK_MODEL,
            finish_reason="stop",
            usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=len(text) // 4),
        )

    async def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(id=model) for model in KNOWN_MODELS]

    async def aclose(self) -> None:
        return None
