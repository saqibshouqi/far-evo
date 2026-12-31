"""Replays one stored model reply, so a fork's first step is exactly the decision its parent made.

A fault fork starts at step ``k`` of a clean parent. The fault is defined against the parent's reply at ``k``, so the
fork must see the parent's prompt there, unchanged; ``ReplayFirstReply`` checks that and answers the step from storage.
Every other request goes to the real provider, so a replayed step costs no live call and writes no ledger row.
"""

from __future__ import annotations

from dataclasses import dataclass

from far.domain.llm import ChatRequest, ChatResponse, Message, ModelInfo, Usage
from far.domain.trajectory import LlmCallRecord, StepRecord
from far.llm.base import LLMProvider


class ForkPrefixDiverged(Exception):
    """The fork's prompt at its first step is not the parent's, so it would not continue the parent. Not retryable."""


@dataclass(frozen=True)
class StoredReply:
    """What the parent said at one step, and the prompt it said it to."""

    step_index: int
    text: str
    reasoning_text: str | None
    messages: tuple[Message, ...]
    model_served: str
    finish_reason: str | None

    @classmethod
    def from_records(cls, step: StepRecord, call: LlmCallRecord) -> StoredReply:
        if step.step_index != call.step_index:
            msg = f"step {step.step_index} and its LLM call (step {call.step_index}) do not belong together"
            raise ValueError(msg)
        return cls(
            step_index=step.step_index,
            text=call.response_text,
            reasoning_text=call.reasoning_text,
            messages=tuple(call.messages),
            model_served=step.llm.model_served,
            finish_reason=step.llm.finish_reason,
        )


class ReplayFirstReply:
    """An ``LLMProvider`` that answers one stored step, once. Every other request is passed to ``inner``."""

    def __init__(self, inner: LLMProvider, stored: StoredReply) -> None:
        self._inner = inner
        self._stored = stored
        self._spent = False
        self.id = inner.id

    async def complete(self, request: ChatRequest) -> ChatResponse:
        if self._spent or request.metadata.get("step_index") != self._stored.step_index:
            return await self._inner.complete(request)
        if request.messages != self._stored.messages:
            msg = f"step {self._stored.step_index}: the fork's prompt differs from the parent's"
            raise ForkPrefixDiverged(msg)
        self._spent = True
        return ChatResponse(
            text=self._stored.text,
            reasoning_text=self._stored.reasoning_text,
            model_served=self._stored.model_served,
            finish_reason=self._stored.finish_reason,
            usage=Usage(),
            attempts=0,
            replayed=True,
        )

    async def list_models(self) -> list[ModelInfo]:
        return await self._inner.list_models()

    async def aclose(self) -> None:
        """The provider registry owns the real provider, so closing the replay closes nothing."""
