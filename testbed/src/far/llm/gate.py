"""The hook every HTTP attempt of a metered provider passes through (zero-spend policy + usage caps).

It lives in the provider's retry loop, so each *attempt* is checked and counted - a retry is another request against
the free quota. ``before`` may raise :class:`~far.llm.errors.SpendRefused` or
:class:`~far.llm.errors.LiveCapReached`, in which case no HTTP request is made.
"""

from __future__ import annotations

from typing import Protocol

from far.domain.llm import ChatRequest, ChatResponse


class AttemptGate(Protocol):
    async def before(self, provider_id: str, request: ChatRequest) -> None: ...
    async def succeeded(
        self, provider_id: str, request: ChatRequest, response: ChatResponse
    ) -> None: ...
    async def failed(self, provider_id: str, request: ChatRequest, error: Exception) -> None: ...
