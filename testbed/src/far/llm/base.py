"""The provider contract plus small shared helpers."""

from __future__ import annotations

import re
from typing import Protocol

from far.domain.llm import ChatRequest, ChatResponse, ModelInfo

_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


class LLMProvider(Protocol):
    id: str

    async def complete(self, request: ChatRequest) -> ChatResponse: ...

    async def list_models(self) -> list[ModelInfo]: ...

    async def aclose(self) -> None: ...


def split_think(text: str) -> tuple[str, str | None]:
    """Separate hidden ``<think>`` reasoning from the answer so "thought" keeps one meaning."""
    reasoning = "\n".join(m.strip() for m in _THINK.findall(text)) or None
    return _THINK.sub("", text).strip(), reasoning
