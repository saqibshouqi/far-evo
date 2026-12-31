"""Provider-neutral chat request/response models."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import ConfigDict, Field

from far.domain.common import FarModel


class Message(FarModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(FarModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        protected_namespaces=(),
        json_schema_serialization_defaults_required=True,
    )

    model: str
    messages: tuple[Message, ...]
    temperature: float = 0.0
    max_tokens: int = 1024
    seed: int | None = None
    json_mode: bool = False
    # Opaque tracing info (trajectory_id, step_index, task_id). Used by MockProvider; never sent upstream.
    metadata: dict[str, str | int] = Field(default_factory=dict)

    @property
    def request_hash(self) -> str:
        """Stable fingerprint of what the model was asked (for dedup / replay auditing)."""
        payload = {
            "model": self.model,
            "messages": [m.model_dump() for m in self.messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
        }
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


class Usage(FarModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ChatResponse(FarModel):
    text: str
    reasoning_text: str | None = (
        None  # hidden chain-of-thought, kept apart from the agent's "thought"
    )
    model_served: str
    finish_reason: str | None = None
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0  # model time of the successful attempt only
    retry_wait_ms: float = 0.0  # time spent backing off between attempts
    queue_wait_ms: float = 0.0  # time spent waiting for the provider rate limiter
    attempts: int = 1
    cost: float | None = (
        None  # what the provider charged, when it reports it (OpenRouter usage accounting)
    )
    replayed: bool = False  # answered from storage, not by the provider (a fork's replayed step)


class ModelInfo(FarModel):
    id: str
