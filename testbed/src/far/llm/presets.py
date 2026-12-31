"""Provider presets. Groq, Gemini and Mock are live-tested; OpenRouter/Ollama are config only."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ProviderPreset:
    id: str
    base_url: str
    requires_key: bool = True
    supports_json_mode: bool = True
    supports_seed: bool = True
    default_rpm: int | None = None  # free-tier requests/minute (override via PROVIDER_RPM__<ID>)
    default_concurrency: int = 2
    extra_body: dict[str, Any] = field(default_factory=dict)


PRESETS: dict[str, ProviderPreset] = {
    "groq": ProviderPreset(
        id="groq",
        base_url="https://api.groq.com/openai/v1",
        default_rpm=30,
    ),
    "gemini": ProviderPreset(
        id="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        supports_seed=False,
        default_rpm=10,
    ),
    "openrouter": ProviderPreset(
        id="openrouter",
        base_url="https://openrouter.ai/api/v1",
        default_rpm=20,
        # OpenRouter may silently route to another upstream: pin the requested model. Usage accounting makes every
        # response report what it cost, which the zero-spend gate asserts to be 0.
        extra_body={"provider": {"allow_fallbacks": False}, "usage": {"include": True}},
    ),
    # Cohere's OpenAI-compatible endpoint (docs.cohere.com/docs/compatibility-api, read 14 Nov 2026). It documents
    # temperature, max_tokens, seed and stop as supported; its JSON mode needs a schema, so the plain flag is off and
    # callers read JSON out of the text. The trial key allows 20 requests/minute and 1,000 calls/month.
    "cohere": ProviderPreset(
        id="cohere",
        base_url="https://api.cohere.ai/compatibility/v1",
        supports_json_mode=False,
        default_rpm=20,
        default_concurrency=1,
    ),
    "ollama": ProviderPreset(
        id="ollama",
        base_url="http://127.0.0.1:11434/v1",  # overridden by OLLAMA_BASE_URL
        requires_key=False,
        default_concurrency=1,
    ),
}
