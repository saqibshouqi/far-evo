"""The model clients: an OpenAI-compatible server on this machine, or study 1's mock model for offline runs.

Zero spend is enforced here: any server address that is not this machine is refused before a request is made, and no
API key is ever sent.
"""

from __future__ import annotations

from urllib.parse import urlsplit

import httpx
from far.domain.llm import ChatRequest, ChatResponse
from far.envs.registry import TaskRegistry
from far.llm.clock import SystemClock
from far.llm.limiter import ProviderLimiter
from far.llm.mock import MockProvider
from far.llm.openai_compat import OpenAICompatibleProvider
from far.llm.presets import ProviderPreset
from far.llm.retry import RetryPolicy

from farevo.config import ActorSettings

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class NotLocalEndpoint(ValueError):
    """The address is not on this machine; refused to keep spending at zero."""


def require_local(base_url: str) -> str:
    parts = urlsplit(base_url)
    if parts.scheme not in {"http", "https"} or parts.hostname not in _LOCAL_HOSTS:
        msg = f"only a model server on this machine is allowed (got {base_url!r})"
        raise NotLocalEndpoint(msg)
    return base_url.rstrip("/")


CUT_OFF_NOTE = "(no answer: the reasoning ran out of room before an action was given)"


def drop_unfinished_reasoning(response: ChatResponse) -> ChatResponse:
    """A reply cut off while the model was still thinking holds no answer.

    Study 1's splitter removes only closed ``<think>`` blocks, so without this the half-finished reasoning would be
    searched for an action and then kept in the agent's memory.
    """
    start = response.text.lower().find("<think>")
    if start == -1:
        return response
    answer = response.text[:start].strip()
    return response.model_copy(
        update={
            "text": answer or CUT_OFF_NOTE,
            "reasoning_text": response.text[start + len("<think>") :].strip(),
        }
    )


class _ThinkingProvider(OpenAICompatibleProvider):
    async def complete(self, request: ChatRequest) -> ChatResponse:
        return drop_unfinished_reasoning(await super().complete(request))


def local_provider(
    base_url: str,
    actor: ActorSettings,
    *,
    concurrency: int,
    timeout_s: float = 1800.0,  # a long reasoning reply can take 15 minutes on a T4
    transport: httpx.AsyncBaseTransport | None = None,
) -> OpenAICompatibleProvider:
    """A client for a local vLLM (or any OpenAI-compatible) server."""
    url = require_local(base_url)
    preset = ProviderPreset(
        id="local",
        base_url=url,
        requires_key=False,
        supports_json_mode=True,
        supports_seed=True,
        default_concurrency=concurrency,
        extra_body={"chat_template_kwargs": {"enable_thinking": actor.thinking}},
    )
    client = httpx.AsyncClient(
        base_url=url + "/",
        timeout=httpx.Timeout(timeout_s, connect=30.0),
        limits=httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency),
        trust_env=False,  # never send local requests through a proxy
        transport=transport,
    )
    kind = _ThinkingProvider if actor.thinking else OpenAICompatibleProvider
    return kind(
        preset,
        api_key=None,
        limiter=ProviderLimiter(rpm=None, max_concurrency=concurrency, clock=SystemClock()),
        retry=RetryPolicy(max_attempts=4, base_delay=2.0, max_delay=30.0),
        client=client,
    )


def mock_provider(registry: TaskRegistry) -> MockProvider:
    """Study 1's deterministic mock: the model name picks the behaviour (``mock-reference``, ``mock-flaky-30``)."""
    tasks = registry.all()
    return MockProvider(
        {t.spec.id: t.spec.reference_plan for t in tasks},
        mutating={t.spec.id: t.spec.mutating_steps() for t in tasks},
        # Like a server call, each answer yields to the event loop, so stops and time budgets work offline too.
        delay_s=1e-9,
    )


async def server_alive(base_url: str, *, timeout_s: float = 10.0) -> bool:
    """Whether the local server answers its model list."""
    url = require_local(base_url)
    try:
        async with httpx.AsyncClient(timeout=timeout_s, trust_env=False) as client:
            response = await client.get(f"{url}/models")
    except httpx.HTTPError:
        return False
    return response.status_code == 200
