"""One provider for every OpenAI-compatible chat endpoint (Groq, Gemini, OpenRouter, Ollama)."""

from __future__ import annotations

import random
import re
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from far.domain.llm import ChatRequest, ChatResponse, ModelInfo, Usage
from far.llm.base import split_think
from far.llm.clock import Clock, SystemClock
from far.llm.errors import (
    AuthError,
    BadRequestError,
    ContextOverflowError,
    MalformedResponseError,
    ModelNotFoundError,
    QuotaExhausted,
    RateLimitError,
    TransientError,
)
from far.llm.gate import AttemptGate
from far.llm.limiter import ProviderLimiter
from far.llm.policy import is_zero_priced
from far.llm.presets import ProviderPreset
from far.llm.retry import RetryPolicy, call_with_retry

# Daily quotas: Groq says "per day"/TPD/RPD; Gemini's quota ids are CamelCase (...PerDayPerProjectPerModel-FreeTier).
_DAILY_QUOTA = re.compile(r"per[ _]?day|daily|\bTPD\b|\bRPD\b", re.IGNORECASE)
# Gemini puts the retry hint in the body (RetryInfo.retryDelay) rather than in a Retry-After header.
_RETRY_DELAY = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')
_CONTEXT_OVERFLOW = re.compile(
    r"context[_ ]length|maximum context|context window|reduce the length|too many tokens|"
    r"exceeds the maximum number of tokens|input token count|prompt is too long|request too large",
    re.IGNORECASE,
)
_TIER_LIMIT = re.compile(r"tokens per minute|\bTPM\b|request too large|service tier", re.IGNORECASE)
# Error bodies are kept in the stored error, bounded and without anything that looks like a credential.
_ERROR_BODY_CHARS = 600
_CREDENTIALS = re.compile(
    r"AIza[0-9A-Za-z_\-]{20,}|gsk_[0-9A-Za-z]{20,}|\bsk-[0-9A-Za-z_\-]{20,}|(?i:key=)[^&\s\"']+"
)
# Gemini's 429 text names the quota metric and its limit; the violation carries the quota id.
_QUOTA_LIMIT = re.compile(
    r"quota exceeded for metric:\s*([^,\s]+),\s*limit:\s*(\d+)", re.IGNORECASE
)
_QUOTA_ID = re.compile(r'"quotaId"\s*:\s*"([^"]+)"')


def parse_retry_after(value: str | None) -> float | None:
    """Retry-After is either delay-seconds or an HTTP date."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def parse_retry_delay_body(text: str) -> float | None:
    """Seconds from a Gemini-style ``"retryDelay": "34s"`` in an error body."""
    match = _RETRY_DELAY.search(text)
    return float(match.group(1)) if match else None


def bounded_error_body(text: str, secret: str | None = None) -> str:
    """A bounded copy of an error body with credential-shaped strings, and the provider's own key, replaced."""
    redacted = _CREDENTIALS.sub(
        "[redacted]", text.replace(secret, "[redacted]") if secret else text
    )
    if len(redacted) <= _ERROR_BODY_CHARS:
        return redacted
    return redacted[:_ERROR_BODY_CHARS] + "..."


def quota_facts(text: str) -> str:
    """The quota metric, limit and id that a 429 body names, or ``""`` when it names none."""
    facts: list[str] = []
    if match := _QUOTA_LIMIT.search(text):
        facts.append(f"metric={match.group(1)} limit={match.group(2)}")
    if match := _QUOTA_ID.search(text):
        facts.append(f"id={match.group(1)}")
    return f" [{' '.join(facts)}]" if facts else ""


class OpenAICompatibleProvider:
    def __init__(
        self,
        preset: ProviderPreset,
        *,
        api_key: str | None,
        base_url: str | None = None,
        limiter: ProviderLimiter,
        retry: RetryPolicy | None = None,
        clock: Clock | None = None,
        client: httpx.AsyncClient | None = None,
        rng: random.Random | None = None,
        timeout_s: float = 120.0,
        gate: AttemptGate | None = None,
    ) -> None:
        self.id = preset.id
        self._secret = api_key  # only ever used to scrub it out of error text
        self._gate = gate
        self._preset = preset
        self._limiter = limiter
        self._retry = retry or RetryPolicy()
        self._clock = clock or SystemClock()
        self._rng = rng or random.Random()
        self.rate_limit: dict[
            str, str
        ] = {}  # latest x-ratelimit-* headers (what the provider says is left)
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.AsyncClient(
            base_url=(base_url or preset.base_url).rstrip("/") + "/",
            headers=headers,
            timeout=httpx.Timeout(timeout_s, connect=10.0),
        )

    # -- public API ----------------------------------------------------------------------------
    async def complete(self, request: ChatRequest) -> ChatResponse:
        queue_wait = 0.0

        async def attempt() -> ChatResponse:
            nonlocal queue_wait
            async with self._limiter.slot() as waited:
                queue_wait += waited
                if self._gate is not None:
                    await self._gate.before(
                        self.id, request
                    )  # may refuse: no HTTP request is made then
                try:
                    response = await self._post_once(request)
                except Exception as exc:
                    if self._gate is not None:
                        await self._gate.failed(self.id, request, exc)
                    raise
                if self._gate is not None:
                    await self._gate.succeeded(self.id, request, response)
                return response

        response, attempts, retry_wait_ms = await call_with_retry(
            attempt, policy=self._retry, clock=self._clock, rng=self._rng
        )
        return response.model_copy(
            update={
                "attempts": attempts,
                "retry_wait_ms": retry_wait_ms,
                "queue_wait_ms": queue_wait * 1000,
            }
        )

    async def list_models(self) -> list[ModelInfo]:
        try:
            resp = await self._client.get("models")
        except httpx.HTTPError as exc:
            raise TransientError(f"{self.id}: {exc!r}") from exc
        self._raise_for_status(resp)
        try:
            ids = [str(m["id"]).removeprefix("models/") for m in resp.json()["data"]]
        except (KeyError, TypeError, ValueError) as exc:
            raise MalformedResponseError(f"{self.id}: unexpected /models payload") from exc
        return [ModelInfo(id=i) for i in sorted(ids)]

    async def zero_cost_models(self) -> frozenset[str]:
        """Ids of the models this provider lists at a price of exactly 0 (OpenRouter publishes prices in /models)."""
        try:
            resp = await self._client.get("models")
        except httpx.HTTPError as exc:
            raise TransientError(f"{self.id}: {exc!r}") from exc
        self._raise_for_status(resp)
        try:
            return frozenset(
                str(m["id"]) for m in resp.json()["data"] if is_zero_priced(m.get("pricing") or {})
            )
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise MalformedResponseError(f"{self.id}: unexpected /models payload") from exc

    async def aclose(self) -> None:
        await self._client.aclose()

    # -- internals -----------------------------------------------------------------------------
    def _body(self, request: ChatRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": request.model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            **self._preset.extra_body,
        }
        if request.seed is not None and self._preset.supports_seed:
            body["seed"] = request.seed
        if request.json_mode and self._preset.supports_json_mode:
            body["response_format"] = {"type": "json_object"}
        return body

    async def _post_once(self, request: ChatRequest) -> ChatResponse:
        started = time.perf_counter()
        try:
            resp = await self._client.post("chat/completions", json=self._body(request))
        except httpx.HTTPError as exc:  # timeouts, connection resets, DNS...
            raise TransientError(f"{self.id}: {type(exc).__name__}: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000
        self.rate_limit = {
            k.lower(): v for k, v in resp.headers.items() if k.lower().startswith("x-ratelimit-")
        }
        self._raise_for_status(resp)
        return self._parse(resp, request, latency_ms)

    def _raise_for_status(self, resp: httpx.Response) -> None:
        status = resp.status_code
        if status < 400:
            return
        detail = bounded_error_body(resp.text, self._secret)
        if status in {400, 413} and (status == 413 or _CONTEXT_OVERFLOW.search(resp.text)):
            raise ContextOverflowError(
                f"{self.id}: prompt too large ({status}): {detail}",
                tier_limited=status == 413 or bool(_TIER_LIMIT.search(resp.text)),
            )
        if status == 429:
            retry_after = parse_retry_after(resp.headers.get("retry-after"))
            if retry_after is None:
                retry_after = parse_retry_delay_body(resp.text)
            facts = quota_facts(resp.text)
            if _DAILY_QUOTA.search(resp.text) or (
                retry_after is not None and retry_after > self._retry.max_retry_after
            ):
                raise QuotaExhausted(f"{self.id}: quota exhausted{facts}: {detail}")
            if retry_after is not None:
                self._limiter.block_for(retry_after)  # shared cooldown for every concurrent run
            raise RateLimitError(f"{self.id}: rate limited: {detail}", retry_after)
        if status in {401, 403}:
            raise AuthError(f"{self.id}: authentication failed ({status}): {detail}")
        if status == 404:
            raise ModelNotFoundError(f"{self.id}: not found: {detail}")
        if status >= 500 or status in {408, 409}:
            raise TransientError(f"{self.id}: server error {status}: {detail}")
        raise BadRequestError(f"{self.id}: bad request ({status}): {detail}")

    def _parse(self, resp: httpx.Response, request: ChatRequest, latency_ms: float) -> ChatResponse:
        try:
            data = resp.json()
            choice = data["choices"][0]
            message = choice["message"]
            content: str = message.get("content") or ""
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            raise MalformedResponseError(f"{self.id}: unexpected completion payload") from exc
        text, think = split_think(content)
        reasoning = message.get("reasoning") or message.get("reasoning_content") or think
        usage = data.get("usage") or {}
        return ChatResponse(
            text=text,
            reasoning_text=reasoning,
            model_served=str(data.get("model") or request.model),
            finish_reason=choice.get("finish_reason"),
            usage=Usage(
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
            ),
            latency_ms=latency_ms,
            cost=float(usage["cost"]) if isinstance(usage.get("cost"), int | float) else None,
        )
