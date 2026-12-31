"""LLM error taxonomy. Only ``retryable`` errors are retried; nothing ever falls back to another model."""

from __future__ import annotations


class LLMError(Exception):
    retryable = False


class RateLimitError(LLMError):
    retryable = True

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class QuotaExhausted(LLMError):
    """Daily/long-horizon quota is gone: pause the worker, do not burn retries."""


class LiveCapReached(QuotaExhausted):
    """The configured live-call cap (total or per day) is used up: refused before any HTTP request."""


class SpendRefused(LLMError):
    """The zero-spend policy refused the call before any HTTP request (model not provably free, or halted)."""


class SpendViolation(SpendRefused):
    """A provider reported a non-zero cost. The platform halts every paid-capable provider until a human resets it."""


class TransientError(LLMError):
    """5xx, timeouts, connection resets."""

    retryable = True


class AuthError(LLMError):
    pass


class BadRequestError(LLMError):
    """The provider rejected the request (4xx other than auth/quota/not-found)."""


class ContextOverflowError(BadRequestError):
    """The prompt is too large to serve. An *agent* failure (long-horizon context exhaustion), not infra.

    ``tier_limited`` separates "this provider tier cannot serve a prompt this large" (e.g. Groq's 413
    'Request too large ... tokens per minute') from the model's own context window; analysis reports both
    and a tier-limited run invalidates a campaign (the measurement would be about the tier, not the model).
    """

    def __init__(self, message: str, *, tier_limited: bool = False) -> None:
        super().__init__(message)
        self.tier_limited = tier_limited


class ModelNotFoundError(LLMError):
    pass


class MalformedResponseError(LLMError):
    pass


class ProviderConfigError(Exception):
    """Unknown provider id, or provider without credentials."""
