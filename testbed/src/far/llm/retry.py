"""Retry with full-jitter exponential backoff, honouring Retry-After."""

from __future__ import annotations

import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from far.llm.clock import Clock
from far.llm.errors import LLMError, RateLimitError


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 5
    base_delay: float = 1.0
    max_delay: float = 30.0
    max_retry_after: float = 90.0  # a longer Retry-After is treated as quota exhaustion


async def call_with_retry[T](
    operation: Callable[[], Awaitable[T]],
    *,
    policy: RetryPolicy,
    clock: Clock,
    rng: random.Random,
) -> tuple[T, int, float]:
    """Run ``operation``; returns ``(result, attempts, retry_wait_ms)``."""
    waited = 0.0
    attempt = 0
    while True:
        attempt += 1
        try:
            return await operation(), attempt, waited * 1000
        except LLMError as exc:
            if not exc.retryable or attempt >= policy.max_attempts:
                raise
            retry_after = exc.retry_after if isinstance(exc, RateLimitError) else None
            if retry_after is not None:
                delay = retry_after
            else:
                delay = rng.uniform(
                    0, min(policy.max_delay, policy.base_delay * 2 ** (attempt - 1))
                )
            await clock.sleep(delay)
            waited += delay
