"""Per-provider limiter: max parallel calls + evenly paced requests/minute + shared 429 cooldown."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from far.llm.clock import Clock


class ProviderLimiter:
    """One instance per provider, shared by every concurrent run on that provider.

    Pacing (one request every ``60/rpm`` s) is a stricter, burst-free cousin of a token bucket and is
    what free tiers actually enforce. ``block_for`` implements the shared cooldown after a 429.
    """

    def __init__(self, *, rpm: int | None, max_concurrency: int, clock: Clock) -> None:
        self._clock = clock
        self._interval = 60.0 / rpm if rpm else 0.0
        self._sem = asyncio.Semaphore(max_concurrency)
        self._lock = asyncio.Lock()
        self._next_slot = 0.0
        self._blocked_until = 0.0

    def block_for(self, seconds: float) -> None:
        self._blocked_until = max(self._blocked_until, self._clock.now() + seconds)

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[float]:
        """Hold a concurrency slot; yields the seconds spent queueing."""
        started = self._clock.now()
        await self._sem.acquire()
        try:
            async with self._lock:
                now = self._clock.now()
                ready = max(now, self._next_slot, self._blocked_until)
                self._next_slot = ready + self._interval
            if ready > now:
                await self._clock.sleep(ready - now)
            yield self._clock.now() - started
        finally:
            self._sem.release()
