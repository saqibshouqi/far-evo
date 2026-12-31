"""Zero-spend policy: which (provider, model) pairs may be called at all. Fail-closed.

* ``mock`` and ``ollama`` (local) are always free.
* Groq, Gemini and Cohere: only models on the configured free-tier allowlist (``Settings.free_models``).
* OpenRouter: only models whose *live* price is exactly 0 for every price field, re-fetched every few minutes.
  A price list that cannot be fetched means "not allowed", never "probably free".

The policy runs before any HTTP request is made (see :class:`far.services.usage.UsageGate`) and again at experiment
creation, so a paid model is refused both when it is chosen and when it is used.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from far.config import Settings

LOCAL_PROVIDERS = frozenset({"mock", "ollama"})
REMOTE_PROVIDERS = frozenset({"groq", "gemini", "openrouter", "cohere"})
PriceList = Callable[[], Awaitable[frozenset[str]]]  # ids of OpenRouter models that cost nothing


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    reason: str = ""


def is_zero_priced(pricing: dict[str, Any]) -> bool:
    """True when every price field is exactly zero. Missing pricing, ``-1`` (dynamic) or junk is not free."""
    if not pricing:
        return False
    try:
        return all(Decimal(str(v)) == 0 for v in pricing.values())
    except (InvalidOperation, ValueError):
        return False


class SpendPolicy:
    def __init__(
        self,
        settings: Settings,
        openrouter_prices: PriceList | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._free = {p: frozenset(models) for p, models in settings.free_models.items()}
        self._base = settings.base_provider  # a key lane follows its provider's allowlist
        self._prices = openrouter_prices
        self._ttl = settings.openrouter_pricing_ttl_seconds
        self._clock = clock
        self._cached: tuple[float, frozenset[str]] | None = None

    async def _openrouter_free(self) -> frozenset[str] | None:
        now = self._clock()
        if self._cached and now - self._cached[0] < self._ttl:
            return self._cached[1]
        if self._prices is None:
            return None
        try:
            free = await self._prices()
        except Exception:
            return None
        self._cached = (now, free)
        return free

    async def check(self, provider_id: str, model: str) -> Verdict:
        provider_id = self._base(provider_id)
        if provider_id in LOCAL_PROVIDERS:
            return Verdict(True)
        if provider_id == "openrouter":
            free = await self._openrouter_free()
            if free is None:
                return Verdict(
                    False,
                    "OpenRouter's price list could not be fetched, so no model is provably free",
                )
            if model not in free:
                return Verdict(
                    False,
                    f"{model!r} is not priced at exactly 0 on OpenRouter (only :free models are allowed)",
                )
            return Verdict(True)
        if provider_id in self._free:
            if model in self._free[provider_id]:
                return Verdict(True)
            return Verdict(
                False,
                f"{model!r} is not on the {provider_id} free-tier allowlist (FREE_MODELS__{provider_id.upper()})",
            )
        return Verdict(False, f"provider {provider_id!r} has no zero-spend policy")

    async def allowed_models(self, provider_id: str, available: list[str]) -> list[str]:
        """Filter a provider's model list down to what may be called (for the UI picker)."""
        return [m for m in available if (await self.check(provider_id, m)).allowed]
