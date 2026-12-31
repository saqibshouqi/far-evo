"""Small offline campaigns with study 1's mock model: no network, no spend, fully repeatable."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from far.domain.llm import ChatRequest, ChatResponse
from far.llm.mock import MockProvider

from farevo.cli import run_campaign
from farevo.config import ActorSettings, CampaignConfig, Plan, core_registry
from farevo.runner import RunnerOptions, RunSummary
from farevo.store import Store

TASKS = ("library_fines", "order_fulfilment", "incident_response")


def mock_config(model: str = "mock-flaky-30", seed: int = 11, **plan: Any) -> CampaignConfig:
    """Three tasks, two clean runs each. The failure cap is high, so results do not depend on finishing order."""
    settings: dict[str, Any] = {
        "tasks": TASKS,
        "clean_reps": 2,
        "replicates_clean": 2,
        "replicates_after": 2,
        "max_planted_failures": 100,
        "max_natural_failures": 100,
        **plan,
    }
    return CampaignConfig(actor=ActorSettings(model=model), plan=Plan(**settings), seed=seed)


async def campaign(store: Store, config: CampaignConfig, **options: Any) -> RunSummary:
    return await run_campaign(
        store,
        config,
        provider_name=config.actor.model,
        base_url="http://127.0.0.1:1/v1",  # never contacted by a mock
        options=RunnerOptions(progress_every=0, **options),
        info={},
        handle_signals=False,
    )


def run_mock(store: Store, config: CampaignConfig, **options: Any) -> RunSummary:
    return asyncio.run(campaign(store, config, **options))


class NamingMock(MockProvider):
    """The mock model, but its thought names the arguments it uses, as a real model's often does."""

    async def complete(self, request: ChatRequest) -> ChatResponse:
        response = await super().complete(request)
        reply = json.loads(response.text)
        reply["thought"] = " ".join(f"Using {v}." for v in reply["action"]["args"].values())
        return response.model_copy(update={"text": json.dumps(reply)})


def naming_mock() -> NamingMock:
    tasks = core_registry().all()
    return NamingMock({t.spec.id: t.spec.reference_plan for t in tasks})


def outcomes(store: Store) -> set[tuple[str, str, bool]]:
    """(run id, kind, success) of every stored run: what two equal campaigns must share."""
    return {(r.id, r.kind.value, r.success) for r in store.runs()}
