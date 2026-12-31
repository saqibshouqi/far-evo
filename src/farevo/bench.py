"""The speed test the proposal asks for before anything depends on it: realistic agent prompts, sent in parallel."""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass

from far.agent.prompts import PROMPT_VERSION, render_messages
from far.domain.llm import ChatRequest
from far.domain.trajectory import FINISH_TOOL, HistoryEntry
from far.envs.registry import TaskRegistry
from far.envs.world import DictWorldEnv
from far.llm.base import LLMProvider

from farevo.config import ActorSettings

# Model calls of each preset, from offline simulation with the mock model (wording varied between runs, so restarts are
# not shared more than a real model would allow). Used to turn a measured speed into hours.
CALL_ESTIMATES = {"smoke": 800, "pilot": 4_500, "main": 52_000}


def sample_requests(
    registry: TaskRegistry, actor: ActorSettings, count: int, seed: int = 0
) -> list[ChatRequest]:
    """Prompts as an agent meets them: each task's reference plan played to a random depth."""
    rng = random.Random(seed)
    tasks = sorted(registry.all(), key=lambda t: t.spec.id)
    requests: list[ChatRequest] = []
    for index in range(count):
        task = tasks[index % len(tasks)].spec
        env = DictWorldEnv(task)
        depth = rng.randrange(len(task.reference_plan))
        history: list[HistoryEntry] = []
        for step, call in enumerate(task.reference_plan[:depth]):
            if call.tool == FINISH_TOOL:
                break
            result = env.step_sync(call)
            history.append(
                HistoryEntry(
                    step_index=step,
                    thought="Next step.",
                    action=call,
                    observation=result.output,
                    ok=result.ok,
                )
            )
        requests.append(
            ChatRequest(
                model=actor.model,
                messages=tuple(render_messages(PROMPT_VERSION, task, history)),
                temperature=actor.temperature,
                max_tokens=actor.max_tokens,
                seed=index,
                json_mode=actor.json_mode,
                metadata={"task_id": task.id, "step_index": len(history)},
            )
        )
    return requests


@dataclass(frozen=True)
class BenchResult:
    requests: int
    seconds: float
    prompt_tokens: int
    completion_tokens: int

    @property
    def tokens_per_second(self) -> float:
        return (self.prompt_tokens + self.completion_tokens) / self.seconds if self.seconds else 0.0

    def report(self) -> str:
        per_call = (self.prompt_tokens + self.completion_tokens) / max(self.requests, 1)
        lines = [
            f"Speed test: {self.requests} calls in {self.seconds:.0f} s | {self.tokens_per_second:,.0f} tokens/s "
            f"| {per_call:,.0f} tokens per call ({self.completion_tokens / max(self.requests, 1):.0f} generated)",
        ]
        if self.tokens_per_second:
            hours = ", ".join(
                f"{name} {calls * per_call / self.tokens_per_second / 3600:.1f} h"
                for name, calls in CALL_ESTIMATES.items()
            )
            lines.append(
                f"Estimated GPU time at this speed: {hours} (the proposal needs about 580 tokens/s)"
            )
        return "\n".join(lines)


async def run_bench(
    provider: LLMProvider, requests: list[ChatRequest], *, concurrency: int
) -> BenchResult:
    gate = asyncio.Semaphore(concurrency)

    async def one(request: ChatRequest) -> tuple[int, int]:
        async with gate:
            response = await provider.complete(request)
        return response.usage.prompt_tokens, response.usage.completion_tokens

    started = time.monotonic()
    usage = await asyncio.gather(*(one(r) for r in requests))
    return BenchResult(
        requests=len(requests),
        seconds=time.monotonic() - started,
        prompt_tokens=sum(p for p, _ in usage),
        completion_tokens=sum(c for _, c in usage),
    )
