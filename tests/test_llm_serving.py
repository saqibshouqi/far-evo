"""The model client talks only to this machine; the server command and the speed test are what they claim."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from far.agent.parser import parse_decision
from far.domain.llm import ChatRequest, Message

from farevo import serving
from farevo.bench import BenchResult, run_bench, sample_requests
from farevo.config import ActorSettings, core_registry
from farevo.llm import (
    CUT_OFF_NOTE,
    NotLocalEndpoint,
    local_provider,
    mock_provider,
    require_local,
)

ACTOR = ActorSettings(model="Qwen/Qwen3-8B")


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1:8000/v1", "http://localhost:8000/v1/", "http://[::1]:8000/v1"]
)
def test_addresses_on_this_machine_are_allowed(url: str) -> None:
    assert require_local(url) == url.rstrip("/")


@pytest.mark.parametrize(
    "url",
    [
        "https://openrouter.ai/api/v1",
        "http://127.0.0.1.example.com/v1",
        "http://127.0.0.1@example.com/v1",
        "http://10.0.0.5:8000/v1",
        "ftp://127.0.0.1/v1",
    ],
)
def test_any_other_address_is_refused(url: str) -> None:
    with pytest.raises(NotLocalEndpoint):
        require_local(url)


async def test_requests_carry_the_settings_and_no_key_and_server_errors_are_retried() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(500, text="overloaded")
        choice = {"message": {"content": "{}"}, "finish_reason": "stop"}
        usage = {"prompt_tokens": 10, "completion_tokens": 2}
        return httpx.Response(200, json={"choices": [choice], "usage": usage, "model": "m"})

    provider = local_provider(
        "http://127.0.0.1:8000/v1", ACTOR, concurrency=2, transport=httpx.MockTransport(handler)
    )
    try:
        request = ChatRequest(
            model=ACTOR.model,
            messages=(Message(role="user", content="hi"),),
            temperature=0.3,
            max_tokens=1024,
            seed=42,
            json_mode=True,
        )
        response = await provider.complete(request)
    finally:
        await provider.aclose()

    assert len(seen) == 2 and response.attempts == 2 and response.usage.prompt_tokens == 10
    assert str(seen[1].url) == "http://127.0.0.1:8000/v1/chat/completions"
    assert "authorization" not in seen[1].headers
    body = json.loads(seen[1].content)
    assert body["seed"] == 42 and body["temperature"] == 0.3 and body["max_tokens"] == 1024
    assert body["response_format"] == {"type": "json_object"}
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


async def test_the_speed_test_reports_hours_for_each_campaign() -> None:
    requests = sample_requests(core_registry(), ActorSettings(model="mock-reference"), 16)
    assert len({r.metadata["task_id"] for r in requests}) == 12
    result = await run_bench(mock_provider(core_registry()), requests, concurrency=4)
    assert result.requests == 16 and result.prompt_tokens > 0
    report = BenchResult(100, 10.0, 200_000, 20_000).report()
    assert "22,000 tokens/s" in report and "pilot" in report and "580" in report


def test_the_server_command_is_local_and_pins_the_revision_only_for_hub_models() -> None:
    hub = serving.ServerSettings(model="Qwen/Qwen3-8B", model_path="Qwen/Qwen3-8B", revision="abc")
    command = serving.vllm_command("vllm", hub)
    assert command[:3] == ["vllm", "serve", "Qwen/Qwen3-8B"]
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--dtype") + 1] == "float16"
    assert command[command.index("--revision") + 1] == "abc"
    local = serving.ServerSettings(
        model="Qwen/Qwen3-8B", model_path="/kaggle/input/q", revision="abc"
    )
    assert "--revision" not in serving.vllm_command("vllm", local)


def test_the_downloaded_revision_is_read_from_the_cache(tmp_path: Path) -> None:
    ref = tmp_path / "hub" / "models--Qwen--Qwen3-8B" / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text("0123abc\n", encoding="utf-8")
    assert serving.resolved_revision("Qwen/Qwen3-8B", tmp_path) == "0123abc"
    assert serving.resolved_revision("Qwen/Qwen3-14B", tmp_path) is None


def test_stopping_without_a_server_is_harmless(tmp_path: Path) -> None:
    assert not serving.stop(tmp_path / "none.pid")
    assert serving.log_tail(tmp_path / "none.log") == ""
    assert serving.package_version("no-such-python", "vllm") is None


async def test_thinking_asks_for_reasoning_and_does_not_force_json() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        content = "<think>two times two</think>\n{}"
        choice = {"message": {"content": content}, "finish_reason": "stop"}
        return httpx.Response(200, json={"choices": [choice], "model": "m"})

    actor = ActorSettings(model=ACTOR.model, thinking=True, json_mode=False)
    provider = local_provider(
        "http://127.0.0.1:8000/v1", actor, concurrency=1, transport=httpx.MockTransport(handler)
    )
    try:
        requests = sample_requests(core_registry(), actor, 1)
        response = await provider.complete(requests[0])
    finally:
        await provider.aclose()

    body = json.loads(seen[0].content)
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert "response_format" not in body
    assert response.text == "{}" and response.reasoning_text == "two times two"


@pytest.mark.parametrize(
    ("content", "text"),
    [
        ('<think>Maybe {"thought": "x", "action": {"tool": "finish", "args": {}}}', CUT_OFF_NOTE),
        ("<think>done</think>\n{}", "{}"),
    ],
)
async def test_reasoning_that_was_cut_off_is_not_an_answer(content: str, text: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        choice = {"message": {"content": content}, "finish_reason": "length"}
        return httpx.Response(200, json={"choices": [choice], "model": "m"})

    actor = ActorSettings(model=ACTOR.model, thinking=True, json_mode=False)
    provider = local_provider(
        "http://127.0.0.1:8000/v1", actor, concurrency=1, transport=httpx.MockTransport(handler)
    )
    try:
        response = await provider.complete(sample_requests(core_registry(), actor, 1)[0])
    finally:
        await provider.aclose()
    assert response.text == text and response.reasoning_text
    if text == CUT_OFF_NOTE:
        assert parse_decision(response.text).decision is None
