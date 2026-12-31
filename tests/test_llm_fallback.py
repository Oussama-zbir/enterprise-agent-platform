"""Tests for the fallback model.

A fallback is only safe if it is narrow. A model that is out of capacity right
now (timeout, rate limit, outage) is worth routing around, so the rule is pinned
from both sides: those failures reach the fallback once the primary's retries are
spent, and every other failure is raised untouched, without the fallback ever
seeing the request. The adapter test runs the real SDK over a mock transport to
show that what changes on the wire is the model ID and nothing else.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx2
import pytest
from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient
from pydantic import BaseModel, ValidationError

from enterprise_agent_platform.config import Settings
from enterprise_agent_platform.llm.anthropic_provider import AnthropicProvider
from enterprise_agent_platform.llm.client import LLMClient
from enterprise_agent_platform.llm.errors import (
    LLMError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMRequestError,
    LLMTimeoutError,
    LLMUnavailableError,
    StructuredOutputError,
)
from enterprise_agent_platform.llm.factory import build_llm_client
from enterprise_agent_platform.llm.models import Completion, CompletionRequest, Message, Role
from enterprise_agent_platform.llm.provider import FakeLLMProvider
from enterprise_agent_platform.llm.retry import RetryPolicy

REQUEST = CompletionRequest(messages=(Message(role=Role.USER, content="Reconcile INV-1"),))


class Verdict(BaseModel):
    approved: bool


class RecordingSleep:
    def __init__(self) -> None:
        self.waits: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


def client_for(
    primary: list[str | Completion | LLMError],
    fallback: list[str | Completion | LLMError],
    *,
    max_attempts: int = 2,
) -> tuple[LLMClient, FakeLLMProvider, FakeLLMProvider, RecordingSleep]:
    primary_provider = FakeLLMProvider(primary, model="big-model")
    fallback_provider = FakeLLMProvider(fallback, model="small-model")
    sleep = RecordingSleep()
    client = LLMClient(
        primary_provider,
        fallback=fallback_provider,
        timeout_seconds=1.0,
        retry=RetryPolicy(max_attempts=max_attempts, base_delay_seconds=0.5, max_delay_seconds=4),
        sleep=sleep,
        jitter=lambda: 1.0,
    )
    return client, primary_provider, fallback_provider, sleep


@pytest.fixture
def llm_logs(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    caplog.set_level("INFO", logger="enterprise_agent_platform.llm")
    yield caplog


def records(caplog: pytest.LogCaptureFixture, message: str) -> list[dict[str, Any]]:
    return [r.__dict__ for r in caplog.records if r.getMessage() == message]


# --- routing -----------------------------------------------------------------


async def test_a_primary_still_failing_after_its_retries_hands_over_to_the_fallback(
    llm_logs: pytest.LogCaptureFixture,
) -> None:
    client, primary, fallback, sleep = client_for(
        [LLMUnavailableError("529"), LLMUnavailableError("529")], ["from the fallback"]
    )

    result = await client.complete(REQUEST, operation="plan")

    assert result.text == "from the fallback"
    assert result.model == "small-model"
    assert primary.requests == [REQUEST, REQUEST]  # the primary's budget is spent first
    assert fallback.requests == [REQUEST]  # then the same request, unchanged
    assert sleep.waits == [0.5]  # no wait before switching: it is another model's capacity
    [handover] = records(llm_logs, "llm.call.falling_back")
    assert (handover["primary_model"], handover["fallback_model"]) == ("big-model", "small-model")
    assert handover["error_type"] == "LLMUnavailableError"
    [completed] = records(llm_logs, "llm.call.completed")
    assert (completed["request_model"], completed["fallback"], completed["attempt"]) == (
        "small-model",
        True,
        1,
    )


async def test_the_fallback_is_not_called_when_the_primary_recovers() -> None:
    client, _, fallback, _ = client_for([LLMTimeoutError("t"), "recovered"], ["unused"])

    result = await client.complete(REQUEST, operation="plan")

    assert result.model == "big-model"
    assert fallback.requests == []


async def test_a_rate_limit_too_long_to_wait_for_goes_straight_to_the_fallback() -> None:
    """Retry-after beyond the cap ends the primary's retries; a quota is per model."""
    client, primary, fallback, sleep = client_for(
        [LLMRateLimitError("429", retry_after_seconds=60.0)], ["ok"], max_attempts=3
    )

    result = await client.complete(REQUEST, operation="plan")

    assert result.model == "small-model"
    assert (len(primary.requests), len(fallback.requests)) == (1, 1)
    assert sleep.waits == []


@pytest.mark.parametrize(
    "error",
    [
        LLMRequestError("400 from the provider"),
        LLMRefusalError("refused"),
        StructuredOutputError("invalid", raw_text="{}"),
    ],
)
async def test_failures_another_model_would_not_fix_are_never_rerouted(error: LLMError) -> None:
    client, _, fallback, _ = client_for([error], ["would mask the failure"])

    with pytest.raises(type(error)) as raised:
        await client.complete(REQUEST, operation="plan")

    assert raised.value is error
    assert fallback.requests == []


async def test_a_bug_is_not_rerouted_either() -> None:
    """Only the failure taxonomy can trigger a fallback, never an arbitrary exception."""
    client, _, fallback, _ = client_for([], ["unused"])  # empty script -> RuntimeError

    with pytest.raises(RuntimeError, match="script exhausted"):
        await client.complete(REQUEST, operation="plan")

    assert fallback.requests == []


async def test_the_fallback_has_its_own_retries_and_its_failure_keeps_the_primary_cause() -> None:
    primary_error = LLMUnavailableError("primary down")
    fallback_error = LLMTimeoutError("fallback slow")
    client, _, fallback, sleep = client_for(
        [LLMUnavailableError("primary down"), primary_error],
        [LLMUnavailableError("fallback down"), fallback_error],
    )

    with pytest.raises(LLMTimeoutError) as raised:
        await client.complete(REQUEST, operation="plan")

    assert raised.value is fallback_error
    assert raised.value.__context__ is primary_error
    assert len(fallback.requests) == 2
    assert sleep.waits == [0.5, 0.5]  # each provider's backoff restarts from attempt 1


async def test_structured_output_from_the_fallback_is_still_validated() -> None:
    client, _, fallback, _ = client_for(
        [LLMUnavailableError("down"), LLMUnavailableError("down")], ['{"approved": "maybe"}']
    )

    with pytest.raises(StructuredOutputError, match="does not match Verdict"):
        await client.complete_structured(REQUEST, Verdict, operation="review")

    # The schema travelled with the request, so a structured-output backend enforces it too.
    assert fallback.requests[0].output_schema == Verdict.model_json_schema()


async def test_without_a_fallback_the_last_error_surfaces_as_before() -> None:
    last = LLMUnavailableError("still down")
    client = LLMClient(
        FakeLLMProvider([last]), timeout_seconds=1.0, retry=RetryPolicy(max_attempts=1)
    )

    with pytest.raises(LLMUnavailableError) as raised:
        await client.complete(REQUEST, operation="plan")

    assert raised.value is last
    assert client.fallback_model is None


# --- real adapter --------------------------------------------------------------


async def test_over_the_wire_only_the_model_id_changes() -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        sent.append(body)
        if body["model"] == "claude-opus-5":
            return httpx2.Response(529, json={"type": "error", "error": {"type": "overloaded"}})
        return httpx2.Response(
            200,
            json={
                "id": "msg_01",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 5, "output_tokens": 1},
            },
        )

    def provider(model: str) -> AnthropicProvider:
        sdk = AsyncAnthropic(
            api_key="test-key",
            max_retries=0,
            http_client=DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
        )
        return AnthropicProvider(sdk, model=model)

    client = LLMClient(
        provider("claude-opus-5"), fallback=provider("claude-haiku-5"), timeout_seconds=5
    )

    result = await client.complete(REQUEST, operation="plan")

    assert result.model == "claude-haiku-5"
    assert [body["model"] for body in sent] == ["claude-opus-5", "claude-haiku-5"]
    primary_body, fallback_body = ({k: v for k, v in b.items() if k != "model"} for b in sent)
    assert primary_body == fallback_body
    await client.aclose()


# --- lifecycle and settings ----------------------------------------------------


class ClosableProvider(FakeLLMProvider):
    def __init__(self, model: str, *, fail: bool = False) -> None:
        super().__init__([], model=model)
        self.closed = False
        self._fail = fail

    async def aclose(self) -> None:
        self.closed = True
        if self._fail:
            raise RuntimeError("close failed")


async def test_closing_the_client_closes_the_fallback_even_if_the_primary_fails_to() -> None:
    primary = ClosableProvider("big-model", fail=True)
    fallback = ClosableProvider("small-model")
    client = LLMClient(primary, fallback=fallback, timeout_seconds=1.0)

    with pytest.raises(RuntimeError, match="close failed"):
        await client.aclose()

    assert primary.closed and fallback.closed


def settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


@pytest.mark.parametrize("backend", ["anthropic", "bedrock"])
def test_the_factory_builds_the_fallback_on_the_same_backend(backend: str) -> None:
    client = build_llm_client(
        settings(
            llm_provider=backend,
            anthropic_api_key="sk-test",
            llm_model="claude-opus-5",
            llm_fallback_model="claude-haiku-5",
        )
    )

    assert client.provider_name == backend
    assert client.fallback_model == "claude-haiku-5"


def test_fallback_is_off_by_default() -> None:
    assert settings().llm_fallback_model is None
    assert build_llm_client(settings()).fallback_model is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"llm_provider": "fake", "llm_fallback_model": "x"}, "needs a real backend"),
        ({"llm_provider": "demo", "llm_fallback_model": "x"}, "needs a real backend"),
        (
            {
                "llm_provider": "anthropic",
                "llm_model": "claude-opus-5",
                "llm_fallback_model": "claude-opus-5",
            },
            "must differ from EAP_LLM_MODEL",
        ),
    ],
)
def test_a_meaningless_fallback_fails_at_startup(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        settings(**overrides)
