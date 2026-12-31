"""Tests for the retry policy and how LLMClient applies it.

The policy is pure arithmetic, so it is tested branch by branch. The client
tests then pin the behaviour a caller depends on: only transient failures are
resent, the last error surfaces unchanged, waits are bounded, and every attempt
leaves its own log record so a retried call is visible rather than hidden
inside one long latency.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from enterprise_agent_platform import request_context
from enterprise_agent_platform.config import Settings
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
from enterprise_agent_platform.llm.models import (
    Completion,
    CompletionRequest,
    Message,
    Role,
    StopReason,
    TokenUsage,
)
from enterprise_agent_platform.llm.provider import FakeLLMProvider
from enterprise_agent_platform.llm.retry import RetryPolicy
from enterprise_agent_platform.logging import RequestContextFilter

REQUEST = CompletionRequest(messages=(Message(role=Role.USER, content="Reconcile INV-1"),))


class Verdict(BaseModel):
    approved: bool


class RecordingSleep:
    """Stands in for ``asyncio.sleep``: records the waits instead of taking them."""

    def __init__(self) -> None:
        self.waits: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


def client_for(
    script: list[str | Completion | LLMError],
    *,
    max_attempts: int = 3,
    jitter: float = 1.0,
    timeout_seconds: float = 1.0,
) -> tuple[LLMClient, FakeLLMProvider, RecordingSleep]:
    provider = FakeLLMProvider(script)
    sleep = RecordingSleep()
    client = LLMClient(
        provider,
        timeout_seconds=timeout_seconds,
        retry=RetryPolicy(max_attempts=max_attempts, base_delay_seconds=0.5, max_delay_seconds=4),
        sleep=sleep,
        jitter=lambda: jitter,
    )
    return client, provider, sleep


@pytest.fixture
def llm_logs(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    caplog.set_level("INFO", logger="enterprise_agent_platform.llm")
    caplog.handler.addFilter(RequestContextFilter())
    token = request_context._request_id.set("req-retry")
    yield caplog
    request_context._request_id.reset(token)


def records(caplog: pytest.LogCaptureFixture, message: str) -> list[dict[str, Any]]:
    return [r.__dict__ for r in caplog.records if r.getMessage() == message]


# --- policy ------------------------------------------------------------------


POLICY = RetryPolicy(max_attempts=10, base_delay_seconds=0.5, max_delay_seconds=4)


def test_backoff_ceiling_doubles_per_attempt_and_is_capped() -> None:
    delays = [POLICY.delay_before_retry(LLMUnavailableError("u"), n, 1.0) for n in range(1, 7)]

    assert delays == [0.5, 1.0, 2.0, 4.0, 4.0, 4.0]


def test_full_jitter_scales_the_whole_ceiling() -> None:
    assert POLICY.delay_before_retry(LLMTimeoutError("t"), 3, 0.25) == 0.5
    assert POLICY.delay_before_retry(LLMTimeoutError("t"), 3, 0.0) == 0.0


@pytest.mark.parametrize(
    "error",
    [
        LLMRequestError("bad request"),
        LLMRefusalError("refused"),
        StructuredOutputError("invalid", raw_text="{}"),
        RuntimeError("a bug, not a provider failure"),
    ],
)
def test_non_retryable_failures_are_never_retried(error: Exception) -> None:
    assert POLICY.delay_before_retry(error, 1, 0.5) is None


def test_the_last_attempt_is_not_followed_by_another() -> None:
    policy = RetryPolicy(max_attempts=3)

    assert policy.delay_before_retry(LLMUnavailableError("u"), 2, 0.5) is not None
    assert policy.delay_before_retry(LLMUnavailableError("u"), 3, 0.5) is None


def test_the_default_policy_does_not_retry() -> None:
    assert RetryPolicy().delay_before_retry(LLMUnavailableError("u"), 1, 0.5) is None


def test_retry_after_is_obeyed_exactly_regardless_of_jitter() -> None:
    error = LLMRateLimitError("429", retry_after_seconds=3.0)

    assert POLICY.delay_before_retry(error, 1, 0.0) == 3.0


def test_a_retry_after_beyond_the_cap_gives_up_instead_of_waiting() -> None:
    error = LLMRateLimitError("429", retry_after_seconds=60.0)

    assert POLICY.delay_before_retry(error, 1, 0.5) is None


def test_a_rate_limit_without_retry_after_falls_back_to_backoff() -> None:
    assert POLICY.delay_before_retry(LLMRateLimitError("429"), 2, 1.0) == 1.0


def test_a_negative_retry_after_is_treated_as_now() -> None:
    error = LLMRateLimitError("429", retry_after_seconds=-5.0)

    assert POLICY.delay_before_retry(error, 1, 0.5) == 0.0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_attempts": 0}, "max_attempts"),
        ({"base_delay_seconds": -1.0}, "negative"),
        ({"base_delay_seconds": 5.0, "max_delay_seconds": 1.0}, "at least base"),
    ],
)
def test_policy_rejects_incoherent_bounds(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        RetryPolicy(**kwargs)


# --- client ------------------------------------------------------------------


async def test_transient_failures_are_retried_until_one_succeeds(
    llm_logs: pytest.LogCaptureFixture,
) -> None:
    client, provider, sleep = client_for(
        [LLMUnavailableError("503"), LLMRateLimitError("429"), "recovered"]
    )

    result = await client.complete(REQUEST, operation="plan")

    assert result.text == "recovered"
    assert provider.requests == [REQUEST, REQUEST, REQUEST]
    assert sleep.waits == [0.5, 1.0]
    failed = records(llm_logs, "llm.call.failed")
    assert [(r["attempt"], r["error_type"]) for r in failed] == [
        (1, "LLMUnavailableError"),
        (2, "LLMRateLimitError"),
    ]
    retrying = records(llm_logs, "llm.call.retrying")
    assert [(r["failed_attempt"], r["delay_ms"]) for r in retrying] == [(1, 500.0), (2, 1000.0)]
    assert all(r["max_attempts"] == 3 and r["request_id"] == "req-retry" for r in retrying)
    [completed] = records(llm_logs, "llm.call.completed")
    assert completed["attempt"] == 3


async def test_the_last_error_surfaces_unchanged_once_attempts_run_out(
    llm_logs: pytest.LogCaptureFixture,
) -> None:
    last = LLMUnavailableError("third 503")
    client, provider, sleep = client_for(
        [LLMUnavailableError("503"), LLMUnavailableError("503"), last]
    )

    with pytest.raises(LLMUnavailableError) as exc_info:
        await client.complete(REQUEST, operation="plan")

    assert exc_info.value is last
    assert len(provider.requests) == 3
    assert len(sleep.waits) == 2
    assert len(records(llm_logs, "llm.call.failed")) == 3
    assert len(records(llm_logs, "llm.call.retrying")) == 2


async def test_a_rejected_request_is_not_resent() -> None:
    client, provider, sleep = client_for([LLMRequestError("400"), "never reached"])

    with pytest.raises(LLMRequestError):
        await client.complete(REQUEST, operation="plan")

    assert len(provider.requests) == 1
    assert sleep.waits == []


async def test_a_retry_after_beyond_the_cap_fails_without_waiting() -> None:
    client, provider, sleep = client_for(
        [LLMRateLimitError("429", retry_after_seconds=30.0), "never reached"]
    )

    with pytest.raises(LLMRateLimitError):
        await client.complete(REQUEST, operation="plan")

    assert len(provider.requests) == 1
    assert sleep.waits == []


async def test_a_provider_retry_after_sets_the_wait() -> None:
    client, _, sleep = client_for(
        [LLMRateLimitError("429", retry_after_seconds=2.0), "ok"], jitter=0.1
    )

    await client.complete(REQUEST, operation="plan")

    assert sleep.waits == [2.0]


async def test_each_attempt_gets_its_own_timeout() -> None:
    class SlowThenFast:
        """First call outlives the deadline; the retry answers at once."""

        name = "slow-then-fast"
        model = "fake-model"

        def __init__(self) -> None:
            self.calls = 0
            self._fast = FakeLLMProvider(["in time"])

        async def complete(self, request: CompletionRequest) -> Completion:
            self.calls += 1
            if self.calls == 1:
                await FakeLLMProvider(["late"], delay_seconds=1).complete(request)
            return await self._fast.complete(request)

        async def aclose(self) -> None:
            """Nothing to release."""

    provider = SlowThenFast()
    sleep = RecordingSleep()
    client = LLMClient(
        provider,
        timeout_seconds=0.05,
        retry=RetryPolicy(max_attempts=2),
        sleep=sleep,
        jitter=lambda: 0.0,
    )

    result = await client.complete(REQUEST, operation="plan")

    assert result.text == "in time"
    assert provider.calls == 2
    assert sleep.waits == [0.0]


async def test_structured_calls_retry_transport_failures_but_not_bad_output() -> None:
    client, provider, _ = client_for(
        [LLMUnavailableError("503"), '{"approved": "maybe"}', '{"approved": true}']
    )

    # A transient failure is retried; the invalid JSON that follows is final,
    # because resending the same prompt is not a repair strategy.
    with pytest.raises(StructuredOutputError):
        await client.complete_structured(REQUEST, Verdict, operation="review")

    assert len(provider.requests) == 2


async def test_usage_reflects_only_the_attempt_that_answered() -> None:
    answered = Completion(
        text="done",
        model="fake-model",
        stop_reason=StopReason.END_TURN,
        usage=TokenUsage(input_tokens=11, output_tokens=2),
    )
    client, _, _ = client_for([LLMTimeoutError("t"), answered])

    result = await client.complete(REQUEST, operation="plan")

    assert result.usage == TokenUsage(input_tokens=11, output_tokens=2)


# --- settings ----------------------------------------------------------------


def settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


def test_the_factory_applies_the_configured_policy() -> None:
    client = build_llm_client(
        settings(
            llm_max_attempts=5,
            llm_retry_base_delay_seconds=0.25,
            llm_retry_max_delay_seconds=2.0,
        )
    )

    assert client.retry_policy == RetryPolicy(
        max_attempts=5, base_delay_seconds=0.25, max_delay_seconds=2.0
    )


def test_retries_are_on_by_default() -> None:
    assert settings().llm_max_attempts == 3


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"llm_max_attempts": 0}, "greater than or equal to 1"),
        ({"llm_max_attempts": 11}, "less than or equal to 10"),
        (
            {"llm_retry_base_delay_seconds": 5.0, "llm_retry_max_delay_seconds": 1.0},
            "at least EAP_LLM_RETRY_BASE_DELAY_SECONDS",
        ),
    ],
)
def test_incoherent_retry_settings_fail_at_startup(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        settings(**overrides)
