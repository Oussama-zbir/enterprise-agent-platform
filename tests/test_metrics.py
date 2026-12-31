"""Tests for the GenAI client metrics the LLM client records.

A metric is only useful if its series are the ones a dashboard expects — named
by the GenAI conventions, split by provider, model and calling step, failures
distinguishable from answers — and only safe if its attributes are bounded by
configuration rather than by what a request contains. Both are asserted against
the data points the SDK actually collects.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from typing import Any

import pytest
from opentelemetry import metrics
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics import export as sdk_export
from opentelemetry.sdk.metrics.export import (
    HistogramDataPoint,
    InMemoryMetricReader,
    MetricExporter,
    PeriodicExportingMetricReader,
)

from enterprise_agent_platform.config import Settings
from enterprise_agent_platform.llm.client import LLMClient
from enterprise_agent_platform.llm.errors import LLMRateLimitError, LLMUnavailableError
from enterprise_agent_platform.llm.models import CompletionRequest, Message, Role
from enterprise_agent_platform.llm.provider import FakeLLMProvider
from enterprise_agent_platform.llm.retry import RetryPolicy
from enterprise_agent_platform.telemetry import (
    TracingUnavailableError,
    build_meter_provider,
    configure_metrics,
)

DURATION = "gen_ai.client.operation.duration"
TOKENS = "gen_ai.client.token.usage"

_READER = InMemoryMetricReader()


@pytest.fixture(scope="module", autouse=True)
def _meter_provider() -> None:
    """Install a recording provider once; the global can only be set once."""
    metrics.set_meter_provider(MeterProvider(metric_readers=[_READER]))


@pytest.fixture
def reader() -> Iterator[InMemoryMetricReader]:
    _READER.get_metrics_data()  # cumulative: drain what earlier tests recorded
    yield _READER


def points(reader: InMemoryMetricReader, name: str) -> list[HistogramDataPoint]:
    """The histogram points recorded for ``name`` since the reader was created."""
    data = reader.get_metrics_data()
    found: list[HistogramDataPoint] = []
    for resource_metrics in data.resource_metrics if data else ():
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                if metric.name == name:
                    found.extend(p for p in metric.data.data_points)  # type: ignore[misc]
    return found


def by_attributes(found: list[HistogramDataPoint]) -> dict[frozenset[Any], HistogramDataPoint]:
    return {frozenset((p.attributes or {}).items()): p for p in found}


def request(content: str = "hello there") -> CompletionRequest:
    return CompletionRequest(messages=(Message(role=Role.USER, content=content),), max_tokens=64)


def client(script: list[Any], *, max_attempts: int = 1) -> LLMClient:
    async def no_wait(_: float) -> None:
        return None

    return LLMClient(
        FakeLLMProvider(script, model="fake-model"),
        timeout_seconds=5,
        retry=RetryPolicy(max_attempts=max_attempts),
        sleep=no_wait,
        jitter=lambda: 0.0,
    )


# Each test uses its own `eap.llm.operation`, so the cumulative points of one
# test never collide with another's.
def base(operation: str) -> dict[str, str]:
    return {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "fake",
        "gen_ai.request.model": "fake-model",
        "eap.llm.operation": operation,
    }


def own(found: list[HistogramDataPoint], operation: str) -> list[HistogramDataPoint]:
    return [p for p in found if (p.attributes or {}).get("eap.llm.operation") == operation]


async def test_an_answered_call_records_its_duration_and_tokens(
    reader: InMemoryMetricReader,
) -> None:
    await client(["one two three"]).complete(request("four words in prompt"), operation="answered")

    [duration] = own(points(reader, DURATION), "answered")
    assert dict(duration.attributes or {}) == {
        **base("answered"),
        "gen_ai.response.model": "fake-model",
    }
    assert duration.count == 1
    assert 0 <= duration.sum < 5

    tokens = by_attributes(own(points(reader, TOKENS), "answered"))
    common = {**base("answered"), "gen_ai.response.model": "fake-model"}
    input_point = tokens[frozenset({**common, "gen_ai.token.type": "input"}.items())]
    output_point = tokens[frozenset({**common, "gen_ai.token.type": "output"}.items())]
    assert (input_point.count, input_point.sum) == (1, 4)
    assert (output_point.count, output_point.sum) == (1, 3)


async def test_a_failed_call_records_its_duration_by_error_type_and_no_tokens(
    reader: InMemoryMetricReader,
) -> None:
    with pytest.raises(LLMUnavailableError):
        await client([LLMUnavailableError("down")]).complete(request(), operation="failed")

    [duration] = own(points(reader, DURATION), "failed")
    # No response model: the call never reached one. The error type is what a
    # latency chart splits on to keep timeouts out of the answer distribution.
    assert dict(duration.attributes or {}) == {
        **base("failed"),
        "error.type": "LLMUnavailableError",
    }
    assert own(points(reader, TOKENS), "failed") == []


async def test_a_timeout_is_recorded_under_its_own_error_type(
    reader: InMemoryMetricReader,
) -> None:
    slow = LLMClient(
        FakeLLMProvider(["late"], delay_seconds=1), timeout_seconds=0.01, retry=RetryPolicy(1)
    )

    with pytest.raises(Exception, match="did not respond"):
        await slow.complete(request(), operation="timed-out")

    [duration] = own(points(reader, DURATION), "timed-out")
    assert (duration.attributes or {})["error.type"] == "LLMTimeoutError"
    assert duration.sum >= 0.01


async def test_every_retry_attempt_is_its_own_observation(
    reader: InMemoryMetricReader,
) -> None:
    script: list[Any] = [LLMRateLimitError("slow down"), LLMUnavailableError("down"), "ok"]

    await client(script, max_attempts=3).complete(request(), operation="retried")

    found = by_attributes(own(points(reader, DURATION), "retried"))
    counts = {dict(attrs).get("error.type"): p.count for attrs, p in found.items()}
    assert counts == {"LLMRateLimitError": 1, "LLMUnavailableError": 1, None: 1}
    # Tokens come only from the attempt that answered.
    assert {p.count for p in own(points(reader, TOKENS), "retried")} == {1}


async def test_primary_and_fallback_calls_are_separate_series(
    reader: InMemoryMetricReader,
) -> None:
    async def no_wait(_: float) -> None:
        return None

    fallback_client = LLMClient(
        FakeLLMProvider([LLMUnavailableError("down")], model="big-model"),
        fallback=FakeLLMProvider(["ok"], model="small-model"),
        timeout_seconds=5,
        sleep=no_wait,
    )

    await fallback_client.complete(request(), operation="fell-back")

    found = own(points(reader, DURATION), "fell-back")
    # A failed call never learns a response model; the request model still
    # says whose failure it was, which is what an error-rate panel needs.
    series = {
        (attrs.get("gen_ai.request.model"), attrs.get("error.type"))
        for attrs in (dict(p.attributes or {}) for p in found)
    }
    assert series == {("big-model", "LLMUnavailableError"), ("small-model", None)}


async def test_metric_attributes_never_carry_request_or_response_content(
    reader: InMemoryMetricReader,
) -> None:
    secret = "customer IBAN DE89370400440532013000"

    await client([f"reply about {secret}"]).complete(request(secret), operation="content")

    recorded = own(points(reader, DURATION), "content") + own(points(reader, TOKENS), "content")
    assert recorded
    allowed = {*base("content"), "gen_ai.response.model", "gen_ai.token.type", "error.type"}
    for point in recorded:
        assert set(point.attributes or {}) <= allowed
        assert secret not in repr(dict(point.attributes or {}))


async def test_histograms_use_the_genai_advisory_buckets(reader: InMemoryMetricReader) -> None:
    await client(["ok"]).complete(request(), operation="buckets")

    [duration] = own(points(reader, DURATION), "buckets")
    [*_, token] = own(points(reader, TOKENS), "buckets")
    # Seconds, not the SDK's millisecond-shaped default of 0..10000.
    assert duration.explicit_bounds[:3] == (0.01, 0.02, 0.04)
    assert duration.explicit_bounds[-1] == 81.92
    assert token.explicit_bounds[:3] == (1, 4, 16)


# --- configuration -----------------------------------------------------------


def test_metrics_are_off_unless_enabled() -> None:
    assert configure_metrics(Settings()) is None


def test_metrics_are_a_separate_switch_from_tracing() -> None:
    # The compose stack traces to Jaeger, which has no metrics receiver.
    assert configure_metrics(Settings(otel_enabled=True)) is None


def test_the_default_reader_exports_periodically_over_otlp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[object] = []

    class RecordingReader(PeriodicExportingMetricReader):
        def __init__(self, exporter: MetricExporter) -> None:
            built.append(exporter)
            super().__init__(exporter)

    monkeypatch.setattr(sdk_export, "PeriodicExportingMetricReader", RecordingReader)

    provider = build_meter_provider(Settings(otel_metrics_enabled=True))
    provider.shutdown(timeout_millis=100)

    [exporter] = built
    assert type(exporter).__name__ == "OTLPMetricExporter"


def test_the_meter_provider_identifies_the_deployment() -> None:
    reader = InMemoryMetricReader()
    provider = build_meter_provider(Settings(environment="staging"), reader=reader)

    provider.get_meter("t").create_counter("probe").add(1)
    data = reader.get_metrics_data()
    provider.shutdown()

    assert data is not None
    resource = dict(data.resource_metrics[0].resource.attributes)
    assert resource["service.name"] == "enterprise-agent-platform"
    assert resource["deployment.environment.name"] == "staging"


def test_enabling_metrics_without_the_extra_fails_loudly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A None entry in sys.modules makes the import raise ImportError.
    monkeypatch.setitem(sys.modules, "opentelemetry.exporter.otlp.proto.http.metric_exporter", None)

    with pytest.raises(TracingUnavailableError, match="EAP_OTEL_METRICS_ENABLED"):
        build_meter_provider(Settings(otel_metrics_enabled=True))
