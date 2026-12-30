"""OpenTelemetry tracing and metrics for agent runs, model calls and tool calls.

The platform instruments itself against the OpenTelemetry *API* only, which is
a no-op until a tracer provider is installed. Exporting is opt-in: with
``EAP_OTEL_ENABLED=true`` the lifespan installs an SDK provider that batches
spans to an OTLP/HTTP collector, configured by the standard ``OTEL_EXPORTER_OTLP_*``
variables. The SDK and exporter are the ``otel`` extra, so a deployment that
does not trace does not carry them.

Span shapes follow the OpenTelemetry GenAI semantic conventions where they
exist — ``invoke_agent`` for a run, ``chat`` for a model call, ``execute_tool``
for a tool call, with the ``gen_ai.*`` attribute names a GenAI-aware backend
groups and charts by. What the conventions do not cover (task id, approval
pauses, tool risk, the run's outcome) is under ``eap.*``.

Prompt and response text, tool arguments and tool results are never recorded,
for the same reason they are never logged: they may carry customer data, and a
trace backend is usually readable by more people than the database is. Spans
carry sizes, names, counts and outcomes — enough to see where a run spent its
steps, tokens and time.

Metrics answer the questions a trace cannot without being sampled and summed:
the latency distribution of model calls and how many tokens they consume, per
provider, model and calling step. They are the two GenAI client metrics,
``gen_ai.client.operation.duration`` and ``gen_ai.client.token.usage``, with the
conventions' advisory bucket boundaries. Exporting them is a separate switch,
``EAP_OTEL_METRICS_ENABLED``, because a trace-only backend such as the compose
stack's Jaeger has no metrics receiver to send them to.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from opentelemetry import metrics, trace

from enterprise_agent_platform import __version__

if TYPE_CHECKING:
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import MetricReader
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SpanExporter

    from enterprise_agent_platform.config import Settings

tracer: Final = trace.get_tracer("enterprise_agent_platform", __version__)

meter: Final = metrics.get_meter("enterprise_agent_platform", __version__)

AGENT_NAME: Final = "operations-agent"

# Instruments are created once against the global meter, which delegates to
# whichever provider is installed later; until then recording is a no-op.
# Bucket boundaries are the GenAI conventions' advice: a default SDK histogram
# (0-10000, tuned for milliseconds) would put every model call in a few buckets.
llm_operation_duration: Final = meter.create_histogram(
    "gen_ai.client.operation.duration",
    unit="s",
    description="Duration of a model call attempt, failed or not.",
    explicit_bucket_boundaries_advisory=[
        0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92,
    ],
)  # fmt: skip
llm_token_usage: Final = meter.create_histogram(
    "gen_ai.client.token.usage",
    unit="{token}",
    description="Tokens per model call, by gen_ai.token.type (input or output).",
    explicit_bucket_boundaries_advisory=[
        1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216,
    ],
)  # fmt: skip

# Values of `gen_ai.provider.name` for the backends this platform can be
# configured with. `bedrock` is the registry name for Anthropic models on AWS;
# the offline backends keep their own names, so a trace from a test or a demo
# can never be mistaken for one that spent money.
_PROVIDER_NAMES: Final = {"anthropic": "anthropic", "bedrock": "aws.bedrock"}


def provider_attribute(provider: str) -> str:
    """The ``gen_ai.provider.name`` value for a configured backend name."""
    return _PROVIDER_NAMES.get(provider, provider)


class TracingUnavailableError(RuntimeError):
    """Tracing or metrics were enabled but the ``otel`` extra is not installed."""


def _resource(settings: Settings) -> Resource:
    from opentelemetry.sdk.resources import Resource

    return Resource.create(
        {
            "service.name": settings.app_name,
            "service.version": __version__,
            "deployment.environment.name": settings.environment,
        }
    )


def build_tracer_provider(
    settings: Settings, *, exporter: SpanExporter | None = None
) -> TracerProvider:
    """Build an SDK tracer provider that batches spans to ``exporter``.

    ``exporter`` defaults to OTLP over HTTP, which reads its endpoint, headers
    and timeout from the standard ``OTEL_EXPORTER_OTLP_*`` variables. Resource
    attributes set in ``OTEL_RESOURCE_ATTRIBUTES`` are merged in; the service
    identity set here wins, so a trace always says which deployment made it.

    Raises:
        TracingUnavailableError: if the SDK or the exporter is not installed.
    """
    try:
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        if exporter is None:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            exporter = OTLPSpanExporter()
    except ImportError as exc:
        raise TracingUnavailableError(
            "EAP_OTEL_ENABLED=true needs the 'otel' extra: "
            "pip install 'enterprise-agent-platform[otel]'"
        ) from exc

    provider = TracerProvider(resource=_resource(settings))
    provider.add_span_processor(BatchSpanProcessor(exporter))
    return provider


def configure_tracing(settings: Settings) -> TracerProvider | None:
    """Install the exporting provider globally if tracing is enabled.

    Returns the provider so the caller can flush and shut it down on exit;
    spans still buffered in the batch processor are otherwise lost on shutdown.
    """
    if not settings.otel_enabled:
        return None
    provider = build_tracer_provider(settings)
    trace.set_tracer_provider(provider)
    return provider


def build_meter_provider(
    settings: Settings, *, reader: MetricReader | None = None
) -> MeterProvider:
    """Build an SDK meter provider that exports through ``reader``.

    ``reader`` defaults to a periodic reader over OTLP/HTTP, configured like the
    span exporter by the standard ``OTEL_EXPORTER_OTLP_*`` variables, with the
    interval in ``OTEL_METRIC_EXPORT_INTERVAL`` (60 s unless set).

    Raises:
        TracingUnavailableError: if the SDK or the exporter is not installed.
    """
    try:
        from opentelemetry.sdk.metrics import MeterProvider

        if reader is None:
            from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
                OTLPMetricExporter,
            )
            from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

            reader = PeriodicExportingMetricReader(OTLPMetricExporter())
    except ImportError as exc:
        raise TracingUnavailableError(
            "EAP_OTEL_METRICS_ENABLED=true needs the 'otel' extra: "
            "pip install 'enterprise-agent-platform[otel]'"
        ) from exc

    return MeterProvider(resource=_resource(settings), metric_readers=[reader])


def configure_metrics(settings: Settings) -> MeterProvider | None:
    """Install the exporting meter provider globally if metrics are enabled.

    Returns the provider so the caller can shut it down on exit, which exports
    what was recorded since the last periodic collection.
    """
    if not settings.otel_metrics_enabled:
        return None
    provider = build_meter_provider(settings)
    metrics.set_meter_provider(provider)
    return provider
