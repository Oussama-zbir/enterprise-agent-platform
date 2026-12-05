"""OpenTelemetry tracing for agent runs, model calls and tool calls.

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
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from opentelemetry import trace

from enterprise_agent_platform import __version__

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SpanExporter

    from enterprise_agent_platform.config import Settings

tracer: Final = trace.get_tracer("enterprise_agent_platform", __version__)

AGENT_NAME: Final = "operations-agent"

# Values of `gen_ai.provider.name` for the backends this platform can be
# configured with. `bedrock` is the registry name for Anthropic models on AWS;
# the offline backends keep their own names, so a trace from a test or a demo
# can never be mistaken for one that spent money.
_PROVIDER_NAMES: Final = {"anthropic": "anthropic", "bedrock": "aws.bedrock"}


def provider_attribute(provider: str) -> str:
    """The ``gen_ai.provider.name`` value for a configured backend name."""
    return _PROVIDER_NAMES.get(provider, provider)


class TracingUnavailableError(RuntimeError):
    """Tracing was enabled but the ``otel`` extra is not installed."""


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
        from opentelemetry.sdk.resources import Resource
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

    resource = Resource.create(
        {
            "service.name": settings.app_name,
            "service.version": __version__,
            "deployment.environment.name": settings.environment,
        }
    )
    provider = TracerProvider(resource=resource)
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
