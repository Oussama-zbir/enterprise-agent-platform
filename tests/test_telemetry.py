"""Tests for the OpenTelemetry spans the platform emits.

The trace is only useful if its shape holds: model and tool calls nested under
the run that made them, a resumed run continuing the task's conversation, and
failures that a backend can group by. And it is only safe if what the logs
refuse to carry — prompts, answers, tool arguments and results — stays out of
it too. Both are asserted against the spans the SDK actually records.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterator

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from enterprise_agent_platform.config import Settings
from enterprise_agent_platform.llm.client import LLMClient
from enterprise_agent_platform.llm.errors import LLMUnavailableError
from enterprise_agent_platform.llm.models import CompletionRequest, Message, Role, ToolCall
from enterprise_agent_platform.llm.provider import FakeLLMProvider
from enterprise_agent_platform.llm.retry import RetryPolicy
from enterprise_agent_platform.logging import JsonFormatter, RequestContextFilter
from enterprise_agent_platform.telemetry import (
    TracingUnavailableError,
    build_tracer_provider,
    configure_tracing,
    provider_attribute,
)
from enterprise_agent_platform.tools.models import RiskLevel, ToolExecutionError
from enterprise_agent_platform.tools.registry import ToolRegistry
from tests.test_agent_runner import (
    LookupArgs,
    answer,
    harness,
    lookup_tool,
    paused_run,
    tool_use,
)

_EXPORTER = InMemorySpanExporter()


@pytest.fixture(scope="module", autouse=True)
def _tracer_provider() -> None:
    """Install a recording provider once; the global can only be set once."""
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(_EXPORTER))
    trace.set_tracer_provider(provider)


@pytest.fixture
def spans() -> Iterator[InMemorySpanExporter]:
    _EXPORTER.clear()
    yield _EXPORTER
    _EXPORTER.clear()


def by_name(exporter: InMemorySpanExporter, prefix: str) -> list[ReadableSpan]:
    return [s for s in exporter.get_finished_spans() if s.name.startswith(prefix)]


def only(exporter: InMemorySpanExporter, prefix: str) -> ReadableSpan:
    matches = by_name(exporter, prefix)
    assert len(matches) == 1, [s.name for s in exporter.get_finished_spans()]
    return matches[0]


def attributes(span: ReadableSpan) -> dict[str, object]:
    return dict(span.attributes or {})


# --- run shape ---------------------------------------------------------------


async def test_model_and_tool_calls_are_children_of_the_run(
    spans: InMemorySpanExporter,
) -> None:
    h = await harness([tool_use(), answer()], tools=[lookup_tool()])

    await h.runner.run(h.task.id)

    run = only(spans, "invoke_agent")
    chats = by_name(spans, "chat")
    tool = only(spans, "execute_tool")
    assert run.name == "invoke_agent operations-agent"
    assert len(chats) == 2
    assert run.context is not None
    for child in (*chats, tool):
        assert child.parent is not None
        assert child.parent.span_id == run.context.span_id
        assert child.context is not None
        assert child.context.trace_id == run.context.trace_id


async def test_the_run_span_reports_outcome_counts_and_tokens(
    spans: InMemorySpanExporter,
) -> None:
    h = await harness([tool_use(), answer()], tools=[lookup_tool()])

    await h.runner.run(h.task.id)

    run = attributes(only(spans, "invoke_agent"))
    assert run["gen_ai.operation.name"] == "invoke_agent"
    assert run["gen_ai.provider.name"] == "fake"
    assert run["gen_ai.conversation.id"] == str(h.task.id)
    assert run["eap.run.trigger"] == "start"
    assert run["eap.run.outcome"] == "completed"
    assert (run["eap.run.steps"], run["eap.run.tool_calls"]) == (2, 1)
    # tool_use() spends 10/5 and answer() 7/3.
    assert (run["gen_ai.usage.input_tokens"], run["gen_ai.usage.output_tokens"]) == (17, 8)


async def test_a_failed_run_is_an_error_span_with_a_groupable_cause(
    spans: InMemorySpanExporter,
) -> None:
    h = await harness([tool_use(), tool_use()], tools=[lookup_tool()], max_steps=2)

    await h.runner.run(h.task.id)

    run = only(spans, "invoke_agent")
    assert run.status.status_code is StatusCode.ERROR
    assert attributes(run)["error.type"] == "step_budget_exhausted"
    assert attributes(run)["eap.run.outcome"] == "failed"


async def test_a_model_failure_marks_both_the_call_and_the_run(
    spans: InMemorySpanExporter,
) -> None:
    h = await harness([LLMUnavailableError("down")])

    await h.runner.run(h.task.id)

    chat = only(spans, "chat")
    assert chat.status.status_code is StatusCode.ERROR
    assert attributes(chat)["error.type"] == "LLMUnavailableError"
    assert attributes(chat)["eap.llm.retryable"] is True
    assert not chat.events  # the exception message is not attached to the span
    assert attributes(only(spans, "invoke_agent"))["error.type"] == "model_error"


async def test_a_retried_model_call_is_one_span_per_attempt_under_the_run(
    spans: InMemorySpanExporter,
) -> None:
    h = await harness([LLMUnavailableError("down"), answer()], retry=RetryPolicy(max_attempts=2))

    await h.runner.run(h.task.id)

    run = only(spans, "invoke_agent")
    assert run.status.status_code is StatusCode.UNSET
    failed, answered = sorted(by_name(spans, "chat"), key=lambda s: s.start_time or 0)
    assert attributes(failed)["eap.llm.attempt"] == 1
    assert attributes(failed)["error.type"] == "LLMUnavailableError"
    assert failed.status.status_code is StatusCode.ERROR
    assert attributes(answered)["eap.llm.attempt"] == 2
    assert answered.status.status_code is StatusCode.UNSET
    assert {failed.parent.span_id, answered.parent.span_id} == {run.context.span_id}  # type: ignore[union-attr]
    # The backoff is an event on the run, between the two attempts.
    [retry] = [e for e in run.events if e.name == "eap.llm.retry"]
    event = dict(retry.attributes or {})
    assert (event["eap.llm.attempt"], event["error.type"]) == (1, "LLMUnavailableError")
    assert 0 <= event["eap.llm.retry_delay_ms"] <= 500  # type: ignore[operator]


async def test_a_fallback_shows_which_model_was_asked_and_why_it_switched(
    spans: InMemorySpanExporter,
) -> None:
    client = LLMClient(
        FakeLLMProvider([LLMUnavailableError("down")], model="big-model"),
        fallback=FakeLLMProvider(["ok"], model="small-model"),
        timeout_seconds=5,
    )

    with trace.get_tracer("test").start_as_current_span("invoke_agent"):
        await client.complete(
            CompletionRequest(messages=(Message(role=Role.USER, content="hi"),)),
            operation="plan",
        )

    failed, answered = sorted(by_name(spans, "chat"), key=lambda s: s.start_time or 0)
    assert attributes(failed)["gen_ai.request.model"] == "big-model"
    assert attributes(failed)["eap.llm.fallback"] is False
    assert failed.status.status_code is StatusCode.ERROR
    assert attributes(answered)["gen_ai.request.model"] == "small-model"
    assert attributes(answered)["eap.llm.fallback"] is True
    assert answered.name == "chat small-model"
    [event] = [e for e in only(spans, "invoke_agent").events if e.name == "eap.llm.fallback"]
    assert dict(event.attributes or {}) == {
        "error.type": "LLMUnavailableError",
        "gen_ai.request.model": "small-model",
    }


# --- approvals ---------------------------------------------------------------


async def test_a_pause_is_an_event_and_an_outcome_not_an_error(
    spans: InMemorySpanExporter,
) -> None:
    await paused_run()

    run = only(spans, "invoke_agent")
    assert run.status.status_code is not StatusCode.ERROR
    assert attributes(run)["eap.run.outcome"] == "awaiting_approval"
    [event] = [e for e in run.events if e.name == "eap.approval.requested"]
    assert list((event.attributes or {})["eap.approval.tools"]) == ["lookup_invoice"]  # type: ignore[arg-type]
    assert not by_name(spans, "execute_tool")  # nothing ran before the decision


async def test_a_resumed_run_continues_the_conversation_without_recounting_tokens(
    spans: InMemorySpanExporter,
) -> None:
    p = await paused_run(follow_up=[answer()])
    spans.clear()

    await p.harness.runner.resume(p.harness.task.id, approved_by="manager-1")

    run = attributes(only(spans, "invoke_agent"))
    assert run["gen_ai.conversation.id"] == str(p.harness.task.id)
    assert run["eap.run.trigger"] == "approval"
    assert run["eap.approval.decision"] == "approved"
    assert run["eap.run.outcome"] == "completed"
    # Steps are the task's running total; tokens are only what the resume spent.
    assert run["eap.run.steps"] == 2
    assert (run["gen_ai.usage.input_tokens"], run["gen_ai.usage.output_tokens"]) == (7, 3)
    assert len(by_name(spans, "execute_tool")) == 1


async def test_a_rejection_is_traced_but_is_not_an_agent_invocation(
    spans: InMemorySpanExporter,
) -> None:
    p = await paused_run()
    spans.clear()

    await p.harness.runner.reject(p.harness.task.id, rejected_by="manager-1")

    span = only(spans, "reject_approval")
    assert "gen_ai.operation.name" not in attributes(span)
    assert attributes(span)["eap.approval.decision"] == "rejected"
    assert attributes(span)["eap.run.outcome"] == "cancelled"
    assert not by_name(spans, "invoke_agent")


async def test_identities_are_left_to_the_audit_trail(spans: InMemorySpanExporter) -> None:
    p = await paused_run(follow_up=[answer()])
    await p.harness.runner.resume(p.harness.task.id, approved_by="manager-1")

    assert len(spans.get_finished_spans()) >= 4  # run, chat, resume, tool, chat
    for span in spans.get_finished_spans():
        values = [str(v) for v in attributes(span).values()]
        assert not any("manager-1" in v or "analyst-1" in v for v in values), span.name


# --- model and tool spans ----------------------------------------------------


async def test_a_chat_span_carries_genai_attributes_but_no_content(
    spans: InMemorySpanExporter,
) -> None:
    secret = "customer IBAN DE89370400440532013000"
    client = LLMClient(FakeLLMProvider([f"reply about {secret}"]), timeout_seconds=5)

    await client.complete(
        CompletionRequest(messages=(Message(role=Role.USER, content=secret),), max_tokens=64),
        operation="probe",
    )

    span = only(spans, "chat")
    assert span.name == "chat fake-model"
    assert span.kind is trace.SpanKind.CLIENT
    attrs = attributes(span)
    assert attrs["gen_ai.operation.name"] == "chat"
    assert attrs["gen_ai.request.max_tokens"] == 64
    assert attrs["gen_ai.response.model"] == "fake-model"
    assert list(attrs["gen_ai.response.finish_reasons"]) == ["end_turn"]  # type: ignore[call-overload]
    assert attrs["eap.llm.operation"] == "probe"
    assert secret not in repr(span.to_json())


async def test_tool_spans_record_outcome_and_risk_but_not_arguments_or_errors(
    spans: InMemorySpanExporter,
) -> None:
    async def leaky(args: LookupArgs) -> str:
        raise RuntimeError(f"postgres://admin:hunter2@db/{args.invoice_id}")

    async def missing(args: LookupArgs) -> str:
        raise ToolExecutionError(f"no invoice {args.invoice_id}")

    registry = ToolRegistry([lookup_tool(risk=RiskLevel.WRITE, handler=leaky)])
    await registry.execute(ToolCall(id="c1", name="lookup_invoice", arguments={"invoice_id": "X"}))
    await registry.execute(ToolCall(id="c2", name="nope", arguments={}))
    missing_registry = ToolRegistry([lookup_tool(handler=missing)])
    await missing_registry.execute(
        ToolCall(id="c3", name="lookup_invoice", arguments={"invoice_id": "INV-9"})
    )

    first, second, third = spans.get_finished_spans()
    assert first.name == "execute_tool lookup_invoice"
    assert attributes(first) == {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "lookup_invoice",
        "gen_ai.tool.call.id": "c1",
        "eap.tool.outcome": "error",
        "eap.tool.risk": "write",
        "error.type": "RuntimeError",
    }
    assert first.status.status_code is StatusCode.ERROR
    assert not first.events  # no recorded exception, so no leaked message
    assert "hunter2" not in first.to_json()
    assert attributes(second)["eap.tool.outcome"] == "unknown_tool"
    assert "eap.tool.risk" not in attributes(second)
    assert attributes(third)["error.type"] == "tool_error"
    assert "INV-9" not in third.to_json()


# --- configuration and log correlation ----------------------------------------


def test_tracing_is_off_unless_enabled() -> None:
    assert configure_tracing(Settings()) is None


def test_the_exporting_provider_identifies_the_deployment() -> None:
    exporter = InMemorySpanExporter()
    provider = build_tracer_provider(Settings(environment="staging"), exporter=exporter)

    with provider.get_tracer("t").start_as_current_span("probe"):
        pass
    provider.shutdown()

    [span] = exporter.get_finished_spans()
    resource = dict(span.resource.attributes)
    assert resource["service.name"] == "enterprise-agent-platform"
    assert resource["deployment.environment.name"] == "staging"


def test_enabling_tracing_without_the_extra_fails_loudly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A None entry in sys.modules makes the import raise ImportError.
    monkeypatch.setitem(sys.modules, "opentelemetry.exporter.otlp.proto.http.trace_exporter", None)

    with pytest.raises(TracingUnavailableError, match="'otel' extra"):
        build_tracer_provider(Settings(otel_enabled=True))


@pytest.mark.parametrize(
    ("configured", "expected"),
    [("anthropic", "anthropic"), ("bedrock", "aws.bedrock"), ("demo", "demo")],
)
def test_provider_names_follow_the_genai_registry(configured: str, expected: str) -> None:
    assert provider_attribute(configured) == expected


def test_logs_written_inside_a_span_carry_its_trace_id(spans: InMemorySpanExporter) -> None:
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "inside", None, None)
    outside = logging.LogRecord("t", logging.INFO, __file__, 1, "outside", None, None)
    log_filter = RequestContextFilter()

    with trace.get_tracer("t").start_as_current_span("probe") as span:
        log_filter.filter(record)
    log_filter.filter(outside)

    payload = json.loads(JsonFormatter().format(record))
    context = span.get_span_context()
    assert payload["trace_id"] == format(context.trace_id, "032x")
    assert payload["span_id"] == format(context.span_id, "016x")
    assert "trace_id" not in json.loads(JsonFormatter().format(outside))
