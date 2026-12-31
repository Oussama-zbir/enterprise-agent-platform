"""LLM client: the single entry point agent code uses to call a model.

Wraps any ``LLMProvider`` with the concerns every call needs regardless of
vendor: a hard timeout per attempt, bounded retries of transient failures (see
``retry``), structured-output validation, and one log record per attempt with
provider, model, token usage, and latency. Records are emitted in the
caller's context, so calls made while handling an HTTP request carry its
``request_id``. Prompt and response text are never logged — they may contain
customer data — only their sizes.

Each attempt is also a ``chat`` span (OpenTelemetry GenAI conventions) carrying
the same numbers, so a trace shows every model call of a run with its tokens,
finish reason and latency, nested under the run that made it. Retries are
separate spans numbered by ``eap.llm.attempt`` — as HTTP clients trace each
resend — so a failed attempt keeps its own error and duration instead of being
folded into the one that succeeded, and the backoff shows as a gap between them.

Every attempt is also recorded in the GenAI client metrics: its duration in
``gen_ai.client.operation.duration`` (with ``error.type`` when it failed, so a
latency chart can separate timeouts from answers) and, when it answered, its
input and output tokens in ``gen_ai.client.token.usage``. Metric attributes are
bounded by configuration — provider, model, calling step — never by request
content, so the series count stays fixed however much traffic there is.

A deployment may name a fallback provider — in practice the same backend with a
different model. It is called only when the primary's failure is still
*transient* after its retries ran out: a timeout, a rate limit or an outage is a
property of that model's capacity right now, and a second model has capacity
of its own. Anything else — a rejected request, a refusal, invalid output — is
raised unchanged, because a different model would either fail the same way or
quietly mask a bug that should page someone. The fallback gets the same retry
policy, so the worst-case latency of a call is twice the primary's. Every
attempt carries ``gen_ai.request.model`` and ``eap.llm.fallback``, so traces and
metrics show which model was asked, not only which one answered.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable

from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from pydantic import BaseModel, ValidationError

from enterprise_agent_platform.llm.errors import (
    LLMError,
    LLMRefusalError,
    LLMTimeoutError,
    StructuredOutputError,
)
from enterprise_agent_platform.llm.models import Completion, CompletionRequest, StopReason
from enterprise_agent_platform.llm.provider import LLMProvider
from enterprise_agent_platform.llm.retry import RetryPolicy
from enterprise_agent_platform.telemetry import (
    llm_operation_duration,
    llm_token_usage,
    provider_attribute,
    tracer,
)

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(
        self,
        provider: LLMProvider,
        *,
        timeout_seconds: float,
        fallback: LLMProvider | None = None,
        retry: RetryPolicy | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        """``sleep`` and ``jitter`` exist so tests can run backoff without waiting."""
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._provider = provider
        self._fallback = fallback
        self._timeout_seconds = timeout_seconds
        self._retry = retry if retry is not None else RetryPolicy()
        self._sleep = sleep
        self._jitter = jitter

    @property
    def provider_name(self) -> str:
        return self._provider.name

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry

    @property
    def fallback_model(self) -> str | None:
        return self._fallback.model if self._fallback is not None else None

    async def aclose(self) -> None:
        """Release the providers' resources; the client is unusable afterwards."""
        try:
            await self._provider.aclose()
        finally:
            if self._fallback is not None:
                await self._fallback.aclose()

    async def complete(self, request: CompletionRequest, *, operation: str) -> Completion:
        """Call the provider, retrying transient failures under the retry policy.

        If the primary still fails transiently once its attempts are spent and a
        fallback is configured, the same request goes to the fallback, under the
        same policy.

        ``operation`` names the calling step (e.g. ``"plan"``) so logs can be
        aggregated per use case rather than per prompt.

        Raises:
            LLMTimeoutError: if the last attempt did not answer within the timeout.
            LLMError: the last attempt's provider failure, unchanged. When the
                fallback also failed, that is the fallback's error, chained to
                the primary's.
        """
        try:
            return await self._with_retries(self._provider, request, operation)
        except LLMError as exc:
            if self._fallback is None or not exc.retryable:
                raise
            self._record_fallback(exc, operation, self._fallback)
            # Raised inside this handler, a fallback failure keeps the primary's
            # error as its __context__, so neither cause is lost.
            return await self._with_retries(self._fallback, request, operation)

    async def _with_retries(
        self, provider: LLMProvider, request: CompletionRequest, operation: str
    ) -> Completion:
        attempt = 1
        while True:
            try:
                return await self._attempt(provider, request, operation, attempt)
            except LLMError as exc:
                delay = self._retry.delay_before_retry(exc, attempt, self._jitter())
                if delay is None:
                    raise
                self._record_retry(provider, exc, operation, attempt, delay)
            # The wait sits outside the attempt's span, so a span's duration is
            # the provider's latency and the backoff shows as the gap between.
            await self._sleep(delay)
            attempt += 1

    async def _attempt(
        self, provider: LLMProvider, request: CompletionRequest, operation: str, attempt: int
    ) -> Completion:
        is_fallback = provider is self._fallback
        log_fields: dict[str, object] = {
            "provider": provider.name,
            "request_model": provider.model,
            "fallback": is_fallback,
            "operation": operation,
            "message_count": len(request.messages),
            "prompt_chars": sum(len(m.content) for m in request.messages),
            "tool_count": len(request.tools),
            "attempt": attempt,
        }
        # The request model separates the primary's series from the fallback's
        # even for failed calls, which never learn a response model.
        metric_attributes: dict[str, str] = {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": provider_attribute(provider.name),
            "gen_ai.request.model": provider.model,
            "eap.llm.operation": operation,
        }
        with tracer.start_as_current_span(
            "chat",
            kind=SpanKind.CLIENT,
            attributes={
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": provider_attribute(provider.name),
                "gen_ai.request.model": provider.model,
                "gen_ai.request.max_tokens": request.max_tokens,
                "eap.llm.operation": operation,
                "eap.llm.message_count": len(request.messages),
                "eap.llm.tool_count": len(request.tools),
                "eap.llm.attempt": attempt,
                "eap.llm.fallback": is_fallback,
            },
            # Failures are recorded below as `error.type`; the default would
            # also attach the exception message, which can quote the request.
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            return await self._complete(provider, request, span, log_fields, metric_attributes)

    async def _complete(
        self,
        provider: LLMProvider,
        request: CompletionRequest,
        span: Span,
        log_fields: dict[str, object],
        metric_attributes: dict[str, str],
    ) -> Completion:
        started = time.perf_counter()
        try:
            async with asyncio.timeout(self._timeout_seconds):
                completion = await provider.complete(request)
        except TimeoutError:
            error: Exception = LLMTimeoutError(
                f"{provider.name} did not respond within {self._timeout_seconds}s"
            )
            self._log_failure(error, started, log_fields, span, metric_attributes)
            raise error from None
        except Exception as exc:
            self._log_failure(exc, started, log_fields, span, metric_attributes)
            raise
        duration_seconds = time.perf_counter() - started
        metric_attributes = {**metric_attributes, "gen_ai.response.model": completion.model}
        llm_operation_duration.record(duration_seconds, metric_attributes)
        usage = completion.usage
        llm_token_usage.record(
            usage.input_tokens, {**metric_attributes, "gen_ai.token.type": "input"}
        )
        llm_token_usage.record(
            usage.output_tokens, {**metric_attributes, "gen_ai.token.type": "output"}
        )

        # The request model is the provider's configuration, not the request's,
        # so the span is named after the model that actually answered.
        span.update_name(f"chat {completion.model}")
        span.set_attributes(
            {
                "gen_ai.response.model": completion.model,
                "gen_ai.response.finish_reasons": [completion.stop_reason.value],
                "gen_ai.usage.input_tokens": completion.usage.input_tokens,
                "gen_ai.usage.output_tokens": completion.usage.output_tokens,
                "eap.llm.tool_calls": [call.name for call in completion.tool_calls],
            }
        )
        logger.info(
            "llm.call.completed",
            extra={
                **log_fields,
                "model": completion.model,
                "stop_reason": completion.stop_reason.value,
                "input_tokens": completion.usage.input_tokens,
                "output_tokens": completion.usage.output_tokens,
                "response_chars": len(completion.text),
                # Tool names are schema, not user data, so they are safe to log
                # and show which capabilities the model actually reaches for.
                "tool_calls": [call.name for call in completion.tool_calls],
                "duration_ms": round(duration_seconds * 1000, 2),
            },
        )
        return completion

    async def complete_structured[T: BaseModel](
        self, request: CompletionRequest, schema: type[T], *, operation: str
    ) -> T:
        """Call the provider and validate the response as ``schema``.

        The schema is attached to the request so providers with native
        structured outputs can enforce it; validation here is the guarantee.

        Raises:
            ValueError: if the request also offers tools — a turn that ends in a
                tool call produces no JSON to validate, so the two modes are
                kept apart instead of failing confusingly at parse time.
            LLMRefusalError: if the model declined to answer.
            StructuredOutputError: if the output was truncated or does not match.
        """
        if request.tools:
            raise ValueError("complete_structured cannot be combined with tools")
        request = request.model_copy(update={"output_schema": schema.model_json_schema()})
        completion = await self.complete(request, operation=operation)

        if completion.stop_reason is StopReason.REFUSAL:
            raise LLMRefusalError(f"model refused structured output for '{operation}'")
        if completion.stop_reason is StopReason.MAX_TOKENS:
            raise StructuredOutputError(
                f"output for '{operation}' was truncated at max_tokens={request.max_tokens}",
                raw_text=completion.text,
            )
        try:
            return schema.model_validate_json(completion.text)
        except ValidationError as exc:
            logger.warning(
                "llm.structured_output.invalid",
                extra={
                    "operation": operation,
                    "schema": schema.__name__,
                    "error_count": exc.error_count(),
                },
            )
            raise StructuredOutputError(
                f"output for '{operation}' does not match {schema.__name__}: "
                f"{exc.error_count()} validation error(s)",
                raw_text=completion.text,
            ) from exc

    def _log_failure(
        self,
        error: Exception,
        started: float,
        fields: dict[str, object],
        span: Span,
        metric_attributes: dict[str, str],
    ) -> None:
        error_type = type(error).__name__
        retryable = isinstance(error, LLMError) and error.retryable
        llm_operation_duration.record(
            time.perf_counter() - started, {**metric_attributes, "error.type": error_type}
        )
        span.set_attributes({"error.type": error_type, "eap.llm.retryable": retryable})
        span.set_status(Status(StatusCode.ERROR, error_type))
        logger.warning(
            "llm.call.failed",
            extra={
                **fields,
                "error_type": error_type,
                "retryable": retryable,
                "duration_ms": _elapsed_ms(started),
            },
        )

    def _record_fallback(self, error: LLMError, operation: str, fallback: LLMProvider) -> None:
        trace.get_current_span().add_event(
            "eap.llm.fallback",
            {
                "error.type": type(error).__name__,
                "gen_ai.request.model": fallback.model,
            },
        )
        logger.warning(
            "llm.call.falling_back",
            extra={
                "provider": self.provider_name,
                "operation": operation,
                "primary_model": self._provider.model,
                "fallback_model": fallback.model,
                "error_type": type(error).__name__,
            },
        )

    def _record_retry(
        self, provider: LLMProvider, error: LLMError, operation: str, attempt: int, delay: float
    ) -> None:
        delay_ms = round(delay * 1000, 2)
        trace.get_current_span().add_event(
            "eap.llm.retry",
            {
                "eap.llm.attempt": attempt,
                "error.type": type(error).__name__,
                "eap.llm.retry_delay_ms": delay_ms,
            },
        )
        logger.info(
            "llm.call.retrying",
            extra={
                "provider": provider.name,
                "request_model": provider.model,
                "operation": operation,
                "failed_attempt": attempt,
                "max_attempts": self._retry.max_attempts,
                "error_type": type(error).__name__,
                "delay_ms": delay_ms,
            },
        )


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)
