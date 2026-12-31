"""Build the LLM client from settings.

The choice of backend is deployment configuration, not application logic, so it
lives here instead of inside the client or the adapter. Everything the platform
calls a model through comes out of ``build_llm_client``.
"""

from __future__ import annotations

from anthropic import AsyncAnthropic, AsyncAnthropicBedrockMantle

from enterprise_agent_platform.config import Settings
from enterprise_agent_platform.demo.provider import DemoLLMProvider
from enterprise_agent_platform.llm.anthropic_provider import AnthropicProvider, AsyncAnthropicClient
from enterprise_agent_platform.llm.client import LLMClient
from enterprise_agent_platform.llm.provider import FakeLLMProvider, LLMProvider
from enterprise_agent_platform.llm.retry import RetryPolicy


def build_llm_client(settings: Settings) -> LLMClient:
    return LLMClient(
        _build_provider(settings),
        timeout_seconds=settings.llm_timeout_seconds,
        fallback=_build_fallback_provider(settings),
        retry=RetryPolicy(
            max_attempts=settings.llm_max_attempts,
            base_delay_seconds=settings.llm_retry_base_delay_seconds,
            max_delay_seconds=settings.llm_retry_max_delay_seconds,
        ),
    )


def build_anthropic_client(settings: Settings) -> AsyncAnthropicClient:
    """Construct the SDK client for the configured backend.

    Two deliberate settings: ``max_retries=0`` keeps retry policy with the
    caller (see ``anthropic_provider``), and the SDK timeout mirrors the
    client's own deadline so a call that ``LLMClient`` abandons also has its
    socket torn down instead of lingering in the pool.
    """
    if settings.llm_provider == "bedrock":
        return AsyncAnthropicBedrockMantle(
            aws_region=settings.aws_region,
            max_retries=0,
            timeout=settings.llm_timeout_seconds,
        )
    api_key = settings.anthropic_api_key
    return AsyncAnthropic(
        api_key=api_key.get_secret_value() if api_key is not None else None,
        max_retries=0,
        timeout=settings.llm_timeout_seconds,
    )


def _build_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "fake":
        # Offline placeholder: an unscripted call fails loudly rather than
        # silently returning something that looks like a model response.
        return FakeLLMProvider([])
    if settings.llm_provider == "demo":
        # Offline too, but scripted to drive the demo tools: the run loop, the
        # risk gate and the approval pause all execute for real.
        return DemoLLMProvider()
    return AnthropicProvider(
        build_anthropic_client(settings),
        model=settings.llm_model,
        name=settings.llm_provider,
    )


def _build_fallback_provider(settings: Settings) -> LLMProvider | None:
    """The fallback model on the primary's backend, with an SDK client of its own.

    A separate client means a separate connection pool and an independent
    lifecycle: closing one provider never closes the other's sockets.
    Settings validation guarantees the backend is a real one.
    """
    if settings.llm_fallback_model is None:
        return None
    return AnthropicProvider(
        build_anthropic_client(settings),
        model=settings.llm_fallback_model,
        name=settings.llm_provider,
    )
