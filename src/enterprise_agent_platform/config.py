"""Application configuration.

Environment-based settings loaded via Pydantic Settings. All values can be
overridden with ``EAP_``-prefixed environment variables or an ``.env`` file.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from enterprise_agent_platform.auth.models import APIClient
from enterprise_agent_platform.mcp.policy import MCPServerConfig
from enterprise_agent_platform.tools.models import RiskLevel

Environment = Literal["development", "staging", "production", "test"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
LLMProviderName = Literal["fake", "demo", "anthropic", "bedrock"]
TaskStoreName = Literal["memory", "postgres"]


class Settings(BaseSettings):
    """Runtime configuration for the platform."""

    model_config = SettingsConfigDict(
        env_prefix="EAP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "enterprise-agent-platform"
    environment: Environment = "development"
    log_level: LogLevel = "INFO"
    debug: bool = Field(
        default=False,
        description="Enable verbose framework behaviour; never enable in production.",
    )

    otel_enabled: bool = Field(
        default=False,
        description=(
            "Export OpenTelemetry traces of agent runs, model calls and tool calls over "
            "OTLP/HTTP. The collector is set with the standard OTEL_EXPORTER_OTLP_* "
            "variables; needs the 'otel' extra."
        ),
    )
    otel_metrics_enabled: bool = Field(
        default=False,
        description=(
            "Export the GenAI client metrics (model call duration, token usage) over "
            "OTLP/HTTP to the same collector. Separate from EAP_OTEL_ENABLED because "
            "a trace-only backend has no metrics endpoint; needs the 'otel' extra."
        ),
    )

    llm_provider: LLMProviderName = Field(
        default="fake",
        description=(
            "Model backend. 'fake' is offline only: every call raises. 'demo' is the "
            "scripted stand-in that drives the shipped demo without an API key."
        ),
    )
    llm_model: str = Field(
        default="claude-opus-5",
        description="Model ID. Bedrock IDs carry an 'anthropic.' prefix.",
    )
    llm_fallback_model: str | None = Field(
        default=None,
        description=(
            "Model on the same backend to call when EAP_LLM_MODEL still fails with a timeout, "
            "rate limit or outage after its retries. Other failures are never re-routed. "
            "Unset disables fallback."
        ),
    )
    llm_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        description="Deadline for a single model call attempt, enforced by LLMClient.",
    )
    llm_max_attempts: int = Field(
        default=3,
        ge=1,
        le=10,
        description=(
            "Attempts per model call, including the first. Only failures the taxonomy marks "
            "retryable (timeout, rate limit, unavailable) are retried; 1 disables retries."
        ),
    )
    llm_retry_base_delay_seconds: float = Field(
        default=0.5,
        ge=0,
        description="Backoff ceiling after the first failed attempt; doubles per attempt.",
    )
    llm_retry_max_delay_seconds: float = Field(
        default=8.0,
        ge=0,
        description=(
            "Longest wait between attempts. A rate limit whose retry-after exceeds it fails "
            "immediately instead of holding the request open."
        ),
    )
    anthropic_api_key: SecretStr | None = Field(
        default=None,
        description="Falls back to the SDK's own credential resolution when unset.",
    )
    aws_region: str = Field(default="us-east-1", description="Region for the Bedrock backend.")

    agent_max_steps: int = Field(
        default=8,
        ge=1,
        le=50,
        description="Model calls allowed in one agent run; bounds cost and tool loops.",
    )
    agent_max_tokens: int = Field(
        default=1024, ge=1, description="Output token budget for a single agent step."
    )
    agent_auto_approve_up_to: RiskLevel = Field(
        default=RiskLevel.READ,
        description="Highest tool risk an agent may run unattended; above it, a human decides.",
    )

    run_lease_seconds: float = Field(
        default=300.0,
        gt=0,
        description=(
            "How long a running task stays claimed without its process checking in. The runner "
            "renews it before every model call; once it lapses the task is failed as orphaned. "
            "Must outlast one step: the model call with all retries and fallback, plus tools."
        ),
    )
    run_sweep_interval_seconds: float = Field(
        default=30.0,
        gt=0,
        description="How often each replica looks for running tasks whose lease has lapsed.",
    )

    demo_tools: bool = Field(
        default=False,
        description=(
            "Register the synthetic accounts-payable tools so the platform can be run "
            "end to end out of the box. Never enable in a real deployment."
        ),
    )

    mcp_servers: tuple[MCPServerConfig, ...] = Field(
        default=(),
        description=(
            "MCP servers whose tools the agent may call, as a JSON list. Each entry names the "
            "server, the command that runs it, and the risk this deployment assigns to its "
            "tools; risk is never read from the server itself."
        ),
    )

    api_clients: tuple[APIClient, ...] = Field(
        default=(),
        description=(
            "Credentials this deployment issues, as a JSON list of {subject, token, scopes}. "
            "Empty means nothing can authenticate and every /tasks call is a 401 — the API "
            "is closed by default rather than open by default."
        ),
    )
    approval_requires_second_person: bool = Field(
        default=True,
        description=(
            "Refuse an approval from the subject that requested the task. Turning this off "
            "keeps the approval gate but removes separation of duties from it."
        ),
    )

    task_store: TaskStoreName = Field(
        default="memory",
        description="Task persistence backend. 'memory' is per-process and lost on restart.",
    )
    database_url: SecretStr | None = Field(
        default=None,
        description="postgresql://user:password@host:5432/database, for task_store='postgres'.",
    )
    database_pool_min_size: int = Field(
        default=1, ge=0, description="Connections kept open per process."
    )
    database_pool_max_size: int = Field(
        default=10,
        ge=1,
        description="Connection ceiling per process; replicas multiply it against the server's.",
    )
    database_command_timeout_seconds: float = Field(
        default=10.0,
        gt=0,
        description="Deadline for a single statement, so a blocked write fails instead of hanging.",
    )

    @model_validator(mode="after")
    def _order_retry_delays(self) -> Settings:
        if self.llm_retry_max_delay_seconds < self.llm_retry_base_delay_seconds:
            raise ValueError(
                "EAP_LLM_RETRY_MAX_DELAY_SECONDS must be at least EAP_LLM_RETRY_BASE_DELAY_SECONDS"
            )
        return self

    @property
    def worst_case_model_call_seconds(self) -> float:
        """The longest one model call can legitimately take under this configuration.

        Every attempt running to its deadline, the longest backoff between each,
        and the whole sequence again on the fallback model.
        """
        attempts = self.llm_max_attempts
        one_model = (
            attempts * self.llm_timeout_seconds + (attempts - 1) * self.llm_retry_max_delay_seconds
        )
        return one_model * (2 if self.llm_fallback_model else 1)

    @model_validator(mode="after")
    def _lease_outlasts_a_model_call(self) -> Settings:
        """Refuse a lease a healthy run could lose while waiting on the model.

        The lease is renewed between steps, so a step longer than the lease gets
        a live run failed as orphaned. Tool time is not included — it is
        unbounded in general — so this is a floor, not a guarantee.
        """
        if self.run_lease_seconds <= self.worst_case_model_call_seconds:
            raise ValueError(
                f"EAP_RUN_LEASE_SECONDS={self.run_lease_seconds:g} must exceed the longest a "
                f"model call can take with retries and fallback "
                f"({self.worst_case_model_call_seconds:g}s)"
            )
        return self

    @model_validator(mode="after")
    def _fallback_model_is_a_second_real_model(self) -> Settings:
        """A fallback only means something when there is a real model to fall back from."""
        if self.llm_fallback_model is None:
            return self
        if self.llm_provider in {"fake", "demo"}:
            raise ValueError(
                f"EAP_LLM_FALLBACK_MODEL needs a real backend, not EAP_LLM_PROVIDER="
                f"{self.llm_provider}"
            )
        if self.llm_fallback_model == self.llm_model:
            raise ValueError("EAP_LLM_FALLBACK_MODEL must differ from EAP_LLM_MODEL")
        return self

    @model_validator(mode="after")
    def _require_a_real_provider_in_production(self) -> Settings:
        """Fail at startup rather than on the first customer request."""
        if self.environment == "production" and self.llm_provider in {"fake", "demo"}:
            raise ValueError(f"EAP_LLM_PROVIDER={self.llm_provider} is not usable in production")
        return self

    @model_validator(mode="after")
    def _keep_the_demo_out_of_production(self) -> Settings:
        """The demo tools move synthetic money; nothing real should offer them.

        They exist to make the approval gate reproducible, which means they are
        registered by configuration rather than by code — and a flag that can
        turn on capabilities is a flag that has to be refused somewhere.
        """
        if self.environment == "production" and self.demo_tools:
            raise ValueError("EAP_DEMO_TOOLS=true is not usable in production")
        return self

    @model_validator(mode="after")
    def _require_a_durable_store_in_production(self) -> Settings:
        """A production deployment must not hold task state in one process.

        Since tasks carry the checkpoint a human approval resumes from, an
        in-memory store in production means a restart can strand a decision
        that has already been made.
        """
        if self.environment == "production" and self.task_store == "memory":
            raise ValueError("EAP_TASK_STORE=memory is not usable in production")
        return self

    @model_validator(mode="after")
    def _api_client_subjects_are_unique(self) -> Settings:
        """Subjects identify the actor in the audit trail, so they must be one actor."""
        subjects = [client.subject for client in self.api_clients]
        if len(set(subjects)) != len(subjects):
            raise ValueError("EAP_API_CLIENTS entries must have unique subjects")
        return self

    @model_validator(mode="after")
    def _require_credentials_in_production(self) -> Settings:
        """A production deployment that can authenticate nobody is misconfigured.

        Elsewhere no credentials is a legitimate state — it is what closed by
        default means, and it is how the test suite proves every route refuses an
        anonymous caller. In production it means every request is a 401, which is
        safe but useless, and it is cheaper to learn that at boot than from a
        pager.
        """
        if self.environment == "production" and not self.api_clients:
            raise ValueError("EAP_API_CLIENTS is required in production")
        return self

    @model_validator(mode="after")
    def _mcp_server_names_are_unique(self) -> Settings:
        """Names namespace tools, so a duplicate would make the prefix ambiguous."""
        names = [server.name for server in self.mcp_servers]
        if len(set(names)) != len(names):
            raise ValueError("EAP_MCP_SERVERS entries must have unique names")
        return self

    @model_validator(mode="after")
    def _database_settings_are_consistent(self) -> Settings:
        if self.task_store == "postgres" and self.database_url is None:
            raise ValueError("EAP_TASK_STORE=postgres requires EAP_DATABASE_URL")
        if self.database_pool_max_size < self.database_pool_min_size:
            raise ValueError(
                "EAP_DATABASE_POOL_MAX_SIZE must be greater than or equal to "
                "EAP_DATABASE_POOL_MIN_SIZE"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Return a cached ``Settings`` instance.

    Caching keeps configuration resolution cheap and consistent across the app.
    Call ``get_settings.cache_clear()`` in tests when overriding environment.
    """
    return Settings()
