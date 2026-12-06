"""Retry policy for model calls.

The failure taxonomy says *whether* a failure is transient (``retryable``);
this module decides *what to do about it*: how many attempts a call gets and
how long to wait between them. It is pure — no clock, no sleeping, no
randomness of its own — so ``LLMClient`` owns the side effects and tests can
drive every branch deterministically.

Model calls are safe to repeat: a completion has no side effects beyond its
cost, so resending the same request cannot double-execute anything. Tool calls
are a different matter and are deliberately not retried anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass

from enterprise_agent_platform.llm.errors import LLMError, LLMRateLimitError


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Bounded exponential backoff with full jitter.

    Attempt ``n`` (1-based) that fails with a retryable error is followed by a
    wait drawn uniformly from ``[0, min(max_delay, base_delay * 2**(n-1))]``.
    Full jitter spreads the retries of many concurrent runs that failed together
    — the usual cause being one provider-wide 429 or 5xx burst — instead of
    having them return in lockstep and fail together again.

    A rate limit that names its own delay (``retry-after``) is obeyed exactly:
    the provider knows when capacity returns and guessing earlier only spends an
    attempt. If that delay exceeds ``max_delay`` the call fails now instead of
    sleeping past the bound the deployment configured, because the caller is a
    synchronous HTTP request that should hear "rate limited" rather than hang.

    With ``max_attempts=1`` the policy never retries, which is the default for
    a bare ``LLMClient``.
    """

    max_attempts: int = 1
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 8.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.base_delay_seconds < 0:
            raise ValueError("base_delay_seconds must not be negative")
        if self.max_delay_seconds < self.base_delay_seconds:
            raise ValueError("max_delay_seconds must be at least base_delay_seconds")

    def delay_before_retry(self, error: Exception, attempt: int, jitter: float) -> float | None:
        """Seconds to wait before retrying after ``attempt`` failed, or ``None`` to give up.

        ``jitter`` is a sample from ``[0, 1)``, supplied by the caller so the
        policy stays deterministic under test.
        """
        if not isinstance(error, LLMError) or not error.retryable:
            return None
        if attempt >= self.max_attempts:
            return None
        if isinstance(error, LLMRateLimitError) and error.retry_after_seconds is not None:
            requested = max(error.retry_after_seconds, 0.0)
            return requested if requested <= self.max_delay_seconds else None
        ceiling = min(self.max_delay_seconds, self.base_delay_seconds * 2.0 ** (attempt - 1))
        return ceiling * jitter
