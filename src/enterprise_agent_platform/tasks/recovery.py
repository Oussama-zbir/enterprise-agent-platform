"""Failing runs whose process stopped driving them.

A run executes inside the process that started it. If that process dies — a
deploy replaces the container, the host is lost, the event loop is killed
mid-step — the task stays ``running`` with nothing behind it, and without this
module it would stay that way forever: not cancellable into a retry, not
resumable, and counted as in progress by anyone reading the task list.

The runner therefore holds a *lease* on every task it drives and renews it
before each model call. :func:`fail_expired_runs` looks for leases nobody
renewed and moves those tasks to ``failed``.

**Fail, never re-run.** A run that died between steps may already have executed
tools — paid an invoice, sent an email — and nothing records which side effects
landed. Starting it again would repeat them. Failing it puts a human back in the
loop, with a reason in the history that says the outcome of in-flight tool calls
is unknown.

**Safe with several replicas.** The expiry check is a read, but the write that
acts on it goes through the task's version check, and the owner's renewal bumps
the version. An owner that renews after the sweeper read the task makes the
sweeper's write fail, so a live run is never declared dead, and two replicas
sweeping at once produce one failure, not two.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from enterprise_agent_platform.tasks.models import AgentTask, InvalidTransitionError, TaskStatus
from enterprise_agent_platform.tasks.repository import (
    ConcurrentUpdateError,
    TaskNotFoundError,
    TaskRepository,
)
from enterprise_agent_platform.tasks.service import transition_task

logger = logging.getLogger(__name__)

DEFAULT_SWEEP_BATCH = 100

LEASE_EXPIRED_REASON = (
    "run lease expired: the process driving this run stopped without finishing it; "
    "tool calls in flight may or may not have taken effect"
)


def _utcnow() -> datetime:
    return datetime.now(UTC)


async def fail_expired_runs(
    repository: TaskRepository, *, now: datetime, limit: int = DEFAULT_SWEEP_BATCH
) -> list[AgentTask]:
    """Fail every running task whose lease ended at or before ``now``.

    Returns the tasks this call failed. A task the owner renewed, finished or
    cancelled after the candidate read — or that another sweeper failed first —
    is skipped: whoever wrote it first decided its fate.
    """
    failed: list[AgentTask] = []
    for candidate in await repository.list_expired_leases(now=now, limit=limit):
        try:
            task = await transition_task(
                repository,
                candidate.id,
                TaskStatus.FAILED,
                reason=LEASE_EXPIRED_REASON,
                expected_version=candidate.version,
            )
        except (ConcurrentUpdateError, InvalidTransitionError, TaskNotFoundError):
            logger.info("task.run.lease_contested", extra={"task_id": str(candidate.id)})
            continue
        logger.warning(
            "task.run.lease_expired",
            extra={
                "task_id": str(task.id),
                "lease_expired_at": (
                    candidate.lease_expires_at.isoformat() if candidate.lease_expires_at else None
                ),
            },
        )
        failed.append(task)
    return failed


class LeaseSweeper:
    """Calls :func:`fail_expired_runs` on a fixed interval until stopped.

    Every replica runs one. That is redundant work by design: a dedicated
    sweeper process would be one more thing that can be down, and the version
    check already makes concurrent sweeps harmless.
    """

    def __init__(
        self,
        repository: TaskRepository,
        *,
        interval_seconds: float,
        clock: Callable[[], datetime] = _utcnow,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        self._repository = repository
        self._interval = interval_seconds
        self._clock = clock
        self._sleep = sleep
        self._task: asyncio.Task[None] | None = None

    async def sweep_once(self) -> list[AgentTask]:
        return await fail_expired_runs(self._repository, now=self._clock())

    async def _loop(self) -> None:
        while True:
            await self._sleep(self._interval)
            try:
                await self.sweep_once()
            except Exception:
                # A database blip must not end recovery for the life of the
                # process; the next tick tries again.
                logger.exception("task.run.sweep_failed")

    def start(self) -> None:
        """Sweep every interval from now on; the first sweep is one interval away."""
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name="eap-lease-sweeper")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
