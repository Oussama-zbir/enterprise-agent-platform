"""Tests for run leases and the recovery of orphaned runs.

A run lives inside the process that started it. These tests pin down what
happens when that process stops driving it: the task must not stay ``running``
forever, it must be failed rather than re-run (tools may already have acted),
and a live run — one whose owner is still renewing — must never be mistaken for
a dead one, even when the renewal and the sweep race.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError

from enterprise_agent_platform.agent.runner import AgentRunner
from enterprise_agent_platform.config import Settings
from enterprise_agent_platform.llm.client import LLMClient
from enterprise_agent_platform.llm.models import (
    Completion,
    CompletionRequest,
    StopReason,
    TokenUsage,
    ToolCall,
)
from enterprise_agent_platform.llm.provider import FakeLLMProvider
from enterprise_agent_platform.main import create_app
from enterprise_agent_platform.tasks.models import AgentTask, TaskStatus
from enterprise_agent_platform.tasks.recovery import (
    LEASE_EXPIRED_REASON,
    LeaseSweeper,
    fail_expired_runs,
)
from enterprise_agent_platform.tasks.repository import InMemoryTaskRepository
from enterprise_agent_platform.tools.models import RiskLevel, Tool
from enterprise_agent_platform.tools.registry import ToolRegistry

T0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
LEASE = timedelta(seconds=300)


class Clock:
    """A settable wall clock, so lease arithmetic is exact."""

    def __init__(self, now: datetime = T0) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def running_task(*, lease_expires_at: datetime | None) -> AgentTask:
    task = AgentTask.create(goal="Reconcile supplier payments", requested_by="analyst-1", now=T0)
    return task.transition_to(TaskStatus.RUNNING, lease_expires_at=lease_expires_at, now=T0)


# --- domain -----------------------------------------------------------------


def test_only_a_running_task_can_hold_a_lease() -> None:
    pending = AgentTask.create(goal="g", requested_by="u", now=T0)

    with pytest.raises(ValidationError, match="cannot hold a run lease"):
        AgentTask.model_validate({**pending.model_dump(), "lease_expires_at": T0})
    with pytest.raises(ValueError, match="cannot hold a run lease"):
        pending.transition_to(TaskStatus.CANCELLED, lease_expires_at=T0)


def test_every_transition_out_of_running_releases_the_lease() -> None:
    running = running_task(lease_expires_at=T0 + LEASE)

    for target in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED):
        assert running.transition_to(target).lease_expires_at is None


def test_renewing_bumps_the_version_without_touching_the_audit_trail() -> None:
    running = running_task(lease_expires_at=T0 + LEASE)

    renewed = running.renew_lease(T0 + 2 * LEASE, now=T0 + LEASE)

    assert renewed.lease_expires_at == T0 + 2 * LEASE
    assert renewed.version == running.version + 1
    assert renewed.updated_at == T0 + LEASE
    assert renewed.history == running.history


def test_a_task_that_is_not_running_cannot_renew() -> None:
    cancelled = running_task(lease_expires_at=T0 + LEASE).transition_to(TaskStatus.CANCELLED)

    with pytest.raises(ValueError, match="cannot renew"):
        cancelled.renew_lease(T0 + LEASE)


def test_a_lease_is_expired_from_its_deadline_on() -> None:
    running = running_task(lease_expires_at=T0 + LEASE)

    assert not running.lease_expired(T0 + LEASE - timedelta(microseconds=1))
    assert running.lease_expired(T0 + LEASE)
    # A run from before leases existed has no deadline to miss.
    assert not running_task(lease_expires_at=None).lease_expired(T0 + 100 * LEASE)


# --- recovery ---------------------------------------------------------------


async def test_an_expired_run_is_failed_with_a_reason_that_warns_about_side_effects() -> None:
    repository = InMemoryTaskRepository()
    orphan = running_task(lease_expires_at=T0 + LEASE)
    await repository.add(orphan)

    failed = await fail_expired_runs(repository, now=T0 + LEASE)

    assert [t.id for t in failed] == [orphan.id]
    stored = await repository.get(orphan.id)
    assert stored.status is TaskStatus.FAILED
    assert stored.lease_expires_at is None
    assert stored.history[-1].reason == LEASE_EXPIRED_REASON
    assert "may or may not have taken effect" in LEASE_EXPIRED_REASON


async def test_a_live_run_and_a_lease_less_run_are_left_alone() -> None:
    repository = InMemoryTaskRepository()
    live = running_task(lease_expires_at=T0 + LEASE)
    legacy = running_task(lease_expires_at=None)
    for task in (live, legacy):
        await repository.add(task)

    assert await fail_expired_runs(repository, now=T0 + LEASE - timedelta(seconds=1)) == []
    assert (await repository.get(live.id)).status is TaskStatus.RUNNING
    assert (await repository.get(legacy.id)).status is TaskStatus.RUNNING


async def test_an_owner_that_renews_after_the_sweep_read_wins_the_race() -> None:
    """The expiry check is a read; the version check is what keeps a live run alive.

    The owner renews between the sweeper listing the task and failing it — the
    exact interleaving a slow model call followed by a late heartbeat produces.
    """
    task = running_task(lease_expires_at=T0 + LEASE)

    class RenewingRepository(InMemoryTaskRepository):
        async def list_expired_leases(self, *, now: datetime, limit: int = 100) -> list[AgentTask]:
            candidates = await super().list_expired_leases(now=now, limit=limit)
            current = await self.get(task.id)
            await self.update(
                current.renew_lease(now + LEASE, now=now), expected_version=current.version
            )
            return candidates

    repository = RenewingRepository()
    await repository.add(task)

    assert await fail_expired_runs(repository, now=T0 + LEASE) == []
    stored = await repository.get(task.id)
    assert stored.status is TaskStatus.RUNNING
    assert stored.lease_expires_at == T0 + 2 * LEASE


async def test_two_replicas_sweeping_at_once_fail_the_run_exactly_once() -> None:
    repository = InMemoryTaskRepository()
    orphan = running_task(lease_expires_at=T0)
    await repository.add(orphan)

    first, second = await asyncio.gather(
        fail_expired_runs(repository, now=T0 + LEASE),
        fail_expired_runs(repository, now=T0 + LEASE),
    )

    assert len(first) + len(second) == 1
    stored = await repository.get(orphan.id)
    assert [t.to_status for t in stored.history].count(TaskStatus.FAILED) == 1


async def test_the_sweeper_survives_a_failing_sweep_and_stops_cleanly(
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls = 0
    ticks = asyncio.Event()

    class FlakyRepository(InMemoryTaskRepository):
        async def list_expired_leases(self, *, now: datetime, limit: int = 100) -> list[AgentTask]:
            nonlocal calls
            calls += 1
            if calls == 1:  # the first tick, one interval after start
                raise ConnectionError("database restarting")
            ticks.set()
            return []

    async def tick(seconds: float) -> None:
        await asyncio.sleep(0)

    sweeper = LeaseSweeper(FlakyRepository(), interval_seconds=30, sleep=tick)
    with caplog.at_level(logging.ERROR):
        sweeper.start()
        await asyncio.wait_for(ticks.wait(), timeout=1)
        await sweeper.stop()

    assert calls >= 2
    assert any(r.message == "task.run.sweep_failed" for r in caplog.records)
    await sweeper.stop()  # idempotent


def test_a_sweeper_needs_a_positive_interval() -> None:
    with pytest.raises(ValueError, match="positive"):
        LeaseSweeper(InMemoryTaskRepository(), interval_seconds=0)


# --- runner -----------------------------------------------------------------


class LookupArgs(BaseModel):
    invoice_id: str


def tool_use() -> Completion:
    return Completion(
        text="",
        model="fake-model",
        stop_reason=StopReason.TOOL_USE,
        usage=TokenUsage(input_tokens=10, output_tokens=5),
        tool_calls=(ToolCall(id="call_1", name="lookup", arguments={"invoice_id": "INV-1"}),),
    )


def answer() -> Completion:
    return Completion(
        text="Done.",
        model="fake-model",
        stop_reason=StopReason.END_TURN,
        usage=TokenUsage(input_tokens=7, output_tokens=3),
    )


def make_runner(
    repository: InMemoryTaskRepository,
    provider: FakeLLMProvider,
    clock: Clock,
    *,
    handler: object = None,
    risk: RiskLevel = RiskLevel.READ,
) -> AgentRunner:
    async def lookup(args: LookupArgs) -> str:
        return "ok"

    tool = Tool(
        name="lookup",
        description="Look something up.",
        arguments=LookupArgs,
        risk=risk,
        handler=handler or lookup,  # type: ignore[arg-type]
    )
    return AgentRunner(
        LLMClient(provider, timeout_seconds=5),
        ToolRegistry([tool]),
        repository,
        auto_approve_up_to=RiskLevel.WRITE,
        lease_seconds=LEASE.total_seconds(),
        clock=clock,
    )


async def test_the_runner_takes_a_lease_renews_it_each_step_and_releases_it() -> None:
    repository = InMemoryTaskRepository()
    clock = Clock()
    leases: list[datetime | None] = []

    class ObservingProvider(FakeLLMProvider):
        async def complete(self, request: CompletionRequest) -> Completion:
            leases.append((await repository.get(task.id)).lease_expires_at)
            clock.advance(60)  # each step takes a minute of wall time
            return await super().complete(request)

    task = AgentTask.create(goal="g", requested_by="u", now=T0)
    await repository.add(task)
    runner = make_runner(repository, ObservingProvider([tool_use(), tool_use(), answer()]), clock)

    result = await runner.run(task.id)
    minute = timedelta(seconds=60)

    assert result.status is TaskStatus.COMPLETED
    # Taken on start, then pushed forward before the second and third model calls.
    assert leases == [T0 + step + LEASE for step in (timedelta(0), minute, 2 * minute)]
    stored = await repository.get(task.id)
    assert stored.lease_expires_at is None
    # Renewals are not lifecycle events.
    assert [t.to_status for t in stored.history] == [TaskStatus.RUNNING, TaskStatus.COMPLETED]


async def test_a_paused_run_holds_no_lease_and_resuming_takes_a_fresh_one() -> None:
    repository = InMemoryTaskRepository()
    clock = Clock()
    task = AgentTask.create(goal="g", requested_by="u", now=T0)
    await repository.add(task)
    runner = make_runner(
        repository, FakeLLMProvider([tool_use(), answer()]), clock, risk=RiskLevel.CRITICAL
    )

    await runner.run(task.id)
    paused = await repository.get(task.id)
    assert paused.status is TaskStatus.AWAITING_APPROVAL
    assert paused.lease_expires_at is None
    # A task waiting days for a human is not an orphan.
    assert await fail_expired_runs(repository, now=T0 + 1000 * LEASE) == []

    clock.advance(3600)
    resumed_leases: list[datetime | None] = []

    async def observe(args: LookupArgs) -> str:
        resumed_leases.append((await repository.get(task.id)).lease_expires_at)
        return "ok"

    runner = make_runner(
        repository, FakeLLMProvider([answer()]), clock, handler=observe, risk=RiskLevel.CRITICAL
    )
    result = await runner.resume(task.id, approved_by="approver-1")

    assert result.status is TaskStatus.COMPLETED
    assert resumed_leases == [clock.now + LEASE]


async def test_a_run_failed_by_the_sweeper_mid_step_is_discarded_not_overwritten() -> None:
    """The slow-step case: the lease lapses while a tool runs, and recovery gets there first."""
    repository = InMemoryTaskRepository()
    clock = Clock()

    async def slow_tool(args: LookupArgs) -> str:
        clock.advance(LEASE.total_seconds() + 1)
        await fail_expired_runs(repository, now=clock())
        return "ok"

    task = AgentTask.create(goal="g", requested_by="u", now=T0)
    await repository.add(task)
    provider = FakeLLMProvider([tool_use(), answer()])
    runner = make_runner(repository, provider, clock, handler=slow_tool)

    result = await runner.run(task.id)

    assert result.status is TaskStatus.FAILED
    assert result.detail == "run stopped: task is 'failed'"
    assert len(provider.requests) == 1  # no model call after losing the lease
    stored = await repository.get(task.id)
    assert stored.history[-1].reason == LEASE_EXPIRED_REASON


def test_a_runner_needs_a_positive_lease() -> None:
    with pytest.raises(ValueError, match="lease_seconds"):
        AgentRunner(
            LLMClient(FakeLLMProvider([]), timeout_seconds=5),
            ToolRegistry([]),
            InMemoryTaskRepository(),
            lease_seconds=0,
        )


# --- configuration and wiring -------------------------------------------------


def test_the_default_lease_outlasts_the_default_worst_case_model_call() -> None:
    settings = Settings()

    assert settings.worst_case_model_call_seconds == 3 * 30 + 2 * 8
    assert settings.run_lease_seconds > settings.worst_case_model_call_seconds


def test_a_lease_shorter_than_a_model_call_with_retries_is_refused() -> None:
    with pytest.raises(ValidationError, match="EAP_RUN_LEASE_SECONDS=100 must exceed"):
        Settings(run_lease_seconds=100)


def test_a_fallback_model_doubles_the_time_the_lease_must_cover() -> None:
    single = Settings(llm_provider="anthropic", llm_model="m1", run_lease_seconds=107)
    assert single.worst_case_model_call_seconds == 106

    with pytest.raises(ValidationError, match=r"\(212s\)"):
        Settings(
            llm_provider="anthropic",
            llm_model="m1",
            llm_fallback_model="m2",
            run_lease_seconds=200,
        )


def test_the_app_fails_orphaned_runs_at_startup() -> None:
    """A restart is the moment orphans appear, so the first sweep runs at boot."""
    repository = InMemoryTaskRepository()
    orphan = running_task(lease_expires_at=T0)
    asyncio.run(repository.add(orphan))

    with TestClient(create_app(task_repository=repository)):
        stored = asyncio.run(repository.get(orphan.id))

    assert stored.status is TaskStatus.FAILED
    assert stored.history[-1].reason == LEASE_EXPIRED_REASON
