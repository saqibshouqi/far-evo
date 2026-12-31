"""Runs queued jobs in parallel until none are left, the time budget is used up, or a stop is requested.

Stopping is always safe: a run is stored only when it finishes (with its follow-up jobs, in one transaction), so an
interrupted run is simply run again next time.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from far.llm.replay import ForkPrefixDiverged

from farevo.execute import Executor, StateKeyMismatch
from farevo.jobs import Job
from farevo.planner import Planner
from farevo.store import RunRecord, Store

log = logging.getLogger("farevo")

# Errors that would repeat identically and mean the data would be wrong: never retried.
_FATAL: tuple[type[Exception], ...] = (ForkPrefixDiverged, StateKeyMismatch)


@dataclass(frozen=True)
class RunnerOptions:
    concurrency: int = 32
    max_attempts: int = 3
    time_budget_s: float | None = None
    drain_s: float = 900.0  # how long in-flight runs may take after the budget is used up
    check_health_after: int = 8  # consecutive failed jobs before asking whether the server is alive
    progress_every: int = 25


@dataclass
class RunSummary:
    completed: int = 0
    failed_attempts: int = 0
    abandoned: int = 0
    stopped: str | None = None  # why the run ended early; None when the queue ran empty
    seconds: float = 0.0
    live_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def tokens_per_second(self) -> float:
        return (self.prompt_tokens + self.completion_tokens) / self.seconds if self.seconds else 0.0


class Runner:
    def __init__(
        self,
        store: Store,
        planner: Planner,
        executor: Executor,
        options: RunnerOptions,
        *,
        session_id: int | None = None,
        health: Callable[[], Awaitable[bool]] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._store = store
        self._planner = planner
        self._executor = executor
        self._options = options
        self._session_id = session_id
        self._health = health
        self._clock = clock
        self._claimed: set[str] = set()
        self._changed = asyncio.Event()
        self._consecutive_failures = 0
        self._started = 0.0
        self.summary = RunSummary()

    def request_stop(self, reason: str) -> None:
        """Take no new jobs; runs in flight finish and are stored."""
        if self.summary.stopped is None:
            self.summary.stopped = reason
            log.info("stopping: %s", reason)
        self._changed.set()

    async def run(self) -> RunSummary:
        self._started = self._clock()
        workers = [asyncio.create_task(self._worker()) for _ in range(self._options.concurrency)]
        try:
            _, pending = await asyncio.wait(
                workers, timeout=self._options.time_budget_s, return_when=asyncio.FIRST_EXCEPTION
            )
            if pending:
                crashed = any(w.done() and w.exception() is not None for w in workers)
                self.request_stop("a worker crashed" if crashed else "time budget used up")
                _, still_running = await asyncio.wait(pending, timeout=self._options.drain_s)
                for worker in still_running:
                    worker.cancel()
                await asyncio.gather(*still_running, return_exceptions=True)
        finally:
            for worker in workers:
                worker.cancel()
            self.summary.seconds = self._clock() - self._started
        for worker in workers:
            if (
                worker.done()
                and not worker.cancelled()
                and (error := worker.exception()) is not None
            ):
                raise error
        return self.summary

    async def _worker(self) -> None:
        while self.summary.stopped is None:
            job = self._store.next_job(self._claimed)
            if job is None:
                if not self._claimed:
                    return  # nothing queued and nothing in flight that could queue more
                self._changed.clear()
                await self._changed.wait()
                continue
            self._claimed.add(job.id)
            try:
                await self._one(job)
            finally:
                self._claimed.discard(job.id)
                self._changed.set()

    async def _one(self, job: Job) -> None:
        try:
            record = await self._executor.execute(job)
        except _FATAL as error:
            self._failed(job, error, max_attempts=1)
            return
        except Exception as error:  # a model or network error: try the job again later
            self._failed(job, error, max_attempts=self._options.max_attempts)
            self._consecutive_failures += 1
            if (
                self._consecutive_failures >= self._options.check_health_after
                and self._health is not None
                and not await self._health()
            ):
                self.request_stop("the model server stopped responding")
            return
        with self._store.transaction():
            self._store.save_run(record, session_id=self._session_id)
            self._planner.follow_ups(job.id)
        self._consecutive_failures = 0
        self._count(record)

    def _failed(self, job: Job, error: Exception, *, max_attempts: int) -> None:
        message = f"{type(error).__name__}: {error}"
        abandoned = self._store.job_failed(job.id, message, max_attempts=max_attempts)
        self.summary.failed_attempts += 1
        self.summary.abandoned += abandoned
        log.warning(
            "%s job %s %s: %s",
            job.kind.value,
            job.id,
            "given up" if abandoned else "will be retried",
            message[:300],
        )

    def _count(self, record: RunRecord) -> None:
        summary = self.summary
        summary.completed += 1
        summary.live_calls += record.live_calls
        summary.prompt_tokens += record.prompt_tokens
        summary.completion_tokens += record.completion_tokens
        every = self._options.progress_every
        if every and summary.completed % every == 0:
            elapsed = max(self._clock() - self._started, 1e-9)
            counts = self._store.job_counts()
            pending = sum(n for (_, status), n in counts.items() if status == "pending")
            tokens = summary.prompt_tokens + summary.completion_tokens
            log.info(
                "%d runs done, %d queued | %.0f tokens/s, %.1f runs/min | %d live calls",
                summary.completed,
                pending,
                tokens / elapsed,
                60 * summary.completed / elapsed,
                summary.live_calls,
            )
