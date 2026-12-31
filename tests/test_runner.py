"""The campaign runs in parallel, survives being stopped at any point, and never repeats or loses work."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from far.domain.llm import ChatRequest, ChatResponse
from far.llm.errors import TransientError
from far.llm.replay import ForkPrefixDiverged

from farevo.config import core_registry
from farevo.execute import Executor
from farevo.jobs import CleanSpec, Job, JobKind, make_job
from farevo.llm import mock_provider
from farevo.planner import Planner
from farevo.runner import Runner, RunnerOptions
from farevo.store import RunRecord, Store
from helpers import campaign, mock_config, outcomes, run_mock


def test_a_campaign_runs_every_kind_of_job_to_the_end(finished: Store) -> None:
    counts = finished.job_counts()
    assert {status for _, status in counts} == {"done"}
    kinds = Counter(r.kind for r in finished.runs())
    assert kinds[JobKind.CLEAN] == 6  # three tasks, two runs each
    assert kinds[JobKind.FAULT] > 0 and kinds[JobKind.RESUME] > 0
    assert any(not r.success for r in finished.runs(JobKind.FAULT))


async def test_runs_execute_in_parallel(store: Store) -> None:
    config = mock_config("mock-reference")
    store.bind(config.fingerprint())
    planner = Planner(store, config, core_registry())
    planner.plan_all()
    model = mock_provider(core_registry())
    model._delay_s = 0.01
    busy, peak = 0, 0
    answer = model.complete

    async def counted(request: ChatRequest) -> ChatResponse:
        nonlocal busy, peak
        busy += 1
        peak = max(peak, busy)
        try:
            return await answer(request)
        finally:
            busy -= 1

    model.complete = counted  # type: ignore[method-assign]
    options = RunnerOptions(concurrency=4, progress_every=0)
    await Runner(store, planner, Executor(store, config, model, core_registry()), options).run()
    assert peak == 4  # as many model calls in flight as the settings allow


def test_running_again_adds_and_repeats_nothing(store: Store) -> None:
    config = mock_config()
    first = run_mock(store, config)
    before = outcomes(store)
    again = run_mock(store, config)
    assert first.completed == len(before)
    assert again.completed == 0 and again.live_calls == 0
    assert outcomes(store) == before
    assert Planner(store, config, core_registry()).plan_all() == 0


def test_stopping_often_gives_the_same_data_as_running_once(tmp_path: Path) -> None:
    config = mock_config()
    with Store.open(tmp_path / "once.sqlite") as once, Store.open(tmp_path / "bits.sqlite") as bits:
        run_mock(once, config)
        stops = 0
        while (summary := run_mock(bits, config, concurrency=3, time_budget_s=0.05)).stopped:
            stops += 1
            assert summary.completed > 0 and stops < 300  # every session makes progress
        assert stops >= 3  # it really was cut off midway, several times
        assert outcomes(bits) == outcomes(once)
        assert bits.job_counts() == once.job_counts()


def test_a_higher_plan_tops_up_the_same_store(store: Store) -> None:
    run_mock(store, mock_config(clean_reps=1, refresh=False))  # like the pilot
    small = outcomes(store)
    assert not any(point.refresh for point in store.resume_points())

    bigger = mock_config(clean_reps=2, replicates_clean=3)  # like the main campaign
    summary = run_mock(store, bigger)
    assert small <= outcomes(store) and summary.completed == len(outcomes(store) - small)
    assert len(store.runs(JobKind.CLEAN)) == 6
    assert any(point.refresh for point in store.resume_points())
    samples = Counter(run.state_key for run in store.runs())
    for point in store.resume_points():  # earlier failures got the third repeat before the mistake
        source = store.run(point.source_run_id)
        if source.fork_step is not None and point.boundary <= source.fork_step:
            assert samples[point.state_key] >= 3


def test_a_lower_cap_for_one_task_holds_back_its_restarts_until_it_is_lifted(
    finished: Store, store: Store
) -> None:
    def with_restarts(db: Store, task: str) -> set[str]:
        """The planted failures of this task that have restarts."""
        found = {point.source_run_id for point in db.resume_points()}
        return {i for i in found if db.run(i).task_id == task and db.run(i).kind is JobKind.FAULT}

    # Otherwise the cap would have nothing to hold back.
    assert with_restarts(finished, "library_fines")
    run_mock(store, mock_config(max_planted_failures_by_task={"library_fines": 0}))
    assert with_restarts(store, "library_fines") == set()
    for other in ("order_fulfilment", "incident_response"):  # the other tasks are untouched
        assert with_restarts(store, other) == with_restarts(finished, other)
    # A later session with the cap lifted queues the restarts it held back.
    run_mock(store, mock_config())
    assert outcomes(store) == outcomes(finished)


class Dying:
    """A provider whose server is down."""

    async def complete(self, request: object) -> object:
        msg = "connection refused"
        raise TransientError(msg)


async def test_a_dead_server_stops_the_run_and_keeps_the_jobs(store: Store) -> None:
    config = mock_config()
    store.bind(config.fingerprint())
    planner = Planner(store, config, core_registry())
    planner.plan_all()

    async def health() -> bool:
        return False

    runner = Runner(
        store,
        planner,
        Executor(store, config, Dying(), core_registry()),  # type: ignore[arg-type]
        RunnerOptions(concurrency=2, max_attempts=3, check_health_after=2, progress_every=0),
        health=health,
    )
    summary = await runner.run()
    assert summary.stopped == "the model server stopped responding"
    assert summary.completed == 0 and store.runs() == []

    # the next session retries everything, including the jobs given up
    summary = await campaign(store, config)
    assert summary.stopped is None
    assert {status for _, status in store.job_counts()} == {"done"}


class Failing(Executor):
    """An executor whose jobs fail with a chosen error."""

    error: Exception = TransientError("busy")

    async def execute(self, job: Job) -> RunRecord:
        raise self.error


async def test_errors_are_retried_then_given_up_but_data_errors_are_not(store: Store) -> None:
    config = mock_config(tasks=("library_fines",), clean_reps=1)
    store.bind(config.fingerprint())
    planner = Planner(store, config, core_registry())
    planner.plan_all()
    executor = Failing(store, config, mock_provider(core_registry()), core_registry())
    options = RunnerOptions(concurrency=1, max_attempts=3, progress_every=0)

    summary = await Runner(store, planner, executor, options).run()
    assert (summary.failed_attempts, summary.abandoned) == (3, 1)

    store.retry_failed_jobs()
    executor.error = ForkPrefixDiverged("the stored prompt differs")
    summary = await Runner(store, planner, executor, options).run()
    assert (summary.failed_attempts, summary.abandoned) == (1, 1)
    assert store.job_errors()[0][1].startswith("ForkPrefixDiverged")


async def test_a_run_cut_off_midway_leaves_nothing_behind(store: Store) -> None:
    config = mock_config(tasks=("library_fines",), clean_reps=1)
    store.bind(config.fingerprint())
    planner = Planner(store, config, core_registry())
    planner.plan_all()
    slow = mock_provider(core_registry())
    slow._delay_s = (
        0.2  # each model call takes long enough that the run is still going when time is up
    )
    runner = Runner(
        store,
        planner,
        Executor(store, config, slow, core_registry()),
        RunnerOptions(concurrency=1, time_budget_s=0.5, drain_s=0.05, progress_every=0),
    )
    summary = await runner.run()
    assert summary.stopped == "time budget used up" and summary.completed == 0
    assert store.runs() == [] and store.steps(_first_job_id(store)) == []

    await campaign(store, config)
    assert len(store.runs(JobKind.CLEAN)) == 1


def _first_job_id(store: Store) -> str:
    job = make_job(CleanSpec(task_id="library_fines", rep=0), block=0, seed=0)
    assert store.job(job.id) is not None
    return job.id
