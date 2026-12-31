"""The settings that pin what data means, and job ids that stay the same from one session to the next."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from farevo.config import (
    DEFAULT_SEED,
    ActorSettings,
    CampaignConfig,
    Plan,
    core_registry,
    derive_seed,
    presets,
)
from farevo.jobs import CleanSpec, ResumeSpec, job_id, make_job


def config(plan: str = "smoke", seed: int = DEFAULT_SEED, **actor: object) -> CampaignConfig:
    settings = ActorSettings.model_validate({"model": "Qwen/Qwen3-8B", **actor})
    return CampaignConfig(actor=settings, plan=presets()[plan], seed=seed)


def test_the_plan_can_grow_but_the_settings_cannot_change() -> None:
    base = config().fingerprint()
    assert config("main").fingerprint() == base
    for other in (
        config(seed=1),
        config(temperature=0.7),
        config(model="other"),
        config(thinking=True),
    ):
        assert other.fingerprint() != base
    assert len(base["task_versions"]) == 12


def test_the_presets_match_the_proposal() -> None:
    plans = presets()
    assert set(plans["main"].tasks) == set(core_registry().ids) == set(plans["pilot"].tasks)
    main = plans["main"]
    assert main.clean_reps == 40
    assert (main.replicates_clean, main.replicates_after) == (2, 2)  # the proposal: 2 to 4
    caps = sorted(main.planted_cap(task) for task in main.tasks)
    assert sum(caps) >= 150  # enough planted failures for gate G3
    # Also when the three tasks with the highest caps never pass a clean run.
    assert sum(caps[:-3]) >= 150
    assert main.planted_cap("meeting_scheduler") == 6  # its restarts cost four times the others'
    assert main.planted_cap("library_fines") == main.max_planted_failures == 22
    assert set(plans["smoke"].tasks) <= set(core_registry().ids)


def test_a_task_cap_must_name_a_real_task_and_not_be_negative() -> None:
    with pytest.raises(ValidationError, match="unknown core tasks"):
        Plan(
            tasks=("library_fines",), clean_reps=1, max_planted_failures_by_task={"no_such_task": 1}
        )
    with pytest.raises(ValidationError):
        Plan(
            tasks=("library_fines",),
            clean_reps=1,
            max_planted_failures_by_task={"library_fines": -1},
        )
    plan = Plan(tasks=("library_fines",), clean_reps=1, max_planted_failures=5)
    assert plan.planted_cap("library_fines") == 5 and plan.max_planted_failures_by_task == {}


def test_unknown_tasks_are_refused() -> None:
    with pytest.raises(ValidationError, match="unknown core tasks"):
        Plan(tasks=("no_such_task",), clean_reps=1)


def test_job_ids_and_seeds_never_drift() -> None:
    # Pinned: a change here would silently duplicate every job of a stored campaign.
    assert derive_seed(DEFAULT_SEED, "clean", "library_fines", 0) == 747626765
    assert job_id(CleanSpec(task_id="library_fines", rep=0)) == "fc8195ffd614b27942ff28e4"
    resume = ResumeSpec(
        task_id="library_fines",
        source_run_id="x",
        boundary=3,
        refresh=False,
        state_key="k",
        replicate=1,
    )
    assert job_id(resume) == "977e5eb403ee51cfe4884583"
    # the same state and repeat is the same job, whoever asked for it first
    elsewhere = resume.model_copy(update={"source_run_id": "y", "boundary": 9, "refresh": True})
    assert job_id(elsewhere) == job_id(resume)


def test_a_resume_job_carries_its_state_key() -> None:
    spec = ResumeSpec(
        task_id="library_fines",
        source_run_id="x",
        boundary=0,
        refresh=False,
        state_key="k",
        replicate=0,
    )
    job = make_job(spec, block=2, seed=3, state_key="ignored")
    assert job.state_key == "k" and job.stage == 2 and job.replicate == 0
