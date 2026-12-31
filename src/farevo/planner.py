"""What follows from each finished run. Idempotent: planning twice adds nothing.

Clean runs come first, in random task order. A successful one gets planted faults; a failed run (planted or natural)
gets restarts before every step. A clean run and everything made from it form one **block**, and the scheduler finishes
the lowest blocks first, so a store stopped at any time holds complete blocks.
"""

from __future__ import annotations

import random

from far.envs.registry import TaskRegistry
from far.faults.sites import ParentRun

from farevo.config import CampaignConfig, core_registry, derive_seed
from farevo.faults import choose_sites, fault_spec
from farevo.jobs import CleanSpec, FaultRunSpec, JobKind, ResumeSpec, make_job
from farevo.resume import build_restart, restart_key
from farevo.store import ResumePointRow, RunRow, Store


class Planner:
    def __init__(
        self, store: Store, config: CampaignConfig, registry: TaskRegistry | None = None
    ) -> None:
        self._store = store
        self._config = config
        self._registry = registry or core_registry()

    def plan_clean(self) -> int:
        """Queue the clean runs: one per task per repeat, tasks in a random order within each repeat."""
        plan, seed = self._config.plan, self._config.seed
        order = list(
            core_registry().ids
        )  # block numbers do not depend on which tasks a preset picks
        added = 0
        with self._store.transaction():
            for rep in range(plan.clean_reps):
                shuffled = list(order)
                random.Random(f"{seed}:blocks:{rep}").shuffle(shuffled)
                for position, task_id in enumerate(shuffled):
                    if task_id not in plan.tasks:
                        continue
                    task = self._registry.get(task_id)
                    job = make_job(
                        CleanSpec(task_id=task_id, rep=rep),
                        block=rep * len(order) + position,
                        seed=derive_seed(seed, "clean", task_id, rep),
                        state_key=restart_key(task.spec, task.version, self._config.actor.digest),
                    )
                    added += self._store.add_job(job)
        return added

    def follow_ups(self, run_id: str) -> int:
        """Queue what a finished run leads to. Returns how many new jobs were added."""
        row = self._store.run(run_id)
        if row.task_id not in self._config.plan.tasks or row.kind is JobKind.RESUME:
            return 0
        if row.success:
            return self._plan_faults(row) if row.kind is JobKind.CLEAN else 0
        if row.kind is JobKind.FAULT and not row.applied:
            return 0  # the planted change never happened, so this is not a planted failure
        return self._plan_restarts(row)

    def plan_all(self) -> int:
        """Bring the queue up to date with the plan (after a restart, or when the plan was raised)."""
        added = self.plan_clean()
        with self._store.transaction():
            for row in self._store.runs():
                added += self.follow_ups(row.id)
        return added

    def _plan_faults(self, row: RunRow) -> int:
        task = self._registry.get(row.task_id)
        parent = ParentRun(
            trajectory_id=row.id,
            experiment_id=None,
            task=task.spec,
            task_version=row.task_version,
            steps=tuple(self._store.steps(row.id)),
        )
        plan, seed = self._config.plan, self._config.seed
        block = self._store.block_of(row.id)
        added = 0
        for candidate in choose_sites(parent, plan.codes, plan.sites_per_code, seed):
            spec, notes = fault_spec(parent, candidate)
            self._store.add_fault(spec, notes)
            job = make_job(
                FaultRunSpec(task_id=row.task_id, parent_run_id=row.id, fault_id=spec.id),
                block=block,
                seed=derive_seed(seed, "fault", spec.id),
            )
            added += self._store.add_job(job)
        return added

    def _plan_restarts(self, row: RunRow) -> int:
        plan, seed = self._config.plan, self._config.seed
        # A stored run never changes, so restart points found in an earlier session are reused, not rebuilt.
        known = {(p.boundary, p.refresh): p for p in self._store.resume_points_of(row.id)}
        # Planted and natural failures have separate caps, so one kind cannot use up the other's places.
        cap = (
            plan.planted_cap(row.task_id)
            if row.kind is JobKind.FAULT
            else plan.max_natural_failures
        )
        if not known and self._store.resume_source_count(row.task_id, row.kind) >= cap:
            return 0
        planted = row.fork_step if row.kind is JobKind.FAULT else None
        block = self._store.block_of(row.id)
        modes = (False, True) if plan.refresh else (False,)
        added = 0
        for boundary in range(row.n_steps):  # every step of the run, inherited ones included
            for refresh in modes:
                point = known.get((boundary, refresh)) or self._new_point(row, boundary, refresh)
                before_mistake = planted is not None and boundary <= planted
                wanted = plan.replicates_clean if before_mistake else plan.replicates_after
                have, next_replicate = self._store.key_samples(point.state_key)
                for replicate in range(next_replicate, next_replicate + wanted - have):
                    spec = ResumeSpec(
                        task_id=row.task_id,
                        source_run_id=row.id,
                        boundary=boundary,
                        refresh=refresh,
                        state_key=point.state_key,
                        replicate=replicate,
                    )
                    job = make_job(
                        spec,
                        block=block,
                        seed=derive_seed(seed, "resume", point.state_key, replicate),
                    )
                    added += self._store.add_job(job)
        return added

    def _new_point(self, row: RunRow, boundary: int, refresh: bool) -> ResumePointRow:
        task = self._registry.get(row.task_id)
        restart = build_restart(
            self._store,
            task.spec,
            row.task_version,
            self._config.actor.digest,
            row.id,
            boundary,
            refresh=refresh,
        )
        point = ResumePointRow(
            row.id, boundary, refresh, restart.state_key, restart.rereads, restart.edits
        )
        self._store.add_resume_point(point)
        return point
