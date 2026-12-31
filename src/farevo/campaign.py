"""Running the phase-3 searches: Optuna tuning, the searches of ADR 0026, and the ablations, in parallel and resumable.

The work is a list of **jobs**, one per ``(fold, kind, run)``. Each job writes one JSON file; a job whose file exists is not
run again, so a stopped campaign carries on where it was. Workers are separate Python processes that claim a job by creating
its ``.lock`` file, so any number of them can share the list. (They are started with ``python -m farevo.campaign``, not
through ``multiprocessing``, so this works the same from the ``farevo`` command and from a script on Windows.)

The kinds: ``nsga2``, ``random``, ``hill``, ``greedy`` (the searches compared), ``grid`` (the 1,024 check assignments), and
the four ablations ``A1`` (checks first, then recovery), ``A2`` (no learned risk model), ``A3`` (mean failure instead of
worst-case failure) and ``A4`` (only what was measured: no second model, no judge).
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from farevo.config import farevo_source_hash, file_sha256
from farevo.futures import World
from farevo.indicators import hypervolume, reference_point
from farevo.policy import JUDGE_ROLLBACK, Policy, check_assignments, seed_policies
from farevo.protocol import Material, build_material, read_folds
from farevo.search import (
    SEARCHES,
    Evaluator,
    GeneSpace,
    NsgaSettings,
    SearchResult,
    evaluate_all,
    nsga2,
    stage_one_space,
    stage_two_space,
)
from farevo.simdata import SimInputs, load_inputs

SEARCH_KINDS = ("nsga2", "random", "hill", "greedy")
ABLATION_KINDS = ("A1", "A2", "A3", "A4")
KINDS = (*SEARCH_KINDS, "grid", *ABLATION_KINDS)
TRACE_EVERY = 1000
SEED_BASE = 7_000_000
TUNING_REFERENCE_SAMPLES = 300


@dataclass(frozen=True)
class Plan:
    """How much to run. The defaults are ADR 0026's; a smaller plan is for tests and pilots and is recorded in the results."""

    evaluations: int = 20_000
    runs: int = 30
    ablation_runs: int = 10
    tune_trials: int = 20
    tune_evaluations: int = 4_000
    bootstrap_draws: int = 1_000
    workers: int = 8


@dataclass(frozen=True)
class Paths:
    steps: Path
    scores: Path
    outcomes: Path
    out: Path

    @property
    def runs(self) -> Path:
        return self.out / "runs"

    @property
    def tuning(self) -> Path:
        return self.out / "tuning"


@dataclass(frozen=True)
class Job:
    fold: int
    kind: str
    run: int = 0

    @property
    def name(self) -> str:
        return f"{self.kind}-f{self.fold}-r{self.run:02d}"

    @property
    def seed(self) -> int:
        return SEED_BASE + 10_000 * self.fold + 100 * self.run + KINDS.index(self.kind)


def make_jobs(plan: Plan, folds: Sequence[int]) -> list[Job]:
    jobs: list[Job] = []
    for fold in folds:
        for kind in SEARCH_KINDS:
            jobs += [Job(fold, kind, run) for run in range(plan.runs)]
        jobs.append(Job(fold, "grid"))
        for kind in ABLATION_KINDS:
            jobs += [Job(fold, kind, run) for run in range(plan.ablation_runs)]
    return jobs


# -- files -----------------------------------------------------------------------------------------------------------------------
def write_json(path: Path, data: Any) -> None:
    """Write atomically, so a stopped campaign never leaves half a file."""
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    os.replace(temporary, path)


def result_path(paths: Paths, job: Job) -> Path:
    return paths.runs / f"{job.name}.json"


def tuning_path(paths: Paths, fold: int) -> Path:
    return paths.tuning / f"tuning-f{fold}.json"


def fingerprint(paths: Paths, plan: Plan) -> dict[str, Any]:
    """What must not change between the runs in one folder: the budget, the data and the code."""
    return {
        "evaluations": plan.evaluations,
        "tune_trials": plan.tune_trials,
        "tune_evaluations": plan.tune_evaluations,
        "steps_sha256": file_sha256(paths.steps),
        "scores_sha256": file_sha256(paths.scores),
        "outcomes_sha256": file_sha256(paths.outcomes),
        "farevo_code_hash": farevo_source_hash(),
    }


def save_campaign(paths: Paths, plan: Plan) -> None:
    """Record the plan. Refuses a folder whose runs were made with a different budget, different data or different code."""
    paths.out.mkdir(parents=True, exist_ok=True)
    target = paths.out / "campaign.json"
    now = fingerprint(paths, plan)
    if target.exists():
        before = json.loads(target.read_text(encoding="utf-8")).get("fingerprint")
        if before is not None and before != now:
            changed = sorted(k for k in now if before.get(k) != now[k])
            raise ValueError(
                f"{paths.out} holds runs made with a different {', '.join(changed)}; "
                "use a new --out folder (mixing them would make the results meaningless)"
            )
    write_json(
        target,
        {
            "plan": asdict(plan),
            "steps": str(paths.steps),
            "scores": str(paths.scores),
            "outcomes": str(paths.outcomes),
            "fingerprint": now,
        },
    )


def load_campaign(out: Path) -> tuple[Paths, Plan]:
    data = json.loads((out / "campaign.json").read_text(encoding="utf-8"))
    paths = Paths(Path(data["steps"]), Path(data["scores"]), Path(data["outcomes"]), out)
    return paths, Plan(**data["plan"])


def result_to_json(
    job: Job, result: SearchResult, seconds: float, settings: NsgaSettings | None
) -> dict[str, Any]:
    return {
        "fold": job.fold,
        "kind": job.kind,
        "run": job.run,
        "seed": job.seed,
        "evaluations": result.evaluations,
        "seconds": round(seconds, 2),
        "settings": asdict(settings) if settings else None,
        "genes": result.genes(),  # exact: the policies themselves
        "objectives": np.round(result.objectives, 7).tolist(),
        "trace": [
            [spent, np.round(np.array(front).reshape(-1, 3), 6).tolist()]
            for spent, front in result.trace
        ],
    }


@dataclass(frozen=True)
class StoredRun:
    job: Job
    seconds: float
    evaluations: int
    policies: list[Policy]
    objectives: np.ndarray[Any, np.dtype[np.float64]]
    trace: list[tuple[int, np.ndarray[Any, np.dtype[np.float64]]]]


def load_run(path: Path) -> StoredRun:
    data = json.loads(path.read_text(encoding="utf-8"))
    return StoredRun(
        job=Job(data["fold"], data["kind"], data["run"]),
        seconds=float(data["seconds"]),
        evaluations=int(data["evaluations"]),
        policies=[Policy.from_genes(g) for g in data["genes"]],
        objectives=np.array(data["objectives"], dtype=float).reshape(-1, 3),
        trace=[(int(s), np.array(f, dtype=float).reshape(-1, 3)) for s, f in data["trace"]],
    )


def load_runs(paths: Paths) -> dict[tuple[int, str], list[StoredRun]]:
    runs: dict[tuple[int, str], list[StoredRun]] = {}
    for path in sorted(paths.runs.glob("*.json")):
        stored = load_run(path)
        runs.setdefault((stored.job.fold, stored.job.kind), []).append(stored)
    return runs


# -- what a worker holds in memory --------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=2)
def _inputs(steps: str, scores: str, outcomes: str) -> tuple[SimInputs, dict[int, tuple[str, ...]]]:
    return load_inputs(Path(steps), Path(scores), Path(outcomes)), read_folds(Path(scores))


@functools.lru_cache(maxsize=16)
def _material(steps: str, scores: str, outcomes: str, fold: int, model: str) -> Material:
    inputs, folds = _inputs(steps, scores, outcomes)
    return build_material(inputs, folds, fold, score_model=model)


def material_for(paths: Paths, fold: int, model: str = "gbt") -> Material:
    return _material(str(paths.steps), str(paths.scores), str(paths.outcomes), fold, model)


def inputs_for(paths: Paths) -> tuple[SimInputs, dict[int, tuple[str, ...]]]:
    return _inputs(str(paths.steps), str(paths.scores), str(paths.outcomes))


def load_tuned(paths: Paths, fold: int) -> NsgaSettings:
    path = tuning_path(paths, fold)
    if not path.exists():
        return NsgaSettings()
    best = json.loads(path.read_text(encoding="utf-8"))["best"]
    return NsgaSettings(
        pop_size=int(best["pop_size"]),
        crossover_prob=float(best["crossover_prob"]),
        gene_mutation_prob=float(best["gene_mutation_prob"]),
    )


# -- one job ------------------------------------------------------------------------------------------------------------------
def pick_for_stage_two(result: SearchResult, evaluator: Evaluator) -> Policy:
    """Between the two stages of A1: the stage-one policy with the lowest failure that costs and harms no more than
    judge-guided rollback on the same world (the lowest failure overall if none does)."""
    reference = evaluator.full(JUDGE_ROLLBACK)
    best: tuple[float, float, Policy] | None = None
    fallback: tuple[float, float, Policy] | None = None
    for policy, objectives in zip(result.policies, result.objectives, strict=True):
        key = (float(objectives[0]), float(objectives[1]), policy)
        if fallback is None or key[:2] < fallback[:2]:
            fallback = key
        within = (
            objectives[1] <= reference.mean_cost + 1e-9
            and objectives[2] <= reference.mean_harm + 1e-9
        )
        if within and (best is None or key[:2] < best[:2]):
            best = key
    chosen = best or fallback
    return chosen[2] if chosen else JUDGE_ROLLBACK


def two_stage(
    evaluator: Evaluator, evaluations: int, seed: int, settings: NsgaSettings
) -> SearchResult:
    """A1: optimise the checks and thresholds with judge-guided recovery, fix them, then optimise the recovery."""
    half = evaluations // 2
    first = nsga2(
        evaluator, stage_one_space(JUDGE_ROLLBACK), half, seed, settings, every=TRACE_EVERY
    )
    pick = pick_for_stage_two(first, evaluator)
    second = nsga2(
        evaluator, stage_two_space(pick), evaluations - half, seed + 1, settings, every=TRACE_EVERY
    )
    shifted = [(half + spent, front) for spent, front in second.trace]
    return SearchResult(
        "two stages",
        second.policies,
        second.objectives,
        first.evaluations + second.evaluations,
        [*first.trace, *shifted],
    )


def run_search(job: Job, paths: Paths, plan: Plan) -> tuple[SearchResult, NsgaSettings | None]:
    model = "position" if job.kind == "A2" else "gbt"
    material = material_for(paths, job.fold, model)
    settings = load_tuned(paths, job.fold)
    evaluator = Evaluator(material.search, objective="mean" if job.kind == "A3" else "cvar")
    if job.kind == "grid":
        return evaluate_all(evaluator, check_assignments(0.0)), None
    if job.kind in ("random", "hill", "greedy"):
        return SEARCHES[job.kind](
            evaluator, GeneSpace(), plan.evaluations, job.seed, every=TRACE_EVERY
        ), None
    space = GeneSpace(checks=(0, 1, 2), estimators=(0,)) if job.kind == "A4" else GeneSpace()
    if job.kind == "A1":
        return two_stage(evaluator, plan.evaluations, job.seed, settings), settings
    return nsga2(
        evaluator, space, plan.evaluations, job.seed, settings, every=TRACE_EVERY
    ), settings


def run_job(job: Job, paths: Paths, plan: Plan) -> float:
    started = time.perf_counter()
    result, settings = run_search(job, paths, plan)
    seconds = time.perf_counter() - started
    write_json(result_path(paths, job), result_to_json(job, result, seconds, settings))
    return seconds


# -- tuning --------------------------------------------------------------------------------------------------------------------
def tuning_reference(world: World, seed: int) -> np.ndarray[Any, np.dtype[np.float64]]:
    """The reference point for the tuning's hypervolume: 1.1 times the worst value, over the simple strategies and a fixed
    sample of random policies, of each objective in this fold's search world."""
    evaluator = Evaluator(world)
    space = GeneSpace()
    rng = np.random.default_rng(seed)
    sample = [*seed_policies(), *(space.sample(rng) for _ in range(TUNING_REFERENCE_SAMPLES))]
    return reference_point([np.array([evaluator(p)[0] for p in sample])])


def tune_fold(paths: Paths, plan: Plan, fold: int) -> float:
    """Optuna's TPE over the population size, crossover probability and per-gene mutation probability, on this fold's
    training tasks only: ``tune_trials`` runs of ``tune_evaluations`` evaluations, each scored by its hypervolume."""
    import optuna  # noqa: PLC0415

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    started = time.perf_counter()
    material = material_for(paths, fold)
    seed = SEED_BASE + 500_000 + fold
    reference = tuning_reference(material.search, seed)

    def objective(trial: Any) -> float:
        settings = NsgaSettings(
            pop_size=trial.suggest_categorical("pop_size", [40, 60, 80, 100, 150, 200]),
            crossover_prob=trial.suggest_float("crossover_prob", 0.5, 1.0),
            gene_mutation_prob=trial.suggest_float("gene_mutation_prob", 0.02, 0.25, log=True),
        )
        result = nsga2(
            Evaluator(material.search),
            GeneSpace(),
            plan.tune_evaluations,
            seed + trial.number,
            settings,
        )
        return hypervolume(result.objectives, reference)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=plan.tune_trials)
    seconds = time.perf_counter() - started
    write_json(
        tuning_path(paths, fold),
        {
            "fold": fold,
            "trials": plan.tune_trials,
            "evaluations_per_trial": plan.tune_evaluations,
            "reference_point": reference.tolist(),
            "best": study.best_params,
            "best_hypervolume": study.best_value,
            "history": [
                {"trial": t.number, "params": t.params, "hypervolume": t.value}
                for t in study.trials
            ],
            "seconds": round(seconds, 1),
        },
    )
    return seconds


# -- workers and the parent ------------------------------------------------------------------------------------------------------
def _claim(lock: Path) -> bool:
    """Create ``lock`` if it does not exist; the one worker that does has the job."""
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.close(descriptor)
    return True


def _work(out: Path, phase: str, say: Callable[[str], None]) -> int:
    """One worker's loop: claim jobs of ``phase`` ("tune" or "search") until none is left."""
    paths, plan = load_campaign(out)
    folds = sorted(read_folds(paths.scores))
    paths.runs.mkdir(parents=True, exist_ok=True)
    paths.tuning.mkdir(parents=True, exist_ok=True)
    failures = 0
    if phase == "tune":
        for fold in folds:
            target = tuning_path(paths, fold)
            if target.exists() or not _claim(target.with_suffix(".lock")):
                continue
            seconds = tune_fold(paths, plan, fold)
            target.with_suffix(".lock").unlink(missing_ok=True)
            say(f"tuned fold {fold} in {seconds:.0f} s")
        return 0
    for job in make_jobs(plan, folds):
        target = result_path(paths, job)
        if target.exists() or not _claim(target.with_suffix(".lock")):
            continue
        try:
            run_job(job, paths, plan)
            target.with_suffix(".lock").unlink(missing_ok=True)
        except Exception:  # keep going: one bad job must not stop the others
            failures += 1
            target.with_suffix(".error").write_text(traceback.format_exc(), encoding="utf-8")
    return 1 if failures else 0


def clear_stale_locks(paths: Paths) -> int:
    """A lock without a result belongs to a worker that died or a job that failed: remove it so the job is done again."""
    removed = 0
    for folder in (paths.runs, paths.tuning):
        for lock in folder.glob("*.lock") if folder.exists() else []:
            if not lock.with_suffix(".json").exists():
                lock.unlink()
                removed += 1
        for error in folder.glob("*.error") if folder.exists() else []:
            error.unlink()  # a job that failed is tried again
    return removed


def _spawn(out: Path, phase: str, workers: int) -> list[subprocess.Popen[bytes]]:
    command = [sys.executable, "-I", "-m", "farevo.campaign", "--out", str(out), "--phase", phase]
    one_thread = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), "1")
    environment = {
        **os.environ,
        **one_thread,
    }  # the workers are the parallelism; do not let each use every core too
    return [subprocess.Popen(command, env=environment) for _ in range(workers)]


def run_campaign(paths: Paths, plan: Plan, say: Callable[[str], None] = print) -> int:
    """Tune, then run every job that has no result yet. Returns the number of jobs that failed."""
    save_campaign(paths, plan)
    folds = sorted(read_folds(paths.scores))
    paths.runs.mkdir(parents=True, exist_ok=True)
    paths.tuning.mkdir(parents=True, exist_ok=True)
    stale = clear_stale_locks(paths)
    if stale:
        say(f"removed {stale} lock(s) left by workers that stopped")
    started = time.monotonic()
    if plan.tune_trials > 0 and not all(tuning_path(paths, f).exists() for f in folds):
        say(
            f"tuning NSGA-II on {len(folds)} folds ({plan.tune_trials} trials of {plan.tune_evaluations} evaluations each)"
        )
        processes = _spawn(paths.out, "tune", min(plan.workers, len(folds)))
        for process in processes:
            process.wait()
        say(f"tuning done in {time.monotonic() - started:.0f} s")
    jobs = make_jobs(plan, folds)
    todo = [j for j in jobs if not result_path(paths, j).exists()]
    say(
        f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run on {plan.workers} workers"
    )
    if todo:
        searching = time.monotonic()
        processes = _spawn(paths.out, "search", plan.workers)
        last = -1
        while any(p.poll() is None for p in processes):
            time.sleep(10)
            done = sum(result_path(paths, j).exists() for j in todo)
            if done != last:
                elapsed = time.monotonic() - searching
                rate = done / elapsed if elapsed > 0 else 0.0
                eta = (len(todo) - done) / rate if rate > 0 else float("nan")
                say(
                    f"  {done}/{len(todo)} jobs done, {elapsed / 60:.1f} min, about {eta / 60:.1f} min left"
                )
                last = done
    errors = sorted(paths.runs.glob("*.error"))
    for error in errors:
        say(f"FAILED {error.stem}: {error.read_text(encoding='utf-8').strip().splitlines()[-1]}")
    missing = [j.name for j in jobs if not result_path(paths, j).exists()]
    if missing:
        say(f"{len(missing)} jobs have no result yet; run the command again to continue")
    return len(missing)


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="farevo.campaign")
    parser.add_argument("--out", required=True)
    parser.add_argument("--phase", choices=("tune", "search"), required=True)
    args = parser.parse_args(argv)
    with contextlib.suppress(KeyboardInterrupt):
        return _work(Path(args.out), args.phase, say=lambda m: print(m, flush=True))
    return 130


if __name__ == "__main__":
    raise SystemExit(_main())
