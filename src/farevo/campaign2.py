"""Running the searches of ADR 0028: factor cells and algorithm bake-offs, in parallel and resumable.

A job is one search run: ``(fold, cell, algorithm, run)``. A **cell** fixes the three things ADR 0028 changes about the
simulator and the search: how a risk gene is read (``absolute`` or ``quantile``), which re-read check the scenarios use
(``plain`` or ``aware``) and how many objectives the search has (``v1``: three, ``v2``: five). Each job writes one JSON
file, a job whose file exists is not run again, and workers are separate processes that claim a job by creating its lock
file, exactly as in :mod:`farevo.campaign`.

A campaign folder refuses to be extended with a different budget, different data or different code. To keep developing
while a campaign runs, start it from a frozen copy of the ``farevo`` package: the workers import the package from the
folder the parent was started in, and the code hash recorded is that folder's.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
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

from farevo.campaign import Paths as TuningPaths
from farevo.campaign import load_tuned, write_json
from farevo.config import file_sha256
from farevo.futures import ASSUMED_RANGES, FutureRanges, read_ranges
from farevo.policy import Policy
from farevo.protocol import (
    FINAL_FOLD,
    Material,
    build_final_material,
    build_material,
    read_folds,
)
from farevo.rereadaware import read_override
from farevo.search import SEARCHES_V2, Evaluator, GeneSpace, NsgaSettings, SearchResult
from farevo.sim import SimSettings
from farevo.simdata import SimInputs, load_inputs

TRACE_EVERY = 1000
SEED_BASE = 8_000_000


@dataclass(frozen=True)
class Cell:
    """One setting of the three factors."""

    threshold_mode: str  # "absolute" or "quantile"
    reread: str  # "plain" or "aware"
    suite: str  # "v1" (three objectives) or "v2" (five)

    def settings(self) -> SimSettings:
        return SimSettings(threshold_mode=self.threshold_mode)


def _cells() -> dict[str, Cell]:
    cells: dict[str, Cell] = {}
    for threshold in ("absolute", "quantile"):
        for reread in ("plain", "aware"):
            for suite in ("v1", "v2"):
                cells[f"{threshold[:3]}-{reread}-{suite}"] = Cell(threshold, reread, suite)
    return cells


CELLS = _cells()  # abs-plain-v1 (ADR 0026) ... qua-aware-v2 (everything ADR 0028 adds)
ALGORITHMS = tuple(SEARCHES_V2)


@dataclass(frozen=True)
class Plan:
    """What to run. A smaller plan is for tests and pilots and is recorded in the results."""

    cells: tuple[str, ...] = ("qua-aware-v2",)
    algorithms: tuple[str, ...] = ("nsga2",)
    evaluations: int = 10_000
    runs: int = 20
    workers: int = 10
    final: bool = (
        False  # also search with no task held out: the policy that is frozen for the fresh runs
    )

    def __post_init__(self) -> None:
        unknown = [c for c in self.cells if c not in CELLS]
        unknown += [a for a in self.algorithms if a not in ALGORITHMS]
        if unknown:
            raise ValueError(f"unknown cell or algorithm: {', '.join(unknown)}")


@dataclass(frozen=True)
class Paths:
    steps: Path
    scores: Path
    outcomes: Path
    aware: Path  # the write-aware re-read verdicts (``farevo reread-aware``)
    tuning: Path  # phase 3's tuned NSGA-II settings, read only
    out: Path
    world: Path | None = (
        None  # the measured ranges of the futures (``measured-world.json``); None: the assumed ones
    )

    @property
    def runs(self) -> Path:
        return self.out / "runs"


@dataclass(frozen=True)
class Job:
    fold: int
    cell: str
    algorithm: str
    run: int

    @property
    def name(self) -> str:
        return f"{self.cell}__{self.algorithm}-f{self.fold}-r{self.run:02d}"

    @property
    def seed(self) -> int:
        return (
            SEED_BASE
            + 100_000 * self.fold
            + 10_000 * list(CELLS).index(self.cell)
            + 1_000 * ALGORITHMS.index(self.algorithm)
            + self.run
        )


def job_folds(plan: Plan, folds: Sequence[int]) -> list[int]:
    """The folds of the data, and the final search that holds no task out when the plan asks for it."""
    return [*folds, FINAL_FOLD] if plan.final else list(folds)


def make_jobs(plan: Plan, folds: Sequence[int]) -> list[Job]:
    return [
        Job(fold, cell, algorithm, run)
        for cell in plan.cells
        for algorithm in plan.algorithms
        for fold in job_folds(plan, folds)
        for run in range(plan.runs)
    ]


# -- files ---------------------------------------------------------------------------------------------------------------------
def package_root() -> Path:
    """The folder that holds the ``farevo`` package in use (a frozen copy, when the campaign runs from one)."""
    return Path(__file__).resolve().parent.parent


def package_hash(root: Path | None = None) -> str:
    """The hash of the package's source: the same recipe as ``farevo_source_hash``, for the package in ``root``."""
    folder = (root or package_root()) / "farevo"
    hasher = hashlib.sha256()
    for path in sorted(folder.rglob("*.py")):
        hasher.update(path.relative_to(folder).as_posix().encode())
        hasher.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return hasher.hexdigest()[:16]


def result_path(paths: Paths, job: Job) -> Path:
    return paths.runs / f"{job.name}.json"


def fingerprint(paths: Paths, plan: Plan) -> dict[str, Any]:
    """What must not change between the runs in one folder: the budget, the data and the code."""
    now = {
        "evaluations": plan.evaluations,
        "steps_sha256": file_sha256(paths.steps),
        "scores_sha256": file_sha256(paths.scores),
        "outcomes_sha256": file_sha256(paths.outcomes),
        "aware_sha256": file_sha256(paths.aware),
        "farevo_code_hash": package_hash(),
    }
    if (
        paths.world is not None
    ):  # only a measured world adds a key, so an assumed-world folder keeps its old fingerprint
        now["world_sha256"] = file_sha256(paths.world)
    return now


def save_campaign(paths: Paths, plan: Plan) -> None:
    """Record the plan. Refuses a folder whose runs were made with another budget, other data or other code."""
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
            "steps": str(
                paths.steps.resolve()
            ),  # workers run from another folder: absolute paths only
            "scores": str(paths.scores.resolve()),
            "outcomes": str(paths.outcomes.resolve()),
            "aware": str(paths.aware.resolve()),
            "tuning": str(paths.tuning.resolve()),
            "world": str(paths.world.resolve()) if paths.world is not None else "",
            "fingerprint": now,
        },
    )


def load_campaign(out: Path) -> tuple[Paths, Plan]:
    data = json.loads((out / "campaign.json").read_text(encoding="utf-8"))
    plan = data["plan"]
    paths = Paths(
        Path(data["steps"]),
        Path(data["scores"]),
        Path(data["outcomes"]),
        Path(data["aware"]),
        Path(data["tuning"]),
        out,
        Path(data["world"]) if data.get("world") else None,
    )
    return paths, Plan(
        cells=tuple(plan["cells"]),
        algorithms=tuple(plan["algorithms"]),
        evaluations=plan["evaluations"],
        runs=plan["runs"],
        workers=plan["workers"],
        final=bool(plan.get("final", False)),
    )


def result_to_json(job: Job, result: SearchResult, seconds: float) -> dict[str, Any]:
    n_obj = result.objectives.shape[1] if result.objectives.size else 0
    return {
        "fold": job.fold,
        "cell": job.cell,
        "algorithm": job.algorithm,
        "run": job.run,
        "seed": job.seed,
        "evaluations": result.evaluations,
        "seconds": round(seconds, 2),
        "n_obj": n_obj,
        "genes": result.genes(),
        "objectives": np.round(result.objectives, 7).tolist(),
        "trace": [
            [spent, np.round(np.array(front).reshape(-1, n_obj), 6).tolist()]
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
    n = int(data["n_obj"])
    return StoredRun(
        job=Job(data["fold"], data["cell"], data["algorithm"], data["run"]),
        seconds=float(data["seconds"]),
        evaluations=int(data["evaluations"]),
        policies=[Policy.from_genes(g) for g in data["genes"]],
        objectives=np.array(data["objectives"], dtype=float).reshape(-1, n),
        trace=[(int(s), np.array(f, dtype=float).reshape(-1, n)) for s, f in data["trace"]],
    )


def load_runs(paths: Paths) -> dict[tuple[int, str, str], list[StoredRun]]:
    """Every stored run, grouped by (fold, cell, algorithm)."""
    runs: dict[tuple[int, str, str], list[StoredRun]] = {}
    for path in sorted(paths.runs.glob("*.json")):
        stored = load_run(path)
        key = (stored.job.fold, stored.job.cell, stored.job.algorithm)
        runs.setdefault(key, []).append(stored)
    return runs


# -- what a worker holds in memory -----------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=4)
def inputs_for(steps: str, scores: str, outcomes: str, aware: str, reread: str) -> SimInputs:
    override = read_override(Path(aware)) if reread == "aware" else None
    return load_inputs(Path(steps), Path(scores), Path(outcomes), override)


def ranges_of(paths: Paths) -> FutureRanges:
    """The ranges of the futures this campaign is run in: the measured ones if it was given a world, else the assumed ones."""
    return read_ranges(paths.world) if paths.world is not None else ASSUMED_RANGES


@functools.lru_cache(maxsize=16)
def _material(
    steps: str,
    scores: str,
    outcomes: str,
    aware: str,
    reread: str,
    fold: int,
    model: str,
    world: str,
) -> Material:
    inputs = inputs_for(steps, scores, outcomes, aware, reread)
    ranges = read_ranges(Path(world)) if world else ASSUMED_RANGES
    if fold == FINAL_FOLD:
        return build_final_material(inputs, score_model=model, ranges=ranges)
    return build_material(inputs, read_folds(Path(scores)), fold, score_model=model, ranges=ranges)


def material_for(paths: Paths, fold: int, reread: str, model: str = "gbt") -> Material:
    return _material(
        str(paths.steps),
        str(paths.scores),
        str(paths.outcomes),
        str(paths.aware),
        reread,
        fold,
        model,
        str(paths.world) if paths.world is not None else "",
    )


def tuned_settings(paths: Paths, fold: int) -> NsgaSettings:
    """Phase 3's tuned NSGA-II settings for this fold (the defaults where the folder is missing)."""
    return load_tuned(
        TuningPaths(paths.steps, paths.scores, paths.outcomes, paths.tuning.parent), fold
    )


# -- one job -----------------------------------------------------------------------------------------------------------------------
def run_search(job: Job, paths: Paths, plan: Plan) -> SearchResult:
    cell = CELLS[job.cell]
    material = material_for(paths, job.fold, cell.reread)
    evaluator = Evaluator(material.search, settings=cell.settings(), suite=cell.suite)
    search = SEARCHES_V2[job.algorithm]
    if job.algorithm == "nsga2":
        return search(
            evaluator,
            GeneSpace(),
            plan.evaluations,
            job.seed,
            tuned_settings(paths, job.fold),
            every=TRACE_EVERY,
        )
    return search(evaluator, GeneSpace(), plan.evaluations, job.seed, every=TRACE_EVERY)


def run_job(job: Job, paths: Paths, plan: Plan) -> float:
    started = time.perf_counter()
    result = run_search(job, paths, plan)
    seconds = time.perf_counter() - started
    write_json(result_path(paths, job), result_to_json(job, result, seconds))
    return seconds


# -- workers and the parent --------------------------------------------------------------------------------------------------------
def _claim(lock: Path) -> bool:
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.close(descriptor)
    return True


def _work(out: Path) -> int:
    paths, plan = load_campaign(out)
    folds = sorted(read_folds(paths.scores))
    paths.runs.mkdir(parents=True, exist_ok=True)
    failures = 0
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
    if not paths.runs.exists():
        return 0
    for lock in paths.runs.glob("*.lock"):
        if not lock.with_suffix(".json").exists():
            lock.unlink()
            removed += 1
    for error in paths.runs.glob("*.error"):
        error.unlink()
    return removed


def _spawn(out: Path, workers: int) -> list[subprocess.Popen[bytes]]:
    command = [sys.executable, "-m", "farevo.campaign2", "--out", str(out.resolve())]
    one_thread = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), "1")
    root = str(package_root())
    environment = {
        **os.environ,
        **one_thread,
        "PYTHONPATH": root + os.pathsep + os.environ.get("PYTHONPATH", ""),
    }
    return [subprocess.Popen(command, env=environment, cwd=root) for _ in range(workers)]


def run_campaign(paths: Paths, plan: Plan, say: Callable[[str], None] = print) -> int:
    """Run every job that has no result yet. Returns the number of jobs still without one."""
    save_campaign(paths, plan)
    folds = sorted(read_folds(paths.scores))
    paths.runs.mkdir(parents=True, exist_ok=True)
    stale = clear_stale_locks(paths)
    if stale:
        say(f"removed {stale} lock(s) left by workers that stopped")
    jobs = make_jobs(plan, folds)
    todo = [j for j in jobs if not result_path(paths, j).exists()]
    say(
        f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run on {plan.workers} workers "
        f"(code {package_hash()} from {package_root()})"
    )
    if todo:
        started = time.monotonic()
        processes = _spawn(paths.out, plan.workers)
        last = -1
        while any(p.poll() is None for p in processes):
            time.sleep(10)
            done = sum(result_path(paths, j).exists() for j in todo)
            if done != last:
                elapsed = time.monotonic() - started
                rate = done / elapsed if elapsed > 0 else 0.0
                eta = (len(todo) - done) / rate if rate > 0 else float("nan")
                say(
                    f"  {done}/{len(todo)} jobs done, {elapsed / 60:.1f} min, about {eta / 60:.1f} min left"
                )
                last = done
    for error in sorted(paths.runs.glob("*.error")):
        say(f"FAILED {error.stem}: {error.read_text(encoding='utf-8').strip().splitlines()[-1]}")
    missing = [j.name for j in jobs if not result_path(paths, j).exists()]
    if missing:
        say(f"{len(missing)} jobs have no result yet; run the command again to continue")
    return len(missing)


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="farevo.campaign2")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    with contextlib.suppress(KeyboardInterrupt):
        return _work(Path(args.out))
    return 130


if __name__ == "__main__":
    raise SystemExit(_main())
