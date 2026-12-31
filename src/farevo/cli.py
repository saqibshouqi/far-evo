"""The command line: ``farevo doctor | serve | stop | bench | run | status | gate | compare | export | restore | steps | risk | outcomes | search | policies | reread-aware | search2 | evaluate2 | measure | measure-report | risk-fit | risk-crossfit | risk-apply | report2 | bakeoff | freeze | confirm | sensitivity | adversary | ablate | demo``."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import shutil
import signal
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from far.envs.versioning import LOCK_PATH

from farevo import measure, rereadaware, serving
from farevo.bench import run_bench, sample_requests
from farevo.config import (
    DEFAULT_SEED,
    ActorSettings,
    CampaignConfig,
    core_registry,
    far_tree_hash,
    farevo_source_hash,
    file_sha256,
    presets,
)
from farevo.execute import Executor
from farevo.jobs import JobKind
from farevo.llm import (
    DEFAULT_BASE_URL,
    NotLocalEndpoint,
    local_provider,
    mock_provider,
    server_alive,
)
from farevo.outcomes import build_outcome_table
from farevo.outcomes import write_csv as write_outcomes
from farevo.planner import Planner
from farevo.report import compare_text, format_gate, gate, status_text, trial_row
from farevo.runner import Runner, RunnerOptions, RunSummary
from farevo.steptable import build_step_table, write_csv
from farevo.store import FingerprintMismatch, Store, restore_latest

log = logging.getLogger("farevo")

DEFAULT_MODEL = "Qwen/Qwen3-8B"
DEFAULT_SECOND_MODEL = (
    "ibm-granite/granite-3.3-8b-instruct"  # a different family from the actor (ADR 0029)
)


def _manifest() -> dict[str, Any]:
    """The bundle's record of where the code came from, when running from a bundle."""
    path = Path(__file__).resolve().parents[3] / "manifest.json"
    return dict(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else {}


def _environment_info(args: argparse.Namespace) -> dict[str, Any]:
    gpus = serving.gpus()
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "gpus": [f"{g.name} {g.memory_mib} MiB" for g in gpus],
        "driver": gpus[0].driver if gpus else None,
        "cuda": serving.driver_cuda_version() if gpus else None,
        "far_tree_hash": far_tree_hash(),
        "farevo_hash": farevo_source_hash(),
        "bundle": _manifest().get("git", {}),
    }
    if getattr(args, "vllm_python", None):
        info["vllm"] = serving.package_version(args.vllm_python, "vllm")
    return info


def _actor(args: argparse.Namespace) -> ActorSettings:
    thinking: bool = args.thinking
    temperature, max_tokens = args.temperature, args.max_tokens
    return ActorSettings(
        model=args.provider if args.provider.startswith("mock") else args.model,
        temperature=(0.6 if thinking else 0.3) if temperature is None else temperature,
        max_tokens=(4096 if thinking else 1024) if max_tokens is None else max_tokens,
        thinking=thinking,
        json_mode=not thinking,
    )


def _free_gb(path: Path) -> float:
    """Free space on the drive that will hold ``path`` (measured at its nearest existing folder)."""
    while not path.exists() and path != path.parent:
        path = path.parent
    return shutil.disk_usage(path).free / 1e9


def cmd_doctor(args: argparse.Namespace) -> int:
    """Checks the machine before spending GPU time. Exit code 1 means something must be fixed first."""
    problems: list[str] = []
    print(f"Python {sys.version.split()[0]}")
    print(f"farevo source {farevo_source_hash()}, study-1 tree {far_tree_hash()}")
    manifest = _manifest()
    if manifest:
        if manifest.get("far_tree_hash") != far_tree_hash():
            problems.append("the study-1 code does not match the bundle manifest")
        print(
            f"Bundle from git {manifest.get('git', {}).get('sha', '?')} built {manifest.get('built_at', '?')}"
        )
    if LOCK_PATH.exists():
        locked = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        changed = [t for t, v in core_registry().versions.items() if locked.get(t) != v]
        if changed:
            problems.append(f"task versions differ from study 1's lock file: {changed}")
        else:
            print(f"All {len(core_registry().ids)} task versions match study 1's lock file")
    gpus = serving.gpus()
    if not gpus:
        problems.append("no GPU found (nvidia-smi)")
    for gpu in gpus:
        print(f"GPU {gpu.name}, {gpu.memory_mib} MiB, driver {gpu.driver}")
    cuda = serving.driver_cuda_version() if gpus else None
    if cuda:
        print(f"Driver supports CUDA {cuda}")
        if int(cuda.split(".")[0]) < 12:
            problems.append(f"driver CUDA {cuda} is older than 12; vLLM's wheels need 12 or newer")
    if args.vllm_python:
        version = serving.package_version(args.vllm_python, "vllm")
        print(f"vLLM {version or 'NOT INSTALLED'}")
        if version is None:
            problems.append("vLLM is not installed in the given environment")
    models = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    free_gb = _free_gb(models)
    print(f"Free disk for the model files: {free_gb:.0f} GB ({models})")
    if free_gb < 20:
        problems.append("less than 20 GB free where the model files are downloaded")
    for problem in problems:
        print(f"PROBLEM: {problem}")
    print("Doctor: " + ("problems found" if problems else "OK"))
    return 1 if problems else 0


def _server_settings(args: argparse.Namespace) -> serving.ServerSettings:
    tensor_parallel = args.tensor_parallel or max(1, len(serving.gpus()))
    return serving.ServerSettings(
        model=args.model,
        model_path=args.model_path or args.model,
        port=args.port,
        revision=args.revision,
        tensor_parallel=tensor_parallel,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        extra_args=tuple(args.vllm_arg or ()),
    )


def cmd_serve(args: argparse.Namespace) -> int:
    """Start the model server in the background and wait until it answers.

    With ``--store``, the model commit is recorded in the store the first time, and loaded again in later sessions.
    """
    settings = _server_settings(args)
    store_path = Path(args.store) if args.store else None
    from_hub = settings.model_path == settings.model  # a directory of files has no commit to pin
    pinned = None
    if from_hub and store_path is not None and store_path.exists():
        with Store.open(store_path) as store:
            pinned = store.meta_get("model_revision")
    if pinned:
        if settings.revision and settings.revision != pinned:
            print(
                f"PROBLEM: this store was collected with model revision {pinned}, not {settings.revision}"
            )
            return 1
        settings = replace(settings, revision=pinned)
        print(f"Loading the model revision this store was collected with: {pinned}")
    command = serving.vllm_command(args.vllm_bin, settings)
    print("Starting: " + " ".join(command))
    process = serving.start(command, Path(args.log), Path(args.pid_file))
    serving.wait_until_ready(settings.base_url, process, Path(args.log), timeout_s=args.timeout)
    print(f"Model server ready at {settings.base_url} (log: {args.log})")
    if from_hub:
        loaded = settings.revision or serving.resolved_revision(settings.model)
        print(f"Model revision: {loaded or 'unknown'}")
        if loaded and store_path is not None and pinned is None:
            with Store.open(store_path) as store:
                store.meta_set("model_revision", loaded)
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    stopped = serving.stop(Path(args.pid_file))
    print("Model server stopped" if stopped else "No model server to stop")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    actor = _actor(args)

    async def go() -> None:
        provider = local_provider(args.base_url, actor, concurrency=args.concurrency)
        try:
            requests = sample_requests(core_registry(), actor, args.requests)
            result = await run_bench(provider, requests, concurrency=args.concurrency)
        finally:
            await provider.aclose()
        print(result.report())

    asyncio.run(go())
    return 0


def _install_signal_handlers(runner: Runner) -> None:
    loop = asyncio.get_running_loop()

    def handler(signum: int, _frame: object) -> None:
        loop.call_soon_threadsafe(runner.request_stop, f"signal {signum}")
        signal.signal(signum, signal.default_int_handler)  # a second Ctrl+C stops at once

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, handler)


async def run_campaign(
    store: Store,
    config: CampaignConfig,
    *,
    provider_name: str,
    base_url: str,
    options: RunnerOptions,
    info: dict[str, Any],
    handle_signals: bool = True,
) -> RunSummary:
    """Plan what is missing and run it. Used by ``farevo run`` and by the tests."""
    store.bind(config.fingerprint())
    store.retry_failed_jobs()
    registry = core_registry()
    planner = Planner(store, config, registry)
    queued = planner.plan_all()
    if queued:
        log.info("queued %d new jobs", queued)
    if provider_name.startswith("mock"):
        provider: Any = mock_provider(registry)
        health = None
    else:
        provider = local_provider(base_url, config.actor, concurrency=options.concurrency)

        async def health() -> bool:
            return await server_alive(base_url)

        pinned = store.meta_get("model_revision")
        cached = serving.resolved_revision(config.actor.model)
        if pinned is None and cached:
            store.meta_set("model_revision", cached)
        elif pinned and cached and cached != pinned:
            log.warning(
                "this store was collected with model revision %s but the newest download is %s; "
                "start the server with 'farevo serve --store' so it loads the stored one",
                pinned,
                cached,
            )
        info = {**info, "model_revision": pinned or cached}
    session = store.start_session(
        {
            **info,
            "model": config.actor.model,
            "thinking": config.actor.thinking,
            "plan": config.plan.model_dump(mode="json"),
        }
    )
    executor = Executor(store, config, provider, registry)
    runner = Runner(store, planner, executor, options, session_id=session, health=health)
    if handle_signals:
        _install_signal_handlers(runner)
    try:
        summary = await runner.run()
    finally:
        done = runner.summary
        store.end_session(
            session,
            {
                "completed": done.completed,
                "seconds": round(done.seconds, 1),
                "tokens": done.prompt_tokens + done.completion_tokens,
                "stopped": done.stopped,
            },
        )
        await provider.aclose()
    return summary


def cmd_run(args: argparse.Namespace) -> int:
    plan = presets()[args.preset]
    overrides = {k: v for k, v in (("clean_reps", args.clean_reps), ("tasks", args.tasks)) if v}
    plan = plan.model_validate({**plan.model_dump(), **overrides})
    config = CampaignConfig(actor=_actor(args), plan=plan, seed=args.seed)
    options = RunnerOptions(
        concurrency=args.concurrency,
        time_budget_s=None if args.time_budget_min is None else args.time_budget_min * 60,
        drain_s=args.drain_min * 60,
    )
    with Store.open(Path(args.store)) as store:
        summary = asyncio.run(
            run_campaign(
                store,
                config,
                provider_name=args.provider,
                base_url=args.base_url,
                options=options,
                info=_environment_info(args),
            )
        )
        print(
            f"Session finished: {summary.completed} runs in {summary.seconds / 60:.1f} min, "
            f"{summary.tokens_per_second:,.0f} tokens/s, {summary.live_calls:,} live calls"
            + (f" (stopped: {summary.stopped})" if summary.stopped else "")
        )
        print(status_text(store))
        print(format_gate(gate(store)))
    return 0 if summary.stopped != "the model server stopped responding" else 1


def cmd_status(args: argparse.Namespace) -> int:
    with Store.open(Path(args.store)) as store:
        print(status_text(store))
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    with Store.open(Path(args.store)) as store:
        print(format_gate(gate(store)))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    rows = []
    for path in map(Path, args.store):
        if not path.exists():
            print(f"No store at {path}")
            continue
        with Store.open(path) as store:
            rows.append(trial_row(path.stem.removeprefix("trial-"), store))
    print(compare_text(rows))
    return 0 if rows else 1


def cmd_export(args: argparse.Namespace) -> int:
    with Store.open(Path(args.store)) as store:
        counts = store.export(Path(args.out), prompts=args.prompts)
    print(f"Exported to {args.out}: " + ", ".join(f"{name} {n}" for name, n in counts.items()))
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    source = restore_latest(Path(args.search), Path(args.store))
    if source is None:
        print(
            f"Nothing restored (no earlier store under {args.search}, or {args.store} already exists)"
        )
    else:
        print(f"Restored {args.store} from {source}")
    return 0


def cmd_steps(args: argparse.Namespace) -> int:
    """Phase 2, step 1: describe every step of every clean and planted run. The store is only read."""
    started = time.monotonic()
    store_path = Path(args.store)
    next_report = [0.1]

    def progress(done: int, total: int) -> None:
        if done / total >= next_report[0]:
            print(f"  {done} of {total} runs")
            next_report[0] += 0.1

    with Store.open_readonly(store_path) as store:
        table = build_step_table(store, progress=progress)
    out = Path(args.out)
    write_csv(table, out)
    rows = table.rows
    own = [r for r in rows if r.own]
    info = {
        "store": store_path.name,
        "store_sha256": file_sha256(store_path),
        "farevo_code_hash": farevo_source_hash(),
        "rows": len(rows),
        "own_rows": len(own),
        "clean_runs": len({r.run_id for r in rows if r.kind == "clean"}),
        "planted_runs": len({r.run_id for r in rows if r.kind == "fault"}),
        "mistake_rows": sum(r.mistake for r in rows if r.own),
        "features": list(table.feature_names),
        "seconds": round(time.monotonic() - started, 1),
    }
    out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out}: {info['rows']} rows ({info['own_rows']} own) from {info['clean_runs']} clean and "
        f"{info['planted_runs']} planted runs; {info['mistake_rows']} mistake steps; {info['seconds']} s"
    )
    return 0


def cmd_reread_aware(args: argparse.Namespace) -> int:
    """ADR 0028: the write-aware re-read check on every step of every clean and planted run. The store is only read.

    Without ``--links-from`` the links between read tools and the writes that explain a change are learned from this store's
    clean runs and saved to ``--links``; with it, links learned elsewhere (the frozen data's) are applied to this store."""
    started = time.monotonic()
    store_path = Path(args.store)
    next_report = [0.1]

    def progress(done: int, total: int) -> None:
        if done / total >= next_report[0]:
            print(f"  {done} of {total} runs")
            next_report[0] += 0.1

    with Store.open_readonly(store_path) as store:
        probes = rereadaware.probe_store(store, progress=progress)
        ordinary = {run.id for run in store.runs(JobKind.CLEAN)}
    if args.links_from:
        links = rereadaware.read_links(Path(args.links_from))
        origin = f"links of {Path(args.links_from).name}"
    else:
        links = rereadaware.learn_links(probes, ordinary)
        origin = "links learned from this store's clean runs"
    out = Path(args.out)
    rereadaware.write_csv(probes, links, out)
    if not args.links_from:
        rereadaware.write_links(
            links,
            Path(args.links),
            {"store": store_path.name, "store_sha256": file_sha256(store_path)},
        )
    plain = sum(p.changed > 0 for p in probes)
    aware = sum(rereadaware.aware_alarm(p, links) for p in probes)
    print(
        f"Wrote {out}: {len(probes)} steps, {plain} with a changed memory, {aware} with an unexplained one "
        f"({origin}); {time.monotonic() - started:.1f} s"
    )
    return 0


def _measure_actor(args: argparse.Namespace) -> ActorSettings:
    """The agent's own settings for the restarts with a note (so each pairs with its stored restart); a reviewer reads
    and answers in one short, greedy, JSON-only reply."""
    if args.stage == "hint":
        thinking: bool = args.thinking
        return ActorSettings(
            model=args.model,
            temperature=(0.6 if thinking else 0.3)
            if args.temperature is None
            else args.temperature,
            max_tokens=(4096 if thinking else 1024) if args.max_tokens is None else args.max_tokens,
            thinking=thinking,
            json_mode=not thinking,
        )
    name = args.provider if args.provider.startswith("mock") else args.model
    return ActorSettings(
        model=name, temperature=0.0, max_tokens=256, thinking=False, json_mode=True
    )


def cmd_measure(args: argparse.Namespace) -> int:
    """ADR 0029: measure the second model, the judge and a reviewer's note on the recorded runs. The store is only read.

    Each stage appends to ``<out>/<stage>-<model>.jsonl`` and skips what is already there, so it can be stopped and run
    again. ``--minutes`` stops it from starting new work after that long (work in flight finishes)."""
    store_path = Path(args.store)
    if args.expect_sha256:
        found = file_sha256(store_path)
        if found != args.expect_sha256:
            print(
                f"REFUSED: {store_path.name} has SHA-256 {found}, not the expected {args.expect_sha256}"
            )
            return 2
    actor = _measure_actor(args)
    out_dir = Path(args.out)
    out = out_dir / f"{args.stage}-{actor.model.replace('/', '_')}.jsonl"
    registry = core_registry()
    if args.provider.startswith("mock"):
        provider: Any = mock_provider(registry)
    else:
        provider = local_provider(args.base_url, actor, concurrency=args.concurrency)

    async def go(store: Store) -> int:
        try:
            match args.stage:
                case "verify":
                    return await measure.verify(
                        store,
                        provider,
                        actor.model,
                        out,
                        concurrency=args.concurrency,
                        limit=args.limit,
                        minutes=args.minutes,
                    )
                case "judge":
                    return await measure.judge(
                        store,
                        provider,
                        actor.model,
                        out,
                        concurrency=args.concurrency,
                        limit=args.limit,
                        minutes=args.minutes,
                    )
                case _:
                    return await measure.hint(
                        store,
                        provider,
                        actor,
                        out,
                        levels=tuple(args.levels),
                        samples=args.samples,
                        concurrency=args.concurrency,
                        limit=args.limit,
                        minutes=args.minutes,
                        tasks=args.tasks,
                        check_only=args.check_only,
                    )
        finally:
            await provider.aclose()

    started = time.monotonic()
    with Store.open_readonly(store_path) as store:
        done = asyncio.run(go(store))
    records = measure.read_records(out)
    if args.check_only:
        print(f"Stage {args.stage}, check only: {done} ready; nothing was run or written")
        return 0
    print(
        f"Stage {args.stage}: {done} new in {(time.monotonic() - started) / 60:.1f} min; "
        f"{out} now holds {len(records)} records ({measure.count_by_kind(records)})"
    )
    return 0


def cmd_measure_report(args: argparse.Namespace) -> int:
    """ADR 0029: the measured rates, with intervals over parent runs, from a folder of ``farevo measure`` results.

    The store and the step table are only read. Writes ``measured-rates.json``, ``measured-rates.md`` and, when every part
    was measured, ``measured-world.json`` (the ranges the simulator will use as its measured world)."""
    from farevo import measured  # noqa: PLC0415 - needs numpy, which the Kaggle runner does not install

    started = time.monotonic()
    rows = measured.read_rows(Path(args.steps))
    with Store.open_readonly(Path(args.store)) as store:
        result = measured.report(
            store, rows, Path(args.measured), second=args.second, draws=args.draws, seed=args.seed
        )
    out = Path(args.out)
    measured.write_report(result, out)
    print((out / "measured-rates.md").read_text(encoding="utf-8"))
    print(f"Wrote {out} in {time.monotonic() - started:.0f} s")
    return 0


def cmd_outcomes(args: argparse.Namespace) -> int:
    """Phase 3, step 1: what happened every time a failed run was resumed. The store is only read."""
    started = time.monotonic()
    store_path = Path(args.store)
    with Store.open_readonly(store_path) as store:
        table = build_outcome_table(store)
    out = Path(args.out)
    write_outcomes(table, out)
    points = [r for r in table.rows if r.table == "point"]
    info = {
        "store": store_path.name,
        "store_sha256": file_sha256(store_path),
        "farevo_code_hash": farevo_source_hash(),
        "rows": len(table.rows),
        "point_rows": len(points),
        "root_rows": len(table.rows) - len(points),
        "failed_runs_with_restarts": len({r.source_run_id for r in points}),
        "seconds": round(time.monotonic() - started, 1),
    }
    out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out}: {info['point_rows']} resume samples from {info['failed_runs_with_restarts']} failed runs "
        f"and {info['root_rows']} clean runs; {info['seconds']} s"
    )
    return 0


def cmd_risk(args: argparse.Namespace) -> int:
    """Phase 2, step 2: fit and evaluate the risk model on tasks it has not seen."""
    try:
        from farevo.risk import RiskSettings  # noqa: PLC0415
        from farevo.riskreport import run_risk  # noqa: PLC0415
    except (
        ImportError
    ) as error:  # scikit-learn is an optional extra, so the Kaggle runner never installs it
        print(f"REFUSED: {error}. Install the analysis extra first: uv sync --extra analysis")
        return 2
    try:
        sizes = tuple(int(x) for x in args.folds.split(","))
    except ValueError:
        print(f"REFUSED: --folds must be whole numbers separated by commas, not {args.folds!r}")
        return 2
    settings = RiskSettings(
        seed=args.seed, tune=not args.no_tune, calibration=args.calibration, fold_sizes=sizes
    )
    try:
        run_risk(
            Path(args.steps),
            Path(args.out),
            settings,
            draws=args.bootstrap,
            models=tuple(args.models),
            say=print,
        )
    except (
        ValueError
    ) as error:  # e.g. a training set with no planted mistakes, or a file that is not a step table
        print(f"REFUSED: {error}")
        return 2
    return 0


def cmd_risk_fit(args: argparse.Namespace) -> int:
    """ADR 0027, section 4: fit the risk models on all the recorded data and keep them as files with a hash, so the model the
    fresh runs are scored with exists (and can be sealed in the freeze record) before the fresh runs are opened."""
    try:
        from farevo.risk import RiskSettings  # noqa: PLC0415
        from farevo.riskapply import fit_and_save  # noqa: PLC0415
    except ImportError as error:
        print(f"REFUSED: {error}. Install the analysis extra first: uv sync --extra analysis")
        return 2
    steps = Path(args.train_steps)
    if not steps.is_file():
        print(f"REFUSED: {steps} does not exist (see 'farevo steps')")
        return 2
    out = Path(args.out)
    if (out / "risk-models.pkl").exists() and not args.overwrite:
        print(
            f"REFUSED: {out} already holds fitted models; use --overwrite only before their hash is written down"
        )
        return 2
    settings = RiskSettings(seed=args.seed, tune=not args.no_tune, calibration=args.calibration)
    try:
        seal = fit_and_save(steps, out, settings, models=tuple(args.models), say=print)
    except ValueError as error:
        print(f"REFUSED: {error}")
        return 2
    print(f"Wrote {out / 'risk-models.pkl'} and {out / 'risk-model.json'}")
    print(f"SHA-256 of the fitted models (it goes into the freeze record): {seal['models_sha256']}")
    return 0


def cmd_risk_crossfit(args: argparse.Namespace) -> int:
    """ADR 0028, amendment 1h: score the recorded runs as new runs of known tasks (each run by models fitted on the other
    parent families), so a policy can be searched on scores of the kind the fresh runs will get."""
    try:
        from farevo.risk import RiskSettings  # noqa: PLC0415
        from farevo.riskapply import run_crossfit  # noqa: PLC0415
    except ImportError as error:
        print(f"REFUSED: {error}. Install the analysis extra first: uv sync --extra analysis")
        return 2
    steps = Path(args.train_steps)
    if not steps.is_file():
        print(f"REFUSED: {steps} does not exist (see 'farevo steps')")
        return 2
    if args.primary_scores and not Path(args.primary_scores).is_file():
        print(f"REFUSED: {args.primary_scores} does not exist (see 'farevo risk')")
        return 2
    out = Path(args.out)
    if (out / "risk-scores.csv").exists() and not args.overwrite:
        print(
            f"REFUSED: {out} already holds scores; use --overwrite only before a search has used them"
        )
        return 2
    settings = RiskSettings(seed=args.seed, tune=not args.no_tune, calibration=args.calibration)
    try:
        run_crossfit(
            steps,
            out,
            settings,
            folds=args.folds,
            seed=args.fold_seed,
            draws=args.bootstrap,
            models=tuple(args.models),
            primary_scores=Path(args.primary_scores) if args.primary_scores else None,
            say=print,
        )
    except ValueError as error:
        print(f"REFUSED: {error}")
        return 2
    print(f"Wrote {out / 'risk-scores.csv'}")
    return 0


def cmd_risk_apply(args: argparse.Namespace) -> int:
    """ADR 0027: fit the risk model on all the recorded data, then score fresh runs with it (they never touch the fit)."""
    try:
        from farevo.risk import RiskSettings  # noqa: PLC0415
        from farevo.riskapply import run_apply  # noqa: PLC0415
    except ImportError as error:
        print(f"REFUSED: {error}. Install the analysis extra first: uv sync --extra analysis")
        return 2
    for needed in (Path(args.train_steps), Path(args.steps)):
        if not needed.is_file():
            print(f"REFUSED: {needed} does not exist (see 'farevo steps')")
            return 2
    settings = RiskSettings(seed=args.seed, tune=not args.no_tune, calibration=args.calibration)
    if bool(args.models_file) != bool(args.models_sha256):
        print(
            "REFUSED: --models-file and --models-sha256 go together (the hash is the one written at the freeze)"
        )
        return 2
    if args.models_file and not Path(args.models_file).is_file():
        print(f"REFUSED: {args.models_file} does not exist (see 'farevo risk-fit')")
        return 2
    try:
        run_apply(
            Path(args.train_steps),
            Path(args.steps),
            Path(args.out),
            settings,
            draws=args.bootstrap,
            models=tuple(args.models),
            say=print,
            models_file=Path(args.models_file) if args.models_file else None,
            models_sha256=args.models_sha256,
        )
    except ValueError as error:  # e.g. step tables made with different features
        print(f"REFUSED: {error}")
        return 2
    return 0


def cmd_bakeoff(args: argparse.Namespace) -> int:
    """ADR 0028, H2 and prediction 5: compare the algorithms of a campaign in one cell (hypervolume, IGD+, Holm-corrected tests)."""
    try:
        from farevo.bakeoff import compare_algorithms, held_out_table, report  # noqa: PLC0415
        from farevo.campaign2 import load_campaign, load_runs  # noqa: PLC0415
        from farevo.protocol import read_folds  # noqa: PLC0415
    except ImportError as error:
        print(f"REFUSED: {error}. Install the analysis extra first: uv sync --extra analysis")
        return 2
    campaign = Path(args.campaign)
    if not (campaign / "campaign.json").is_file():
        print(f"REFUSED: {campaign} holds no campaign; run 'farevo search2' first")
        return 2
    paths, plan = load_campaign(campaign)
    algorithms = list(args.algorithms or plan.algorithms)
    folds = sorted(read_folds(paths.scores))
    runs = load_runs(paths)
    missing = [
        (f, args.cell, a)
        for f in folds
        for a in algorithms
        if len(runs.get((f, args.cell, a), ())) < plan.runs
    ]
    if missing:
        print(
            f"REFUSED: {len(missing)} (fold, cell, algorithm) groups lack runs, e.g. {missing[0]}"
        )
        return 2
    comparison = compare_algorithms(runs, folds, args.cell, algorithms)
    held: dict[str, Any] = {}
    if args.held_out:
        for algorithm in algorithms:
            path = Path(args.held_out) / algorithm / "cells.json"
            if path.is_file():
                held[algorithm] = json.loads(path.read_text(encoding="utf-8"))
    table = held_out_table(held, args.cell) if held else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bakeoff.json").write_text(
        json.dumps({**comparison, "held_out": table}, indent=1, default=float) + "\n",
        encoding="utf-8",
    )
    (out / "bakeoff-report.md").write_text(
        report(comparison, table, name=Path(args.campaign).name), encoding="utf-8"
    )
    print(f"Wrote {out / 'bakeoff.json'} and {out / 'bakeoff-report.md'}")
    return 0


def cmd_report2(args: argparse.Namespace) -> int:
    """ADR 0028, section 7: write the report of a campaign's cells and score the registered predictions."""
    try:
        from farevo.v2report import predictions, report  # noqa: PLC0415
    except ImportError as error:
        print(f"REFUSED: {error}")
        return 2
    source = Path(args.cells)
    if not source.is_file():
        print(f"REFUSED: {source} does not exist (see 'farevo evaluate2')")
        return 2
    data = json.loads(source.read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(report(data), encoding="utf-8")
    (out / "predictions.json").write_text(
        json.dumps(predictions(data), indent=1, default=float) + "\n", encoding="utf-8"
    )
    print(f"Wrote {out / 'report.md'} and {out / 'predictions.json'}")
    return 0


def cmd_freeze(args: argparse.Namespace) -> int:
    """ADR 0028, section 6: pick the policy and the baseline the fresh runs will judge, and seal them in a record.
    Reads the finished searches and the recorded data only. Write the printed hash into ADR 0027 before the fresh runs are opened."""
    try:
        from farevo.campaign2 import load_campaign  # noqa: PLC0415
        from farevo.freeze import make_record, summary, write_record  # noqa: PLC0415
    except ImportError as error:
        print(f"REFUSED: {error}. Install the analysis extra first: uv sync --extra analysis")
        return 2
    campaign = Path(args.campaign)
    if not (campaign / "campaign.json").is_file():
        print(f"REFUSED: {campaign} holds no campaign; run 'farevo search2 --final' first")
        return 2
    out = Path(args.out)
    if out.exists() and not args.overwrite:
        print(
            f"REFUSED: {out} exists. A freeze is made once; use --overwrite only before the hash is written down"
        )
        return 2
    paths, plan = load_campaign(campaign)
    seal = None
    if args.risk_model:
        seal_path = Path(args.risk_model)
        if not seal_path.is_file():
            print(f"REFUSED: {seal_path} does not exist (see 'farevo risk-fit')")
            return 2
        seal = json.loads(seal_path.read_text(encoding="utf-8"))
        if seal.get("kind") != "farevo-risk-model":
            print(f"REFUSED: {seal_path} is not a risk-model seal")
            return 2
    try:
        record = make_record(
            paths,
            plan,
            cell_name=args.cell,
            rule=args.rule,
            algorithm=args.algorithm,
            workers=args.workers,
            say=print,
            risk_model=seal,
        )
    except ValueError as error:  # e.g. an unfinished search, or a campaign with no final search
        print(f"REFUSED: {error}")
        return 2
    digest = write_record(out, record)
    print()
    print(summary(record))
    print()
    print(f"Wrote {out}")
    print(
        f"SHA-256 of the record (write this into ADR 0027 before the fresh runs are opened): {digest}"
    )
    return 0


def cmd_confirm(args: argparse.Namespace) -> int:
    """ADR 0028, section 6: judge the frozen policy on the fresh runs and write the confirmation report."""
    try:
        from farevo.confirm import (  # noqa: PLC0415
            check_risk_results,
            load_fresh,
            run_confirm,
            write_outputs,
        )
        from farevo.freeze import read_record  # noqa: PLC0415
        from farevo.protocol import FRESH_OFFSET  # noqa: PLC0415
    except ImportError as error:
        print(f"REFUSED: {error}. Install the analysis extra first: uv sync --extra analysis")
        return 2
    needed = [Path(args.freeze), Path(args.steps), Path(args.scores), Path(args.outcomes)]
    if args.aware:
        needed.append(Path(args.aware))
    for path in needed:
        if not path.is_file():
            print(f"REFUSED: {path} does not exist")
            return 2
    try:
        record = read_record(Path(args.freeze), args.freeze_sha256)
        note = check_risk_results(
            record, Path(args.risk_results) if args.risk_results else None, Path(args.steps)
        )
        print(note)
        inputs = load_fresh(
            Path(args.steps),
            Path(args.scores),
            Path(args.outcomes),
            Path(args.aware) if args.aware else None,
            record["reread"],
        )
        results = run_confirm(record, inputs, draws=args.draws, seed=args.seed, say=print)
    except ValueError as error:  # a record that was changed, a wrong hash, files that do not fit
        print(f"REFUSED: {error}")
        return 2
    from farevo.config import farevo_source_hash, file_sha256  # noqa: PLC0415

    setup = {
        "fresh_files": {
            name: file_sha256(Path(path))
            for name, path in (
                ("steps", args.steps),
                ("scores", args.scores),
                ("outcomes", args.outcomes),
                ("aware", args.aware),
            )
            if path
        },
        "freeze_file": file_sha256(Path(args.freeze)),
        "code_hash": farevo_source_hash(),
        "fresh_world_seed_offset": FRESH_OFFSET,
    }
    files = write_outputs(results, record, Path(args.out), setup)
    h1 = results["h1"]
    diff = h1["difference"]["worst-case failure"]
    print(
        f"H1 {h1['verdict']}: worst-case failure, frozen policy minus strongest simple strategy {diff['estimate']:+.4f} "
        f"(95% interval {diff['low']:+.4f} to {diff['high']:+.4f}); {h1['reason']}"
    )
    for file in files:
        print(f"Wrote {file}")
    return 0


def _load_recorded(args: argparse.Namespace, minimum_worlds: int) -> tuple[Any, Any, Any]:
    """What the analyses of the RECORDED data start from: the freeze record (its hash checked), the tables it was frozen from
    (each checked against the record) and the worlds named on the command line. Raises ValueError when something is refused."""
    from farevo.config import file_sha256  # noqa: PLC0415
    from farevo.confirm import load_fresh  # noqa: PLC0415
    from farevo.freeze import read_record  # noqa: PLC0415
    from farevo.sensitivity import parse_worlds  # noqa: PLC0415

    needed = [Path(args.freeze), Path(args.steps), Path(args.scores), Path(args.outcomes)]
    if args.aware:
        needed.append(Path(args.aware))
    for path in needed:
        if not path.is_file():
            raise ValueError(f"{path} does not exist")
    record = read_record(Path(args.freeze), args.freeze_sha256)
    for name in ("steps", "scores", "outcomes", "aware"):
        given = getattr(args, name)
        if given and file_sha256(Path(given)) != record["inputs"][name]:
            raise ValueError(
                f"the {name} file is not the one the policy was frozen from: this analysis uses the recorded data, not fresh runs"
            )
    worlds = parse_worlds(args.world, minimum=minimum_worlds)
    inputs = load_fresh(
        Path(args.steps),
        Path(args.scores),
        Path(args.outcomes),
        Path(args.aware) if args.aware else None,
        record["reread"],
    )
    return record, inputs, worlds


def cmd_sensitivity(args: argparse.Namespace) -> int:
    """ADR 0028, H4: score the frozen record's panel in other worlds and find where the people's rate decides the result."""
    try:
        from farevo.sensitivity import LEVELS, run_sensitivity, write_outputs  # noqa: PLC0415

        record, inputs, worlds = _load_recorded(args, minimum_worlds=2)
        levels = LEVELS if args.levels is None else tuple(float(x) for x in args.levels)
        results = run_sensitivity(record, inputs, worlds, levels=levels, say=print)
    except ImportError as error:
        print(f"REFUSED: {error}. Install the analysis extra first: uv sync --extra analysis")
        return 2
    except ValueError as error:
        print(f"REFUSED: {error}")
        return 2
    for file in write_outputs(results, Path(args.out)):
        print(f"Wrote {file}")
    for other, agreement in results["agreement"].items():
        tau = agreement["tau"]["worst-case failure"]
        print(
            f"{results['reference']} against {other}: tau {'n/a' if tau is None else f'{tau:+.2f}'}, "
            f"verdict {'kept' if agreement['same_verdict'] else 'changed'}"
        )
    return 0


def cmd_ablate(args: argparse.Namespace) -> int:
    """ADR 0028, amendment 1i (exploratory): which settings of the frozen policy carry its gain, and the oracle bounds."""
    try:
        from farevo.ablate import run_ablation, write_outputs  # noqa: PLC0415

        record, inputs, _ = _load_recorded(args, minimum_worlds=0)
        results = run_ablation(record, inputs, draws=args.draws, seed=args.seed, say=print)
    except ImportError as error:
        print(f"REFUSED: {error}. Install the analysis extra first: uv sync --extra analysis")
        return 2
    except ValueError as error:
        print(f"REFUSED: {error}")
        return 2
    for file in write_outputs(results, Path(args.out)):
        print(f"Wrote {file}")
    gap = results["frozen_minus_simple"]["worst-case failure"]
    print(
        "the frozen policy against the strongest simple strategy, in worst-case failure: "
        f"{100 * gap['estimate']:+.2f} points ({100 * gap['low']:+.2f} to {100 * gap['high']:+.2f})"
    )
    return 0


def cmd_adversary(args: argparse.Namespace) -> int:
    """ADR 0028, amendment 1g (exploratory): the worlds in which the frozen policy does worst against the strongest simple strategy."""
    try:
        from farevo.adversary import run_adversary, write_outputs  # noqa: PLC0415

        record, inputs, worlds = _load_recorded(args, minimum_worlds=1)
        results = run_adversary(
            record,
            inputs,
            worlds,
            futures=args.futures,
            cloud=args.cloud,
            generations=args.generations,
            seed=args.seed,
            say=print,
        )
    except ImportError as error:
        print(f"REFUSED: {error}. Install the analysis extra first: uv sync --extra analysis")
        return 2
    except ValueError as error:
        print(f"REFUSED: {error}")
        return 2
    for file in write_outputs(results, Path(args.out)):
        print(f"Wrote {file}")
    cloud, worst = results["cloud"], results["extremes"]["worst"]
    print(
        f"the frozen policy is better in {cloud['frozen_better']} of {cloud['worlds']} worlds; "
        f"in the worst world found it is {100 * worst['value']:+.2f} points against the strongest simple strategy"
    )
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """A short end-to-end run of the method on the compact tables (about a minute, no GPU, no model server)."""
    try:
        from farevo.demo import DemoSettings, run_demo  # noqa: PLC0415
    except ImportError as error:
        print(f"REFUSED: {error}. Install the analysis extra first: uv sync --extra analysis")
        return 2
    try:
        settings = DemoSettings(
            fold=args.fold,
            evaluations=args.evaluations,
            population=args.population,
            seed=args.seed,
            rule=args.rule,
            cell=args.cell,
        )
        run_demo(Path(args.data), Path(args.out), settings, say=print)
    except (ValueError, FileNotFoundError) as error:
        print(f"REFUSED: {error}")
        return 2
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    """Phase 3, step 2: tune and run every search of ADR 0026. Safe to stop: run it again to carry on."""
    try:
        from farevo.campaign import Paths, Plan, run_campaign  # noqa: PLC0415
    except (
        ImportError
    ) as error:  # pymoo and optuna are optional extras, so the Kaggle runner never installs them
        print(f"REFUSED: {error}. Install the analysis extra first: uv sync --extra analysis")
        return 2
    paths = Paths(Path(args.steps), Path(args.scores), Path(args.outcomes), Path(args.out))
    for needed in (paths.steps, paths.scores, paths.outcomes):
        if not needed.is_file():
            print(
                f"REFUSED: {needed} does not exist (see 'farevo steps', 'farevo risk' and 'farevo outcomes')"
            )
            return 2
    counts = {
        "--evaluations": args.evaluations,
        "--runs": args.runs,
        "--ablation-runs": args.ablation_runs,
        "--workers": args.workers,
        "--tune-evaluations": args.tune_evaluations,
    }
    for name, value in counts.items():
        if value < 1:
            print(f"REFUSED: {name} must be a whole number of at least 1, not {value}")
            return 2
    if args.tune_trials < 0:
        print(f"REFUSED: --tune-trials must be 0 or more, not {args.tune_trials}")
        return 2
    plan = Plan(
        evaluations=args.evaluations,
        runs=args.runs,
        ablation_runs=args.ablation_runs,
        tune_trials=args.tune_trials,
        tune_evaluations=args.tune_evaluations,
        workers=args.workers,
    )
    try:
        missing = run_campaign(paths, plan, say=print)
    except (
        ValueError
    ) as error:  # e.g. a folder that holds results of a different plan or different data
        print(f"REFUSED: {error}")
        return 2
    return 1 if missing else 0


def cmd_search2(args: argparse.Namespace) -> int:
    """ADR 0028: run the factor cells and the algorithm bake-off. Safe to stop: run it again to carry on."""
    try:
        from farevo.campaign2 import ALGORITHMS, CELLS, Paths, Plan, run_campaign  # noqa: PLC0415
    except ImportError as error:
        print(f"REFUSED: {error}. Install the analysis extra first: uv sync --extra analysis")
        return 2
    paths = Paths(
        Path(args.steps),
        Path(args.scores),
        Path(args.outcomes),
        Path(args.aware),
        Path(args.tuning),
        Path(args.out),
        Path(args.world) if args.world else None,
    )
    for needed in (
        paths.steps,
        paths.scores,
        paths.outcomes,
        paths.aware,
        *([paths.world] if paths.world else []),
    ):
        if not needed.is_file():
            print(
                f"REFUSED: {needed} does not exist (see 'farevo steps', 'farevo risk', 'farevo outcomes' and 'farevo reread-aware')"
            )
            return 2
    for name, value in (
        ("--evaluations", args.evaluations),
        ("--runs", args.runs),
        ("--workers", args.workers),
    ):
        if value < 1:
            print(f"REFUSED: {name} must be a whole number of at least 1, not {value}")
            return 2
    unknown = [c for c in args.cells if c not in CELLS] + [
        a for a in args.algorithms if a not in ALGORITHMS
    ]
    if unknown:
        print(
            f"REFUSED: unknown {', '.join(unknown)}; cells are {', '.join(CELLS)}; algorithms are {', '.join(ALGORITHMS)}"
        )
        return 2
    plan = Plan(
        cells=tuple(args.cells),
        algorithms=tuple(args.algorithms),
        evaluations=args.evaluations,
        runs=args.runs,
        workers=args.workers,
        final=args.final,
    )
    try:
        missing = run_campaign(paths, plan, say=print)
    except ValueError as error:
        print(f"REFUSED: {error}")
        return 2
    return 1 if missing else 0


def cmd_evaluate2(args: argparse.Namespace) -> int:
    """ADR 0028: choose a policy in each cell and fold, score it on held-out tasks and compare it with the strongest simple
    strategy that may ask. Reads the campaign folder that ``farevo search2`` filled; writes JSON and a text table."""
    try:
        from farevo.campaign2 import load_campaign  # noqa: PLC0415
        from farevo.v2eval import analyse_cells, summary_table, write_json  # noqa: PLC0415
    except ImportError as error:
        print(f"REFUSED: {error}. Install the analysis extra first: uv sync --extra analysis")
        return 2
    paths, plan = load_campaign(Path(args.campaign))
    cells = args.cells or list(plan.cells)
    try:
        results = analyse_cells(
            paths, cells, args.algorithm, draws=args.draws, workers=args.workers, say=print
        )
    except ValueError as error:
        print(f"REFUSED: {error}")
        return 2
    out = Path(args.out)
    write_json(out / "cells.json", results)
    table = summary_table(results)
    (out / "cells.txt").write_text(table + "\n", encoding="utf-8")
    print(table)
    print(f"Wrote {out} in {results['seconds']:.0f} s")
    return 0


def cmd_policies(args: argparse.Namespace) -> int:
    """Phase 3, step 3: choose the policies, score them on held-out tasks and write the results and the report."""
    try:
        from farevo.campaign import load_campaign  # noqa: PLC0415
        from farevo.policyeval import analyse  # noqa: PLC0415
        from farevo.policyreport import write_outputs  # noqa: PLC0415
    except ImportError as error:
        print(f"REFUSED: {error}. Install the analysis extra first: uv sync --extra analysis")
        return 2
    out = Path(args.out)
    if not (out / "campaign.json").is_file():
        print(f"REFUSED: {out} holds no campaign; run 'farevo search --out {out}' first")
        return 2
    paths, plan = load_campaign(out)
    if args.bootstrap is not None:
        if args.bootstrap < 1:
            print(f"REFUSED: --bootstrap must be at least 1, not {args.bootstrap}")
            return 2
        plan = replace(plan, bootstrap_draws=args.bootstrap)
    try:
        results = analyse(paths, plan, say=print)
    except ValueError as error:  # e.g. searches that have not finished
        print(f"REFUSED: {error}")
        return 2
    files = write_outputs(results, paths, Path(args.results) if args.results else None)
    main_test = results["held_out"]["main_test"]
    drop = main_test["differences"]["worst-case failure"]
    print(
        f"Worst-case failure, evolved minus strongest simple strategy: {drop.estimate:+.4f} "
        f"(95% interval {drop.low:+.4f} to {drop.high:+.4f}); pre-registered test "
        f"{'confirmed' if main_test['confirmed'] else 'not confirmed'}"
    )
    for file in files:
        print(f"Wrote {file}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="farevo", description="FAR-Evo data engine")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler: Any, help_text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text)
        sub.set_defaults(handler=handler)
        return sub

    def model_args(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--model", default=DEFAULT_MODEL, help="name the model is served and recorded under"
        )

    def request_args(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--provider",
            default="local",
            help="'local' (a server on this machine) or a mock such as mock-flaky-30",
        )
        sub.add_argument("--base-url", default=DEFAULT_BASE_URL)
        sub.add_argument(
            "--thinking",
            action="store_true",
            help="let the model reason before each action (slower)",
        )
        sub.add_argument("--temperature", type=float, help="default 0.3, or 0.6 with --thinking")
        sub.add_argument("--max-tokens", type=int, help="default 1024, or 4096 with --thinking")
        sub.add_argument("--concurrency", type=int, default=32)

    doctor = add("doctor", cmd_doctor, "check the machine")
    doctor.add_argument("--vllm-python", help="the interpreter vLLM is installed in")

    serve = add("serve", cmd_serve, "start the model server in the background")
    model_args(serve)
    serve.add_argument("--vllm-bin", required=True, help="the 'vllm' executable")
    serve.add_argument(
        "--model-path", help="files to load (default: the model id, downloaded from Hugging Face)"
    )
    serve.add_argument("--revision", help="Hugging Face commit to load")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--tensor-parallel", type=int, help="GPUs to split the model over (default: all)"
    )
    serve.add_argument("--max-model-len", type=int, default=16384)
    serve.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    serve.add_argument(
        "--vllm-arg", action="append", help="extra argument passed to 'vllm serve' (repeatable)"
    )
    serve.add_argument("--store", help="reuse the model revision recorded in this store")
    serve.add_argument("--log", default="vllm.log")
    serve.add_argument("--pid-file", default="vllm.pid")
    serve.add_argument("--timeout", type=float, default=1800)

    stop = add("stop", cmd_stop, "stop the model server")
    stop.add_argument("--pid-file", default="vllm.pid")

    bench = add("bench", cmd_bench, "measure speed with realistic prompts")
    model_args(bench)
    request_args(bench)
    bench.add_argument("--requests", type=int, default=128)

    run = add("run", cmd_run, "collect data (safe to stop and run again)")
    model_args(run)
    request_args(run)
    run.add_argument("--store", required=True)
    run.add_argument("--preset", choices=sorted(presets()), default="smoke")
    run.add_argument("--clean-reps", type=int, help="override the preset's clean runs per task")
    run.add_argument("--tasks", nargs="+", help="override the preset's tasks")
    run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run.add_argument(
        "--time-budget-min", type=float, help="stop taking new jobs after this many minutes"
    )
    run.add_argument(
        "--drain-min",
        type=float,
        default=15,
        help="minutes runs in flight may still take after the budget",
    )
    run.add_argument("--vllm-python", help="recorded in the session (vLLM version)")

    status = add("status", cmd_status, "progress")
    status.add_argument("--store", required=True)

    gate_parser = add("gate", cmd_gate, "the proposal's model gate")
    gate_parser.add_argument("--store", required=True)

    compare = add("compare", cmd_compare, "put model trials side by side")
    compare.add_argument("--store", required=True, nargs="+")

    export = add("export", cmd_export, "write the store as JSON lines")
    export.add_argument("--store", required=True)
    export.add_argument("--out", required=True)
    export.add_argument("--prompts", action="store_true", help="include every prompt (large)")

    restore = add("restore", cmd_restore, "continue from the most advanced store under a folder")
    restore.add_argument("--search", required=True)
    restore.add_argument("--store", required=True)

    steps = add(
        "steps", cmd_steps, "describe every step of every run, for the risk model (only reads)"
    )
    steps.add_argument("--store", required=True)
    steps.add_argument("--out", required=True, help="the CSV file to write")

    aware = add(
        "reread-aware",
        cmd_reread_aware,
        "the write-aware re-read check on every step of every run (only reads)",
    )
    aware.add_argument("--store", required=True)
    aware.add_argument("--out", required=True, help="the CSV file to write")
    aware.add_argument(
        "--links", default="data/v2/reread-links.json", help="where to save the links learned"
    )
    aware.add_argument(
        "--links-from",
        help="apply the links in this file (learned on other data) instead of learning",
    )

    outcomes = add(
        "outcomes",
        cmd_outcomes,
        "list the result of every resume, for the simulator (only reads)",
    )
    outcomes.add_argument("--store", required=True)
    outcomes.add_argument("--out", required=True, help="the CSV file to write")

    search = add(
        "search",
        cmd_search,
        "tune and run the policy searches of phase 3 (needs: uv sync --extra analysis)",
    )
    search.add_argument("--steps", default="data/final/steps.csv")
    search.add_argument("--scores", default="data/final/primary/risk-scores.csv")
    search.add_argument("--outcomes", default="data/final/outcomes.csv")
    search.add_argument("--out", required=True, help="folder for the runs; run again to carry on")
    search.add_argument(
        "--evaluations", type=int, default=20_000, help="policies scored per search run"
    )
    search.add_argument("--runs", type=int, default=30, help="independent runs per search per fold")
    search.add_argument("--ablation-runs", type=int, default=10, help="runs per ablation per fold")
    search.add_argument(
        "--tune-trials", type=int, default=20, help="Optuna trials per fold (0: none)"
    )
    search.add_argument(
        "--tune-evaluations", type=int, default=4_000, help="evaluations per tuning trial"
    )
    search.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))

    search2 = add(
        "search2",
        cmd_search2,
        "run the factor cells and the algorithm bake-off of ADR 0028 (needs: uv sync --extra analysis)",
    )
    search2.add_argument("--steps", default="data/final/steps.csv")
    search2.add_argument("--scores", default="data/final/primary/risk-scores.csv")
    search2.add_argument("--outcomes", default="data/final/outcomes.csv")
    search2.add_argument("--aware", default="data/v2/reread-aware.csv")
    search2.add_argument(
        "--tuning", default="data/phase3/tuning", help="phase 3's tuned NSGA-II settings"
    )
    search2.add_argument("--out", required=True, help="folder for the runs; run again to carry on")
    search2.add_argument("--cells", nargs="+", default=["qua-aware-v2"])
    search2.add_argument("--algorithms", nargs="+", default=["nsga2"])
    search2.add_argument("--evaluations", type=int, default=10_000)
    search2.add_argument("--runs", type=int, default=20)
    search2.add_argument("--workers", type=int, default=10)
    search2.add_argument(
        "--final",
        action="store_true",
        help="also search on every task at once: the policy to freeze for the fresh runs",
    )
    search2.add_argument(
        "--world",
        help="measured-world.json from 'farevo measure-report': search in the measured ranges, not the assumed ones",
    )

    measure_parser = add(
        "measure",
        cmd_measure,
        "measure the second model, the judge and a reviewer's note on the recorded runs (only reads)",
    )
    model_args(measure_parser)
    request_args(measure_parser)
    measure_parser.add_argument("--stage", choices=("verify", "judge", "hint"), required=True)
    measure_parser.add_argument("--store", required=True, help="the recorded runs (only read)")
    measure_parser.add_argument("--out", required=True, help="folder for the JSON-lines results")
    measure_parser.add_argument("--expect-sha256", help="refuse unless the store has this SHA-256")
    measure_parser.add_argument(
        "--limit", type=int, help="measure at most this many items (a trial)"
    )
    measure_parser.add_argument(
        "--minutes", type=float, help="start no new work after this many minutes"
    )
    measure_parser.add_argument(
        "--levels", nargs="+", choices=measure.LEVELS, default=list(measure.LEVELS)
    )
    measure_parser.add_argument(
        "--samples", type=int, default=2, help="restarts per failure and note level"
    )
    measure_parser.add_argument("--tasks", nargs="+", help="only these tasks (notes only)")
    measure_parser.add_argument(
        "--check-only",
        action="store_true",
        help="notes only: rebuild and check every restart against the store, run nothing",
    )

    report_parser = add(
        "measure-report",
        cmd_measure_report,
        "the measured rates with intervals, from the results of 'farevo measure' (only reads)",
    )
    report_parser.add_argument("--store", required=True, help="the recorded runs (only read)")
    report_parser.add_argument("--steps", default="data/final/steps.csv")
    report_parser.add_argument("--measured", required=True, help="folder of the JSON-lines results")
    report_parser.add_argument("--out", required=True, help="folder for the report")
    report_parser.add_argument(
        "--second",
        default=DEFAULT_SECOND_MODEL,
        help="the model whose verdicts are the second-model check",
    )
    report_parser.add_argument("--draws", type=int, default=2000)
    report_parser.add_argument("--seed", type=int, default=0)

    evaluate2 = add(
        "evaluate2",
        cmd_evaluate2,
        "choose and score the policies of each cell of a 'farevo search2' campaign (needs: uv sync --extra analysis)",
    )
    evaluate2.add_argument("--campaign", required=True, help="the folder 'farevo search2' wrote to")
    evaluate2.add_argument("--out", required=True, help="folder for cells.json and cells.txt")
    evaluate2.add_argument("--cells", nargs="+", help="default: every cell of the campaign")
    evaluate2.add_argument("--algorithm", default="nsga2")
    evaluate2.add_argument("--draws", type=int, default=1000, help="bootstrap draws")
    evaluate2.add_argument("--workers", type=int, default=8)

    bakeoff = add(
        "bakeoff",
        cmd_bakeoff,
        "compare the algorithms of a campaign in one cell: hypervolume, IGD+, tests, prediction 5",
    )
    bakeoff.add_argument("--campaign", required=True, help="the folder 'farevo search2' wrote to")
    bakeoff.add_argument("--cell", required=True, help="the cell, e.g. qua-aware-v2")
    bakeoff.add_argument("--algorithms", nargs="+", help="default: every algorithm of the plan")
    bakeoff.add_argument(
        "--held-out",
        default=None,
        help="folder with one 'farevo evaluate2 --algorithm X' output per algorithm (X/cells.json)",
    )
    bakeoff.add_argument(
        "--out", required=True, help="folder for bakeoff.json and bakeoff-report.md"
    )

    report2 = add(
        "report2",
        cmd_report2,
        "write the report of a campaign's cells and score the registered predictions (reads cells.json)",
    )
    report2.add_argument("--cells", required=True, help="cells.json from 'farevo evaluate2'")
    report2.add_argument("--out", required=True, help="folder for report.md and predictions.json")

    freeze = add(
        "freeze",
        cmd_freeze,
        "pick and seal the policy the fresh runs will judge (needs: uv sync --extra analysis)",
    )
    freeze.add_argument(
        "--campaign", required=True, help="the folder 'farevo search2 --final' wrote to"
    )
    freeze.add_argument("--cell", required=True, help="the cell, e.g. qua-aware-v2")
    freeze.add_argument(
        "--rule", required=True, choices=("A", "B"), help="the selection rule of ADR 0028"
    )
    freeze.add_argument("--algorithm", default="nsga2")
    freeze.add_argument("--out", required=True, help="the record to write (a new file)")
    freeze.add_argument("--workers", type=int, default=4)
    freeze.add_argument(
        "--risk-model",
        default=None,
        help="risk-model.json from 'farevo risk-fit': seals the model the fresh runs are scored with",
    )
    freeze.add_argument(
        "--overwrite",
        action="store_true",
        help="replace a record (before its hash is written down)",
    )

    confirm = add(
        "confirm",
        cmd_confirm,
        "judge the frozen policy on the fresh runs and report H1 and H5 (needs: uv sync --extra analysis)",
    )
    confirm.add_argument("--freeze", required=True, help="the record 'farevo freeze' wrote")
    confirm.add_argument(
        "--freeze-sha256",
        required=True,
        help="the record's hash as written in ADR 0027 at the freeze: a record that does not match is refused",
    )
    confirm.add_argument("--steps", required=True, help="the fresh runs' step table")
    confirm.add_argument(
        "--scores", required=True, help="the fresh runs' risk scores ('farevo risk-apply')"
    )
    confirm.add_argument(
        "--outcomes", required=True, help="the fresh runs' outcomes ('farevo outcomes')"
    )
    confirm.add_argument(
        "--aware",
        default=None,
        help="the fresh runs' write-aware verdicts ('farevo reread-aware --links-from')",
    )
    confirm.add_argument(
        "--risk-results",
        default=None,
        help="risk-results.json from 'farevo risk-apply --models-file' (required when the freeze sealed a risk model)",
    )
    confirm.add_argument("--out", required=True, help="folder for the results and the report")
    confirm.add_argument("--draws", type=int, default=1000, help="bootstrap draws")
    confirm.add_argument("--seed", type=int, default=17)

    sensitivity = add(
        "sensitivity",
        cmd_sensitivity,
        "H4: score the frozen panel in other worlds (assumed, measured) and find the break-even people's rate (needs: uv sync --extra analysis)",
    )
    sensitivity.add_argument("--freeze", required=True, help="the record 'farevo freeze' wrote")
    sensitivity.add_argument(
        "--freeze-sha256", required=True, help="the record's hash as written in ADR 0027"
    )
    sensitivity.add_argument("--steps", required=True, help="the RECORDED runs' step table")
    sensitivity.add_argument("--scores", required=True, help="the recorded runs' risk scores")
    sensitivity.add_argument("--outcomes", required=True, help="the recorded runs' outcomes")
    sensitivity.add_argument(
        "--aware", default=None, help="the recorded runs' write-aware verdicts"
    )
    sensitivity.add_argument(
        "--world",
        action="append",
        required=True,
        help="a world to score in: 'assumed' or name=path (a measured-world.json); give at least two, the first is the reference",
    )
    sensitivity.add_argument(
        "--levels",
        nargs="+",
        default=None,
        help="the people's success rates of the break-even table (default 0, 0.1, ... 1)",
    )
    sensitivity.add_argument(
        "--out", required=True, help="folder for sensitivity.json and sensitivity.md"
    )

    adversary = add(
        "adversary",
        cmd_adversary,
        "exploratory: search the box of assumed or measured worlds for where the frozen policy does worst (needs: uv sync --extra analysis)",
    )
    adversary.add_argument("--freeze", required=True, help="the record 'farevo freeze' wrote")
    adversary.add_argument(
        "--freeze-sha256", required=True, help="the record's hash as written in ADR 0027"
    )
    adversary.add_argument("--steps", required=True, help="the RECORDED runs' step table")
    adversary.add_argument("--scores", required=True, help="the recorded runs' risk scores")
    adversary.add_argument("--outcomes", required=True, help="the recorded runs' outcomes")
    adversary.add_argument("--aware", default=None, help="the recorded runs' write-aware verdicts")
    adversary.add_argument(
        "--world",
        action="append",
        required=True,
        help="a world the box must hold: 'assumed' or name=path (a measured-world.json); give one or more",
    )
    adversary.add_argument(
        "--futures", type=int, default=60, help="random futures replayed at each point"
    )
    adversary.add_argument(
        "--cloud", type=int, default=400, help="worlds spread over the box for the cloud"
    )
    adversary.add_argument(
        "--generations", type=int, default=25, help="generations of each evolution strategy"
    )
    adversary.add_argument("--seed", type=int, default=29)
    adversary.add_argument(
        "--out", required=True, help="folder for adversary.json and adversary.md"
    )

    ablate = add(
        "ablate",
        cmd_ablate,
        "exploratory: which settings of the frozen policy carry its gain, and how far it is from the oracles (needs: uv sync --extra analysis)",
    )
    ablate.set_defaults(world=[])
    ablate.add_argument("--freeze", required=True, help="the record 'farevo freeze' wrote")
    ablate.add_argument(
        "--freeze-sha256", required=True, help="the record's hash as written in ADR 0027"
    )
    ablate.add_argument("--steps", required=True, help="the RECORDED runs' step table")
    ablate.add_argument("--scores", required=True, help="the recorded runs' risk scores")
    ablate.add_argument("--outcomes", required=True, help="the recorded runs' outcomes")
    ablate.add_argument("--aware", default=None, help="the recorded runs' write-aware verdicts")
    ablate.add_argument("--draws", type=int, default=1000, help="bootstrap draws for the intervals")
    ablate.add_argument("--seed", type=int, default=31)
    ablate.add_argument(
        "--out", required=True, help="folder for ablation-results.json and ablation-report.md"
    )

    demo = add(
        "demo",
        cmd_demo,
        "run the whole method on a small scale and write a page with the result (needs: uv sync --extra analysis)",
    )
    demo.add_argument(
        "--data",
        default="demo-data",
        help="a folder with steps.csv, risk-scores.csv, outcomes.csv and reread-aware.csv (default: demo-data)",
    )
    demo.add_argument(
        "--out", default="demo-out", help="folder for demo-results.json and demo-report.html"
    )
    demo.add_argument(
        "--fold", type=int, default=1, help="the fold whose tasks are held out (1 to 4)"
    )
    demo.add_argument("--evaluations", type=int, default=4000, help="the search budget")
    demo.add_argument("--population", type=int, default=60, help="NSGA-II population size")
    demo.add_argument("--seed", type=int, default=7)
    demo.add_argument(
        "--rule", choices=("A", "B"), default="B", help="the selection rule of ADR 0028, section 4"
    )
    demo.add_argument(
        "--cell",
        default="abs-aware-v2",
        help="the design: thresholds (abs or qua), re-read check (plain or aware), objectives (v1 or v2)",
    )

    policies = add(
        "policies",
        cmd_policies,
        "choose, score on held-out tasks and report the policies (needs: uv sync --extra analysis)",
    )
    policies.add_argument("--out", required=True, help="the folder 'farevo search' wrote to")
    policies.add_argument(
        "--results", default=None, help="where to write the results and the report (default: --out)"
    )
    policies.add_argument(
        "--bootstrap", type=int, default=None, help="bootstrap draws (default: the plan's, 1,000)"
    )

    risk = add(
        "risk", cmd_risk, "fit and evaluate the risk model (needs: uv sync --extra analysis)"
    )
    risk.add_argument("--steps", required=True, help="the CSV file written by 'farevo steps'")
    risk.add_argument("--out", required=True, help="folder for the report, results and scores")
    risk.add_argument("--seed", type=int, default=DEFAULT_SEED)
    risk.add_argument(
        "--no-tune", action="store_true", help="fixed settings instead of a grid search"
    )
    risk.add_argument("--calibration", choices=("sigmoid", "isotonic", "none"), default="sigmoid")
    risk.add_argument("--bootstrap", type=int, default=1000, help="draws for the intervals")
    risk.add_argument(
        "--folds", default="3,3,2,2", help="sizes of the held-out groups of tasks (default 3,3,2,2)"
    )
    risk.add_argument(
        "--models",
        nargs="+",
        choices=("position", "logistic", "gbt"),
        default=["position", "logistic", "gbt"],
    )

    risk_fit = add(
        "risk-fit",
        cmd_risk_fit,
        "fit the risk model on all recorded data and keep it as a hashed file (needs: uv sync --extra analysis)",
    )
    risk_fit.add_argument(
        "--train-steps", default="data/final/steps.csv", help="the recorded data's step table"
    )
    risk_fit.add_argument(
        "--out", required=True, help="folder for risk-models.pkl and risk-model.json"
    )
    risk_fit.add_argument("--seed", type=int, default=DEFAULT_SEED)
    risk_fit.add_argument(
        "--no-tune", action="store_true", help="fixed settings instead of a grid search"
    )
    risk_fit.add_argument(
        "--calibration", choices=("sigmoid", "isotonic", "none"), default="sigmoid"
    )
    risk_fit.add_argument(
        "--models",
        nargs="+",
        choices=("position", "logistic", "gbt"),
        default=["position", "logistic", "gbt"],
    )
    risk_fit.add_argument("--overwrite", action="store_true")

    risk_crossfit = add(
        "risk-crossfit",
        cmd_risk_crossfit,
        "score the recorded runs as new runs of known tasks, by parent-family cross-fitting (needs: uv sync --extra analysis)",
    )
    risk_crossfit.add_argument(
        "--train-steps", default="data/final/steps.csv", help="the recorded data's step table"
    )
    risk_crossfit.add_argument(
        "--out", required=True, help="folder for risk-scores.csv, the report and risk-crossfit.json"
    )
    risk_crossfit.add_argument("--folds", type=int, default=5, help="folds of parent families")
    risk_crossfit.add_argument(
        "--fold-seed", type=int, default=7, help="deals the families out over the folds"
    )
    risk_crossfit.add_argument("--seed", type=int, default=DEFAULT_SEED)
    risk_crossfit.add_argument(
        "--no-tune", action="store_true", help="fixed settings instead of a grid search"
    )
    risk_crossfit.add_argument(
        "--calibration", choices=("sigmoid", "isotonic", "none"), default="sigmoid"
    )
    risk_crossfit.add_argument(
        "--bootstrap", type=int, default=1000, help="draws for the intervals"
    )
    risk_crossfit.add_argument(
        "--models",
        nargs="+",
        choices=("position", "logistic", "gbt"),
        default=["position", "logistic", "gbt"],
    )
    risk_crossfit.add_argument(
        "--primary-scores",
        default=None,
        help="the leave-tasks-out score file of 'farevo risk': also writes risk-scores-search.csv, that file with the model columns replaced",
    )
    risk_crossfit.add_argument("--overwrite", action="store_true")

    risk_apply = add(
        "risk-apply",
        cmd_risk_apply,
        "fit the risk model on all recorded data and score fresh runs (needs: uv sync --extra analysis)",
    )
    risk_apply.add_argument(
        "--train-steps", default="data/final/steps.csv", help="the recorded data's step table"
    )
    risk_apply.add_argument("--steps", required=True, help="the fresh runs' step table")
    risk_apply.add_argument("--out", required=True, help="folder for the scores, results, report")
    risk_apply.add_argument("--seed", type=int, default=DEFAULT_SEED)
    risk_apply.add_argument(
        "--no-tune", action="store_true", help="fixed settings instead of a grid search"
    )
    risk_apply.add_argument(
        "--calibration", choices=("sigmoid", "isotonic", "none"), default="sigmoid"
    )
    risk_apply.add_argument("--bootstrap", type=int, default=1000, help="draws for the intervals")
    risk_apply.add_argument(
        "--models-file",
        default=None,
        help="the sealed models of 'farevo risk-fit': nothing is refitted",
    )
    risk_apply.add_argument(
        "--models-sha256", default=None, help="their hash as written in the freeze record"
    )
    risk_apply.add_argument(
        "--models",
        nargs="+",
        choices=("position", "logistic", "gbt"),
        default=["position", "logistic", "gbt"],
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(
        logging.WARNING
    )  # one line per request would bury the progress
    try:
        result: int = args.handler(args)
    except (
        FingerprintMismatch,
        NotLocalEndpoint,
        FileNotFoundError,
    ) as error:  # a refusal, not a crash
        print(f"REFUSED: {error}")
        return 2
    return result
