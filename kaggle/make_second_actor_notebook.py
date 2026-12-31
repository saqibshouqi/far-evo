"""Builds ``farevo_second_actor.ipynb`` from the Qwen chain's notebook (ADR 0030).

The chain notebook is not touched. The cells that install the code are copied from it unchanged; the cells that choose a
model, serve it, collect and finish are written here. ``python kaggle/make_second_actor_notebook.py`` rewrites the file, and a
test checks that the file on disk is exactly what this script builds.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "farevo_kaggle.ipynb"
TARGET = HERE / "farevo_second_actor.ipynb"
TARGET_ROUND2 = HERE / "farevo_second_actor_round2.ipynb"
TARGETS = {1: TARGET, 2: TARGET_ROUND2}

INTRO = """
# FAR-Evo second actor (ADR 0030)

A second agent model on the same 12 tasks, to check that the findings are not about one model. **Do not mix it with the Qwen chain:** this notebook has its own seed and writes its own database.

**Before running:** attach only your private `farevo-bundle-3` dataset (from the second collection session on, also the previous session's output), set the accelerator to **GPU T4 x2** and turn **internet on**. Keep the notebook private.

**Step 1, the trial (`PRESET = "trial"`, about 3.5 hours):** runs three model settings in turn, each on 3 clean runs of all 12 tasks, and prints a table of the tasks each one passes. The rule written in ADR 0030 turns that table into the values to put in the settings below.

**Step 2, collection (`PRESET = "main"`):** set `MODEL`, `THINKING`, `SERVE_ARGS` and `TASKS` as told, `FIRST_SESSION = True` for the first session and `False` after that (attach the previous session's output), and keep `SEED` the same in every session of this database. One session at a time.

If your remaining weekly GPU quota is shorter than `SESSION_MINUTES`, lower it (hours left x 60 - 40): a session cut off by the quota may not save its output.
"""

SETTINGS = """
PRESET = "trial"  # "trial" first; "main" for the collection sessions (ADR 0030)
# Collection sessions only (the values come from the trial's table, by the rule in ADR 0030):
MODEL = ""  # for example "ibm-granite/granite-3.3-8b-instruct"
THINKING = False  # True for a reasoning model
SERVE_ARGS = []  # extra vLLM arguments of that setting, for example ["--reasoning-parser", "deepseek_r1"]
TASKS = []  # the tasks the trial found passing; [] means all 12
FIRST_SESSION = (
    True  # False from the second collection session on, with the previous output attached
)
SEED = 6_000_017  # this database only (ADR 0030); the Qwen chain uses 5_000_011, the frozen data 4_000_037
TRIAL_SEED = 6_000_003  # the trial's runs; different, so the collection is a fresh sample of the tasks it picked
MODEL_PATH = ""  # optional: a directory with the model files (an attached Kaggle model)
SESSION_MINUTES = 9 * 60  # your notebook's time limit; the run stops itself before it
CONCURRENCY = 32  # runs in parallel
# What the trial compares, each on 3 clean runs of all 12 tasks: (name, model, thinking, extra vLLM arguments).
CANDIDATES = [
    ("granite-8b", "ibm-granite/granite-3.3-8b-instruct", False, []),
    (
        "r1-llama-8b",
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        True,
        ["--reasoning-parser", "deepseek_r1"],
    ),
    (
        "olmo3-7b-think",
        "allenai/Olmo-3-7B-Think",
        True,
        ["--reasoning-parser", "deepseek_r1"],
    ),
]
TRIAL_MINUTES = 40  # per setting; runs still going then get 15 more minutes
SERVER_TIMEOUT_S = (
    720  # a model server not ready by then is given up (the default is 30 minutes of quota)
)
"""

SERVER = """
def serve(model, thinking, store, log, model_path="", extra_args=(), timeout=1800):
    command = [
        FAREVO,
        "serve",
        "--vllm-bin",
        "/tmp/env-vllm/bin/vllm",
        "--model",
        model,
        "--store",
        store,
        "--log",
        log,
        "--pid-file",
        "/tmp/vllm.pid",
        "--timeout",
        str(timeout),
    ]
    if model_path:
        command += ["--model-path", model_path]
    for argument in extra_args:
        command.append(f"--vllm-arg={argument}")  # "=" keeps a value that starts with "--" together
    if not thinking:
        sh(command)
        return
    command += ["--max-model-len", "32768"]  # room for the reasoning
    try:
        sh([*command, "--gpu-memory-utilization", "0.95"])  # server memory limits the speed
    except RuntimeError:
        stop()
        sh([*command, "--gpu-memory-utilization", "0.90"])


def collect(preset, model, thinking, store, minutes, concurrency, drain=15, tasks=(), seed=None):
    command = [FAREVO, "run", "--preset", preset, "--store", store, "--model", model]
    command += ["--concurrency", str(concurrency), "--time-budget-min", f"{minutes:.0f}"]
    command += ["--drain-min", str(drain), "--vllm-python", VLLM_PYTHON]
    seed = SEED if seed is None else seed
    command += ["--seed", str(seed)]
    if thinking:
        command.append("--thinking")
    if tasks:
        command += ["--tasks", *tasks]
    sh(command, check=False)


def stop():
    sh([FAREVO, "stop", "--pid-file", "/tmp/vllm.pid"], check=False)
    time.sleep(20)  # let the GPUs empty


if PRESET != "trial":
    assert MODEL, "Set MODEL (and THINKING, SERVE_ARGS, TASKS) to what the trial chose"
    # Continue from an attached earlier run, if there is one.
    sh([FAREVO, "restore", "--search", "/kaggle/input", "--store", STORE])
    assert FIRST_SESSION or os.path.exists(STORE), "Attach the output of your last session first"
    serve(MODEL, THINKING, STORE, f"{WORK}/vllm.log", MODEL_PATH, SERVE_ARGS)
    if PRESET != "main":  # the speed test costs GPU minutes the main run does not need
        bench = [FAREVO, "bench", "--model", MODEL, "--concurrency", str(CONCURRENCY)]
        sh(bench + (["--thinking"] if THINKING else []))
"""

RUN = """
if PRESET == "trial":
    stores = []
    for name, model, thinking, extra in CANDIDATES:
        print(f"\\n===== {name}: {model}, thinking {'on' if thinking else 'off'} =====", flush=True)
        store = f"{WORK}/trial-{name}.sqlite"
        try:
            serve(
                model,
                thinking,
                store,
                f"{WORK}/vllm-{name}.log",
                extra_args=extra,
                timeout=SERVER_TIMEOUT_S,
            )
            collect(
                "trial", model, thinking, store, TRIAL_MINUTES, 36, seed=TRIAL_SEED
            )  # all at once
            stores.append(store)
            sh([FAREVO, "compare", "--store", *stores], check=False)  # the table so far
        except RuntimeError as error:  # one setting failing must not lose the others
            print(f"{name} did not run: {error}")
        finally:
            stop()
else:
    drain = (
        40 if THINKING else 15
    )  # minutes for runs in flight to finish once the budget is used up
    budget = (
        SESSION_MINUTES - (time.time() - START) / 60 - drain - 15
    )  # and time to report and save
    collect(PRESET, MODEL, THINKING, STORE, budget, CONCURRENCY, drain, TASKS)
"""


FINISH = """
if PRESET != "trial":
    stop()  # sealed data (ADR 0030): nothing about it is printed here
sh(["ls", "-lh", WORK], check=False)
"""


# --- Round 2 of the trial (ADR 0030, amendment 2): its own file; round 1's notebook above is not touched. ---

INTRO_ROUND2 = """
# FAR-Evo second actor: trial, round 2 (ADR 0030, amendment 2)

Round 1 of the trial found that none of three 7 to 8 billion parameter models from other labs completes a task on this harness: Granite 3.3 8B answered wrongly, DeepSeek-R1-Distill-Llama-8B gave replies the harness could mostly not read, and Olmo-3-7B-Think did not start (a wrong server setting). Round 2 tries the last two again with changed server arguments, adds GLM-4-9B, and measures Qwen3-14B-AWQ (the registered fallback, same family) so the collection knows which tasks it can do.

**Before running:** attach only your private `farevo-bundle-3` dataset, set the accelerator to **GPU T4 x2** and turn **internet on**. Keep the notebook private and do not edit any cell. It takes about 1.5 to 3.5 hours and stops by itself.

**What it does:** serves four settings in turn, each on 3 clean runs of all 12 tasks (no planted mistakes, trial seed), and prints the table of tasks each one passes after each setting. The "Model trial" table is printed in the log and saved in the output zip. The rule written in ADR 0030 turns it into the values for the first notebook's settings for the collection.
"""

SETTINGS_ROUND2 = """
PRESET = "trial"  # this notebook only runs the trial; the collection uses the first notebook
MODEL = ""
THINKING = False
SERVE_ARGS = []
TASKS = []
FIRST_SESSION = True
SEED = 6_000_017  # this database only (ADR 0030); the Qwen chain uses 5_000_011
TRIAL_SEED = 6_000_003  # the same as in round 1, so every row of the table is comparable
MODEL_PATH = ""
SESSION_MINUTES = 9 * 60
CONCURRENCY = 32
# Keeps every model reply in the server log, to see why a setting fails.
LOG_ARGS = ["--enable-log-requests", "--enable-log-outputs"]
# What round 2 compares, each on 3 clean runs of all 12 tasks:
# (name, model, thinking, the sets of extra vLLM arguments to try, in this order).
CANDIDATES = [
    ("glm4-9b", "zai-org/GLM-4-9B-0414", False, [[]]),
    ("r1-llama-8b-raw", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", True, [LOG_ARGS]),
    (
        "olmo3-7b-think-r2",
        "allenai/Olmo-3-7B-Think",
        True,
        [["--reasoning-parser", "olmo3", *LOG_ARGS], LOG_ARGS],
    ),
    ("qwen3-14b-awq", "Qwen/Qwen3-14B-AWQ", True, [[]]),
]
TRIAL_MINUTES = 40  # per setting; runs still going then get 15 more minutes
SERVER_TIMEOUT_S = 720  # a model server not ready by then is given up
"""

RUN_ROUND2 = """
import json

if PRESET == "trial":
    stores = []
    for name, model, thinking, alternatives in CANDIDATES:
        print(f"\\n===== {name}: {model}, thinking {'on' if thinking else 'off'} =====", flush=True)
        store = f"{WORK}/trial-{name}.sqlite"
        started = False
        for number, extra in enumerate(alternatives, start=1):
            try:
                log = f"{WORK}/vllm-{name}-{number}.log"
                serve(model, thinking, store, log, extra_args=extra, timeout=SERVER_TIMEOUT_S)
            except RuntimeError as error:  # try the next set of arguments
                print(f"{name} did not start with {extra}: {error}")
                stop()
                continue
            started = True
            record = {"name": name, "model": model, "thinking": thinking, "serve_args": extra}
            with open(f"{WORK}/serve-{name}.json", "w", encoding="utf-8") as handle:
                json.dump(record, handle)
            break
        if not started:
            print(f"{name} did not run")
            continue
        try:
            collect("trial", model, thinking, store, TRIAL_MINUTES, 36, seed=TRIAL_SEED)
            stores.append(store)
            sh([FAREVO, "compare", "--store", *stores], check=False)  # the table so far
        finally:
            stop()
"""


def _lines(text: str) -> list[str]:
    """Jupyter's layout: every line ends with a newline except the last."""
    return text.strip("\n").splitlines(keepends=True)


def _id(name: str) -> str:
    return hashlib.sha256(f"farevo-second-actor:{name}".encode()).hexdigest()[:32]


def _markdown(name: str, text: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "id": _id(name), "metadata": {}, "source": _lines(text)}


def _code(name: str, text: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": _id(name),
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    }


def build(round_number: int = 1) -> dict[str, Any]:
    """The notebook of a round of the trial (1: the first notebook, 2: round 2) as a dictionary."""
    assert round_number in TARGETS, "there are two notebooks: round 1 and round 2"
    chain = json.loads(SOURCE.read_text(encoding="utf-8"))
    cells = chain["cells"]
    assert len(cells) == 7, "the chain notebook changed shape: check what this script copies"
    first = round_number == 1
    notebook: dict[str, Any] = {
        "cells": [
            _markdown("intro" if first else "intro-round2", INTRO if first else INTRO_ROUND2),
            _code(
                "settings" if first else "settings-round2", SETTINGS if first else SETTINGS_ROUND2
            ),
            cells[2],  # imports, the sh helper, the code bundle: unchanged
            cells[3],  # the two environments and the checks: unchanged
            _code("server", SERVER),
            _code("run" if first else "run-round2", RUN if first else RUN_ROUND2),
            _code("finish", FINISH),  # stop the server and list the files; no status or gate
        ],
        "metadata": chain["metadata"],
        "nbformat": chain["nbformat"],
        "nbformat_minor": chain["nbformat_minor"],
    }
    return notebook


def render(round_number: int = 1) -> str:
    return json.dumps(build(round_number), indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main() -> int:
    for round_number, target in TARGETS.items():
        target.write_text(render(round_number), encoding="utf-8", newline="\n")
        print(f"Wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
