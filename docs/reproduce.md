# Reproducing the results

Five levels, each needing more than the one before. The first three need **no GPU and no model**, and the third rebuilds every
registered result, file by file, **byte for byte**.

| Level | You run | You need | Time | What it shows |
|---|---|---|---|---|
| [1. The demo](#1-the-demo-two-minutes-no-data-no-gpu) | `farevo demo` | this repository | under a minute | the whole method, end to end, on a small budget |
| [2. Checks](#2-checks-no-data-needed) | tests, lint, types, `verify_release.py` | this repository | about ten minutes | the code is what the records say it is; every registered file matches its recorded hash |
| [3. Rebuild and re-judge](#3-rebuild-and-re-judge) | `regenerate_results.sh`; with the databases also `regenerate_tables.sh` and the confirmation scripts | this repository (3a); the three recorded-runs databases (3b) | about eight minutes (3a); a few minutes (3b) | the tables and every result, including the registered confirmations, are rebuilt identically |
| [4. Re-run the searches](#4-re-run-the-searches) | `farevo search`, `search2`, `policies`, `freeze` ... | this repository; hours of CPU | hours | the policy searches (not repeated in this release) |
| [5. Collect new data](#5-collect-new-data) | the Kaggle notebooks, or the mock model | a free Kaggle account (GPU); nothing for the mock | hours a session | a new database (it cannot be merged with the recorded ones) |

Timings are from a Windows laptop with no GPU.

## Setup (once)

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). Linux, macOS and Windows work; on Windows run the `.sh` scripts in Git
Bash (`bash scripts/...`).

```bash
uv sync --extra analysis     # creates .venv with the pinned versions in uv.lock
```

`--extra analysis` adds numpy, scikit-learn, scipy, pymoo and optuna, which the risk model, the search and the confirmations
need. The collection code never imports them, so a Kaggle install without the extra stays small. Every command below can be run
as `uv run <command>` or from the activated `.venv`; the shell scripts find `.venv` themselves (set `PY` and `FAREVO` to use another
environment).

## 1. The demo (two minutes, no data, no GPU)

```bash
uv run farevo demo --data demo-data --out demo-out      # open demo-out/demo-report.html
```

[`demo-data/`](../demo-data) holds four small tables written from the recorded runs (steps, risk scores, outcomes and write-aware
verdicts, with checksums), so the demo never needs the databases. It evolves policies with NSGA-II on the training tasks of one
fold, picks one by the registered rule, finds the strongest simple strategy that may also ask a person, scores all three on the
held-out tasks, and writes a page with the trade-off chart, the chosen policy in words and the per-task results. It took 24 seconds
here. The budget is small (4,000 evaluations), so the page says **do not quote these numbers**: the numbers of the study are in
[`results/`](../results/README.md). Options: `--fold`, `--evaluations`, `--population`, `--seed`, `--rule A|B`, `--cell` (for example
`abs-plain-v1`, the first design).

## 2. Checks (no data needed)

```bash
uv run ruff check . && uv run ruff format --check .      # style
uv run mypy                                               # strict types: src/farevo, tests, kaggle
uv run pytest                                             # about 530 tests, about seven minutes, no database needed
uv run python scripts/verify_release.py                   # hashes, manifests, guard strings, sizes, links
uv run python scripts/make_results_summary.py --check     # docs/results.md is exactly what the result files give
```

`make check` runs the first three. What `verify_release.py` covers is listed in [provenance](provenance.md). The test suite
covers the simulator, the risk model, every check, the statistics and the command line; it needs none of the large databases
and builds its own small ones with the mock model.

## 3. Rebuild and re-judge

### 3a. From the shipped tables (no database)

```bash
bash scripts/regenerate_results.sh          # about eight minutes (QUICK=1: three); writes to regenerated/results (ignored by git)
```

It re-runs, in this order, and compares each output with the shipped copy:

| Step | Rebuilds | Shipped copy | Record |
|---|---|---|---|
| `farevo risk` (four times) | the phase 2 risk model on tasks it never saw, and its three variants (isotonic calibration, a second seed, leaving one task out at a time; `QUICK=1` skips the variants) | `data/final/`, `results/phase2/` (`primary`, `isotonic`, `seed2`, `loto`) | ADR 0025 |
| `farevo risk-apply` (twice) | the **sealed** models applied to the final snapshot's runs and to the second actor's runs; nothing is refitted | `data/fresh-snapshot1/risk/`, `data/second-actor/risk/` | ADR 0027, 0030 |
| `farevo confirm` | the registered confirmation: H1, H1b and H5 on the final snapshot | `results/v2/confirm-snapshot1/` | ADR 0027, 0028 |
| `farevo confirm` | the frozen policy's numbers on the second actor's runs (X5) | `results/v2/second-actor/confirm/` | ADR 0030 |
| `natural_failure_check.py` | X6: do natural failures show in the risk score? | `results/v2/second-actor/x6a-second-actor.json` | ADR 0030 |
| `farevo sensitivity` | H4: does the verdict change between the assumed and the measured world, and where is the break-even rate of people? | `results/v2/sensitivity/` | ADR 0028 |
| `farevo ablate` | which settings of the frozen policy carry its gain (exploratory) | `results/v2/ablate/` | ADR 0028 |
| `farevo adversary` | the worlds in which the frozen policy does worst (exploratory) | `results/v2/adversary/` | ADR 0028 |

The last line is `every rebuilt file matches the shipped copy`, and the exit code is 0. In this release all 29 compared files
match: 25 are byte-identical, and four (`results/phase2/<variant>/risk-results.json`) name the code hash of the day they were run
(`a11bffd365a38017`, when the risk model was first built), so the script compares everything else in them. A full run took 471 seconds
on a laptop (`QUICK=1`: 20 files, about three minutes). The confirmation files also match the SHA-256 values recorded in ADR 0028.

The analyses that judge the frozen policy on the recorded runs (`sensitivity`, `ablate`, `adversary`) take the scores the policy was
searched and frozen on, [`data/v2/crossfit/risk-scores-search.csv`](../data/v2/crossfit/risk-scores-search.csv). Any other scores
file is refused with *"the scores file is not the one the policy was frozen from"*.

### 3b. From the databases

The three SQLite files (the recorded runs, the final fresh-run snapshot and the second actor's runs) are too large for the
repository. [`data/STORES.md`](../data/STORES.md) lists them with their SHA-256 and says where to put them. Every command below only reads
a database.

```bash
# the step, outcome and write-aware tables of the recorded runs; 20 seconds
bash scripts/regenerate_tables.sh data/farevo-frozen.sqlite

# the measured rates and the measured world, from the measurement session's raw replies; 3 seconds
uv run farevo measure-report --store data/farevo-frozen.sqlite --steps data/final/steps.csv \
    --measured data/v2/measured --out regenerated/measure-report
for f in measured-rates.json measured-rates.md measured-world.json; do
  cmp regenerated/measure-report/$f results/v2/measured/$f && echo "identical  $f"
done
```

`regenerate_tables.sh` ends with four `identical` lines. `measured-world.json` is a registered file; its SHA-256 is
`873bb827c21f4e35f5a19de79e814707dc829e26cf6158ad79af5feb36e4992e` and the rebuilt copy has the same one.

The two pipelines that produced the confirmation results run the whole chain from the databases: tables, sealed scores, then the
registered test. They **write into `data/` and `results/`** and refuse to run twice on the same data (exit code 6), so use a
throw-away clone, with the recorded runs at `data/farevo-frozen.sqlite` (the scripts check it by SHA-256):

```bash
git clone <this repository> rerun && cd rerun && uv sync --extra analysis
# unpack the three databases into data/ as data/STORES.md says, then
ALLOW_RERUN=1 SNAPSHOT=1 bash scripts/confirm_fresh.sh data/fresh-final.sqlite       # about 1.5 minutes
ALLOW_RERUN=1 bash scripts/second_actor_confirm.sh data/second-actor.sqlite          # about 2 minutes
git status --short
```

`git status` then lists six files and nothing else: the two analysis logs (the new run's lines are appended to the ones shipped)
and the `seconds` field in the `steps.json` and `outcomes.json` of each pipeline, which holds the run time. Every table and every
result file (`results/v2/confirm-snapshot1/`, `results/v2/second-actor/`) is byte-identical to the shipped copy. This was checked
for this release by running both scripts on the released files in a git working copy. `.gitattributes` keeps the recorded files
byte for byte, so a clone is identical to the release with and without `core.autocrlf`.

`REHEARSAL=1` instead tests the plumbing with the recorded runs standing in for fresh ones: it writes under `data/rehearsal-*` and
`results/rehearsal-*`, skips the guards, and nothing it prints is a result. Both scripts read the registered hashes from the
decision records ([provenance](provenance.md)).

## 4. Re-run the searches

These are the expensive steps; they ran once, on the code recorded in each result file. This release re-ran everything in levels
1 to 3 and did **not** repeat the searches below. They write into `data/` and `results/` and the registered files there must stay
as they are, so run them in a throw-away clone as well.

**Phase 3, the first search (ADR 0026).** About 3.5 hours of work for the 644 searches, about 25 minutes to score them. Both are
resumable: finished searches are kept.

```bash
uv run farevo search   --out data/phase3 --workers 10
uv run farevo policies --out data/phase3 --results results/phase3
```

The finished search runs are in the [data bundle](../data/STORES.md); put them in `data/phase3/runs/` and `farevo policies` scores
them without searching again. `results/phase3/provenance/` lists the hash of every source file the searches ran on.

**Version 2 (ADRs 0027 to 0029).** Every campaign's `data/v2/campaign*/campaign.json` records its plan (cells, algorithms,
evaluations, runs), its input files and their hashes. For example, the final search that produced the frozen policy:

```bash
uv run farevo search2 --out data/v2/campaign5 --cells abs-aware-v2 --algorithms nsga2 --evaluations 10000 --runs 20 \
    --workers 10 --final --scores data/v2/crossfit/risk-scores-search.csv --world results/v2/measured/measured-world.json
uv run farevo risk-fit --out data/v2/riskmodel                       # seals the risk models (nothing is refitted later)
uv run farevo freeze --campaign data/v2/campaign5 --cell abs-aware-v2 --rule B \
    --risk-model data/v2/riskmodel/risk-model.json --out data/v2/freeze/freeze.json
```

Development campaigns are scored with `farevo evaluate2`, `farevo report2` and `farevo bakeoff`; the commands are named in
[results/README.md](../results/README.md). The campaigns ran from a frozen copy of the source so that later changes could not
alter them; the copies are in the data bundle, and `freeze` refuses a record whose hashes do not match. Re-running a campaign from
today's source is allowed, but this release does not claim it reproduces the same policies; the shipped records are the registered
ones.

## 5. Collect new data

**The mock model (free, no GPU, four seconds).** The mock follows the reference plans and adds mistakes at random; it exercises the
whole engine.

```bash
uv run farevo run --preset smoke --provider mock-flaky-30 --store data/mock.sqlite
uv run farevo status --store data/mock.sqlite
uv run farevo export --store data/mock.sqlite --out data/export --prompts
```

`farevo doctor` checks the machine; on a laptop it reports that no GPU was found, which only matters for the notebooks.

**The real model (Kaggle).** The notebooks in [`kaggle/`](../kaggle/README.md) serve an open model locally with vLLM on two free T4
GPUs. Build the code upload with `python kaggle/build_bundle.py` (about 0.7 MB). How the sessions were run, with the seeds, is in
[data collection](data-collection.md).

A new collection records the hash of *this* repository's testbed, which is a subset of the first study's package (see
[testbed/README.md](../testbed/README.md)), so it starts a new database and cannot be merged into the recorded ones. The 12 task
versions are checked against `docs/reference/task-versions.lock.json` and do match.

## If something does not match

| You see | Because | Do |
|---|---|---|
| `exit 6` from a confirmation script | the analysis was already run on this data | use a throw-away copy and `ALLOW_RERUN=1`, and compare with `git diff` |
| a numeric difference of the last digit | different numpy, scikit-learn or scipy versions | `uv sync --frozen --extra analysis`; the versions in `uv.lock` are the ones used |
| `the frozen data file changed` | `data/farevo-frozen.sqlite` is not the recorded one | check its SHA-256 against [`data/STORES.md`](../data/STORES.md) |
| `REFUSED: the scores file is not the one the policy was frozen from` | the wrong scores file | pass `data/v2/crossfit/risk-scores-search.csv` |
| `verify_release.py` reports a changed file | a shipped file was edited | `git diff` it; registered files must stay byte-identical |
