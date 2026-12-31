# Architecture

`src/farevo` is one package of 48 Python files: 46 modules plus `__init__` and `__main__`. Its source hash, `f4d3bea537d71e78`
(`farevo.config.farevo_source_hash`, a SHA-256 over every `.py` file's relative path and bytes), is quoted by the decision
records and stored with every result, so **no module is renamed, moved or edited**: the layout around it (tests, scripts,
docs) is where the repository is organised. The package imports the first study's package `far`
([`testbed/`](../testbed/README.md)) and changes none of it.

## Data flow

```
              Kaggle GPU sessions (kaggle/*.ipynb)  ──►  farevo.sqlite   one file per configuration
                                                              │
        ┌─────────────────────────────┬───────────────────────┴────────────────────┐
  farevo steps                  farevo outcomes                          farevo reread-aware
        │                             │                                            │
   steps.csv                    outcomes.csv                       reread-aware.csv, reread-links.json
        │                             │                                            │
  farevo risk ──► risk-scores.csv     │                                            │
        │               │             │                                            │
        └───────────────┴─────────────┴────────────────────────────────────────────┘
                                      │
                      simdata (runs as arrays) ──► sim (replay a policy in sampled futures)
                                      │
                          search / campaign / campaign2 (NSGA-II and the others, in parallel, resumable)
                                      │
                    policyeval, v2eval, bakeoff, sensitivity, ablate, adversary ──► results/
                                      │
                      freeze ──► freeze.json ──► confirm (fresh runs) ──► confirm-results.json
```

Three ideas keep the flow honest:

* **Every analysis opens the store read-only** (`Store.open_readonly`: no journal file, no write), so the recorded runs cannot
  be changed by analysing them; a test confirms that a read-only file is left byte for byte as it was.
* **Checks and the risk model see only the live view** (`farevo.view.live_view`): the task, the memory and the proposed action,
  never the fault record or the model's original reply.
* **Everything is derived and keyed**: a job id depends only on what the job is, a restart is named by the state it starts
  from, and a campaign folder refuses a different budget, data or code, so a run is never repeated or mixed.

## Modules by stage

**Engine: record the runs (phase 1; runs on Kaggle with only the testbed's dependencies)**

| Module | Holds |
|---|---|
| `config` | what to collect, with which model, the presets, the fingerprint that pins what stored data mean, the code hash |
| `jobs`, `planner` | the three kinds of work (clean run, planted run, restart), their deterministic ids, and what follows from each finished run |
| `store` | the SQLite database: runs, steps, checkpoints, compressed prompts, faults, restart points, sessions |
| `faults` | where faults are planted (study 1's five codes, random eligible sites) |
| `execute`, `runner` | running one job with study 1's agent loop; running queued jobs in parallel until done, out of time or stopped |
| `resume`, `view` | restart points (memory and world before a step, optional refresh) and reading stored runs back |
| `llm`, `serving`, `bench` | the model clients (a local OpenAI-compatible server, or the mock), the vLLM server, the speed test |
| `report` | progress and the model gate, computed from the store |

**Describe, check, score (phase 2; needs the `analysis` extra)**

| Module | Holds |
|---|---|
| `features` | the 32 inputs a live system can compute for a proposed action |
| `checks` | the rule check and the re-read check, with their verdicts and costs |
| `steptable` | the step table: one row per step with features, verdicts and the label |
| `risk`, `riskeval`, `riskreport` | the position-only, logistic and tree models with whole-task folds, tuning, calibration; metrics and the two-level bootstrap; the report |

**Simulate (phase 3, M4)**

| Module | Holds |
|---|---|
| `outcomes` | the outcome table: one row per stored restart sample |
| `simdata`, `futures` | recorded runs and restart results as padded arrays; the sampled futures (assumed or measured ranges) |
| `policy` | the 15-gene policy, its plain-words description, the simple strategies as settings of the same genes |
| `sim` | Algorithm 1: replay a policy over all runs and futures at once (a plain loop in `tests/test_sim.py` must agree) |

**Search and judge (phase 3, M5)**

| Module | Holds |
|---|---|
| `search`, `indicators` | NSGA-II, NSGA-III, SMS-EMOA, MOEA/D, random, hill-climbing, greedy and a TPE comparator; hypervolume, IGD+, A12, Holm |
| `protocol` | the three worlds of a fold (search, re-scoring, test), the choice rule, pooling the folds, the bootstrap |
| `campaign` | the jobs, the workers, the Optuna tuning and the safe-to-stop runner of the phase-3 searches |
| `policyeval`, `policyreport` | the analysis behind the phase-3 results file and report |

**Version 2: repair, measure, freeze, confirm**

| Module | Holds |
|---|---|
| `rereadaware`, `baselines` | the write-aware re-read check; the simple strategies that may ask a person, and judge-guided rollback |
| `campaign2`, `v2eval`, `v2report` | the design cells and the bake-off as jobs; choosing and scoring policies held out; the report and the registered predictions |
| `bakeoff`, `sensitivity`, `ablate`, `adversary` | the algorithm comparison; H4; which settings carry the gain; where the frozen policy does worst |
| `measure`, `measured` | the second-model, judge and reviewer's-note stages (prompts built from the live view only); the measured world |
| `riskapply` | sealed risk models, scoring new runs, and the cross-fit that gives the final search scores like those of fresh runs |
| `freeze`, `confirm` | the sealed record; the confirmation test |

**Entry points**

| Module | Holds |
|---|---|
| `cli`, `__main__` | the `farevo` command line (`doctor`, `serve`, `run`, `status`, `gate`, `steps`, `risk`, `outcomes`, `search`, `policies`, `search2`, `evaluate2`, `bakeoff`, `freeze`, `confirm`, `demo`, and the rest) |
| `demo` | a short end-to-end run for a reader with no GPU and no model server |

## The dashboard

[`dashboard/`](../dashboard/README.md) is a separate package next to `src/farevo`, not part of it, so the code hash does not move.
`python -m dashboard` reads ten result files and writes one self-contained page, `dashboard/index.html`, using only the standard
library. `facts.py` reads the files into typed facts, `charts.py` and `svg.py` draw the figures as inline SVG with a table behind
each, `page.py` holds the words, and `theme.py` and `assets/` the colours, the styles and the small script (theme switch, hover
texts, run picker, presenting mode). No number on the page is typed by hand; `tests/test_dashboard.py` checks that each one is
printed in [results](results.md).

## Dependencies and the optional extra

The engine needs only `far` (and so `pydantic`, `httpx`); a Kaggle session installs nothing else. Everything from the risk
model on needs the optional `analysis` extra (`numpy`, `scikit-learn`, `scipy`, `pymoo`, `optuna`), and a test confirms that the
command line does not import them. The versions are pinned in `uv.lock`.

## Tests

`tests/` holds the test suite (about 530 tests). It follows the stages: engine and store invariants (idempotent planning, restarts
checked against the stored prompt, read-only stores), the checks and risk model on small made-up data, the simulator against a
plain-loop reference, the searches and indicators, the registered protocol (folds, selection, bootstrap), the freeze and
confirmation machinery (including a rehearsal on recorded data), the notebooks (every cell run with a recording shell) and the
release itself (`tests/test_release.py`: hashes, manifests, links) and the dashboard (`tests/test_dashboard.py`: the page is current, every number is on the results page). A regression test re-scores the stored phase-3 policies with
the current code and requires the stored numbers to 1e-9.
