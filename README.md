# FAR-Evo

**Evolutionary search for check, ask and restart policies for LLM agents, built on recorded planted-fault runs.**

A language-model agent that works through a long task can make one wrong move early (a wrong figure, a skipped step) and only
fail many steps later, after an action that cannot be undone. Two decisions could save the run: *when to check an action before
it runs*, and *how far to roll back after a failure*. FAR-Evo asks whether a **search** finds a better rule book for these
decisions than hand-written rules, and whether that rule book still holds on tasks and runs the search never saw.

It is a complete, checkable study rather than only code: about 9,900 recorded runs on a testbed of 12 small tasks, a risk model, a replay
simulator, NSGA-II and seven other searches, one policy frozen and judged **once** on fresh runs that were kept sealed, a second
model as a replication, and a record of what was predicted before each result was seen.

## What it found

<!-- headline:start -->
| Question | Answer |
|---|---|
| Does a small risk model find the mistaken step on tasks it never saw? | Yes: AUC 0.804 (0.751 to 0.854) against 0.685 for the step's position alone. Most of the gain is recognising a skipped step. |
| Can the rates the simulator had to assume be measured? | Yes: 6 of 6 registered predictions held. |
| Does the frozen policy beat judge-guided rollback (the first study's method) on fresh runs? | Yes, "supported": -5.45 points of worst-case failure (-8.00 to -2.73). |
| ... and the strongest simple strategy? | "Consistent with": -1.35 points (-4.31 to +0.26). The estimate is below zero, but the interval includes zero, so these runs cannot separate the two. |
| Does the simulator rank policies as the fresh runs do? | Yes: Spearman +0.99 for worst-case failure. |
| Does it carry over to a second model? | The registered rules X1, X3, X4a and X4b hold; the sealed risk model's AUC is 0.883 (0.858 to 0.905) against 0.715 for position alone. |
| What did not work? | The first search was not confirmed on unseen tasks (worst-case failure 8.5% against 10.5%), and the frozen policy asked slightly more people per run than registered (0.0256 against 0.025). |
<!-- headline:end -->

Every number is generated from the result files into [`docs/results.md`](docs/results.md), with the registered predictions scored
as worded. Where a result is negative, it is reported as such.

## See it on one page

[`dashboard/index.html`](dashboard/index.html) shows these results as nine short slides, from the question to the limits, with a
table behind every chart and a presenting mode (press **P**). It is one file: download it and open it in any browser; it needs no
installation and no network. How it is built and checked is in [`dashboard/README.md`](dashboard/README.md).

![The answers slide of the dashboard: six cards, each with one number and a verdict](dashboard/preview/answers.png)

## Try it in two minutes

No GPU, no model and no database are needed. You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra analysis
uv run farevo demo --data demo-data --out demo-out     # then open demo-out/demo-report.html
```

The demo evolves policies on the training tasks of one fold, picks one by the registered rule, finds the strongest simple
strategy, scores all three on held-out tasks and writes a page with the trade-off chart and the chosen policy in words. Its
budget is small, so the page says not to quote its numbers; the numbers of the study are in [`results/`](results/README.md).

## Where to start

| You want to | Read |
|---|---|
| understand the idea | [overview](docs/overview.md), then the [method](docs/method.md) |
| see every result | [results](docs/results.md), or the [dashboard](dashboard/README.md) for the same results on one page |
| check what was decided before each result was seen | [protocol](docs/protocol.md) and the [decision records](docs/decisions/README.md) (ADR 0024 to 0030) |
| check that the files are what the records say | [provenance](docs/provenance.md) and `uv run python scripts/verify_release.py` |
| rerun it | [reproduce](docs/reproduce.md) |
| build on it | [architecture](docs/architecture.md) and the [testbed](docs/testbed.md) |
| know what it cannot show | [limitations](docs/limitations.md) |

[`docs/README.md`](docs/README.md) is the full index.

## What is in the repository

| Path | What it holds |
|---|---|
| [`src/farevo/`](src/farevo) | the package (48 files): data engine, features and checks, risk model, replay simulator, the searches, the freeze and the confirmations |
| [`testbed/`](testbed/README.md) | the first study's agent, its 12 tasks and fault planter: the part FAR-Evo imports, unmodified |
| [`tests/`](tests) | the test suite (needs no database; builds small ones with a mock model) |
| [`scripts/`](scripts/README.md) | the analysis pipelines, the regeneration scripts and the verifier |
| [`kaggle/`](kaggle/README.md) | the notebooks that collected the runs on free GPUs, and the builder of their code bundle |
| [`demo-data/`](demo-data) | four small tables for the demo |
| [`data/`](data/README.md) | derived tables, the frozen-policy record, the sealed risk model, session logs; the large databases are listed in [`data/STORES.md`](data/STORES.md) |
| [`results/`](results/README.md) | every result file of the study: phase 2 (risk model), phase 3 (search), version 2 (measure, freeze, confirm, second actor) |
| [`dashboard/`](dashboard/README.md) | a one-page dashboard of the results: nine slides, a table behind every chart, a presenting mode; built from the result files (`make dashboard`) |
| [`docs/`](docs/README.md) | the pages above and the decision records |

## Reproducing the results

| Level | You run | Needs | Shows |
|---|---|---|---|
| 1 | `farevo demo` | this repository | the whole method on a small budget (under a minute) |
| 2 | `make check` and `make verify` | this repository | tests, strict types, and that every registered file matches its recorded hash |
| 3 | `bash scripts/regenerate_results.sh` | this repository | rebuilds 29 result files (about eight minutes); all match the shipped copies |
| 3 | `bash scripts/regenerate_tables.sh` and the confirmation scripts | the three databases ([`data/STORES.md`](data/STORES.md)) | rebuilds the tables, the registered confirmations and the measured world |
| 4, 5 | `farevo search`, the Kaggle notebooks | hours of CPU; a free GPU account | re-runs the searches; collects new data |

Details, timings and troubleshooting: [`docs/reproduce.md`](docs/reproduce.md).

## Provenance

The design, the hypotheses and the rules for the words used in the results ("supported", "consistent with", "did not hold") were
written into dated decision records before the data they judge were opened; the policy was frozen with a recorded hash; the two
confirmations were run once each. [`scripts/verify_release.py`](scripts/verify_release.py) checks the registered files byte for
byte, the hashes the records quote, the guard strings the pipelines rely on and the size of every file.
[`docs/provenance.md`](docs/provenance.md) explains what can and cannot be re-checked, and
[`docs/provenance/registration-ledger.md`](docs/provenance/registration-ledger.md) lists every file of this repository against its
original.

## What it cannot show

* **One model family.** The recorded and fresh runs are Qwen3-8B; the second actor is a second size of the same family, not a
  second family.
* **Synthetic tasks, planted mistakes.** The 12 tasks are small simulated worlds, and the mistakes are injected at known steps.
* **Few independent runs.** Runs copied from one parent are not independent, so every interval resamples parents; the fresh runs
  hold 23 of them, and the intervals are wide.
* **Fresh runs, not fresh tasks.** The confirmation covers new runs of known tasks; the test on unseen tasks is phase 3, and it
  was not confirmed.

[`docs/limitations.md`](docs/limitations.md) has the full list.

## Licence

MIT (see [`LICENSE`](LICENSE)).
