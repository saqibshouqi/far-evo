# Decision records

Seven records (0024 to 0030) hold every design decision of FAR-Evo, in the order it was taken. Each states the decision, the
reason for it and, where a test is involved, the **predictions registered before the result was seen**; the result and how each
prediction fared are added afterwards under their own dated headings. A record is never rewritten after the fact: later facts
go into dated amendments at its end.

The numbers continue the decision log of the first study of this project, whose records (0001 to 0023) belong to that study and
are not part of this repository. "Study 1" below is that earlier work: the agent, the task suite and the fault planner that
FAR-Evo builds on (they ship in [`testbed/`](../../testbed/README.md)). "The proposal" is the design document that set the
questions below; its terms appear in the records: modules M1 to M6, research questions RQ1 to RQ4, and the 15-gene policy.

| Record | Phase | Decides | Outcome |
|---|---|---|---|
| [0024](0024-far-evo-data-engine.md) | 1, data engine (M1) | a separate package; one SQLite file per configuration; restarts keyed by state; Qwen3-8B with thinking on a local server; how much to collect | 5,021 runs; 319 planted-mistake runs, 154 failures, 141 with restarts, from 67 parent runs on 10 tasks (data frozen) |
| [0025](0025-far-evo-risk-model-and-checks.md) | 2, checks and risk model (M2, M3) | features, two cheap checks, whole-task held-out folds, a position-only baseline | trees beat position alone on unseen tasks; the re-read check false-alarms after writes |
| [0026](0026-far-evo-simulator-and-policy-search.md) | 3, simulator and policy search (M4, M5) | the replay simulator, the 15-gene policy, NSGA-II and four other searches, the held-out test | the registered main test is **not confirmed**; the checks it chose fail on two unseen tasks |
| [0027](0027-far-evo-fresh-sealed-confirmation-data.md) | v2, fresh data | fresh runs under a new seed, sealed until the policy is frozen; the freeze record; snapshots | policy frozen before the fresh runs were opened; Snapshot 1 is the final snapshot |
| [0028](0028-far-evo-v2-protocol.md) | v2, protocol | budgeted thresholds, a write-aware re-read check, five goals, newer searches, fairer baselines; hypotheses H1 to H5 and their predictions | H1 "consistent with", H1b "supported", H5 held on the fresh runs; one of four predictions missed |
| [0029](0029-far-evo-measurements.md) | v2, measurements | measure what phase 3 had assumed: a second model, an LLM judge, a reviewer's note | six of six predictions held; the measured ranges replace the assumed ones |
| [0030](0030-far-evo-second-actor.md) | v2, second actor | a second model on the same tasks; how it is picked; predictions X1 to X6 | X1, X3, X4a and X4b hold; X2, X5, X6 exploratory |

The numbers are collected, generated from the result files, on the [results page](../results.md).

## How to read a record

* **Status** (top) says when it was written and what had and had not been seen by then.
* **Decision** is the protocol. Everything under it that is dated is an **amendment**; each says what it was written before.
* **Results** sections say what ran, what came out, and score each registered prediction *as worded*.
* **Note on this copy** (last section) says how the shipped copy differs from the file as first written. Hashes quoted inside a
  record are those of the original files; see [the provenance notes](../provenance.md) and the
  [ledger](../provenance/registration-ledger.md) for how they map to this repository.
