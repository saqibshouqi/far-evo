# Protocol: what was fixed before each result was seen

FAR-Evo is a method whose first test failed, was repaired using the data that showed the failure, and then had to be judged on
data nobody had looked at. The protocol is built around that. Four rules ran through all of it:

1. **Write the test before the result.** Each decision record states its hypotheses, predictions and verdict rules with a date
   and says what had and had not been seen when it was written. A result is added later under its own heading; the text above it
   is not edited. Changes go into dated amendments.
2. **Keep development and confirmation apart.** Anything used to build or tune the method is *development data*, however carefully
   it was analysed. Only an analysis fixed in advance and run once on data that no design decision touched may be called a
   confirmation.
3. **Seal, freeze, record the hash.** The fresh runs were collected under a new seed and read only as counts until the policy and
   every setting it needs were written to disk and their SHA-256 values recorded in the decision record.
4. **Score every prediction as worded.** A prediction that missed is reported as missed, with the reason where one is known.

## Data roles

| Data | Seed | Role | Opened |
|---|---|---|---|
| Recorded runs of the first actor (Qwen3-8B), seven sessions, 5,021 runs | 4,000,037 | **development**: risk model, simulator, every search and bake-off, the measurement | frozen on 23 Dec (ADR 0024); read from then on |
| Fresh runs of the same actor, same tasks and engine | 5,000,011 | **confirmation** of the frozen policy (H1, H1b, H5) | counts only until the analysis of 30 Dec (Snapshot 1, scored once); the policy was frozen on 25 Dec, before any run was scored |
| Runs of a second model (Qwen3-14B-AWQ, four tasks) | 6,000,017 | **replication**: does the evidence carry over (X1 to X6) | counts only until the single analysis (30 Dec) |

The three databases are never merged (a job id does not contain the seed, so pooled analyses prefix every run id with its
database's seed first).

**Snapshots.** The fresh chain was cut at a time fixed in advance (ADR 0027, amendment 1). Snapshot 1 is the runs that existed
at the cut. No session has run since, so Snapshot 1 is also the final snapshot and its result is not interim; the planned
replication part (parents that came later) is empty.

## The questions and their tests

| Id | Question | Registered rule | Record | Result |
|---|---|---|---|---|
| RQ3, phase 3 | Does a searched policy beat the strongest simple strategy on tasks the search never saw? | **Confirmed** only if the upper end of the 95% interval of the difference in worst-case failure is below zero and cost and harm are not higher | ADR 0026 | not confirmed ([results](results.md#2-searching-for-a-policy-phase-3-adr-0026)) |
| H1 | Does the frozen v2 policy beat the strongest simple strategy that may ask a person, on fresh runs? | statistic: difference in pooled worst-case failure (CVaR 90 over 200 test futures); **supported** if the interval's upper end is below 0 and neither cost nor harm exceeds the comparator's by more than 1% (cost) and 10% (harm); **consistent with** if the estimate is below 0 and the interval includes 0; **not supported** otherwise | ADR 0028 section 6, amendments 1e, 1j | [results](results.md#5-confirmation-on-fresh-runs-snapshot-1-adr-0027-and-adr-0028) |
| H1b | The same against judge-guided rollback (study 1's method) | same rule | ADR 0028, amendment 1f | same |
| H2 | Does the optimiser matter, or only the objective? | hypervolume and IGD+ with Holm-corrected rank-sum tests and A12 over algorithm pairs; development folds | ADR 0028 section 6 | [results](results.md#4-development-campaigns-adr-0028) |
| H3 | What repairs the failure on unseen tasks? | held-out worst-case failure and the number of *damaged tasks* (more than 2 points worse than the simple strategy) per design | ADR 0028 | development |
| H4 | Does the ranking of policies change between assumed and measured rates? | Kendall tau over strategies and chosen policies; a break-even table for people's success | ADR 0028, amendment 1c | exploratory page, `results/v2/sensitivity/` |
| H5 | Does the simulator rank the policies as the fresh runs do? | Spearman correlation of predicted and fresh scores across a panel of policies; calibration per policy | ADR 0028 | [results](results.md#5-confirmation-on-fresh-runs-snapshot-1-adr-0027-and-adr-0028) |
| X1 to X6 | Does the evidence carry over to a second model? | X1 holds if at least 10% of applied planted mistakes cause failure; X3 (primary) carries over if the lower end of the sealed model's AUC is above 0.5 and beyond position if the lower end of the difference to position-only is above 0; X4a and X4b are thresholds on the two re-read checks; X2, X5 and X6 are descriptive or exploratory | ADR 0030 | [results](results.md#6-a-second-actor-adr-0030) |

Each prediction registered with a test, and how it fared, is in the record of the test (and in `docs/results.md`): ADR 0026
(six predictions), ADR 0028 (five before the first cell, and four for the confirmation), ADR 0029 (six) and ADR 0030 (X1 to X6).

## How results may be worded

* **"Confirmed", "supported", "consistent with", "held"** are used only for registered tests, under their own rules.
  "Consistent with" means the estimate has the predicted sign but the interval includes zero: the runs cannot separate the two
  policies, and they do not say the new one is no better.
* **Exploratory analyses** (an ablation, adversarial worlds, a Bayesian comparator, per-task and per-type breakdowns, the
  second actor's X2, X5, X6) carry no verdict word and are labelled as run after a result was seen.
* **The second actor** is "a descriptive replication on N parent runs of a second size of the first actor's family, on four
  tasks", never a second confirmation, and no difference is attributed to one cause (model, size, weight format and the easier
  task subset all differ from the first actor at once).
* **Intervals** resample parent runs (or whole families of runs), because runs copied from one parent are not independent.
* **The simulator's assumed rates** are always marked as assumptions; where a result depends on them, the report says so and
  shows the result without them.

## Order of events

| Date (2026) | Record | What was written, and before what |
|---|---|---|
| 16 Dec | ADR 0024 | the data engine and how much to collect (accepted on 16 Dec; the results of the collection sessions were added to it up to the freeze of the data on 23 Dec) |
| 23 Dec | ADR 0025 | the risk-model protocol, before the first run on the frozen data; data frozen the same day |
| 23 to 24 Dec | ADR 0026 | the simulator and the search protocol, before any search and before any held-out task was scored; the main test is not confirmed |
| 24 Dec | ADR 0027 | the fresh-data rules, before the first fresh session |
| 24 Dec | ADR 0028, 0029 | the v2 design and the measurements, before any v2 search and before any measurement reply was read |
| 25 Dec | ADR 0029 results, ADR 0028 amendment 2 | the measurement session; the freeze (record hash `45a34502...`) and the predictions for H1, H1b and H5, before any fresh run was opened |
| 27 Dec | ADR 0030 | the second actor's trial, rule and predictions, before its first run |
| 30 Dec | ADR 0028, 0030 results | Snapshot 1 and the second actor, each analysed once, after both registration files had been sent unchanged to a third party |

The two registration files list the hashes of the records, scripts and notebooks as they stood when the fresh runs and the
second actor's runs were still sealed; see [the provenance notes](provenance.md) for how they map to this repository.
