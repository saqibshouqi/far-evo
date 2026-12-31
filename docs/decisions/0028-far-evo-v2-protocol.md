# ADR 0028: FAR-Evo v2: budgeted thresholds, a write-aware re-read check, robust objectives, newer searches and fairer baselines

**Status:** accepted (24 Dec 2026, evening, **before any v2 search was run** and before the fresh data of ADR 0027 were
opened). Amendments are appended at the end, dated, and never edit the text above them. Campaign 1 (section 3) is
**development**; the confirmation (section 6, H1) uses only the fresh data of ADR 0027.

## Context

ADR 0026's pre-registered test was not confirmed: the evolved policy's worst-case failure on held-out tasks was 8.5%
against 10.5% for the strongest simple strategy (difference -1.9 points, 95% interval -5.0 to +5.4). Its diagnosis, which is
the basis of everything below:

1. Two evolved checks wrecked two unseen tasks (library_fines: a re-read check, 40.8% failure against 13.9%;
   expense_report: a second-model check, 17.7% against 7.6%). The thresholds were absolute risk numbers, so on a task whose
   risk scores sit higher, one threshold fires on almost every action.
2. The re-read check fires on about half of the steps after the agent's own first write, because the agent's write changed
   what a read returns (ADR 0025). It was never a fault, and it still stopped the run.
3. The gain came from asking people (assumed 70 to 100% success), and the strongest *simple* strategy could not ask, so it
   was not a fair opponent. A simple strategy allowed to ask closed about 60% of the gap.
4. The second-model check, the judge and the people's success rate are assumed ranges, not measurements.
5. Random search's policy did better on held-out tasks than NSGA-II's (post hoc, uncorrected).

The author has seen how every held-out task behaved under the v1 policies. The design below is therefore **not blind to the
frozen data**. That is why the confirmation uses fresh data (ADR 0027).

## Decision

### 1. What changes

| Change | What it is | Where |
|---|---|---|
| Budgeted thresholds | Genes 6 to 10 become **levels in [0, 1]**: a check runs on an action whose risk is at least that quantile of the risk of this task's *ordinary* actions of the same class (a level of 0.9 checks about the riskiest tenth). Ordinary means any run with no planted mistake, whatever its outcome; no label is used. | `sim.quantile_thresholds`, `SimSettings(threshold_mode="quantile")`, `simdata.reference_risks` |
| Write-aware re-read | An alarm only for a changed memory that nothing the agent did since the read explains. What explains a change is learned per task from its ordinary runs: read tool R is *linked* to write tool W when, in those runs, a memory made by R had changed in at least half of at least two cases where a W followed the read. | `rereadaware.py`, `farevo reread-aware` |
| Robust objectives | Five objectives: the three of ADR 0026 (worst-case failure, cost, harm), the **failure rate of the worst task** (mean over futures) and the **number of action classes with a check**. The human limit (0.02 requests per task) stays a constraint. | `Evaluator(suite="v2")`, `Score.objectives_v2` |
| Newer searches | NSGA-III, SMS-EMOA and MOEA/D (pymoo 0.6.2), and NSGA-II on the same **random-key encoding** as a control. All use pymoo's default operators with the settings of `search.KeySettings` and **no tuning**. AGE-MOEA-II needs `numba`, which is not installed, so it is not run. | `search.py` |
| Fair baselines | The simple strategies of ADR 0026, **each allowed to ask a person** below a threshold chosen from 0 to 0.40 in steps of 0.02 (the best one is picked on the same world, like every grid's best). A Learn-then-Test (conformal) gate is added as a baseline; its definition is fixed in Amendment 1 before it is scored. | `baselines.py` |
| Measured rates | Second-model hit and false-alarm rates, the judge's accuracy and the rescue rate of a hint are measured on the recorded runs (ADR 0029, written before that session). Until they exist the assumed ranges of ADR 0026 stay. | `measure.py` |

Nothing else changes: the 15 genes, the simulator's replay, the three worlds of a fold (search 40 futures and repeat set 0,
re-scoring 100 and repeat set 1, test 200 and repeat set 1, with the seeds of `protocol.SEEDS`), the folds, the bootstrap.
A **regression test** (`tests/test_v1_regression.py`) re-scores the stored phase 3 policies with the new code in its default
mode and requires the stored numbers to 1e-9. It passes.

### 2. Observations made while building (frozen data, descriptive, not tests)

On the frozen data's 6,288 steps: the plain re-read check alarmed on 26.9% of the ordinary runs' action steps (0.0% up to and
including the first write, 42.9% after it); the write-aware check on 1.6% (2.5% after the first write). Learned on three
quarters of a task's ordinary runs and applied to the rest, it alarmed on 1.7%. At the planted step of the memory-corruption
faults (M1, M2) the plain check alarmed on 112 of 118 and the write-aware check on 96 of 118. The plain check also alarmed on
the other fault types (53% of P1, 29% of R1, 26% of T1) only because the agent's own writes changed later reads; the
write-aware check does not.

### 3. Campaign 1: which change repairs the failure on unseen tasks (development)

A 2 x 2 x 2 factorial: threshold reading (`abs` or `qua`) x re-read check (`plain` or `aware`) x objectives (`v1` or `v2`),
named `qua-aware-v2` and so on. Each cell is NSGA-II with phase 3's tuned settings for the fold, 20 runs of 10,000
evaluations on each of the four folds (640 jobs). `abs-plain-v1` is ADR 0026's method at half its budget. In each cell the
simple strategies are scored in the same cell's world, so a cell compares like with like.

Its held-out results may be used to fix the final configuration and rule (Amendment 1, written **before** campaign 2).
Every cell is reported, including the ones that do not help.

### 4. Selection rules compared in campaign 1

Both rules take the union of the cell's Pareto fronts on a fold, keep the policies that are feasible and no costlier and no
more harmful than judge-guided rollback on the **re-scoring** world, and then pick:

* **Rule A** (ADR 0026): the lowest worst-case failure (CVaR 0.90 over futures); ties by cost, then harm.
* **Rule B** (robust): the lowest failure rate of the worst task; ties by worst-case failure, then cost.

Both are scored on the held-out test world. Which rule is the v2 rule is decided in Amendment 1.

### 5. Campaign 2: the algorithm bake-off (final)

In the cell and with the rule fixed by Amendment 1, every algorithm gets 20 runs of 10,000 evaluations per fold: NSGA-II
(mixed variables, tuned, as in ADR 0026), NSGA-II (random keys), NSGA-III, SMS-EMOA, MOEA/D, random search, hill climbing
and greedy one-gene-at-a-time. The futures use the measured rates if ADR 0029's measurements exist by the time Amendment 1 is
written, and the assumed ranges otherwise; the other is run as a sensitivity analysis.

### 6. Hypotheses and tests

* **H1 (confirmation, fresh data only).** The frozen v2 policy beats the frozen strongest simple strategy that may ask
  people. Statistic: the difference in pooled worst-case failure (CVaR 0.90 over the 200 test futures), v2 minus simple, with
  a two-level bootstrap (tasks, then runs within tasks; 1,000 draws) 95% percentile interval. **Supported** if the upper end
  is below 0 and the mean cost and mean harm of the v2 policy are no higher; **consistent with** if the estimate is below 0
  and the interval includes 0; **not supported** otherwise. The fresh runs are new runs of the same twelve task worlds, so
  H1 is about new runs, not new tasks. The bound is set by the fresh data's size (see Amendment 2).
* **H2 (bake-off, development folds).** Search quality (hypervolume and IGD+ against the pooled reference front of a fold)
  and held-out quality of the policy each algorithm yields, with Holm-corrected rank-sum tests over the algorithm pairs, and
  Vargha-Delaney A12 as the effect size. The question is whether the optimiser matters or only the objective does.
* **H3 (what repairs it, development folds).** Pooled held-out worst-case failure and the number of **damaged tasks** (a task
  on which the evolved policy fails more than the strongest simple strategy by more than 2 points) in each cell. ADR 0026 had
  2 damaged tasks out of 10.
* **H4 (assumption sensitivity).** Whether the ranking of policies and strategies changes when the futures use measured rates
  instead of assumed ranges (Kendall tau over the strategies and the chosen policies), and a break-even table for the people's
  success rate.
* **H5 (simulator fidelity, fresh data).** Whether the simulator's predicted failure rates of the frozen policy and the
  baselines rank them as the fresh recorded outcomes do (Spearman correlation across policies; per-policy calibration).

### 7. Predictions, registered before the first cell is run

1. In at least 3 of the 4 folds the `qua` cells' chosen policy has a lower worst-task failure rate on the held-out tasks than
   the `abs` cells' (same re-read check and objectives).
2. The `v2` cells choose policies with fewer checks: a median of at most 3 active classes, against at least 4 for the `v1` cells.
3. `qua-aware-v2` has a lower pooled held-out worst-case failure than `abs-plain-v1`, by at least one point.
4. The strongest simple strategy that may ask people is within two points of the best cell's policy on pooled worst-case failure.
5. NSGA-II on random keys reaches a hypervolume within 5% of mixed NSGA-II's in at least 3 of the 4 folds.

### 8. Exploratory, and reported as such

Everything not named above: per-task and per-fault-code breakdowns, the check mix of the chosen policies, the Optuna and
MAP-Elites variants if they are run, mixed-effects models, and any comparison made after seeing a result.

### 9. Provenance

Campaigns run from a **frozen copy** of `src/farevo`, whose hash the campaign folder records and enforces; analysis code may
change afterwards, and its hash is recorded with the results, as in ADR 0026. The frozen data file, its SHA-256
(`addc6937...4366c2`) and the first study's package (`testbed/` here) are not touched.

### 10. Limits that apply however the results come out

One actor (Qwen3-8B), twelve task worlds that the engine builds, planted faults, one risk-model family, a simulator whose
unmeasured rates are ranges, and 141 development failures that come from 67 parent runs. The fresh data test new runs of the
same tasks.

## Consequences

* A negative H1 is a result: it would say that a well-chosen simple strategy that may ask people is as good as an evolved
  policy, and the contribution becomes the measurements, the diagnosis and the benchmark.
* Because campaign 1 is development, its held-out numbers must not be quoted as confirmation in any report.
* If a cell or an algorithm fails to run, that is reported in the results, not hidden.

## Amendments

### Amendment 1a (24 Dec 2026, about 19:25 UTC+5:30): campaign 2 starts now. Written before campaign 2 and before campaign 1's results were opened

When this was written, campaign 1's scoring (`farevo evaluate2`) was still running and no `cells.json` existed. The scoring
rules of predictions 1 to 4 (`v2report.py`) and the bake-off's definitions (`bakeoff.py`) were written first and are fixed
below. Campaign 1 is complete (640 of 640 searches, no errors).

1. **Campaign 2 runs in cell `qua-aware-v2`** (the one cell with every change of section 1) with the **assumed** ranges (no
   measurement exists yet), in a new folder, from a frozen copy of the source (hash `6639e0d147c497ca`): NSGA-II (mixed
   variables, tuned as in campaign 1), NSGA-II on random keys, NSGA-III, SMS-EMOA, MOEA/D, random search, hill climbing and
   greedy one-gene-at-a-time (AGE-MOEA-II needs `numba`, which is not installed, so it is not run) x 4 folds x 20 runs x
   10,000 evaluations = 640 jobs. NSGA-II's campaign 1 runs in this cell are not reused. It starts before campaign 1's
   numbers have been read because the scoring uses one core and the others were idle. If campaign 1 shows that another
   cell is better, that cell's bake-off is added; **Amendment 1b**, written after reading campaign 1 and before any freeze,
   fixes the cell and the selection rule that are frozen.
2. **Search quality (H2).** On each fold the objectives of every run of every algorithm are rescaled by the ideal and the
   nadir of the fold's pooled reference front (the non-dominated set of all those runs); the hypervolume is taken in the
   rescaled space against the reference point 1.1 in every objective; IGD+ is measured against the pooled reference front.
   Two algorithms are compared on a fold with a two-sided rank-sum test over their 20 runs; the p-values of all pairs and all
   folds are Holm-corrected together, separately for the two indicators; the effect size is Vargha and Delaney's A12.
3. **Prediction 5** is scored on the **median hypervolume over the 20 runs**: NSGA-II on random keys reaches at least 95% of
   mixed NSGA-II's in at least 3 of the 4 folds.
4. **Predictions 1 to 4** are scored by the rules in `v2report.py`: P1 holds for a matched pair of cells and a selection
   rule if the budgeted cell's chosen policy has the lower held-out worst-task failure in at least 3 of the 4 folds, and as a
   whole if it holds in at least 6 of the 8 pair-and-rule combinations; P2 holds if, for each rule, the median number of
   active classes over the policies chosen in the four `v2` cells is at most 3 and over the four `v1` cells at least 4; P3
   holds if `qua-aware-v2` beats `abs-plain-v1` by at least 0.01 of pooled held-out worst-case failure under both rules;
   P4 holds if, for each rule, the best cell's pooled held-out worst-case failure differs from its own simple strategy's by
   at most 0.02.
5. **The policy each algorithm yields** is chosen and scored with both rules exactly as in campaign 1
   (`farevo evaluate2 --algorithm`).
6. **The final search** of section 6 (every task, no task held out, the out-of-fold `gbt` scores) is run later for NSGA-II only
   (`farevo search2 --final`), with NSGA-II's default settings because no tuning exists for it (the four folds use their
   tuned settings), 20 runs of 10,000 evaluations, and added to the campaign 2 folder.
7. **The Learn-then-Test (conformal) gate of section 1 is not built.** The budgeted threshold is itself the split-conformal
   construction (a quantile of the same task's own ordinary scores), and the property a gate would certify, that the share of
   actions checked on new runs matches the budget, is measured directly (`confirm.budget_fidelity`) and reported in the
   confirmation. A formal gate is future work.

### Amendment 1b (24 Dec 2026, 21:45 UTC+5:30): campaign 1 has been read; the cell and the rule that are frozen; campaign 2 is restarted in that cell. Written before any freeze and before the sealed data of ADR 0027 were opened

**What campaign 1 showed** (development: frozen data, leave-tasks-out; every cell and both rules are in
`results/v2/campaign1/report.md`, scored by `farevo evaluate2` and `farevo report2`; the scoring rules of predictions 1 to 4
were written before the results were opened, in Amendment 1a).

* **P1 did not hold**: the budgeted (`qua`) cell's chosen policy had the lower held-out worst-task failure in 0 to 2 of the 4
  folds in each of the 8 pair-and-rule combinations (0 of 8 held). **P2 did not hold**: median active classes 1.0 (v2) against 2.0
  (v1) under rule A, 2.0 against 2.5 under rule B. **P3 did not hold**: `qua-aware-v2` had a pooled held-out worst-case failure of
  9.9% against 6.6% (rule A) and 7.3% (rule B) for `abs-plain-v1`. **P4 held**: the best cell is within 0.94 (rule A) and 1.33
  (rule B) points of its own simple strategy that may ask. Prediction 5 waits for campaign 2.
* **The budgeted thresholds failed, and the reason is known.** In 7 of the 8 `qua` combinations one held-out task fails about 39%
  of the time (`order_fulfilment`; under `qua-aware-v2` and rule B its worst-case failure is 61.1% against 3.1% for the simple
  strategy). The chosen policy there checks "writes that a counter-action can undo" with the rule check at level 0.37, that is on
  about the riskiest 63% of them. On the recorded steps the rule check alarms on **100%** of the ordinary actions of that class in
  `order_fulfilment` (one per run) and on 0 to 5% in every other task that has any
  (`results/v2/campaign1/rule-alarm-rates.txt`, made by `scripts/rule_alarm_rates.py` from the step table), so a budget
  below 100% stops every run there. A share-of-actions budget bounds how often a check *runs*; the damage depends on how often it is
  *wrong* on the task, and that differs by task (the same table shows 40% for reads in `expense_report`, 89% for writes a snapshot can
  undo (`C`) in `lab_protocol`, 62% for permanent steps in `research_digest`).
* **The write-aware re-read check is the change that works.** The four `abs-aware` combinations have a worst held-out task of 3.3%
  to 4.0% (mean failure rate), the four `abs-plain` ones of 11.5% to 16.9%. `library_fines`, which ADR 0026's policy broke, is 10.3%
  against 13.9% for the simple strategy in `abs-aware-v2` under rule B (worst-case failure).
* Rule B (the lowest worst-task failure) is lower than rule A in both `abs-aware` cells (5.60% against 6.61% for v1, 5.68% against
  5.99% for v2), and no combination beats its own simple strategy with an interval that excludes zero (the best, `abs-aware-v1`
  under rule B, is -1.33 points, interval -3.08 to +0.80).

**The frozen cell and rule.** The choice below was made **after reading all 16 combinations of campaign 1**. That use of
development data is what section 3 allowed, and the choice is not a result: its development numbers are optimistically biased
(one cell was picked from 16), and only the fresh data count.

*Rule.* Among the combinations whose worst held-out task has a mean failure rate of at most 10%, take the one with the lowest pooled
held-out worst-case failure; a qualifying combination within 0.25 points of it and with a lower median number of checks replaces it.
*Result* (a script that reads `cells.json` only): the qualifying combinations are abs-aware-v1 B (5.60%, median 3.5 checks),
abs-aware-v2 B (5.68%, 2.0), abs-aware-v2 A (5.99%, 2.0), qua-plain-v1 B (6.31%, 2.0) and abs-aware-v1 A (6.61%, 4.0); abs-aware-v1 B
is lowest and abs-aware-v2 B is within 0.25 points with fewer checks. **The frozen design is cell `abs-aware-v2` (absolute
thresholds, the write-aware re-read check, the five objectives) with selection rule B.**

**Campaign 2 is stopped and restarted.** Campaign 2 of Amendment 1a was running in `qua-aware-v2`. A bake-off of search algorithms
in a cell that nobody will use, whose held-out part is dominated by one task, would answer the wrong question, so it was stopped by
the author at 21:43 with **134 of 640 searches finished**. Its folder is kept (`data/v2/campaign2-stopped-qua-aware-v2`) and
**not analysed**; if it is ever used it will be reported as an incomplete run. Campaign 2 was restarted at 21:44 in
`abs-aware-v2` with the same algorithms, folds, runs, budgets and frozen source copy (hash `6639e0d147c497ca`) in a new folder,
`data/v2/campaign2`. Everything else of Amendment 1a (the definitions of H2 and prediction 5, the final search later) stands.

**The rest of what the freeze needs, fixed now.**

1. *World of the final search.* The final search (every task, NSGA-II) is run in the assumed world as soon as campaign 2 has
   finished, so that a frozen policy always exists. If `measured-world.json` exists by Saturday 26 Dec 18:00, the final search is
   repeated in the measured world and **the measured one is frozen**, because it replaces assumed numbers by measured ones; this rule
   does not look at any result. The other is kept as a sensitivity analysis.
2. *Strongest simple strategy.* Chosen on the final search's re-scoring world from `simple_candidates_ask()` (the asking grid
   0 to 0.40), as in `farevo freeze`.
3. *Risk model for the fresh runs.* Fitted once on all the frozen data and sealed (`farevo risk-fit`); the fresh runs are scored by
   it unchanged, and `farevo confirm` refuses a model whose hash is not the one in the freeze record.
4. *Fresh runs.* Both repeat sets are pooled (`ALL_SETS`); every analysis other than H1 and H5 is exploratory.
5. *Budgeted thresholds.* They stay in the code and in the report as a **negative result** (P1), and are not used in the frozen
   design. An alarm-rate budget per task (a check that alarms on more than a set share of a task's own ordinary runs is switched
   off on that task) is the remedy the table above points to. It is **not** part of the frozen design; if it is built and
   evaluated, it is exploratory and says so.

### Amendment 1c (24 Dec 2026, 22:25 UTC+5:30): H4 is made concrete. Written before a measured world, a final search or a freeze existed

H4 was named in section 6 without code. It is now `farevo sensitivity` (`src/farevo/sensitivity.py`, 20 tests), defined
as follows, before any number of it was seen:

* **Data.** The recorded runs (the development data), not the fresh runs, so it can be run before the fresh runs are opened
  and never touches them. The tables must be the ones the policy was frozen from (their hashes are in the record).
* **Panel.** The freeze record's panel: the frozen policy, the four folds' policies, the best simple strategy of each family
  that may ask a person, the strongest simple strategy and judge-guided rollback.
* **Worlds.** `assumed` (the ranges of ADR 0026) and `measured` (`measured-world.json`, if it exists; section 4 of ADR 0029).
  The record says which one the search used. Each panel member is scored on every recorded task in 200 futures drawn from
  the world's ranges (the same recipe as the test worlds of the folds).
* **Ranking.** Kendall's tau between the panel's scores in the two worlds, for worst-case failure, mean failure, cost and
  harm, and whether the difference (frozen policy minus strongest simple strategy) in worst-case failure keeps its sign. No
  threshold for "robust" was set: the numbers are reported, and "keeps its sign" is the only yes or no.
* **Break-even.** The rate at which a person who is asked puts things right is fixed at 0, 0.1, ... 1 (every other quantity
  still ranges as in the world), and the difference above is tabulated, with the level at which it changes sign found by
  linear interpolation.
* **If no measured world exists by 18:00 on 26 Dec**, H4 is reported with the break-even table in the assumed world only.

The result is development-only and is not a confirmation of anything.

### Amendment 1d (24 Dec 2026, 22:36 UTC+5:30): a Bayesian-optimisation comparator at a small budget (campaign 3). Written before campaign 3 ran, while campaign 2 was running and before any measured world, final search or freeze existed

Reviewers of search-based work ask why a model-based method (Bayesian optimisation) was not used. The simulator makes one policy
evaluation cost about 7 ms, so a model-based search is not expected to pay. Campaign 3 answers the question with numbers at a
budget where it might. It is **exploratory**: it is not part of H2's Holm family, it chooses no policy, and the frozen design
does not depend on its result.

* **Algorithm.** `tpe` (`farevo.search.tpe_search`, 6 tests), appended **last** to the registry so that no other algorithm's
  index, and so none of campaign 2's seeds, changes (a test guards this). It is Optuna's multi-objective tree-structured Parzen
  estimator with the multivariate option and `n_startup_trials = max(10, evaluations / 20)`, which is 100 at the budget below.
  Nothing else was tuned. The simple strategies are evaluated first, as in every other search, and a policy over the human limit
  is made worse by `PENALTY` times the excess, as for MOEA/D.
* **Design.** Cell `abs-aware-v2`, the same four folds, the same data and the same (assumed) futures as campaign 2. Algorithms:
  `tpe`, `nsga2` (mixed variables, tuned, as in campaign 2) and `random`. **2,000 evaluations** per run, **10 runs** per fold.
  The folder is `data/v2/campaign3`, run from a new frozen copy of the source at `data/v2-frozen-src/campaign3` (its hash is
  recorded by the folder); campaign 2's copy is not touched. The runs use up to 3 workers while campaign 2 is still running.
* **Analysis.** `farevo bakeoff` on the campaign 3 folder: hypervolume and IGD+ against that campaign's own pooled reference
  front (so its hypervolumes are **not comparable** with campaign 2's), the median hypervolume at 500, 1,000, 1,500 and 2,000
  evaluations, Holm-corrected rank-sum tests and A12. No policy is scored on held-out tasks: this compares searches, not policies.
* **Predictions, registered now.**
  6. At 2,000 evaluations NSGA-II's median hypervolume is higher than TPE's in at least 3 of the 4 folds.
  7. TPE's median hypervolume is higher than random search's in at least 3 of the 4 folds.
  (Ties count as not higher. Each is scored on its own.)
* **What was seen before this was written.** A throwaway probe on the real data (1 run per fold, 400 evaluations, a scratch
  folder, not kept as a result) was run to time the code: TPE took 13 to 19 s a run and random search 3 to 4 s. The fronts
  held 3, 15, 42 and 18 policies for TPE and 33, 22, 24 and 41 for random search. No hypervolume was computed. The small front
  in one fold is why prediction 7 is not certain.
* **Limits.** One budget, one TPE configuration (the defaults named above) and one problem. A TPE that does worse here does not
  show that Bayesian optimisation cannot work on this problem; it shows that it did not at this setting and budget.


### Amendment 1e (24 Dec 2026, 23:03 UTC+5:30): the interval of H1 also covers a bootstrap that draws parent families. Written before the freeze and before any fresh run was opened

* **What was noticed.** Section 6 defines H1's interval as a two-level bootstrap: tasks are drawn, then runs within each task,
  one by one. But the planted runs are copies of a smaller number of **parent runs** (the clean runs they were copied from): the
  development data hold 141 planted failures with restarts that come from 67 parents, and the planted runs of one parent share
  its clean steps and, for restarts before the mistake, their restart samples. They are not independent evidence, so the
  registered interval is probably too narrow. This was noticed while reading the confirmation code before the freeze, not from
  any result on the fresh runs (none has been opened or scored).
* **The change.** `farevo confirm` computes a second interval in which, within a drawn task, the planted runs are drawn in
  **whole parent families**: all the planted runs copied from one clean run enter or leave a draw together. Clean runs are
  drawn one by one as before, and the weights are normalised by the number of planted runs drawn, so every drawn task keeps the
  same weight. The interval that decides H1 is **the registered interval widened to cover the clustered one** (the lower of
  the two lower ends and the higher of the two upper ends), so the change can only make "supported" and "consistent with"
  harder to reach, never easier. Both intervals and the number of families are reported next to it, and the detectable effect
  is read off the widened interval.
* **What is not changed.** The statistic (pooled worst-case failure, CVaR 0.90 over the 200 futures), the comparison (frozen
  policy against the frozen strongest simple strategy that may ask), the 1,000 draws, the seed, the three verdict words and the
  rule that gives them (section 6).
* **Code and tests.** `protocol.parent_clusters`, `resample_weights(..., planted_cluster)`, `bootstrap_differences(...,
  planted_cluster)` and `protocol.widen`, with `tests/test_cluster_bootstrap.py` (7 tests: with every cluster of one run the
  weights equal the plain draw; weights stay a distribution; siblings move together; drawing families doubles the spread of a
  family-level statistic when four runs share a parent) and a check in the confirmation test.
* **What it does not touch.** ADR 0026's results and campaigns 1 and 2 used the plain draw and say so: their intervals are
  probably narrower than a clustered bootstrap would give. That is a limit of the development results, stated in the report.


### Amendment 1f (24 Dec 2026, 23:12 UTC+5:30): a secondary hypothesis H1b, the frozen policy against judge-guided rollback. Written before the freeze and before any fresh run was opened

* **What was missing.** Section 6 registers H1 as the frozen policy against the frozen strongest simple strategy that may ask a
  person. The confirmation code also computes the same difference against judge-guided rollback (study 1's method), but section
  6 gives it no verdict, so a reader could not tell whether that number was a test or a description. Study 1's method is what
  the project started from, so "does the evolved policy improve on it?" is a question the write-up has to answer, and it should be
  answered by a rule fixed before the fresh runs are opened.
* **The change.** **H1b** is registered as a **secondary** hypothesis: the same statistic (pooled worst-case failure, CVaR 0.90
  over the 200 futures), the same interval (the registered one widened by amendment 1e), the same 1,000 draws and seed, and
  **the same rule and the same three verdict words as H1** (supported, consistent with, not supported), applied to the
  difference between the frozen policy and judge-guided rollback. `farevo confirm` reports it next to H1 as
  `h1.secondary`, with its own verdict and reason.
* **Status.** H1 stays the primary hypothesis and the headline claim comes from H1 alone. H1b is reported whatever it
  says and does not change H1's verdict. No correction for several comparisons is applied between H1 and H1b, because H1b is
  not used to support the headline claim. If the two disagree, both are reported.
* **No prediction.** No expected size or direction is registered for H1b; the verdict is whatever the rule gives.
* **What H1b can and cannot show (clarification added 25 Dec, 00:53 UTC+5:30, before the freeze and before any fresh run was opened; the rule is unchanged).** Judge-guided rollback cannot ask a person, and the frozen policy can. A favourable H1b therefore compares the whole package (checks, recovery rule and the option to ask) with study 1's method; it does not isolate the checks or the choice of resume point. H1 (against a simple strategy that may also ask) is the comparison that can. Any report of H1b says this.
* **What is not changed.** Everything else in sections 6 to 8 and in amendments 1a to 1e.
* **Code and tests.** `confirm.run_confirm` adds the `secondary` entry and one sentence in the report; `tests/test_freeze.py`
  checks that the entry exists, names the comparator and carries one of the three verdict words.


### Amendment 1g (24 Dec 2026, 23:27 UTC+5:30): adversarial worlds, an exploratory search for where the frozen policy does worst. Written before the freeze and before any fresh run was opened

* **The question.** H4 (amendment 1c) moves the uncertain quantities between worlds (assumed, measured) and moves the people's
  rate alone. A reviewer's sharper question is whether **any** world the authors would call plausible makes the frozen policy lose
  to the strongest simple strategy that may ask, and how far from the middle of the box that world lies. It is a search problem,
  and the method of this project is a search: the same kind of algorithm that designs the policy is used to attack it.
* **The analysis.** `farevo adversary` reads the freeze record (hash checked) and the recorded data's tables (each checked
  against the record, as `farevo sensitivity` does). The **box** is the smallest box that holds the worlds given with `--world`
  (the assumed ranges, and the measured ones if they exist). A **point** of the box fixes every uncertain quantity; it is replayed
  over 60 random futures, the same draws at every point, so two points differ because their quantities differ. The metric is the
  failure rate averaged over the futures of the point, for the frozen policy, the strongest simple strategy and judge-guided
  rollback; the difference is frozen policy minus strongest simple strategy, in points. Three things are reported: a **tornado**
  (each quantity moved alone from one end of its interval to the other, the rest at the middle); a **cloud** (400 points spread
  evenly over the box by a Latin hypercube, and in how many of them the frozen policy has the lower failure rate); and an
  **adversary** (a (mu + lambda) evolution strategy, mu 8, lambda 24, 25 generations, a Gaussian step of 0.20 shrinking to 0.02
  of the box's width, about 600 evaluations, seed 29) that searches the box for the point where the difference is largest and,
  separately, for the point where it is smallest.
* **Status.** Exploratory and descriptive, on the **development data only**: no fresh run is read, so it can be run before the
  fresh runs are opened and nothing in the freeze depends on it. It has no verdict words and is not used for the headline claim.
* **Prediction 8, registered now.** The quantity with the largest swing in the tornado is **the people's rate**
  (`human_resolves`). The reason is ADR 0026's finding that what remained of the gain came from the recovery rule's asking a
  person. The prediction can fail: the fault frequency or the second-model check's hit rate could move the difference more, and a
  simple strategy that may also ask is affected by the people's rate too. The command scores it from its own tornado and writes
  "held" or "did not hold" in the report.
* **Limits.** A point is not a probability model, and the box is as wide as the worlds given: the search cannot leave it. The
  score of a point carries the noise of its random draws, which is the same at every point but is not removed. The simulator is
  built from the recorded runs, so a world where the frozen policy loses says which assumption the comparison is most sensitive
  to, not that the world exists.
* **Code and tests.** `adversary.py`, the command `farevo adversary`, `tests/test_adversary.py` (the box, the points, the Latin
  hypercube, the evolution strategy on a function with a known best point, prediction 8, the refusals of a wrong hash and of runs
  that are not the recorded ones, and repeatability from the seed). `sensitivity.parse_worlds` gains a minimum (two for H4 as
  before, one here) and `farevo sensitivity` and `farevo adversary` share the loading of the recorded data.


### Amendment 1h (25 Dec 2026, 00:41 UTC+5:30): the final search and the freeze use risk scores of the kind the fresh runs will get. Written before the freeze and before any fresh run was opened

* **What happened.** After campaign 2 an unattended script made the final search of amendment 1b (every task, NSGA-II, cell
  abs-aware-v2, assumed world; it took five minutes), scored the eight algorithms on held-out tasks, sealed the risk model, and
  started a rehearsal of the freeze. The rehearsal stopped at an error (the frozen copy of the code that ran campaign 2 predates
  the `--risk-model` option of `freeze`). The rehearsal freeze was then run from the working code, which section 9 allows because
  analysis code may change after a campaign, and the rest of the pipeline was rehearsed with the **recorded** runs standing in
  for fresh ones. Those outputs were read: the policy in words, the predicted scores of the panel, the per-task table. The
  rehearsal said the frozen policy was 3.0 points **worse** than the strongest simple strategy that may ask; the freeze had
  predicted 0.3 points better. Nothing in it is a result: the runs are the recorded ones, not fresh ones.
* **The cause, on development data only.** The policy was searched on scores from risk models that **never saw the task** (the
  leave-tasks-out scores of ADR 0025, which the folds of campaigns 1 to 3 need, because they ask about unseen tasks). The fresh
  runs of ADR 0027 are new runs of the **same ten tasks**, scored by a model fitted on all the recorded runs. The model is
  better for known tasks and its scores are a little higher, and a policy tuned on the first kind meets the second kind. The
  same panel was scored on the same final test world (assumed world, 200 futures, every recorded task) with three kinds of
  score in the `gbt` column; the strongest simple strategy and the frozen policy are the ones of the rehearsal freeze:

| Where the risk scores come from | Frozen policy, worst-case / mean failure | Strongest simple, worst-case / mean failure | Own steps scoring 0.29 or more |
|---|---|---|---|
| a. a model that never saw the task (what the search used) | 5.47% / 1.79% | 5.81% / 1.86% | 5.2% |
| b. a model that saw the task but not the run's parent family (5 folds): what fresh runs will get | 7.12% / 3.03% | 5.89% / 1.90% | 5.7% |
| c. the sealed model on the runs it was fitted on (what the rehearsal used): in-sample | 7.76% / 3.97% | 5.45% / 1.74% | 5.9% |

  The simple strategy hardly moves; the frozen policy, which runs a rule check from a risk of 0.29, loses 1.7 points of worst-case
  failure to the change of regime a to b, because the rule check fires on a few more ordinary steps. That is a result about the
  design of the confirmation, not about the fresh runs: if nothing were done, H1 would compare a policy tuned for one kind of
  score with a baseline that does not care, on another kind.
* **The change.**
  1. `farevo risk-crossfit` scores the recorded runs as **new runs of known tasks**: the parent families of each task are dealt out
     over 5 folds (fold seed 7), and each fold is scored by models fitted on the other folds' families of every task, with the
     fitting, tuning and calibration of `risk-fit` (whole tasks held out inside the training rows; seed 4000037, sigmoid, 5 inner
     folds). The gradient-boosted trees reach AUC 0.876 (0.844 to 0.902) against 0.733 for step position alone on these scores,
     against 0.80 and 0.69 on unseen tasks (ADR 0025): the model is better on tasks it knows. Files in `data/v2/crossfit`.
  2. **The final search and the freeze use these scores as the `gbt` column** (and as the `position` and `logistic` columns). The
     file the search reads is `data/v2/crossfit/risk-scores-search.csv`: the leave-tasks-out file of `farevo risk` with those three
     columns replaced and its fold columns left as they were, so the four fold searches, which the freeze record needs for the
     panel's fold policies, see exactly what they saw in campaign 2. Everything else in amendment 1b stays: cell
     abs-aware-v2, rule B, NSGA-II with the mixed encoding, 20 runs of 10,000 evaluations, the assumed world (and the measured-world
     repeat if `measured-world.json` exists by Sat 26 Dec 18:00, searched on the same scores), the strongest simple strategy
     chosen from `simple_candidates_ask()`. The folds' searches and held-out evaluations of campaigns 1 to 3 stay on the
     leave-tasks-out scores: they answer the question about unseen tasks, and the report says which question each number answers.
  3. The new final search is a new folder, `data/v2/campaign4`, run from a new frozen copy of the source
     (`data/v2-frozen-src/campaign4`; its hash is written next to the results). Campaign 2's final search, the rehearsal freeze
     made from it and the rehearsal confirmation are **not used for the freeze** and their numbers are not quoted as results.
  4. The sealed risk model for the fresh runs (`risk-fit`, hash `f644a0be7707685d4defb5a3e4c6f41d8c7e1e33d20570a0534255b69325094b`)
     is unchanged: it is the model of regime b, fitted on all the recorded families.
* **Why this is not tuning to the confirmation.** No fresh run exists in this analysis, the only thing changed is which scores the
  final search sees, and the reason is the logic of what the fresh scores will be (supported by development data), not a better
  number. No other change was tried. The one alternative that was considered, scoring the fresh runs with models that exclude
  their task, was rejected because it would handicap the policy relative to how it would be used.
* **What it costs.** The final search now sees every task, as before, but on scores that match the fresh runs, so its predicted
  scores for the panel are in-sample in the tasks: only the fresh runs count. The confirmation is, as ADR 0027 says, about new
  runs of known tasks; whether a policy transfers to new tasks is answered by the folds (unseen-task scores), not by H1.
* **Code and tests.** `riskapply.family_folds`, `cross_fit_within_tasks`, `run_crossfit` and the command `farevo risk-crossfit`;
  `tests/test_riskapply.py` (a family never splits across folds, every task is in every fold, a row's score comes from a model
  fitted without its family, flipping a family's labels does not change its own scores but does change the others', the files and
  their hashes, repeatability from the seed).


### Amendment 1i (25 Dec 2026, 01:20 UTC+5:30): an exploratory ablation, which part of the frozen policy carries the gain. Written before the real freeze and before any fresh run was opened

* **Why.** The frozen policy and the strongest simple strategy that may ask differ in a few settings (a check before one class
  of action, how far back to resume, when to ask a person, the memory refresh). A reader will ask which of them carries the
  difference, and how far both are from what perfect attribution or perfect checks could reach. H1 does not say.
* **What.** `farevo ablate` (`src/farevo/ablate.py`, `tests/test_ablate.py`) scores every mixture of those settings, each taken
  from the frozen policy or from the simple strategy (all `2^k` mixtures while `k` is at most 8, otherwise one change at a
  time in both directions), in the world and on the futures of the freeze record's panel. It reports (a) the split between the
  checks and everything else (the recovery settings), (b) each setting on its own, starting from either policy, (c) every
  mixture, with a flag for the ones that ask more people than the registered limit of 0.02 per run, and (d) three upper bounds
  (an oracle that knows the mistake step when it recovers, one that stops exactly at the mistake, both) and judge-guided
  rollback. Intervals are the registered two-level bootstrap widened to cover the parent-family bootstrap (as for H1).
* **Status.** Exploratory, development data only (the recorded runs), no verdict words, not part of H1 to H5, never used to
  choose anything. It runs on the real freeze record after the freeze, and its results are reported as a description of the
  frozen policy. The oracle rows are not policies and are not held to the people-asked limit.
* **Disclosure.** The command was developed and run on the rehearsal freeze of campaign 4 (record SHA-256 `e8bc1dee2eba3b53...`;
  the same inputs as a freeze from that campaign would have), and its output was read before this amendment was written. It
  showed that the recovery settings carry about two thirds of the gap to the simple strategy and the re-read check about one
  third, and that the two settings that change how many people are asked (when to ask, the memory refresh) have large opposite
  effects on their own because they trade against each other through the people-asked limit. **No design decision changed
  because of it**: the cell, the rule, the algorithm and the score regime stay as registered.
* **Addition (25 Dec 2026, 01:40).** One more section was added after the first read, "Failures rescued and successes broken":
  for the frozen policy, the strongest simple strategy and judge-guided rollback, the share of the planted runs that fail on
  their own that are still failures at the end, and the share of the runs that succeed on their own that the policy breaks
  (averaged over the futures, unweighted over runs). It reads the same replays and changes no other number (all other numbers of
  the rehearsal output were checked equal to the first run). The simulator replays the clean successes and the planted runs, so
  clean runs that failed on their own are not part of it. On the rehearsal freeze: of the 154 planted failures 37.2% (frozen),
  49.1% (simple) and 81.6% (judge rollback) still fail; of the 250 runs that succeed on their own 0.06%, 0% and 0% are broken.
  Development data again, a description of the rehearsal's policy and not a result.
* **Code and tests.** 12 tests (the settings found, the mixtures, the two ends reproducing the record's panel to 1e-12, the
  flags, the blocks, the two kinds of run and the fact that a judge-guided rollback breaks no successful run, the files and
  their repeatability, the refusals).

### Amendment 1j (25 Dec 2026, 01:25 UTC+5:30): a margin for cost and harm in the verdicts of H1 and H1b. Written before the real freeze and before any fresh run was opened

* **What was noticed.** Section 6 says H1 is **supported** if the upper end of the interval is below 0 "and the mean cost and
  mean harm of the v2 policy are no higher". The code reads that literally: any positive difference in the point estimate,
  however small, makes the verdict "not supported". In the rehearsal of the confirmation on the recorded runs (record
  `e8bc1dee2eba3b53...`, development data, plumbing only) the frozen policy's worst-case failure was 1.41 points lower with an
  interval of -2.90 to -0.27, but its cost was higher by 0.006 calls (0.05% of 11.93; the interval of that difference was
  -0.037 to +0.063) and the literal rule said "not supported". A frozen policy with a check costs a little more than one
  without, so the sign of a difference this small is noise, and a verdict that turns on it says nothing about the policy.
* **The change.** "No higher" now means **no higher by more than a margin**: **1% of the comparator's mean cost** and **10% of
  its mean harm**, both read off the comparator's pooled scores on the fresh runs (the comparator of H1 is the strongest simple
  strategy, that of H1b judge-guided rollback). The two margins are round numbers at least as large as one standard error of
  the same difference on the recorded data (0.0256 calls, 0.2% of the cost; 0.0044, 7% of the harm) and small against the spread
  among the policies of the rehearsal's panel (frozen, simple, judge rollback and the four fold policies: cost 11.92 to 12.26
  calls, a spread of about 3%; harm 0.050 to 0.072, about 37%). Nothing else in the rule changes: the upper end of the failure interval must still be below zero, "consistent with" and
  "not supported" are defined as before, the interval is the one of amendment 1e, and the verdict words are the same.
* **Disclosure.** The margins were chosen after the rehearsal above had been read, so they are not independent of it; the reasons
  are the ones given, and any cost margin of 0.05% or more would have changed that verdict (the harm was lower), so the choice
  among round numbers is not tuned to it. The literal rule cannot be reported alongside as a second verdict without confusion, but the report prints
  the cost and harm differences with their intervals, so a reader can apply any other margin.
* **What is not changed.** The selection of the policy to freeze and the search constraints (cost and harm no higher than the
  reference's, a limit of 0.02 people per task) are those of amendments 1a to 1b; v1's registered test (ADR 0026) is untouched.
* **Code and tests.** `confirm.verdict(..., cost_margin, harm_margin)`, `confirm.margins_for`, `COST_MARGIN = 0.01`,
  `HARM_MARGIN = 0.10`; the confirmation results carry `h1.margins` and the report states the rule with its margins;
  `tests/test_freeze.py` covers a margin that lets a negligible rise pass, one that does not, and that the margins touch neither
  of the other two verdicts.

### Result of campaign 3 (amendment 1d), 25 Dec 2026, 00:48 UTC+5:30. Exploratory

Campaign 3 finished all 120 jobs (tpe, nsga2 and random search; 4 folds; 10 runs of 2,000 evaluations each; cell abs-aware-v2;
assumed world; folder `data/v2/campaign3`, run from the frozen copy of the source whose hash is `0b3e13395dfebc08`; analysis with
`farevo bakeoff` and `scripts/score_campaign3.py`; files in `results/v2/campaign3`).

* **Prediction 6 held (4 of 4 folds):** NSGA-II's median hypervolume is above TPE's in every fold, and each difference survives
  Holm's correction (A12 between 0.01 and 0.16 for TPE against NSGA-II).
* **Prediction 7 held (4 of 4 folds):** TPE's is above random search's in every fold, but the difference survives Holm's
  correction in only one fold (fold 2, A12 1.00).

| | median hypervolume | IGD+ | folds with the best hypervolume | front size | seconds per run |
|---|---|---|---|---|---|
| NSGA-II | 1.297 | 0.028 | 4 of 4 | 157 | 9 |
| TPE (Optuna, multivariate) | 1.178 | 0.068 | 0 of 4 | 147 | 334 |
| random search | 1.107 | 0.098 | 0 of 4 | 82 | 10 |

At this budget (2,000 evaluations) and with these settings, the model-based optimiser found worse fronts than NSGA-II and took
about 37 times as long, because the simulator is cheap to evaluate and its search space mixes categorical and real genes in 15
dimensions. One budget, one configuration of TPE and one problem: this does not show that Bayesian optimisation cannot work here.
The hypervolumes are on the footing of campaign 3's own reference front and are not comparable with campaign 2's.


### Result of campaign 2 (the bake-off, H2 and prediction 5), 25 Dec 2026, 00:48 UTC+5:30. Development data

Campaign 2 finished all 640 jobs (8 algorithms, 4 folds of unseen tasks, 20 runs of 10,000 evaluations; cell abs-aware-v2;
assumed world; folder `data/v2/campaign2`; run from the frozen copy whose hash is `6639e0d147c497ca`, which was not changed).
The held-out scoring of each algorithm (`farevo evaluate2`) and the analysis (`farevo bakeoff`) ran from the working code, which
section 9 allows. Files: `results/v2/campaign2/bakeoff-report.md` and `bakeoff.json`. These scores are on **unseen tasks**; the
runs were scored on the leave-tasks-out risk scores (amendment 1h explains why the final search uses other scores).

* **Prediction 5 held (4 of 4 folds).** NSGA-II on random keys reaches 0.996 to 1.017 times the hypervolume of NSGA-II with mixed
  genes in every fold (within 5% was predicted for at least 3 of 4).
* **The front (H2).** Median hypervolume over runs, then folds (larger is better): random-key NSGA-II 1.241, NSGA-II 1.239,
  SMS-EMOA 1.237, NSGA-III 1.228, hill climbing 1.135, greedy 1.100, random search 1.060, MOEA/D 1.013. The four evolutionary
  algorithms are within 1.1% of each other and clearly above the rest: after Holm's correction NSGA-II differs from random search,
  hill climbing, greedy and MOEA/D in all four folds (A12 0.94 to 1.00). NSGA-II is not separated from NSGA-III, SMS-EMOA or the
  random-key variant in any fold; the only differences among the four are random-key NSGA-II above NSGA-III in folds 1, 2 and 4
  (A12 0.84 to 0.88) and SMS-EMOA above NSGA-III in folds 2 and 4. MOEA/D returns only about 20 policies (the others
  hundreds), probably because it has few reference directions in five objectives. SMS-EMOA took about three times as long as the others per run
  (the seconds are from a loaded machine and only roughly comparable).
* **The policy each algorithm yields, on held-out tasks (pooled worst-case failure; the strongest simple strategy that may ask
  has 6.9%).** Rule B: NSGA-II 5.7%, NSGA-III 6.0%, MOEA/D 5.9%, greedy 6.1%, random search 7.1%, hill climbing 7.1%, random-key
  NSGA-II 8.7%, SMS-EMOA 9.2%. Rule A: 6.0%, 6.7%, 5.8%, 6.1%, 7.3%, 6.6%, 9.3%, 6.2%. **No interval excludes zero** (for NSGA-II
  under rule B the difference is -1.24 points, interval -2.89 to +0.63), and the intervals draw runs one by one, so they are
  probably too narrow (amendment 1e). The ranking by held-out policy does not follow the ranking by hypervolume: greedy search
  and MOEA/D, with much poorer fronts, yield policies as good as NSGA-II's (greedy damages no task), while the two algorithms whose
  fronts are as good as NSGA-II's yield the worst policies under rule B (random-key NSGA-II 8.7%, SMS-EMOA 9.2%), and random-key
  NSGA-II under rule A (9.3%). A good front is needed for a good set of candidates but does not make a policy that transfers: the
  step that picks one policy from the front, and which tasks are held out, matter at least as much as the search. This describes
  four folds and ten tasks; it is not a prediction.


### Result of campaign 4 (amendment 1h), 25 Dec 2026, 01:08 UTC+5:30. Development data; a rehearsal, not the freeze

Campaign 4 (100 jobs: the four fold searches and the final search, NSGA-II, 20 runs of 10,000 evaluations, cell abs-aware-v2,
rule B, assumed world, on `data/v2/crossfit/risk-scores-search.csv`) finished with no failed job in 17 minutes. It ran from the
frozen copy of the source whose hash is `db42e5b191a36b28`. A rehearsal freeze from the working code
(`farevo freeze --campaign data/v2/campaign4 --cell abs-aware-v2 --rule B --risk-model data/v2/riskmodel/risk-model.json`, record
`data/v2/rehearsal4/freeze.json`, SHA-256 `e8bc1dee2eba3b53b2e9126f2db1f8907c494b46b24c760b99b99e56bc2c46f8`) chose this policy:
a re-read check before writes that a counter-action can undo, when the risk is at least 0.25; no other check; on a failure,
go back to the best allowed step using the risk model (cost weight 0.52) without refreshing the agent's memory; ask a person when
the chance of rescue is below 0.16; if the resumed run fails too, start again from the beginning if that is allowed.

Predicted on the recorded runs and the scores the search used (200 futures, every recorded task; the final search saw all ten
tasks, so these are optimistic by construction and are **not** a test):

| policy | worst-case failure | mean failure | cost | harm | people asked per task |
|---|---|---|---|---|---|
| frozen policy (campaign 4) | 5.15% | 1.63% | 11.94 | 0.058 | 0.019 |
| strongest simple strategy that may ask | 6.44% | 2.07% | 11.92 | 0.059 | 0.016 |
| judge-guided rollback | 10.22% | 3.39% | 11.95 | 0.058 | 0.000 |

The strongest simple strategy is the recovery rule with no checks (risk model for the resume point, cost weight 0.40, memory
refreshed, asks below 0.26). The four fold policies (found without the tasks of one fold each) score 3.3%, 9.5%, 3.7% and 11.1%
on the same world; they differ a lot from one another, and they are not held-out scores here (about three quarters of the panel's tasks are tasks that each of them was tuned on).
The panel was read once. **Nothing in the design was changed after reading it**: the cell, the rule, the algorithm and the score
regime stay as registered. The real freeze (amendment 1b's rule, from this campaign or, if a measured world exists by Saturday
18:00, from a campaign on that world) is still to come, and its record is the one whose hash goes into ADR 0027.
A pseudo-confirmation of the recorded runs with the cross-fit scores cannot be run through `farevo confirm`, which refuses scores
that the sealed risk model did not make; that refusal is the intended guard.

### Amendment 2 (25 Dec 2026, 19:24 UTC+5:30): the real freeze, the predictions for H1, H1b and H5, and how the minimum detectable effect is stated. Written after the freeze and before any fresh run was opened

**The freeze.** Amendment 1b, item 1, applied as written: the measurement (ADR 0029) produced `measured-world.json` on 25 Dec at
18:50, before the 26 Dec 18:00 limit, so the final search was repeated in the measured world (campaign 5, 100 jobs, 25 minutes,
from the same frozen source copy `db42e5b191a36b28` as campaign 4, on the same cross-fit scores) and **that** policy was frozen
with `farevo freeze --campaign data/v2/campaign5 --cell abs-aware-v2 --rule B` at 19:22 (13:52 UTC). The record's hash and
every other hash are in the freeze record of ADR 0027. Nothing in the design changed after the measurement was read; the
assumed-world final search (campaign 4) stays as the sensitivity analysis. The first fresh-data session had not ended, and no
fresh run had been opened, when the record was written.

**What the recorded data say (development data: the search was tuned on them, so these are not tests).** Worst-case failure on the
200 futures of the measured world over every recorded task: frozen policy 6.23%, strongest simple strategy 7.43%, judge-guided
rollback 10.37%. Difference frozen minus strongest simple: **-1.20 points (-2.48 to -0.34)** by the registered interval widened to
parent families (amendment 1e); frozen minus judge rollback -4.14 (-5.89 to -2.32). The frozen policy and the strongest simple
strategy differ in three settings (`farevo ablate`, amendment 1i, run once on this record, `results/v2/ablate`): a re-read
check before writes that a counter-action can undo (alone, from the simple strategy: -0.50 points, -1.78 to +0.03); the cost
weight (0.41 against 0.40: no effect); and the chance of rescue below which a person is asked (0.262 against 0.260). The last looks
like nothing, but the frozen policy asks 0.0196 people per run and the simple one 0.0159, against a limit of 0.02, and using that
room is worth -0.7 to -0.8 points. **The reading is therefore that about 0.4 to 0.5 of the 1.2 points comes from the check and
the rest from asking people up to the limit**; the strongest simple strategy is the best on the registered coarse grid and stops
below the limit. This is disclosed here so that the report does not credit the evolved checks with the whole gain. Of the 154
planted failures, 44% still end in failure under the frozen policy, 56% under the simple strategy and 82% under judge rollback.

**The minimum detectable effect.** `farevo confirm` states it from the interval it computes: 2.8 standard errors, i.e. 1.43
times the half-width of the 95% interval. On the recorded data the half-width of the H1 interval is 1.07 points (141 failures
from 67 parent runs). The fresh interval will be wider by about $\sqrt{67/F}$ for $F$ fresh parent runs that have at least one
restarted planted failure, so the minimum detectable effect is about $1.5\sqrt{67/F}$ points: 2.3 points for $F = 30$, 1.9 for
$F = 45$, 1.5 for $F = 67$. It is stated again from the counts of the final fresh database (counts only, from
`farevo confirm`'s own count table or `fresh_health`) before the database is opened, in a note below this amendment. A
predicted effect smaller than the minimum detectable effect is an under-powered test, and its verdict is worded accordingly
(ADR 0027, rule 8).

**Predictions, registered now.** Each is scored as worded, with its number, whichever way it falls.

1. **H1.** The difference in worst-case failure, frozen policy minus strongest simple strategy, on the fresh runs is **negative
   and between -3 and 0 points** (the recorded data say -1.2), and its interval **includes 0** (the verdict word is "consistent
   with"), because the predicted effect is below the minimum detectable effect for any plausible number of fresh parents (below
   about 100).
2. **H1b.** Frozen policy minus judge-guided rollback is **at most -2 points** (the recorded data say -4.1), its interval's upper
   end is below 0, and the cost and harm margins of amendment 1j hold: the verdict is **"supported"**.
3. **H5.** Across the ten policies of the panel, the Spearman correlation between the predicted and the fresh worst-case failure
   is **at least 0.5**, and the mean of fresh minus predicted worst-case failure over the panel lies **within +-3 points**.
4. **People asked.** The frozen policy asks **at most 0.025** people per run on the fresh runs (the limit is 0.02; the
   recorded data predict 0.0196, so the margin is 0.005).

**What is exploratory and stays so:** the ablation, the adversarial worlds, the sensitivity analysis, every per-task or per-fault
breakdown, and the measured-against-assumed comparison. Only H1, H1b and H5 are tested on the fresh data, each once.

**Code after the freeze.** The record's code hash is `f4d3bea537d71e78`. A change to `src/farevo` after this point is disclosed
below with its reason and its effect on the record (none is expected; `confirm_fresh.sh` checks the record hash, the sealed risk
model and the frozen data file before it opens a single fresh run).

### Results of the exploratory analyses on the real freeze record (25 Dec 2026, 19:27 UTC+5:30). Development data, run once each, no fresh run opened

All three were run on the recorded runs with the record of ADR 0027 (hash `45a34502bc271e44...`), from the live source (section 9), and are in
`results/v2/ablate`, `results/v2/sensitivity` and `results/v2/adversary`. None has a verdict word.

* **Ablation (amendment 1i).** Frozen minus strongest simple: **-1.20 points (-2.48 to -0.34)**; the check before writes that a counter-action
  can undo alone -0.50 (-1.78 to +0.03); the person-asking threshold (which sits closer to the 0.02 limit: 0.0196 asks per run against
  0.0159) -0.7 to -0.8; the cost weight 0.00. Planted failures still failing at the end: 44.2% frozen, 56.0% simple, 82.4% judge rollback;
  successful runs broken: 0.13%, 0%, 0%. Oracles: knowing the mistake step when recovering would bring the frozen policy to 4.4%,
  stopping exactly at the mistake to 3.4%, both to 2.0%.
* **Sensitivity (H4, amendment 1c).** Between the assumed and the measured world Kendall's tau over the panel is +0.91 for worst-case failure
  (+1.00 mean failure, +0.86 cost, +0.77 harm); the frozen-minus-simple difference is -1.5 points in the assumed world and -1.2 in the
  measured one, so **the verdict keeps its sign**. Break-even over the rate at which a person who is asked puts things right: the frozen
  policy is better at **every** rate from 0 to 1 (-0.6 points at 0, -1.4 at 0.7, -1.7 at 1.0), so the result does not hinge on that assumption.
* **Adversarial worlds (amendment 1g).** Over the box (assumed and measured ranges together) the frozen policy has the lower failure rate in
  **400 of 400** worlds (median -0.27 points of mean failure; the worst world found by the evolution strategy: -0.04, the best: about -2.1).
  **Prediction 8 did not hold**: it said the largest swing of the difference in the tornado would be the people's rate; the largest swing is
  the **fault frequency** (1.50 points, from -0.05 at 0.01 to -1.55 at 0.30), then the people's rate (0.15), then the task check miss
  (0.02); the second model's rates and the judge's accuracy do not move the difference at all, because the frozen policy uses neither.
  The advantage is therefore small where mistakes are rare and grows with how often they happen.

### Note to Amendment 2 (Wed 30 Dec 2026, 06:32 UTC+5:30): the minimum detectable effect from the counts of Snapshot 1. Written before Snapshot 1 was opened; only counts have been read

`scripts/fresh_counts.py` on the database at the cut (the output of session F, SHA-256 `522ec4c3627a666d6491a4421744a089c9acecb6e30db58bdc82ad70e5412e30`) reports **61 planted failures with at least one restart, from F = 23 clean parent runs** (64 planted failures in all; 77 clean runs, 106 planted-mistake runs and 2,322 restarts; no job with an error text). The rule of this amendment gives a minimum detectable effect of 1.43 x 1.07 x sqrt(67 / 23) = **2.6 points** for H1, against a predicted effect of -1.2 points (registered between -3 and 0). H1 on Snapshot 1 is therefore under-powered, and prediction 1 stands as written: the interval is expected to include 0 and the verdict word to be "consistent with". Such a verdict says that these runs cannot separate the frozen policy from the strongest simple strategy; it does not say that the policy is no better.

The same arithmetic for H1b uses the recorded interval of frozen minus judge-guided rollback (-4.14 points, -5.89 to -2.32, a half-width of 1.79 points). This is a calculation made now from numbers written in this amendment, not an output of `fresh_counts.py`. It gives about 1.43 x 1.79 x sqrt(67 / 23) = 4.4 points, against a predicted effect of at most -2 (recorded: -4.1). By the normal approximation, if the true effect equals the recorded one, the chance that the interval excludes 0 is about three in four, so prediction 2 ("supported") can miss through lack of power alone. It is scored as worded.

### Result of the confirmation on Snapshot 1 (Wed 30 Dec 2026, 06:32 to 06:35 UTC+5:30): H1, H1b and H5, each run once

**What ran.** `SNAPSHOT=1 bash scripts/confirm_fresh.sh` (from the repository root), once, on a copy of the output of session F (SHA-256
`522ec4c3627a666d6491a4421744a089c9acecb6e30db58bdc82ad70e5412e30`). It started at 06:32:40 and ended with exit code 0 at 06:34:43,
after the notes to ADR 0027 (amendment 1) and to amendment 2 above had been written (06:32) and after both registration files had been sent, unchanged, to a third party (at about
06:30). The script checked the freeze record (`45a34502...`, found in ADR 0027), the
sealed risk models (`f644a0be...`) and the frozen data file (`addc6937...`); the code hash was `f4d3bea537d71e78`, unchanged. Files:
`results/v2/confirm-snapshot1/confirm-results.json` (SHA-256 `d47e3509826ad07658f2ce335abb839b85c7d2528cc86ffbf58354f60fc661ab`), `confirm-report.md` (`1afd6981331f43d6ce24931b0ce6a179f68db6cf76ee8b626ea078ce8ddf2f58`) and the
log `data/fresh-snapshot1/confirm.log` (`38957617e1e174128232b1fceb519603f34ae62873458f0c161f3070ded8fca1`). No session has run since the cut and none is planned (ADR 0030,
amendment 4), so by amendment 1, item 5, this snapshot is also Snapshot 2 and the primary result unless a session is run
before Tue 5 Jan 12:00; the replication part is empty. The analysis is not rerun.

**What the runs hold.** Nine tasks that have planted runs (bug_triage, data_cleanup and grade_book have none and are left out):
56 clean runs of them (32 successes), 106 planted-mistake runs, 64 planted
failures, 61 of them with at least one restart, from 23 parent runs (25 families of planted runs
for the parent bootstrap). The smallest difference these runs could detect (80% power, 1.43 times the interval's half-width of
2.29 points) is **3.3 points of worst-case failure**. The note to amendment 2 had stated 2.6 points from the counts,
by the rule 1.43 x 1.07 x sqrt(67 / 23); the interval came out about 25% wider than that rule assumed, so this test was less
powerful than stated before it was opened.

| | Frozen policy | Strongest simple strategy | Judge-guided rollback |
|---|---|---|---|
| Worst-case failure (CVaR 90) | 7.5% | 8.9% | 13.0% |
| Mean failure | 2.4% | 3.0% | 4.4% |
| Cost (calls per run) | 12.40 | 12.46 | 12.44 |
| Harm | 0.079 | 0.093 | 0.098 |
| People asked per run | 0.0256 | 0.0185 | 0.0000 |
| Worst task | 3.9% | 5.7% | 7.6% |

* **H1: consistent with.** Frozen minus strongest simple, worst-case failure: **-1.35 points (95% interval -4.31 to
  +0.26)**; the interval that draws whole parent families is -3.44 to +0.10. Mean failure
  -0.54 (-1.54 to +0.02), cost -0.058 calls
  (-0.216 to +0.043), harm -0.0139 (-0.0466 to +0.0000). The estimate is below
  zero and the interval includes zero, so the rule's word is "consistent with": these runs cannot separate the frozen policy from
  the strongest simple strategy, and they do not say the policy is no better. No task is more than 2 points worse than the simple
  strategy.
* **H1b: supported.** Frozen minus judge-guided rollback: **-5.45 points (-8.00 to
  -2.73)**; cost and harm are within the margins of amendment 1j. The strongest simple strategy alone is already
  -4.10 (-6.35 to -1.72) below judge-guided rollback, so most of this gain comes from the
  recovery rule and from asking a person, which the simple strategy shares.
* **H5.** Over the ten policies of the panel, the Spearman correlation between the predicted and the fresh score is
  +0.99 for worst-case failure, +1.00 for mean failure and +0.33 for cost; fresh minus
  predicted is on average +2.00 points of worst-case failure (+0.67 of mean failure) and
  +0.489 calls. The simulator ranks the policies as the fresh runs do, and its numbers are about 2 points too low.
* **Do the assumptions hold on new runs?** Rescue rate (share of resumed runs that pass) from or before the mistake: 59.4% when
  the policy was built, 64.3% now; after it without a refresh 15.5% then, 8.9% now; with a refresh
  25.6% then, 25.3% now.

**The registered predictions (amendment 2), scored as worded.**

| # | Prediction | Result | |
|---|---|---|---|
| 1 | H1 difference between -3 and 0 points, interval includes 0 ("consistent with") | -1.35 (-4.31 to +0.26), "consistent with" | held |
| 2 | H1b at most -2 points, upper end below 0, margins hold ("supported") | -5.45 (-8.00 to -2.73), "supported" | held |
| 3 | H5 Spearman at least 0.5 and mean fresh minus predicted within +-3 points | +0.99 and +2.00 points | held |
| 4 | the frozen policy asks at most 0.025 people per run | 0.0256 (the limit of the search was 0.02; the recorded data predicted 0.0196) | **did not hold** (by 0.0006) |

Prediction 4 is scored as worded. The frozen policy asked more people on the fresh runs than on the recorded ones, and more than the
strongest simple strategy (0.0185); the ablation of 25 Dec already said that 0.7 to 0.8 of the policy's 1.2-point gain on
the recorded runs comes from asking people closer to the limit (the check itself accounts for 0.4 to 0.5), so this is a reason
to read the H1 estimate with care. Why the asking rate rose was not examined.

**What may be said.** The frozen policy has the lower worst-case failure rate than the strongest simple strategy that may ask
(7.5% against 8.9%), as predicted (-1.2), but 23 parent runs cannot separate the two (the interval
includes 0): "consistent with", not "confirmed". It beats judge-guided rollback, the method of study 1 (H1b "supported"). The
simulator's ranking of policies carries over to fresh runs of the same tasks (H5). The fresh runs are new runs of the same nine tasks
with the same actor, not new tasks. Because no later session runs, this result is not interim (amendment 1, item 5).

## Note on this copy

This is the copy of the record that ships with the code. Compared with the file as it was written on the dates above, it differs in three
ways only: wording that named people or accounts, the time zone of the sessions (where one is named it is now UTC+5:30), or how the work
was organised; file paths (the `evo/` prefix is gone, and the first study's package lives in `testbed/`, as a subset: see
`testbed/README.md`); and this note. No number, hash, rule, prediction or verdict was changed. The recorded-runs databases and the
search-run folders are not in the repository; `data/STORES.md` lists them with their SHA-256 values. Hash values of the original files, and
the prefix checks described in the text, refer to the original files: see `docs/provenance/registration-ledger.md` and
`docs/provenance/release-edits.md`.
