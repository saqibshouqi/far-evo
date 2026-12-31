# ADR 0026: FAR-Evo's policies are searched on recorded runs in sampled futures and judged on tasks the search never saw

**Status:** accepted; searches and held-out analysis done (FAR-Evo phase 3, modules M4 and M5, 23 to 24 Dec 2026). The protocol
below was written **before any search was run and before any held-out task was scored**; anything changed after that is listed
under "Changes after the first real run". The main hypothesis is **not confirmed**; see "Results".

## Context

Phase 1 recorded what happens when failed runs are resumed. Phase 2 gave every step a risk score and two cheap checks.
Phase 3 answers the proposal's main question (RQ3): **does a policy found by search, which chooses checks and recovery
together, beat the strongest simple strategy on tasks it never saw, with a lower worst-case failure rate at no more cost
or harm?** It also answers RQ4 (when does evolution pay: against other searches, against optimising checks and recovery
separately, and as the risk model gets worse).

A policy is the proposal's 15-gene chromosome (`farevo.policy`). Replaying a policy needs no model call: every step of every
run is recorded, the checks' verdicts are recorded, and what happens after a resume is recorded (twice). What is not
recorded has to be drawn, and the draws have to be honest about what is assumed.

## Decision

**What is replayed** (`farevo.simdata`, `farevo.sim`). For each of the ten tasks that have planted mistakes: its clean
successes (a run with no mistake) and every applied planted run, self-corrected or failed. A future fixes the share `f` of
runs that contain a mistake; a task's failure rate is `(1 - f)` times the clean runs' plus `f` times the planted runs', and
tasks count equally. `bug_triage` and `inventory_reorder` have no clean success, so no planted run: ten tasks, not twelve.
Natural failures (24 restarted clean runs) are not in the primary batch; the proposal reports them separately, and the
simulator has no mistake step for them. They are not evaluated here.

**One replay (Algorithm 1)** is as written in the proposal and in `farevo/sim.py`. Details that were free choices:

* A check that raises an alarm stops the run *before* the action. The step's model call was already made, so a stop before
  step `t` has used `t + 1` calls.
* The boundaries allowed after `t` steps are those with no permanent step (class P or I, study 1's blocking set) at or after
  them (`recovery.selector`'s strict reading). A resume at `t` itself is allowed.
* The recovery rule is the proposal's, with `Pr(k >= b)` taken over the steps already taken. Ties go to the earliest boundary,
  so `lambda = 0` means "go back as far as allowed" (restart).
* `r1` and `r0` (the chance a resume is rescued from at or before the mistake, and after it, without or with a memory
  refresh) are estimated on the **training tasks, repeat set 0** only and kept when a policy is scored elsewhere.
* A person who is asked resolves the case with the future's `human` chance. If no boundary is allowed (a permanent step
  is the last step) the only option is to ask.
* Fallback after a failed resume: `stop`; `restart` (from the beginning, only if no permanent step forbids it);
  `back` (resume half way further back). One fallback attempt at most. A task check that misses a failure ends the matter.
* **Cost** counts model calls: steps taken (a stop included), a second-model check and an LLM-judge reading are one call
  each, a repeated read-only call is 0.1 of a call (a re-read check pays this for each read it repeats, a memory refresh for
  each read it repeats), and a resume costs the model calls it made. **Harm** counts permanent steps taken in an attempt
  that failed: after the mistake in the first attempt, and all of a resumed attempt's own. **Human requests** are counted
  per task, not priced, and limited to **0.02 per task** (on average over futures).

**Where the replay gets its numbers** (`farevo.simdata.build_scenario`).

* A resume at a recorded point is the **recorded sample of the repeat set in use**: repeat set 0 (even repeats) for any
  search, repeat set 1 (odd repeats) for scoring a chosen policy. A resume from the beginning is a draw from the task's clean
  runs of that set (8 each). Restarts before the mistake reach the parent's own state, so they are shared by the parent and
  all its planted runs (counted once per state and repeat).
* Where nothing was recorded (about 40 % of the lookups), the **scenario's pooled rate** is drawn from: before the mistake
  (or in a clean run) the task's rate over recorded resumes from clean prefixes, after it the task's rate with or without
  refresh, each pulled towards the scenario's pooled rate by 4 pseudo-samples. This is a modelling assumption; its share
  is reported. In the data, resumes from a clean prefix pass about 60 % of the time wherever in the run they start.

**The futures** (`farevo.futures`). A Latin hypercube over: fault frequency, log-uniform 0.01 to 0.30; a second-model
check's hit rate on a harmful mistake, 0.50 to 0.95; its false-alarm rate on any other step it is run at, 0.01 to 0.10; an
LLM judge's chance of naming the mistake step exactly, 0.35 to 0.65 (study 1 measured 0.51 on 35 failures; otherwise it names
a uniformly random step among those taken); the task check's miss rate, 0 to 0.10; the chance a person resolves the case,
0.70 to 1.00. **These ranges are assumptions informed by study 1 and the proposal, not measurements**: no second-model check
or judge was run on these data. The rule and re-read checks are **not drawn**: their recorded verdicts at every step are used.
A second-model check is "bad" (raises an alarm with the hit rate) at steps from the mistake on of a planted run that fails;
anywhere else it raises one with the false-alarm rate. All policies see the same futures and the same random numbers.

**Objectives** (all minimised): the **worst-case failure rate** (CVaR 90: the mean failure rate of the worst tenth of the
futures), the mean cost, the mean harm; constraint: mean human requests per task at most 0.02. Constrained domination
ranks feasible policies first.

**Folds.** The phase-2 folds: held-out groups of 3, 3, 2 and 2 of the ten tasks (seed 4,000,037). For a held-out group the
search sees the other seven or eight tasks, their repeat set 0, and the risk model's out-of-fold scores for them
(`gbt_fold<f>` in `risk-scores.csv`). Everything is then scored on the held-out tasks with repeat set 1 and the held-out
scores, in 200 fresh futures.

**The search.** NSGA-II from pymoo with mixed variables (7 real, 8 categorical): binary tournament on rank then crowding
distance, simulated binary crossover (probability 0.9, eta 15) and polynomial mutation (eta 20) for the real genes, uniform
crossover and random reset for the categorical ones, about one gene mutated per child, generational with elitism, 100
policies. The first population is the three named simple strategies plus random policies. **Budget:** 20,000 evaluations
(200 generations) and 30 independent runs per fold; a pilot may lower either if one run is too slow, and the number
actually used is stated in the results. The 40 futures of a search are fixed for the whole search. Optuna tunes the
population size, crossover probability and mutation probability on the training tasks of each fold only (20 trials of
4,000 evaluations each, maximising hypervolume), and the tuned values are then used for that fold.

**Other searches, same budget:** random search; multi-start hill climbing on a scalarised objective with random weights;
greedy one-gene-at-a-time search from the simple strategies; and all 4^5 = 1,024 check assignments with thresholds fixed at
0 and judge-guided recovery.

**Simple strategies** (settings of the same chromosome): restart; judge-guided rollback (study 1's strategy); a second-model
check before every action that leaves a trace or cannot be undone, with judge-guided rollback; the recovery rule with no
checks (best of a 90-policy grid, chosen on the training tasks); the best fixed policy (best of a 128-policy grid, chosen on
the training tasks). **The strongest simple strategy** is the one with the lowest worst-case failure rate on the training
tasks (repeat set 1, 100 fresh futures) among those whose cost and harm do not exceed judge-guided rollback's.

**Selection rule, fixed now.** From the union of the final non-dominated sets of a fold's 30 NSGA-II runs, re-scored on the
training tasks (repeat set 1, 100 fresh futures, so not on the repeats and futures it was searched on): take the feasible
policy with the lowest worst-case failure rate whose cost and harm do not exceed judge-guided rollback's. If none is below
judge-guided rollback's worst-case failure, the chosen policy is judge-guided rollback itself (a tie).

**Main test.** On the held-out tasks, the chosen policy against the strongest simple strategy: the difference in worst-case
failure rate, pooled over the ten held-out tasks (each scored by the fold that held it out), with a 95 % interval from a
two-level bootstrap that resamples tasks and then runs within tasks (1,000 draws). **The hypothesis is confirmed only if
the upper end of that interval is below zero and cost and harm are not higher** (their intervals are reported). A tie or a
loss is reported as such. Secondary: the same against restart, judge-guided rollback and the oracle bounds; mean failure;
failure by task and by fault type.

**Comparing searches.** Hypervolume (reference point: 1.1 times the worst value of each objective over all fronts of the
fold) and IGD+ (reference front: the non-dominated union of all fronts of the fold), per run, on the training objectives;
Wilcoxon rank-sum tests of NSGA-II against each other search, Holm-corrected, with Vargha-Delaney A12. The 1,024-assignment
search is one deterministic front: it is reported as a value and as NSGA-II's win rate against it.

**Ablations** (10 independent runs per fold, each chosen and scored as above): (A1) checks optimised first, recovery
second; (A2) no learned risk model (the position-only scores); (A3) mean failure instead of worst-case failure; (A4) only
what was measured: no second-model check and no judge. **Break-even.** The chosen policies are scored on the held-out tasks
with the risk model made less accurate (a blend of its scores and the position-only scores, then a flat score), and the
advantage over the strongest simple strategy is plotted against the blend's AUC. A re-evolved version at three levels
if time allows.

**Oracle bounds** (not deployable, for RQ3's "how close to knowing where the mistake is"): rollback that knows the mistake
step; checks that stop exactly at the mistake of every run that goes on to fail, plus that rollback.

**Code checks.** A plain loop that follows Algorithm 1 step by step must give the same result as the array code on small
worlds (`tests/test_sim.py`); every chosen boundary must be allowed; a policy that never alarms and never recovers must give
the recorded failure rate; held-out tasks' outcomes must not change anything a search or `r1`/`r0` sees; a policy that
uses no judge, second model or oracle must act identically if the planted step of every run is moved.

**Details settled while writing the search and evaluation code** (23 Dec, after the protocol above and before any held-out
task was scored; recorded here so that none of them is chosen after seeing a result):

* **Random policies** (the first population of NSGA-II, random search, restarts of the other searches) draw each real gene as
  the square of a uniform number, so values near 0 (where the risk scores, the cost weight and the human threshold that
  matter live) are denser. Every search starts from the same kind of draw. Search operators work on the raw 0 to 1 genes.
* **Archive.** Each search returns the non-dominated feasible set of *everything it evaluated*, so searches are compared on
  what they found and not on how they keep a population. NSGA-II finishes its last generation but the evaluations beyond the
  budget are not counted. Every search starts with the three named simple strategies that fit its space, and the space's own
  base policy.
* **NSGA-II operators:** binary tournament on constraint violation, then rank, then crowding distance (explicit, because
  pymoo's mixed-variable mating otherwise picks parents at random); `SBX` (probability 0.9, eta 15) and polynomial mutation (eta
  20) on the seven real genes; uniform crossover (probability 0.9) and random reset on the eight categorical ones; each gene is
  mutated with probability 1/15, about one gene a child; duplicates removed. Optuna's TPE tunes the population size (40, 60,
  80, 100, 150 or 200), the crossover probability (0.5 to 1) and the per-gene mutation probability (0.02 to 0.25, log scale):
  20 trials of 4,000 evaluations per fold, one run each, scored by the hypervolume against a reference point of 1.1 times the
  worst value of each objective over the simple strategies and 300 random policies, in the fold's search world.
* **Other searches.** Hill climbing: first-improvement on a weighted sum of the three objectives (random weights, each
  objective divided by its value for the first start) with a one-gene neighbourhood, restarting after 120 steps without
  improvement; the first restarts are the simple strategies. Greedy: from the same starts, each gene in turn is set to its best
  value (every option of a categorical gene, a 9-point grid of a real gene) for the same kind of weighted sum, in a random order,
  until a sweep changes nothing. A policy that exceeds the human limit never beats one that keeps it.
* **The strongest simple strategy** is chosen on the re-scoring world, not the search world: each of the two grids' best is
  the policy with the lowest worst-case failure rate there among those within judge-guided rollback's cost and harm, and then the
  best of the five candidates. This is a stronger baseline than choosing a grid's best on the search world, and treats the
  baseline exactly as the evolved policy is treated.
* **Futures.** The 40 futures of a fold's search are the same for every run of every search of that fold, so runs are comparable;
  the 100 re-scoring futures are fresh and differ by fold; the 200 held-out futures are the same in all four folds, so the folds
  pool into one future-by-future result in which every held-out task counts equally.
* **Other searches' policies are judged too.** The policy chosen by the same rule from random search, hill climbing, the greedy
  search and the 1,024 check assignments is scored on the held-out tasks like the evolved one, so "does evolution pay" is
  answered on held-out tasks as well as by hypervolume.
* **Oracle bounds** are reported in two forms: the fixed ones in the protocol (rollback that knows the mistake step, and checks
  that stop exactly at the mistake plus that rollback, both with judge-guided rollback's other settings), and the *evolved
  policy's own settings* with the same perfect information. The first form turned out not to be an upper bound on a searched
  policy, which also uses fallbacks and people.
* **A cost-limit ladder** (not part of the main test): the same selection with the cost limit at 1.05, 1.10 and 1.25 times
  judge-guided rollback's, reported with the held-out result, because a cost limit of exactly judge-guided rollback's leaves
  little room for a check that costs a call.
* **Ablations.** A1 spends 10,000 evaluations on the checks and thresholds (recovery as judge-guided rollback), takes the
  best of that front (lowest worst-case failure within judge-guided rollback's cost and harm, on the search world), pins it and
  spends 10,000 on the recovery genes. A2 uses the position-only scores for the search, the re-scoring and the held-out replay.
  A3 minimises the mean failure rate and is then chosen by the worst-case rule. A4 allows the rule and re-read checks only, and
  the risk model as the only estimator. All four use the fold's tuned NSGA-II settings and are compared with the main test's
  strongest simple strategy and with the evolved policy.
* **Indicators.** Hypervolume uses the reference point of 1.1 times the worst value of each objective over all fronts of the fold
  (the four searches' runs and the 1,024-assignment front). IGD+ is computed on objectives scaled to 0 to 1 by the reference
  front's ideal and worst values. The 12 tests of NSGA-II against another search (3 searches times 4 folds) are corrected
  together, separately for hypervolume and for IGD+.
* **Bootstrap.** 1,000 draws; tasks are drawn with replacement, then within each drawn task the clean and the planted runs are
  drawn with replacement separately; the same draws are used for every policy, so differences are paired; a 95 % percentile
  interval. "Confirmed" needs the upper end of the interval of the worst-case failure difference below zero and the *point
  estimates* of the cost and harm differences at or below zero (their intervals are reported).
* **A worse risk model.** The held-out scores are replaced by blends of the risk model's and position's (75 : 25, 50 : 50,
  25 : 75, 0 : 100) and by a flat score of 0.11; the chosen policies and the strongest simple strategy are replayed on them
  unchanged. The re-evolved version at three levels is **not done**.
* **Not done:** the natural-failure analysis, the live check on the model server, genetic feature selection, surrogate
  outcome models and the other optional searches of the proposal.

## What had been seen before writing this

* **Structure only, no policy scores:** 141 of the 154 planted failures have restarts; every step of every restart is
  recorded twice; resumes from before the mistake pass about 60 %, after it about 15 % (25 % with a refresh); in 114 of the
  154 planted failures a permanent step stands at or after the mistake, so from the end of the run no boundary at or before the
  mistake is allowed; every clean success and every self-corrected planted run contains a permanent step.
* **One smoke test of the simulator on the training tasks of fold 1** (repeat set 0, 40 futures), to find bugs and time it.
  It showed restart and judge-guided rollback at about the same worst-case failure (0.10), a second-model check before every
  permanent action worse (0.15: its false alarms stop runs that would have passed), the oracle rollback only a little better
  (0.09), and the oracle checks half as many failures (0.05). No search had been run, and no held-out task and no repeat
  set 1 had been scored.

* **A pilot of every search on fold 1's training world** (repeat set 0, the 40 futures of the search, seed 1, 20,000 evaluations
  each), run after the code was written and before the real campaign, to time the searches and see that they work. It showed:
  one search run takes about 37 s (so prediction 6 is likely to hold, and the full budget is affordable); NSGA-II's hypervolume
  (0.0937) was ahead of hill climbing's (0.0916), the greedy search's (0.0852), random search's (0.0846) and the 1,024 check
  assignments' (0.0628), but the lowest worst-case failure rate any search found on that training world was about the same for
  NSGA-II, hill climbing and random search (0.033 to 0.035, against 0.099 for judge-guided rollback); and **the lowest-failure
  policies cost more than judge-guided rollback (13.4 against 12.7 model calls) and used second-model checks before two
  classes of action**. That last point suggests that predictions 2 may fail and that the main test's cost limit (judge-guided
  rollback's cost) will be binding. Nothing was scored on repeat set 1 or on a held-out task, and nothing was changed in the
  protocol because of the pilot.

## Predictions, stated so that the results cannot be explained after the fact

1. NSGA-II reaches a larger hypervolume than random search, hill climbing and the greedy search on every fold.
2. The chosen policies check little: mostly re-read or rule checks before actions that leave a trace or cannot be undone,
   gated by the risk score; rarely a second-model check (its assumed false alarms are costly).
3. Held-out, the chosen policy has a lower worst-case failure rate than the strongest simple strategy in the point estimate
   (relative reduction of 10 to 40 %), but the 95 % interval **includes zero**: with ten tasks the main hypothesis is
   **not confirmed** at that level (registered probability: 55 %).
4. Policy A4 (only what was measured) gets at least half of the full search's gain over the strongest simple strategy.
5. The advantage disappears when the risk model is as informative as position alone.
6. One 20,000-evaluation NSGA-II run takes under three minutes on this laptop.

## Results

Full tables: [results/phase3/policy-report.md](../../results/phase3/policy-report.md) (written by `farevo policies`, code
`feaa919e4cacecce`), the numbers in `policy-results.json`, and the exploratory follow-ups in
`results/phase3/exploratory-followups.md` (`scripts/phase3_followups.py`). Everything below is copied from them.

**What ran.** The campaign started on 23 Dec at 21:38 on a laptop (code `a714ae27c37cef8e`): Optuna tuned NSGA-II on
each fold (12 minutes), then 644 searches of 20,000 evaluations ran on 10 workers: 30 runs each of NSGA-II, random search, hill
climbing and greedy search per fold, the 1,024 check assignments once per fold, and 10 runs of each ablation per fold. All 644
finished; none failed or was repeated. The laptop went into Windows standby for about six hours in total (23:32 to 02:48, about
03:07 to 05:00, and about 54 minutes before 07:12; a keep-awake request started at 05:01 did not prevent the third), which
froze the workers. Nothing was lost, but the campaign took 9 hours 49 minutes on the clock (21:38 to 07:28) for about 3.8 hours
of work, its "minutes left" estimates were wrong, and 30 run times (the A1 and A2 runs of fold 2 and the greedy runs of fold 4)
are inflated by up to 3.1 hours. The other 614 runs took
a median of 171 s each with ten at once (one search alone took about 37 s in the pilot); together 34 hours of one worker, 3.4
hours of work on ten.

**The main test (pre-registered): not confirmed.** Held-out tasks, ten tasks each scored by the fold that never saw it, 1,000
bootstrap draws:

| | evolved policy | strongest simple strategy | difference (95% interval) |
|---|---|---|---|
| worst-case failure rate | 8.5% | 10.5% | -0.019 (-0.050 to +0.054) |
| mean failure rate | 4.4% | 3.5% | +0.009 (-0.017 to +0.053) |
| cost (model calls per run) | 12.58 | 11.96 | +0.63 (+0.04 to +1.37) |
| harm (permanent steps in failed attempts) | 0.082 | 0.059 | +0.023 (+0.001 to +0.055) |
| people asked per task (limit 0.02) | 0.036 | 0.000 | |

The point estimate is the predicted kind of gain (18% lower worst-case failure) and the interval includes zero, as prediction 3
said. The test needs the upper end below zero **and** cost and harm not higher; both are higher, and their intervals lie above
zero. On the training tasks every chosen policy kept to the 0.02 people limit (0.0197 to 0.0200); on the held-out tasks the evolved
policies asked 0.011, 0.031, 0.086 and 0.030 times per task (folds 1 to 4).

**What lies behind it.**

* **Better on eight of ten held-out tasks and on every kind of mistake, much worse on two.** Worst-case failure, evolved against
  strongest simple: order_fulfilment 3.4% against 7.9%, lab_protocol 3.6% against 9.0%, data_cleanup 13.4% against 19.1%,
  incident_response 12.9 against 15.0, research_digest 5.7 against 8.1, travel_booking 6.7 against 9.2, grade_book 10.6 against
  11.8, meeting_scheduler 4.0 against 4.8; but **library_fines 40.8% against 13.9% and expense_report 17.7% against 7.6%**. Of the
  planted runs, the evolved policy fails 20% (M1), 32% (M2), 10% (P1), 23% (R1) and 23% (T1), against 62%, 54%, 14%, 45% and 39%.
* **One check explains each big loss.** Taking out each check of each evolved policy on its own and replaying the held-out
  tasks (`policyeval.check_removal`): the re-read check before writes that a counter-action can undo (fold 3, risk at least 0.10)
  moves library_fines from 40.8% to 12.6% (cost 13.15 to 9.27); the second-model check before actions that leave a trace (fold 4,
  risk at least 0.10) moves expense_report from 17.7% to 3.1% (cost 13.21 to 11.53); the second-model check before reads (fold 2,
  risk at least 0.28) moves data_cleanup from 13.4% to 5.0%. Of the 41 pairs of a check and a held-out task, 8 do better without
  the check and 1 worse. A check that pays on average on the training tasks raises many alarms on a task with many actions of that
  class.
* **The evolved recovery rule carries the gain; the evolved checks lose part of it.** Crossing the two with the strongest simple
  strategy's (held-out, worst-case failure, cost): simple recovery plus the evolved checks 12.4%, 12.73 (+0.020, interval -0.003
  to +0.091); **the evolved recovery rule with no checks 6.3%, 11.94 (-0.042, interval -0.070 to -0.016)**; both together 8.5%,
  12.58.
* **NSGA-II found the best fronts, and its chosen policy generalised worst.** NSGA-II's median hypervolume is the largest of the
  four searches on every fold (A12 of at least 0.97 against each other search, Holm-corrected p at most 3.6e-10; for IGD+ A12 at
  least 0.93, p at most 1.0e-8), and it beats the 1,024 check assignments in every run. On the training tasks its chosen policy
  has the lowest worst-case failure of the four in 4 of 4 folds; held out, in 0 of 4:

  | search | worst-case failure on the training tasks, folds 1 to 4 | held out, pooled | against the strongest simple strategy |
  |---|---|---|---|
  | NSGA-II | 5.0, 3.0, 5.0, 6.0% | 8.5% | -0.019 (-0.050 to +0.054) |
  | random search | 5.9, 3.3, 6.0, 6.6% | 6.1% | -0.044 (-0.071 to -0.019) |
  | hill climbing | 5.5, 3.5, 5.3, 6.1% | 6.8% | -0.037 (-0.058 to +0.003) |
  | greedy | 6.1, 4.3, 5.7, 7.0% | 7.4% | -0.030 (-0.056 to +0.021) |
  | strongest simple strategy | 9.9, 9.3, 10.1, 10.7% | 10.5% | |

  On the training tasks NSGA-II's policy is lower than each other search's by 0.1 to 1.3 points in every fold; pooled over the
  held-out tasks it is higher than each of them, by 1.1 to 2.4 points (NSGA-II minus random search +0.024, interval -0.002 to
  +0.094). The interval of random search's policy against the strongest simple strategy excludes zero, but it is one of more than
  a dozen comparisons with the strongest simple strategy that were looked at after the held-out result was seen, so it is **not** a
  confirmation of anything.
* **Ablations** (10 runs per fold, each pooled, against the strongest simple strategy): A1 checks first then recovery 7.1%
  (-0.033, interval -0.064 to -0.001); A2 no learned risk model 7.2% (-0.032, -0.073 to +0.043); A3 mean failure 8.2% (-0.022,
  -0.054 to +0.048); **A4 only what was measured 12.5% (+0.020, -0.039 to +0.150)**. Against the full evolved policy A2 is lower by
  0.013 (interval -0.041 to -0.002) and A3 by 0.003 (-0.026 to -0.000).
* **Headroom** (not deployable): the evolved policy knowing the mistake step 6.3%, and knowing it and stopping exactly there 3.3%;
  oracle rollback alone 9.5% and oracle checks with rollback 4.4%. The evolved policy closes about a third of the gap between the
  strongest simple strategy and 4.4%.
* **A worse risk model.** With the chosen policies kept as they are, the held-out difference is -0.019 with the risk model (AUC
  0.768), -0.015, -0.014 and -0.018 at blends of 75, 50 and 25% model, **-0.019 with position alone (AUC 0.642)**, and +0.010 with
  no information (AUC 0.500).
* **A looser cost limit** (reported, not used for the test): 1.05, 1.10 and 1.25 times judge-guided rollback's cost give worst-case
  failure 6.0%, 5.9% and 5.9% (difference -0.044 to -0.046, interval upper end +0.019) at 13.9 to 14.0 model calls, about 17% more
  than the strongest simple strategy's 11.96.
* **It depends on how often mistakes happen** (exploratory): evolved minus strongest simple, in the lowest, middle and highest
  third of the futures for the share of runs that contain a mistake: +0.041 (1 to 3%), +0.022 (3 to 10%), -0.022 (10 to 30%).
  The thirds of the second-model hit rate (0.50 to 0.95), its false-alarm rate, the judge's accuracy and the chance a person
  resolves the case (0.70 to 1.00) all stay between -0.010 and -0.029.

**Exploratory follow-ups** (`scripts/phase3_followups.py`, written after the held-out result was seen; one bootstrap each,
uncorrected, with its own seed, so read the intervals as a guide):

* **The whole gain comes from asking people.** For all four searches, with the checks removed the policy keeps its gain (NSGA-II
  6.3%, random 6.1%, hill climbing 5.9%, greedy 6.4%; the LLM judge is not needed: 6.5%, 6.2%, 6.4%, 7.2% without it), and with
  nobody asked it falls back to the strongest simple strategy (10.7%, 10.3%, 10.2%, 10.6%; differences -0.003 to +0.005, intervals
  within -0.013 to +0.016). The evolved recovery rules ask a person when the chance of rescue is below a threshold of 0.16 to 0.18
  (0.184, 0.163, 0.164 and 0.160 on the four folds), which comes to 0.018 to 0.020 people per task, inside the limit.
  **This rests on an assumption**: a person who is asked resolves the case 70 to 100% of the time. Nothing in the data
  measures it.
* **The pre-registered simple strategies cannot ask people, which is unfair to them.** Their grids leave the human threshold at 0.
  Crossing the same grids with seven thresholds and choosing by the evolved policy's own rule (on the training tasks, within the
  0.02 limit) gives a simple strategy that may also ask people: **8.0% worst-case failure** (-0.025 against the one that never
  asks, interval -0.059 to -0.001), about 60% of the gap to the evolved recovery rule. The evolved recovery rule with no checks is
  still lower than it (6.3%, -0.017, interval -0.030 to -0.004); the evolved policy as chosen is not (8.5%, +0.006, interval
  -0.018 to +0.073).

**The six predictions.**

| # | prediction | what happened | |
|---|---|---|---|
| 1 | NSGA-II has the larger hypervolume on every fold | highest median hypervolume on 4 of 4 folds | held |
| 2 | the chosen policies check little and rarely use a second model | 16 of 20 check slots hold a check; 2 of the 16 checks are second-model (12%) | partly held: the second model is rare, checking is not little |
| 3 | held out 10 to 40% lower, interval includes zero (registered probability that the hypothesis is not confirmed: 55%) | 18% lower, interval -0.050 to +0.054; not confirmed | held |
| 4 | A4 gets at least half of the full search's gain | A4 gets -106% of it (it is worse than the strongest simple strategy) | did not hold |
| 5 | the advantage disappears at position-only risk quality | -0.019 with the model and -0.019 with position alone (-0.032 when the policy is evolved on position-only scores, A2) | did not hold (the first scoring rule would have said "held"; see the changes) |
| 6 | one 20,000-evaluation run takes under three minutes | median 178 s with ten searches sharing the laptop (about 37 s alone in the pilot) | held |

Predictions 4 and 5 were both about leaning on the unmeasured or the learned parts, and they failed for other reasons than were expected: A4's checks fail on unseen tasks like the others, and the gain was never in the risk model but in asking people.

**What this rests on.** The second-model hit and false-alarm rates, the judge's accuracy, the task check's miss rate and the
people's success rate are assumed (ranges above), not measured. The recorded share of the lookups is 48 to 67% (the rest use
pooled rates). Ten tasks whose planted runs share parent runs (the 141 failures come from 67 parents) make the intervals wide.
The checks' behaviour is task specific, which the training tasks could not teach. Natural failures are not analysed, there is
one model on twelve synthetic tasks, and the live check on the model server has not been done.

## Changes after the first real run

Nothing in the protocol above, the selection rule, the main test, the seeds, the budgets or the bootstrap was changed. What
changed, and when relative to what had been seen:

1. **The scorecard's rules for predictions 2 and 5** (after the first held-out result). The first rules were: prediction 2 held if
   second-model checks were at most 25% of the chosen policies' check slots (all 20, empty ones included); prediction 5 held if the
   interval of the position-only difference included zero. On the real numbers the first said "held" (10% of the slots) although 16
   of 20 slots hold a check, and the second said "held" only because the main interval includes zero at every blend, the full
   model's own included (the point estimate is -0.019 with and without the model). Both would have been technically true and
   misleading, so they were rewritten: prediction 2 holds if at most half the slots hold a check and at most a quarter of the checks
   are second-model checks, and partly if only one of the two is true; prediction 5 holds if the position-only difference is no
   longer an advantage or is at most half the full model's. `tests/test_scorecard.py` pins both. Every other number of the first run
   was reproduced exactly by the final run (the 39 differences in the results file are the new keys, the code hash, and the wording
   and verdict of predictions 2, 5 and 6).
2. **Analyses added after the first held-out result was seen**, all descriptive and none used to choose anything: the other
   searches' policies against the strongest simple strategy and the training-against-held-out table; the crossing of checks and
   recovery rule; the one-check-at-a-time diagnosis (a scratch run found the two big losses first, then the same was written into
   `policyeval.check_removal` so that it is reproducible); the two follow-ups in `scripts/phase3_followups.py`.
3. **The assumption-sensitivity table** ("does the answer depend on what was assumed?") was written during the search, before any
   held-out scoring, but it was not in the protocol.
4. **Code that ran what.** The searches ran on code `a714ae27c37cef8e`; the analysis on `feaa919e4cacecce` (both are in
   `policy-results.json`). Only `policyeval.py` and `policyreport.py` differ between the two, and the searches do not import
   them (the per-file hashes at launch and the first run's results file are kept in `results/phase3/provenance/`). A first
   analysis run (code `c63ac77716b337ae`) and a second that was stopped were replaced by the final one.
5. **A fairness gap that only showed in the results:** the simple strategies cannot ask people (see the follow-ups). It was a choice made in
   the protocol; the main test is unchanged, and the fairer baseline is reported next to it.

## Consequences

* Results depend on the assumed second-model, judge and people rates; A4, the oracle bounds and the follow-ups show how much.
  The report states the assumption next to every number that uses it. The gain that is left rests on the assumption that a
  person who is asked resolves the case 70 to 100% of the time.
* The result is a negative one for the pre-registered hypothesis, and phase 4 (dashboard, write-up) should lead with that:
  **not confirmed**, then what is solid (NSGA-II finds the best fronts on every fold; the evolved recovery rule helps on
  unseen tasks while the evolved checks do not; two checks explain the two big losses) and what is not (the people
  assumption, ten tasks, the exploratory comparisons).
* Phase 4 (dashboard, write-up, live check) reads `policy-results.json`, the fronts and the chosen policies' plain-words text.
* A live check of the chosen policy needs the model server, which the Kaggle quota did not allow before 26 Dec:
  not part of this phase. It is also where the assumed second-model, judge and people rates could first be measured.
* If this work goes on, the experiments the results point to are: give the simple strategies the same access to people;
  choose checks on more tasks, or with a per-task false-alarm rate, so that one check cannot fail on a task it never saw;
  and measure the assumed rates. None of them is done here.

## Note on this copy

This is the copy of the record that ships with the code. Compared with the file as it was written on the dates above, it differs in three
ways only: wording that named people or accounts, the time zone of the sessions (where one is named it is now UTC+5:30), or how the work
was organised; file paths (the `evo/` prefix is gone, and the first study's package lives in `testbed/`, as a subset: see
`testbed/README.md`); and this note. No number, hash, rule, prediction or verdict was changed. The recorded-runs databases and the
search-run folders are not in the repository; `data/STORES.md` lists them with their SHA-256 values. Hash values of the original files, and
the prefix checks described in the text, refer to the original files: see `docs/provenance/registration-ledger.md` and
`docs/provenance/release-edits.md`.
