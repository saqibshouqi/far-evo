# FAR-Evo phase 3: does a searched policy beat the simple strategies on tasks it never saw?

Code `feaa919e4cacecce` (the searches ran on `a714ae27c37cef8e`). Search budget: 20,000 evaluations a run, 30 runs per search per fold, 10 runs per ablation per fold, 4 folds. The protocol (ADR 0026) was written before any search was run and before any held-out task was scored; only the main test below was set up as a test, every other comparison is descriptive, and what was changed after the first real run is listed in the ADR.

## The answer

On the ten tasks that have planted mistakes, each scored by the policy that never saw it, the pre-registered test is **not confirmed**.

|  | evolved policy | strongest simple strategy | difference (95% interval) |
|---|---|---|---|
| worst-case failure rate | 8.5% | 10.5% | -0.019 (-0.050 to +0.054) |
| mean failure rate | 4.4% | 3.5% | +0.009 (-0.017 to +0.053) |
| cost (model calls per run) | 12.58 | 11.96 | +0.63 (+0.04 to +1.37) |
| harm (permanent steps in failed attempts) | 0.082 | 0.059 | +0.023 (+0.001 to +0.055) |
| people asked (per task) | 0.036 | 0.000 |  |

The evolved policy's worst-case failure rate is 18.2% lower than the strongest simple strategy's. The test needs the upper end of the interval to be below zero, with cost and harm not higher: the upper end is +0.054, the cost difference +0.63 and the harm difference +0.023. For orientation, judge-guided rollback (study 1's strategy) has a worst-case failure rate of 10.3% and restarting 10.1%.

*Worst-case failure rate* is the mean failure rate in the worst tenth of the sampled futures (futures differ in how often mistakes happen and how well the checks work). Every number that depends on an assumed check or judge rate is marked in the last section.

## The folds, one by one

| fold | held-out tasks | candidates | the search | strongest simple strategy | evolved (held out) | simple (held out) |
|---|---|---|---|---|---|---|
| 1 | incident_response, research_digest, travel_booking | 6771 | found one | recovery rule with no checks | 8.4% | 10.7% |
| 2 | data_cleanup, grade_book, order_fulfilment | 7050 | found one | best fixed policy | 7.3% | 12.6% |
| 3 | library_fines, meeting_scheduler | 8696 | found one | judge rollback | 21.2% | 9.3% |
| 4 | expense_report, lab_protocol | 8228 | found one | judge rollback | 9.2% | 8.2% |

### The chosen policies in plain words

**Fold 1** (judged on incident_response, research_digest, travel_booking):

- Before reads: a rule check when the risk is at least 0.92.
- Before writes that a snapshot can undo: a rule check when the risk is at least 0.68.
- Before writes that a counter-action can undo: a rule check when the risk is at least 0.04.
- Before actions that leave a trace: a rule check when the risk is at least 0.03.
- Before actions that cannot be undone: no check.
- After a stop or a failure: go back to the best allowed step, using the risk model to say where the mistake was (cost weight 0.45), do not refresh the agent's memory first.
- Ask a person when the chance of rescue is below 0.18.
- If the resumed run fails too: go half way further back.

**Fold 2** (judged on data_cleanup, grade_book, order_fulfilment):

- Before reads: a second-model check when the risk is at least 0.28.
- Before writes that a snapshot can undo: a rule check when the risk is at least 0.36.
- Before writes that a counter-action can undo: a rule check when the risk is at least 0.94.
- Before actions that leave a trace: a rule check when the risk is at least 0.03.
- Before actions that cannot be undone: a re-read check when the risk is at least 1.00.
- After a stop or a failure: go back to the best allowed step, using the risk model to say where the mistake was (cost weight 0.50), do not refresh the agent's memory first.
- Ask a person when the chance of rescue is below 0.16.
- If the resumed run fails too: stop.

**Fold 3** (judged on library_fines, meeting_scheduler):

- Before reads: a re-read check when the risk is at least 0.83.
- Before writes that a snapshot can undo: no check.
- Before writes that a counter-action can undo: a re-read check when the risk is at least 0.10.
- Before actions that leave a trace: a rule check when the risk is at least 0.16.
- Before actions that cannot be undone: no check.
- After a stop or a failure: go back to the best allowed step, using the risk model and an LLM judge together to say where the mistake was (cost weight 0.41), do not refresh the agent's memory first.
- Ask a person when the chance of rescue is below 0.16.
- If the resumed run fails too: stop.

**Fold 4** (judged on expense_report, lab_protocol):

- Before reads: a rule check when the risk is at least 0.41.
- Before writes that a snapshot can undo: a re-read check when the risk is at least 0.44.
- Before writes that a counter-action can undo: a rule check when the risk is at least 0.11.
- Before actions that leave a trace: a second-model check when the risk is at least 0.10.
- Before actions that cannot be undone: no check.
- After a stop or a failure: go back to the best allowed step, using the risk model and an LLM judge together to say where the mistake was (cost weight 0.53), do not refresh the agent's memory first.
- Ask a person when the chance of rescue is below 0.16.
- If the resumed run fails too: go half way further back.

## How the searches compare

Median hypervolume of the final front (larger is better; one column per fold, last column: time per run):

| search | fold 1 | fold 2 | fold 3 | fold 4 | time |
|---|---|---|---|---|---|
| NSGA-II | 0.4732 | 0.1007 | 0.4702 | 0.1968 | 175 s |
| random search | 0.4448 | 0.0925 | 0.4214 | 0.1799 | 191 s |
| hill climbing | 0.4540 | 0.0959 | 0.4274 | 0.1868 | 201 s |
| greedy one gene at a time | 0.4433 | 0.0961 | 0.4170 | 0.1850 | 216 s |
| all 1,024 check assignments | 0.3563 | 0.0553 | 0.3352 | 0.1207 | - |

NSGA-II against each other search: the chance an NSGA-II run is better than a run of the other search (A12; 0.5 is no difference) and the Holm-corrected rank-sum p-value, for hypervolume and for IGD+.

| fold | against | A12 (hypervolume) | p | A12 (IGD+) | p |
|---|---|---|---|---|---|
| 1 | random search | 1.00 | 3.62e-10 | 1.00 | 3.62e-10 |
| 1 | hill climbing | 0.99 | 3.62e-10 | 0.96 | 3.52e-09 |
| 1 | greedy one gene at a time | 1.00 | 3.62e-10 | 0.99 | 3.62e-10 |
| 2 | random search | 1.00 | 3.62e-10 | 1.00 | 3.62e-10 |
| 2 | hill climbing | 1.00 | 3.62e-10 | 1.00 | 3.62e-10 |
| 2 | greedy one gene at a time | 1.00 | 3.62e-10 | 1.00 | 3.62e-10 |
| 3 | random search | 1.00 | 3.62e-10 | 0.93 | 1.01e-08 |
| 3 | hill climbing | 0.97 | 3.62e-10 | 0.96 | 3.52e-09 |
| 3 | greedy one gene at a time | 1.00 | 3.62e-10 | 0.99 | 3.62e-10 |
| 4 | random search | 1.00 | 3.62e-10 | 1.00 | 3.62e-10 |
| 4 | hill climbing | 0.99 | 3.62e-10 | 0.99 | 3.62e-10 |
| 4 | greedy one gene at a time | 1.00 | 3.62e-10 | 1.00 | 3.62e-10 |

Share of NSGA-II runs whose hypervolume beats the 1,024-assignment search (a single deterministic front):

| fold | NSGA-II wins | its front size |
|---|---|---|
| 1 | 100% | 2 |
| 2 | 100% | 4 |
| 3 | 100% | 2 |
| 4 | 100% | 3 |

## Do better fronts give better policies on unseen tasks?

Each search's own policy, chosen by the same rule (the lowest worst-case failure rate on fresh futures of the training tasks, among the policies that cost no more than judge-guided rollback). Each cell: worst-case failure rate on the training tasks, then on the held-out tasks of that fold.

| search | fold 1: training -> held out | fold 2: training -> held out | fold 3: training -> held out | fold 4: training -> held out | held out, pooled | against the strongest simple strategy | NSGA-II minus this search | cost |
|---|---|---|---|---|---|---|---|---|
| NSGA-II | 5.0% -> 8.4% | 3.0% -> 7.3% | 5.0% -> 21.2% | 6.0% -> 9.2% | 8.5% | -0.019 (-0.050 to +0.054) |  | 12.58 |
| random search | 5.9% -> 7.2% | 3.3% -> 6.1% | 6.0% -> 6.2% | 6.6% -> 4.9% | 6.1% | -0.044 (-0.071 to -0.019) | +0.024 (-0.002 to +0.094) | 11.94 |
| hill climbing | 5.5% -> 7.8% | 3.5% -> 7.3% | 5.3% -> 12.9% | 6.1% -> 3.9% | 6.8% | -0.037 (-0.058 to +0.003) | +0.018 (-0.000 to +0.060) | 12.63 |
| greedy one gene at a time | 6.1% -> 8.4% | 4.3% -> 5.8% | 5.7% -> 12.8% | 7.0% -> 12.2% | 7.4% | -0.030 (-0.056 to +0.021) | +0.011 (-0.019 to +0.055) | 12.64 |
| all 1,024 check assignments | 10.3% -> 10.1% | 9.2% -> 27.3% | 10.1% -> 9.3% | 10.7% -> 8.2% | 14.0% | +0.036 (-0.005 to +0.147) | -0.055 (-0.175 to +0.029) | 12.52 |
| strongest simple strategy | 9.9% -> 10.7% | 9.3% -> 12.6% | 10.1% -> 9.3% | 10.7% -> 8.2% | 10.5% |  |  | 11.96 |

On the training tasks NSGA-II's policy has the lowest worst-case failure rate of the four searches in 4 of 4 folds; on the held-out tasks it has the lowest in 0 of 4 folds, and pooled the lowest is random search's. NSGA-II's lead on the training tasks did not carry over to the held-out tasks. The differences between the searches' held-out results are small next to their intervals, so this says what happened in this experiment, not that one search is better.

## Does searching checks and recovery together matter? The ablations

| variant | worst-case failure | cost | against the strongest simple strategy | against the full evolved policy |
|---|---|---|---|---|
| A1: checks first, recovery second | 7.1% | 12.03 | -0.033 (-0.064 to -0.001) | -0.014 (-0.086 to +0.019) |
| A2: no learned risk model (position only) | 7.2% | 12.31 | -0.032 (-0.073 to +0.043) | -0.013 (-0.041 to -0.002) |
| A3: mean failure instead of worst-case failure | 8.2% | 12.45 | -0.022 (-0.054 to +0.048) | -0.003 (-0.026 to -0.000) |
| A4: only what was measured (no second model, no judge) | 12.5% | 13.30 | +0.020 (-0.039 to +0.150) | +0.039 (-0.036 to +0.171) |

## How close to knowing where the mistake is?

| policy | worst-case failure | cost | harm |
|---|---|---|---|
| evolved | 8.5% | 12.58 | 0.082 |
| evolved, knowing the mistake step | 6.3% | 12.45 | 0.096 |
| evolved, checks and rollback both know | 3.3% | 11.86 | 0.023 |
| oracle rollback | 9.5% | 11.91 | 0.058 |
| oracle checks and rollback | 4.4% | 11.81 | 0.021 |

The oracle rows are not deployable: they know the mistake step (and, in the last two, stop exactly there).

## Where does the gain come from: the checks or the recovery rule? (exploratory)

Not part of the protocol. The evolved policy is a set of checks plus a recovery rule (which step to go back to, when to ask a person, what to do when the resumed run fails too). Crossing the evolved checks and the evolved recovery rule with the strongest simple strategy's, on the held-out tasks:

| policy | worst-case failure | mean failure | cost | harm | against the strongest simple strategy |
|---|---|---|---|---|---|
| strongest simple strategy (its recovery rule, no checks) | 10.5% | 3.5% | 11.96 | 0.059 |  |
| its recovery rule plus the evolved checks | 12.4% | 6.3% | 12.73 | 0.083 | +0.020 (-0.003 to +0.091) |
| evolved recovery rule, no checks | 6.3% | 2.1% | 11.94 | 0.063 | -0.042 (-0.070 to -0.016) |
| evolved checks and evolved recovery rule | 8.5% | 4.4% | 12.58 | 0.082 | -0.019 (-0.050 to +0.054) |

### Which checks matter on which held-out task?

Each check of each evolved policy was taken out on its own and the fold's held-out tasks were replayed: of the 41 pairs of a check and a held-out task, 8 have a lower worst-case failure rate without the check and 1 a higher one. The pairs that move by two points or more:

| fold | held-out task | check | worst-case failure with -> without it | cost with -> without it |
|---|---|---|---|---|
| 3 | library_fines | a re-read check before writes that a counter-action can undo when the risk is at least 0.10 | 40.8% -> 12.6% | 13.15 -> 9.27 |
| 4 | expense_report | a second-model check before actions that leave a trace when the risk is at least 0.10 | 17.7% -> 3.1% | 13.21 -> 11.53 |
| 2 | data_cleanup | a second-model check before reads when the risk is at least 0.28 | 13.4% -> 5.0% | 14.90 -> 14.34 |

## What if the risk model were worse?

The chosen policies are kept as they are and the held-out tasks' risk scores are blended with position alone (AUC is of the scores on the held-out planted runs):

| scores | AUC | evolved | strongest simple | difference (95% interval) |
|---|---|---|---|---|
| the risk model | 0.768 | 8.5% | 10.5% | -0.019 (-0.055 to +0.056) |
| 75% model, 25% position | 0.773 | 9.0% | 10.5% | -0.015 (-0.050 to +0.058) |
| half model, half position | 0.770 | 9.1% | 10.5% | -0.014 (-0.050 to +0.059) |
| 25% model, 75% position | 0.751 | 8.7% | 10.5% | -0.018 (-0.059 to +0.056) |
| position alone | 0.642 | 8.6% | 10.5% | -0.019 (-0.061 to +0.053) |
| no information (flat score) | 0.500 | 11.6% | 10.6% | +0.010 (-0.010 to +0.065) |

## A looser cost limit

The main test limits the chosen policy's cost to judge-guided rollback's. A sensitivity analysis, reported but not used for the test:

| cost limit | worst-case failure | cost | against the strongest simple strategy |
|---|---|---|---|
| cost up to 1.00 x (the main test) | 8.5% | 12.58 | -0.019 (-0.050 to +0.054) |
| cost up to 1.05 x judge-guided rollback's | 6.0% | 13.99 | -0.044 (-0.063 to +0.019) |
| cost up to 1.10 x judge-guided rollback's | 5.9% | 13.92 | -0.046 (-0.065 to +0.019) |
| cost up to 1.25 x judge-guided rollback's | 5.9% | 13.92 | -0.046 (-0.065 to +0.019) |

## By task and by kind of mistake

| held-out task | evolved | strongest simple | judge-guided rollback | restart |
|---|---|---|---|---|
| incident_response | 12.9% | 15.0% | 14.8% | 13.6% |
| research_digest | 5.7% | 8.1% | 7.4% | 7.4% |
| travel_booking | 6.7% | 9.2% | 8.3% | 7.0% |
| data_cleanup | 13.4% | 19.1% | 19.1% | 19.1% |
| grade_book | 10.6% | 11.8% | 11.8% | 13.8% |
| order_fulfilment | 3.4% | 7.9% | 7.9% | 7.9% |
| library_fines | 40.8% | 13.9% | 13.9% | 13.9% |
| meeting_scheduler | 4.0% | 4.8% | 4.8% | 3.5% |
| expense_report | 17.7% | 7.6% | 7.6% | 7.6% |
| lab_protocol | 3.6% | 9.0% | 9.0% | 8.2% |

Failure rate of the planted runs of each fault code (given that a mistake was planted):

| fault code | runs | evolved | strongest simple | judge-guided rollback |
|---|---|---|---|---|
| M1 | 37 | 20.0% | 62.3% | 59.6% |
| M2 | 81 | 32.1% | 53.7% | 51.8% |
| P1 | 81 | 10.2% | 14.2% | 14.2% |
| R1 | 59 | 22.7% | 45.3% | 45.3% |
| T1 | 61 | 22.7% | 38.8% | 38.3% |

## Does the answer depend on what was assumed? (exploratory)

Not part of the protocol. The 200 held-out futures are split into the lowest, middle and highest third of each assumed or sampled quantity; each cell is the worst-case failure rate of the evolved policy minus the strongest simple strategy's in that third of the futures (negative: the evolved policy is better). Point estimates only.

| quantity | lowest third (range) | middle third | highest third |
|---|---|---|---|
| how often a second-model check catches a harmful step | -0.021 (0.50 to 0.65) | -0.019 (0.65 to 0.80) | -0.017 (0.80 to 0.95) |
| how often a second-model check raises a false alarm | -0.029 (0.01 to 0.04) | -0.015 (0.04 to 0.07) | -0.014 (0.07 to 0.10) |
| how often the LLM judge names the mistake step exactly | -0.010 (0.35 to 0.45) | -0.020 (0.45 to 0.55) | -0.021 (0.55 to 0.65) |
| how often a person who is asked resolves the case | -0.017 (0.70 to 0.80) | -0.011 (0.80 to 0.90) | -0.027 (0.90 to 1.00) |
| the share of runs that contain a mistake | +0.041 (0.01 to 0.03) | +0.022 (0.03 to 0.10) | -0.022 (0.10 to 0.30) |

## The predictions made in advance

| # | prediction | what happened |  |
|---|---|---|---|
| 1 | NSGA-II reaches a larger hypervolume than random search, hill climbing and the greedy search on every fold | NSGA-II had the highest median hypervolume on 4 of 4 folds | held |
| 2 | the chosen policies check little and rarely use a second model | 16 of 20 check slots hold a check, 2 of them a second-model check (12% of the checks) | partly held |
| 3 | held out, a 10 to 40% lower worst-case failure rate than the strongest simple strategy, with an interval that includes zero | 18% lower (interval -0.050 to +0.054); includes zero | held |
| 4 | A4 (only what was measured) gets at least half of the full search's gain | A4 gets -106% of the full search's gain | did not hold |
| 5 | the advantage disappears when the risk model is as informative as position alone | difference to the strongest simple strategy -0.019 with the risk model and -0.019 with position-only scores on the held-out tasks; -0.032 when the policy is evolved on position-only scores (A2) | did not hold |
| 6 | one 20,000-evaluation NSGA-II run takes under three minutes on this laptop | median 178 s per run (several searches shared the laptop at once) | held |

## What this rests on, and what it does not show

- **Assumed, not measured:** how often a second-model check catches a harmful step (50 to 95%) or raises a false alarm (1 to 10%), how often an LLM judge names the mistake step exactly (35 to 65%), how often the task check misses a failure (0 to 10%) and how often a person resolves a case (70 to 100%). No second-model check or judge was run on these data. The A4 row and the oracle rows show how much of the result depends on them.
- **Recorded versus filled in:** a resume that was recorded is replayed as recorded; where none was recorded the scenario's pooled rate is used. In fold 1 the share of lookups with a recorded sample was 61% (search), 61% (re-scoring) and 57% (held-out).
- **Ten tasks, not twelve:** `bug_triage` and `inventory_reorder` never succeed, so they have no planted mistakes. The intervals are wide because a policy is judged on ten tasks and on runs that share parent runs.
- **Natural failures** (clean runs that fail by themselves) are not in this analysis.
- **One lab, one model:** Qwen3-8B on twelve synthetic tasks; nothing here says the policies transfer to other agents.

