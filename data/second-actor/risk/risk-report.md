# FAR-Evo risk model on fresh runs (ADR 0027)

Mistake steps in the held-out data: 185 planted mistakes from 47 parent runs on 4 tasks. A step is a mistake when it is the step a fault planted (base rate 9.0% of held-out steps). Every figure below is for runs the model did not see (the tasks are the ones it was fitted on); intervals are 95% and resample tasks first, then parent runs inside them (1000 draws). Seed 4000037, calibration sigmoid, settings tuned inside the training tasks.

## 1. Does a score rank the mistake step above the other steps?

| Model | AUC | Average precision | Brier score | Calibration error before, after |
|---|---|---|---|---|
| Position only | 0.715 (0.653 to 0.775) | 0.174 (0.126 to 0.264) | 0.0781 (0.0658 to 0.0926) | 0.0180, 0.0211 |
| Logistic regression | 0.877 (0.854 to 0.897) | 0.479 (0.393 to 0.588) | 0.0633 (0.0494 to 0.0755) | 0.0458, 0.0457 |
| Gradient-boosted trees | 0.883 (0.856 to 0.908) | 0.544 (0.482 to 0.610) | 0.0586 (0.0466 to 0.0709) | 0.0339, 0.0383 |

A random ranking has AUC 0.5 and average precision equal to the base rate (9.0%).

Calibration on held-out tasks (Gradient-boosted trees): the model says 11.3% of steps are mistakes and 9.0% are. By task the largest gap is 4.1 points (lab_protocol).

| Score between | Steps | Predicted | Observed |
|---|---|---|---|
| 0.00 and 0.05 | 762 | 2.3% | 0.9% |
| 0.05 and 0.10 | 495 | 6.9% | 2.2% |
| 0.10 and 0.20 | 437 | 13.9% | 8.9% |
| 0.20 and 0.30 | 231 | 25.9% | 23.4% |
| 0.30 and 0.50 | 93 | 34.6% | 34.4% |
| 0.50 and 1.00 | 43 | 67.1% | 97.7% |

## 2. Does the model learn more than where mistakes are planted?

The position-only model sees the step number and how much of the step budget is used, nothing else.

| Comparison | AUC difference | Average-precision difference |
|---|---|---|
| logistic minus position | 0.162 (0.103 to 0.225) | 0.305 (0.215 to 0.418) |
| gbt minus position | 0.168 (0.110 to 0.225) | 0.371 (0.299 to 0.438) |

## 3. The planted step against the same step of its clean parent

185 pairs. Both steps have the same position and the same earlier history; only the planted step carries the mistake. A score of 50% is chance, and the position-only model scores exactly 50% by construction.

| Model | Share of pairs where the planted step scores higher |
|---|---|
| Position only | 50.0% (50.0% to 50.0%) |
| Logistic regression | 59.5% (51.0% to 68.0%) |
| Gradient-boosted trees | 64.3% (59.6% to 71.1%) |

## 4. Finding the mistake in a failed run

82 planted runs that failed. A run's scores, divided by their sum over its steps, give the chance that each step was the mistake. Ties for the top step share the credit.

| Method | Top step is the mistake | Top step is at or before it | Probability on the mistake |
|---|---|---|---|
| Position only | 17.7% (6.7% to 30.8%) | 72.0% (38.4% to 100.0%) | 11.6% (8.6% to 15.1%) |
| Logistic regression | 24.4% (11.4% to 35.6%) | 75.6% (52.9% to 89.3%) | 16.0% (11.6% to 20.5%) |
| Gradient-boosted trees | 24.4% (12.5% to 36.4%) | 75.6% (52.2% to 93.9%) | 16.4% (12.7% to 20.1%) |
| Always the first step | 0.0% (0.0% to 0.0%) | 100.0% (100.0% to 100.0%) | n/a |
| Always the last step | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | n/a |
| Every step equally likely | 8.5% (6.9% to 10.0%) | 49.0% (41.6% to 54.0%) | 8.5% (6.9% to 10.0%) |

## 5. By fault type (AUC of the mistake steps of that type against all non-mistake steps)

| Model | M1 corrupted memory | M2 corrupted memory | P1 skipped step | R1 wrong number | T1 wrong identifier |
|---|---|---|---|---|---|
| Position only | 0.84 (n=23) | 0.79 (n=46) | 0.54 (n=47) | 0.77 (n=35) | 0.72 (n=34) |
| Logistic regression | 0.91 (n=23) | 0.78 (n=46) | 0.99 (n=47) | 0.87 (n=35) | 0.84 (n=34) |
| Gradient-boosted trees | 0.90 (n=23) | 0.82 (n=46) | 1.00 (n=47) | 0.86 (n=35) | 0.82 (n=34) |

## 6. By held-out group of tasks (AUC)

| Held-out tasks | Mistakes | Position only | Logistic regression | Gradient-boosted trees |
|---|---|---|---|---|
| lab_protocol, library_fines, meeting_scheduler, order_fulfilment | 185 | 0.715 | 0.877 | 0.883 |

## 7. What the trees rely on

Drop in held-out AUC when one feature's values are shuffled (average over folds).

| Feature | AUC drop |
|---|---|
| repeat_exact | 0.1431 |
| budget_used | 0.0373 |
| n_args | 0.0196 |
| prev_errors | 0.0175 |
| last_obs_len | 0.0133 |
| cls_R | 0.0080 |
| n_ids | 0.0054 |
| steps_left | 0.0051 |
| distinct_tools_prev | 0.0050 |
| n_numbers | 0.0044 |

## 8. Mistake rate by action class (held-out steps)

| Class | Steps | Mistakes | Rate |
|---|---|---|---|
| R | 889 | 85 | 9.6% |
| C | 563 | 91 | 16.2% |
| K | 252 | 3 | 1.2% |
| P | 120 | 5 | 4.2% |
| I | 237 | 1 | 0.4% |

## 9. The checks

A hit is an alarm at the planted mistake's step. A false alarm is an alarm at a step of a clean, successful run.

| Check | Hit rate | False-alarm rate | Alarm rate after the mistake | Read-only calls per check |
|---|---|---|---|---|
| rule | 23.2% (43 of 185) | 17.7% (140 of 793) | 30.0% (325 of 1083) | 0.00 |
| re-read | 71.4% (132 of 185) | 35.6% (282 of 793) | 81.9% (887 of 1083) | 4.61 |

Hit rate by fault type:

| Check | M1 corrupted memory | M2 corrupted memory | P1 skipped step | R1 wrong number | T1 wrong identifier |
|---|---|---|---|---|---|
| rule | 52.2% (12 of 23) | 15.2% (7 of 46) | 0.0% (0 of 47) | 25.7% (9 of 35) | 44.1% (15 of 34) |
| re-read | 100.0% (23 of 23) | 100.0% (46 of 46) | 59.6% (28 of 47) | 48.6% (17 of 35) | 52.9% (18 of 34) |

False-alarm rate before and after the agent's first write (a re-read can only disagree with memory once the agent has changed something):

| Check | Clean steps before the first write | Clean steps after it |
|---|---|---|
| rule | 11.8% (40 of 338) | 22.0% (100 of 455) |
| re-read | 0.0% (0 of 338) | 62.0% (282 of 455) |

False-alarm rate by action class:

| Check | R | C | K | P | I |
|---|---|---|---|---|---|
| rule | 8.1% (36 of 442) | 47.2% (85 of 180) | 23.9% (17 of 71) | 5.9% (2 of 34) | 0.0% (0 of 66) |
| re-read | 17.2% (76 of 442) | 42.2% (76 of 180) | 42.3% (30 of 71) | 100.0% (34 of 34) | 100.0% (66 of 66) |

Why the rule check alarmed (steps): unsupported_number 424, unsupported_id 40, repeated_permanent_call 35, repeated_failed_call 22

## Notes

- The 185 mistakes come from 47 clean parent runs, so mistakes of one parent are not independent. The intervals resample whole parents for that reason.
- The model sees only what a live system sees: the tool and its class, the position in the run, whether each argument appears in the task or in earlier results, errors and repeated calls. Fault records, task-checker messages and the agent's thought text are never inputs.
- Wrong numbers (R1) and wrong identifiers (T1) are taken from earlier text by construction, so a grounding feature cannot tell them from a right value. A weak score for those types is expected, not a defect.
- A corrupted memory (M1, M2) starts at its planted step, but the action there need not be wrong. The re-read check can see it, because it compares the memory with the world; the model, which sees only the action, mostly cannot.
- Probabilities are calibrated at the data's own mistake rate. The simulator moves them to another fault frequency (`rebase_prior`) before using them.
- Not measured here: a language-model judge and a second-model check (no GPU time was left for their verdicts). The simulator draws their hit and false-alarm rates instead.
