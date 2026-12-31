# FAR-Evo risk model and checks

Mistake steps in the held-out data: 318 planted mistakes from 81 parent runs on 10 tasks. A step is a mistake when it is the step a fault planted (base rate 10.5% of held-out steps). Every figure below is for tasks the model did not see; intervals are 95% and resample tasks first, then parent runs inside them (1000 draws). Seed 4000038, calibration sigmoid, settings tuned inside the training tasks.

## 1. Does a score rank the mistake step above the other steps?

| Model | AUC | Average precision | Brier score | Calibration error before, after |
|---|---|---|---|---|
| Position only | 0.685 (0.653 to 0.723) | 0.172 (0.150 to 0.207) | 0.0912 (0.0825 to 0.1004) | 0.0235, 0.0184 |
| Logistic regression | 0.826 (0.784 to 0.866) | 0.397 (0.324 to 0.509) | 0.0777 (0.0693 to 0.0871) | 0.0129, 0.0198 |
| Gradient-boosted trees | 0.833 (0.794 to 0.870) | 0.407 (0.318 to 0.514) | 0.0778 (0.0689 to 0.0899) | 0.0222, 0.0179 |

A random ranking has AUC 0.5 and average precision equal to the base rate (10.5%).

Calibration on held-out tasks (Gradient-boosted trees): the model says 10.2% of steps are mistakes and 10.5% are. By task the largest gap is 2.4 points (travel_booking).

| Score between | Steps | Predicted | Observed |
|---|---|---|---|
| 0.00 and 0.05 | 1340 | 2.5% | 1.9% |
| 0.05 and 0.10 | 617 | 7.2% | 6.6% |
| 0.10 and 0.20 | 667 | 13.9% | 14.8% |
| 0.20 and 0.30 | 277 | 24.1% | 31.4% |
| 0.30 and 0.50 | 39 | 40.2% | 51.3% |
| 0.50 and 1.00 | 75 | 70.7% | 61.3% |

## 2. Does the model learn more than where mistakes are planted?

The position-only model sees the step number and how much of the step budget is used, nothing else.

| Comparison | AUC difference | Average-precision difference |
|---|---|---|
| logistic minus position | 0.141 (0.103 to 0.175) | 0.225 (0.155 to 0.318) |
| gbt minus position | 0.149 (0.124 to 0.170) | 0.234 (0.149 to 0.330) |

## 3. The planted step against the same step of its clean parent

318 pairs. Both steps have the same position and the same earlier history; only the planted step carries the mistake. A score of 50% is chance, and the position-only model scores exactly 50% by construction.

| Model | Share of pairs where the planted step scores higher |
|---|---|
| Position only | 50.0% (50.0% to 50.0%) |
| Logistic regression | 62.6% (55.4% to 69.7%) |
| Gradient-boosted trees | 66.0% (62.1% to 70.1%) |

## 4. Finding the mistake in a failed run

154 planted runs that failed. A run's scores, divided by their sum over its steps, give the chance that each step was the mistake. Ties for the top step share the credit.

| Method | Top step is the mistake | Top step is at or before it | Probability on the mistake |
|---|---|---|---|
| Position only | 16.2% (4.8% to 34.9%) | 65.3% (38.2% to 90.0%) | 11.8% (9.3% to 13.7%) |
| Logistic regression | 29.9% (19.2% to 40.9%) | 76.6% (59.4% to 89.3%) | 15.8% (12.9% to 18.6%) |
| Gradient-boosted trees | 36.7% (23.1% to 47.8%) | 77.3% (62.0% to 89.7%) | 16.4% (13.2% to 19.2%) |
| Always the first step | 0.0% (0.0% to 0.0%) | 100.0% (100.0% to 100.0%) | n/a |
| Always the last step | 1.3% (0.0% to 3.9%) | 1.3% (0.0% to 3.9%) | n/a |
| Every step equally likely | 9.4% (7.8% to 11.0%) | 50.7% (45.1% to 56.6%) | 9.4% (7.8% to 11.0%) |

## 5. By fault type (AUC of the mistake steps of that type against all non-mistake steps)

| Model | M1 corrupted memory | M2 corrupted memory | P1 skipped step | R1 wrong number | T1 wrong identifier |
|---|---|---|---|---|---|
| Position only | 0.82 (n=37) | 0.79 (n=80) | 0.51 (n=81) | 0.66 (n=59) | 0.71 (n=61) |
| Logistic regression | 0.77 (n=37) | 0.78 (n=80) | 0.96 (n=81) | 0.79 (n=59) | 0.78 (n=61) |
| Gradient-boosted trees | 0.85 (n=37) | 0.82 (n=80) | 0.97 (n=81) | 0.74 (n=59) | 0.76 (n=61) |

## 6. By held-out group of tasks (AUC)

| Held-out tasks | Mistakes | Position only | Logistic regression | Gradient-boosted trees |
|---|---|---|---|---|
| expense_report, incident_response, library_fines | 107 | 0.704 | 0.838 | 0.855 |
| data_cleanup, order_fulfilment, travel_booking | 104 | 0.687 | 0.848 | 0.843 |
| meeting_scheduler, research_digest | 63 | 0.668 | 0.800 | 0.823 |
| grade_book, lab_protocol | 44 | 0.699 | 0.807 | 0.811 |

## 7. What the trees rely on

Drop in held-out AUC when one feature's values are shuffled (average over folds).

| Feature | AUC drop |
|---|---|
| repeat_exact | 0.1325 |
| cls_R | 0.0309 |
| budget_used | 0.0288 |
| prev_errors | 0.0221 |
| prev_writes | 0.0136 |
| n_args | 0.0094 |
| last_obs_len | 0.0080 |
| steps_left | 0.0075 |
| distinct_tools_prev | 0.0052 |
| n_ids | 0.0049 |

## 8. Mistake rate by action class (held-out steps)

| Class | Steps | Mistakes | Rate |
|---|---|---|---|
| R | 1141 | 135 | 11.8% |
| C | 871 | 132 | 15.2% |
| K | 379 | 31 | 8.2% |
| P | 247 | 8 | 3.2% |
| I | 377 | 12 | 3.2% |

## 9. The checks

A hit is an alarm at the planted mistake's step. A false alarm is an alarm at a step of a clean, successful run.

| Check | Hit rate | False-alarm rate | Alarm rate after the mistake | Read-only calls per check |
|---|---|---|---|---|
| rule | 15.4% (49 of 318) | 14.4% (138 of 956) | 21.5% (375 of 1741) | 0.00 |
| re-read | 58.8% (187 of 318) | 31.0% (296 of 956) | 71.3% (1242 of 1741) | 3.92 |

Hit rate by fault type:

| Check | M1 corrupted memory | M2 corrupted memory | P1 skipped step | R1 wrong number | T1 wrong identifier |
|---|---|---|---|---|---|
| rule | 48.6% (18 of 37) | 13.8% (11 of 80) | 0.0% (0 of 81) | 15.3% (9 of 59) | 18.0% (11 of 61) |
| re-read | 86.5% (32 of 37) | 98.8% (79 of 80) | 53.1% (43 of 81) | 28.8% (17 of 59) | 26.2% (16 of 61) |

False-alarm rate before and after the agent's first write (a re-read can only disagree with memory once the agent has changed something):

| Check | Clean steps before the first write | Clean steps after it |
|---|---|---|
| rule | 7.1% (27 of 378) | 19.2% (111 of 578) |
| re-read | 0.0% (0 of 378) | 51.2% (296 of 578) |

False-alarm rate by action class:

| Check | R | C | K | P | I |
|---|---|---|---|---|---|
| rule | 9.3% (44 of 473) | 29.3% (72 of 246) | 14.1% (12 of 85) | 0.0% (0 of 60) | 10.9% (10 of 92) |
| re-read | 16.1% (76 of 473) | 35.8% (88 of 246) | 27.1% (23 of 85) | 80.0% (48 of 60) | 66.3% (61 of 92) |

Why the rule check alarmed (steps): unsupported_number 431, unsupported_id 68, repeated_permanent_call 63, repeated_failed_call 7

## Notes

- The 318 mistakes come from 81 clean parent runs, so mistakes of one parent are not independent. The intervals resample whole parents for that reason.
- The model sees only what a live system sees: the tool and its class, the position in the run, whether each argument appears in the task or in earlier results, errors and repeated calls. Fault records, task-checker messages and the agent's thought text are never inputs.
- Wrong numbers (R1) and wrong identifiers (T1) are taken from earlier text by construction, so a grounding feature cannot tell them from a right value. A weak score for those types is expected, not a defect.
- A corrupted memory (M1, M2) starts at its planted step, but the action there need not be wrong. The re-read check can see it, because it compares the memory with the world; the model, which sees only the action, mostly cannot.
- Probabilities are calibrated at the data's own mistake rate. The simulator moves them to another fault frequency (`rebase_prior`) before using them.
- Not measured here: a language-model judge and a second-model check (no GPU time was left for their verdicts). The simulator draws their hit and false-alarm rates instead.
