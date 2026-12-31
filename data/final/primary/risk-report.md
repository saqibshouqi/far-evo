# FAR-Evo risk model and checks

Mistake steps in the held-out data: 318 planted mistakes from 81 parent runs on 10 tasks. A step is a mistake when it is the step a fault planted (base rate 10.5% of held-out steps). Every figure below is for tasks the model did not see; intervals are 95% and resample tasks first, then parent runs inside them (1000 draws). Seed 4000037, calibration sigmoid, settings tuned inside the training tasks.

## 1. Does a score rank the mistake step above the other steps?

| Model | AUC | Average precision | Brier score | Calibration error before, after |
|---|---|---|---|---|
| Position only | 0.685 (0.644 to 0.729) | 0.176 (0.140 to 0.225) | 0.0910 (0.0826 to 0.1006) | 0.0190, 0.0131 |
| Logistic regression | 0.765 (0.694 to 0.832) | 0.362 (0.288 to 0.480) | 0.0810 (0.0707 to 0.0934) | 0.0267, 0.0228 |
| Gradient-boosted trees | 0.804 (0.751 to 0.854) | 0.382 (0.309 to 0.501) | 0.0775 (0.0677 to 0.0896) | 0.0196, 0.0195 |

A random ranking has AUC 0.5 and average precision equal to the base rate (10.5%).

Calibration on held-out tasks (Gradient-boosted trees): the model says 10.8% of steps are mistakes and 10.5% are. By task the largest gap is 3.1 points (library_fines).

| Score between | Steps | Predicted | Observed |
|---|---|---|---|
| 0.00 and 0.05 | 1287 | 2.4% | 2.6% |
| 0.05 and 0.10 | 667 | 7.1% | 7.8% |
| 0.10 and 0.20 | 621 | 13.4% | 12.2% |
| 0.20 and 0.30 | 259 | 24.8% | 20.1% |
| 0.30 and 0.50 | 90 | 35.5% | 47.8% |
| 0.50 and 1.00 | 91 | 76.4% | 67.0% |

## 2. Does the model learn more than where mistakes are planted?

The position-only model sees the step number and how much of the step budget is used, nothing else.

| Comparison | AUC difference | Average-precision difference |
|---|---|---|
| logistic minus position | 0.081 (-0.006 to 0.144) | 0.186 (0.097 to 0.291) |
| gbt minus position | 0.119 (0.078 to 0.160) | 0.206 (0.127 to 0.318) |

## 3. The planted step against the same step of its clean parent

318 pairs. Both steps have the same position and the same earlier history; only the planted step carries the mistake. A score of 50% is chance, and the position-only model scores exactly 50% by construction.

| Model | Share of pairs where the planted step scores higher |
|---|---|
| Position only | 50.0% (50.0% to 50.0%) |
| Logistic regression | 61.6% (54.6% to 67.9%) |
| Gradient-boosted trees | 65.4% (61.9% to 69.3%) |

## 4. Finding the mistake in a failed run

154 planted runs that failed. A run's scores, divided by their sum over its steps, give the chance that each step was the mistake. Ties for the top step share the credit.

| Method | Top step is the mistake | Top step is at or before it | Probability on the mistake |
|---|---|---|---|
| Position only | 14.0% (2.1% to 32.7%) | 79.9% (63.8% to 92.8%) | 12.1% (9.3% to 14.8%) |
| Logistic regression | 24.7% (12.8% to 37.1%) | 73.4% (52.2% to 89.0%) | 14.0% (10.2% to 17.4%) |
| Gradient-boosted trees | 33.1% (22.4% to 43.4%) | 75.3% (57.1% to 90.1%) | 16.5% (13.6% to 18.9%) |
| Always the first step | 0.0% (0.0% to 0.0%) | 100.0% (100.0% to 100.0%) | n/a |
| Always the last step | 1.3% (0.0% to 3.8%) | 1.3% (0.0% to 3.8%) | n/a |
| Every step equally likely | 9.4% (7.8% to 10.9%) | 50.7% (44.8% to 56.6%) | 9.4% (7.8% to 10.9%) |

## 5. By fault type (AUC of the mistake steps of that type against all non-mistake steps)

| Model | M1 corrupted memory | M2 corrupted memory | P1 skipped step | R1 wrong number | T1 wrong identifier |
|---|---|---|---|---|---|
| Position only | 0.83 (n=37) | 0.77 (n=80) | 0.52 (n=81) | 0.68 (n=59) | 0.70 (n=61) |
| Logistic regression | 0.77 (n=37) | 0.69 (n=80) | 0.96 (n=81) | 0.73 (n=59) | 0.64 (n=61) |
| Gradient-boosted trees | 0.84 (n=37) | 0.75 (n=80) | 0.97 (n=81) | 0.72 (n=59) | 0.71 (n=61) |

## 6. By held-out group of tasks (AUC)

| Held-out tasks | Mistakes | Position only | Logistic regression | Gradient-boosted trees |
|---|---|---|---|---|
| incident_response, research_digest, travel_booking | 98 | 0.677 | 0.680 | 0.731 |
| data_cleanup, grade_book, order_fulfilment | 73 | 0.703 | 0.842 | 0.885 |
| library_fines, meeting_scheduler | 78 | 0.718 | 0.881 | 0.879 |
| expense_report, lab_protocol | 69 | 0.701 | 0.774 | 0.792 |

## 7. What the trees rely on

Drop in held-out AUC when one feature's values are shuffled (average over folds).

| Feature | AUC drop |
|---|---|
| repeat_exact | 0.1307 |
| budget_used | 0.0443 |
| cls_R | 0.0264 |
| prev_errors | 0.0200 |
| n_args | 0.0097 |
| steps_left | 0.0093 |
| steps_since_write | 0.0092 |
| prev_writes | 0.0062 |
| last_failed | 0.0034 |
| distinct_tools_prev | 0.0020 |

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
