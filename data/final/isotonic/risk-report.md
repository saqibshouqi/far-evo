# FAR-Evo risk model and checks

Mistake steps in the held-out data: 318 planted mistakes from 81 parent runs on 10 tasks. A step is a mistake when it is the step a fault planted (base rate 10.5% of held-out steps). Every figure below is for tasks the model did not see; intervals are 95% and resample tasks first, then parent runs inside them (1000 draws). Seed 4000037, calibration isotonic, settings tuned inside the training tasks.

## 1. Does a score rank the mistake step above the other steps?

| Model | AUC | Average precision | Brier score | Calibration error before, after |
|---|---|---|---|---|
| Position only | 0.684 (0.643 to 0.722) | 0.175 (0.142 to 0.210) | 0.0908 (0.0823 to 0.1005) | 0.0190, 0.0106 |
| Logistic regression | 0.760 (0.690 to 0.824) | 0.351 (0.279 to 0.459) | 0.0802 (0.0702 to 0.0919) | 0.0267, 0.0174 |
| Gradient-boosted trees | 0.788 (0.738 to 0.845) | 0.373 (0.298 to 0.472) | 0.0792 (0.0686 to 0.0915) | 0.0196, 0.0223 |

A random ranking has AUC 0.5 and average precision equal to the base rate (10.5%).

Calibration on held-out tasks (Gradient-boosted trees): the model says 11.0% of steps are mistakes and 10.5% are. By task the largest gap is 5.5 points (library_fines).

| Score between | Steps | Predicted | Observed |
|---|---|---|---|
| 0.00 and 0.05 | 1255 | 1.3% | 2.6% |
| 0.05 and 0.10 | 841 | 7.4% | 8.0% |
| 0.10 and 0.20 | 474 | 14.0% | 12.2% |
| 0.20 and 0.30 | 179 | 28.6% | 21.8% |
| 0.30 and 0.50 | 169 | 36.4% | 33.7% |
| 0.50 and 1.00 | 97 | 75.3% | 66.0% |

## 2. Does the model learn more than where mistakes are planted?

The position-only model sees the step number and how much of the step budget is used, nothing else.

| Comparison | AUC difference | Average-precision difference |
|---|---|---|
| logistic minus position | 0.077 (-0.001 to 0.136) | 0.175 (0.100 to 0.281) |
| gbt minus position | 0.104 (0.061 to 0.147) | 0.198 (0.123 to 0.287) |

## 3. The planted step against the same step of its clean parent

318 pairs. Both steps have the same position and the same earlier history; only the planted step carries the mistake. A score of 50% is chance, and the position-only model scores exactly 50% by construction.

| Model | Share of pairs where the planted step scores higher |
|---|---|
| Position only | 50.0% (50.0% to 50.0%) |
| Logistic regression | 63.1% (56.0% to 69.0%) |
| Gradient-boosted trees | 64.6% (61.2% to 68.6%) |

## 4. Finding the mistake in a failed run

154 planted runs that failed. A run's scores, divided by their sum over its steps, give the chance that each step was the mistake. Ties for the top step share the credit.

| Method | Top step is the mistake | Top step is at or before it | Probability on the mistake |
|---|---|---|---|
| Position only | 8.4% (2.0% to 15.7%) | 70.4% (51.8% to 86.9%) | 12.8% (9.7% to 15.6%) |
| Logistic regression | 24.7% (13.1% to 37.6%) | 73.5% (52.9% to 88.6%) | 14.6% (10.2% to 18.8%) |
| Gradient-boosted trees | 32.3% (21.4% to 42.7%) | 72.5% (51.4% to 89.5%) | 16.5% (13.3% to 19.1%) |
| Always the first step | 0.0% (0.0% to 0.0%) | 100.0% (100.0% to 100.0%) | n/a |
| Always the last step | 1.3% (0.0% to 3.8%) | 1.3% (0.0% to 3.8%) | n/a |
| Every step equally likely | 9.4% (7.8% to 10.9%) | 50.7% (44.8% to 56.6%) | 9.4% (7.8% to 10.9%) |

## 5. By fault type (AUC of the mistake steps of that type against all non-mistake steps)

| Model | M1 corrupted memory | M2 corrupted memory | P1 skipped step | R1 wrong number | T1 wrong identifier |
|---|---|---|---|---|---|
| Position only | 0.81 (n=37) | 0.77 (n=80) | 0.53 (n=81) | 0.67 (n=59) | 0.71 (n=61) |
| Logistic regression | 0.78 (n=37) | 0.68 (n=80) | 0.96 (n=81) | 0.72 (n=59) | 0.63 (n=61) |
| Gradient-boosted trees | 0.83 (n=37) | 0.73 (n=80) | 0.97 (n=81) | 0.69 (n=59) | 0.69 (n=61) |

## 6. By held-out group of tasks (AUC)

| Held-out tasks | Mistakes | Position only | Logistic regression | Gradient-boosted trees |
|---|---|---|---|---|
| incident_response, research_digest, travel_booking | 98 | 0.664 | 0.664 | 0.716 |
| data_cleanup, grade_book, order_fulfilment | 73 | 0.699 | 0.830 | 0.880 |
| library_fines, meeting_scheduler | 78 | 0.684 | 0.877 | 0.876 |
| expense_report, lab_protocol | 69 | 0.686 | 0.772 | 0.779 |

## 7. What the trees rely on

Drop in held-out AUC when one feature's values are shuffled (average over folds).

| Feature | AUC drop |
|---|---|
| repeat_exact | 0.1336 |
| budget_used | 0.0364 |
| cls_R | 0.0243 |
| prev_errors | 0.0172 |
| steps_since_write | 0.0108 |
| n_args | 0.0099 |
| steps_left | 0.0085 |
| prev_writes | 0.0040 |
| last_failed | 0.0030 |
| prev_P | 0.0014 |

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
