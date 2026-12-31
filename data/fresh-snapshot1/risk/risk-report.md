# FAR-Evo risk model on fresh runs (ADR 0027)

Mistake steps in the held-out data: 105 planted mistakes from 25 parent runs on 9 tasks. A step is a mistake when it is the step a fault planted (base rate 9.7% of held-out steps). Every figure below is for runs the model did not see (the tasks are the ones it was fitted on); intervals are 95% and resample tasks first, then parent runs inside them (1000 draws). Seed 4000037, calibration sigmoid, settings tuned inside the training tasks.

## 1. Does a score rank the mistake step above the other steps?

| Model | AUC | Average precision | Brier score | Calibration error before, after |
|---|---|---|---|---|
| Position only | 0.698 (0.624 to 0.775) | 0.194 (0.123 to 0.314) | 0.0835 (0.0687 to 0.0941) | 0.0091, 0.0179 |
| Logistic regression | 0.823 (0.760 to 0.884) | 0.434 (0.323 to 0.531) | 0.0699 (0.0581 to 0.0787) | 0.0176, 0.0138 |
| Gradient-boosted trees | 0.846 (0.777 to 0.905) | 0.502 (0.391 to 0.584) | 0.0659 (0.0535 to 0.0761) | 0.0180, 0.0234 |

A random ranking has AUC 0.5 and average precision equal to the base rate (9.7%).

Calibration on held-out tasks (Gradient-boosted trees): the model says 10.1% of steps are mistakes and 9.7% are. By task the largest gap is 2.7 points (meeting_scheduler).

| Score between | Steps | Predicted | Observed |
|---|---|---|---|
| 0.00 and 0.05 | 458 | 2.2% | 1.1% |
| 0.05 and 0.10 | 238 | 6.8% | 5.0% |
| 0.10 and 0.20 | 251 | 14.7% | 13.1% |
| 0.20 and 0.30 | 84 | 25.4% | 22.6% |
| 0.30 and 0.50 | 40 | 35.5% | 47.5% |
| 0.50 and 1.00 | 17 | 69.2% | 100.0% |

## 2. Does the model learn more than where mistakes are planted?

The position-only model sees the step number and how much of the step budget is used, nothing else.

| Comparison | AUC difference | Average-precision difference |
|---|---|---|
| logistic minus position | 0.125 (0.059 to 0.195) | 0.240 (0.145 to 0.327) |
| gbt minus position | 0.148 (0.092 to 0.210) | 0.308 (0.214 to 0.371) |

## 3. The planted step against the same step of its clean parent

105 pairs. Both steps have the same position and the same earlier history; only the planted step carries the mistake. A score of 50% is chance, and the position-only model scores exactly 50% by construction.

| Model | Share of pairs where the planted step scores higher |
|---|---|
| Position only | 50.0% (50.0% to 50.0%) |
| Logistic regression | 59.5% (51.6% to 70.1%) |
| Gradient-boosted trees | 61.4% (56.8% to 66.7%) |

## 4. Finding the mistake in a failed run

63 planted runs that failed. A run's scores, divided by their sum over its steps, give the chance that each step was the mistake. Ties for the top step share the credit.

| Method | Top step is the mistake | Top step is at or before it | Probability on the mistake |
|---|---|---|---|
| Position only | 23.0% (7.1% to 42.2%) | 73.0% (50.0% to 92.7%) | 12.4% (9.1% to 16.5%) |
| Logistic regression | 36.5% (22.1% to 50.0%) | 77.8% (64.0% to 89.6%) | 17.3% (13.0% to 22.5%) |
| Gradient-boosted trees | 33.3% (17.8% to 47.3%) | 79.4% (62.2% to 91.7%) | 18.6% (13.3% to 25.8%) |
| Always the first step | 0.0% (0.0% to 0.0%) | 100.0% (100.0% to 100.0%) | n/a |
| Always the last step | 1.6% (0.0% to 8.1%) | 1.6% (0.0% to 8.1%) | n/a |
| Every step equally likely | 9.6% (8.2% to 11.4%) | 51.3% (43.2% to 58.7%) | 9.6% (8.2% to 11.4%) |

## 5. By fault type (AUC of the mistake steps of that type against all non-mistake steps)

| Model | M1 corrupted memory | M2 corrupted memory | P1 skipped step | R1 wrong number | T1 wrong identifier |
|---|---|---|---|---|---|
| Position only | 0.84 (n=15) | 0.79 (n=22) | 0.55 (n=25) | 0.69 (n=21) | 0.68 (n=22) |
| Logistic regression | 0.78 (n=15) | 0.82 (n=22) | 0.95 (n=25) | 0.78 (n=21) | 0.76 (n=22) |
| Gradient-boosted trees | 0.82 (n=15) | 0.86 (n=22) | 0.97 (n=25) | 0.77 (n=21) | 0.77 (n=22) |

## 6. By held-out group of tasks (AUC)

| Held-out tasks | Mistakes | Position only | Logistic regression | Gradient-boosted trees |
|---|---|---|---|---|
| expense_report, incident_response, inventory_reorder, lab_protocol, library_fines, meeting_scheduler, order_fulfilment, research_digest, travel_booking | 105 | 0.698 | 0.823 | 0.846 |

## 7. What the trees rely on

Drop in held-out AUC when one feature's values are shuffled (average over folds).

| Feature | AUC drop |
|---|---|
| repeat_exact | 0.1220 |
| budget_used | 0.0321 |
| last_obs_len | 0.0296 |
| prev_errors | 0.0159 |
| cls_R | 0.0156 |
| n_args | 0.0132 |
| prev_writes | 0.0108 |
| last_failed | 0.0098 |
| n_new_params | 0.0034 |
| steps_left | 0.0032 |

## 8. Mistake rate by action class (held-out steps)

| Class | Steps | Mistakes | Rate |
|---|---|---|---|
| R | 407 | 47 | 11.5% |
| C | 365 | 39 | 10.7% |
| K | 108 | 9 | 8.3% |
| P | 65 | 4 | 6.2% |
| I | 143 | 6 | 4.2% |

## 9. The checks

A hit is an alarm at the planted mistake's step. A false alarm is an alarm at a step of a clean, successful run.

| Check | Hit rate | False-alarm rate | Alarm rate after the mistake | Read-only calls per check |
|---|---|---|---|---|
| rule | 17.1% (18 of 105) | 16.6% (62 of 373) | 27.5% (168 of 610) | 0.00 |
| re-read | 57.1% (60 of 105) | 20.6% (77 of 373) | 60.5% (369 of 610) | 3.83 |

Hit rate by fault type:

| Check | M1 corrupted memory | M2 corrupted memory | P1 skipped step | R1 wrong number | T1 wrong identifier |
|---|---|---|---|---|---|
| rule | 46.7% (7 of 15) | 18.2% (4 of 22) | 0.0% (0 of 25) | 19.0% (4 of 21) | 13.6% (3 of 22) |
| re-read | 93.3% (14 of 15) | 100.0% (22 of 22) | 52.0% (13 of 25) | 23.8% (5 of 21) | 27.3% (6 of 22) |

False-alarm rate before and after the agent's first write (a re-read can only disagree with memory once the agent has changed something):

| Check | Clean steps before the first write | Clean steps after it |
|---|---|---|
| rule | 8.3% (12 of 144) | 21.8% (50 of 229) |
| re-read | 0.0% (0 of 144) | 33.6% (77 of 229) |

False-alarm rate by action class:

| Check | R | C | K | P | I |
|---|---|---|---|---|---|
| rule | 12.6% (23 of 182) | 26.9% (28 of 104) | 12.1% (4 of 33) | 0.0% (0 of 16) | 18.4% (7 of 38) |
| re-read | 9.9% (18 of 182) | 21.2% (22 of 104) | 27.3% (9 of 33) | 62.5% (10 of 16) | 47.4% (18 of 38) |

Why the rule check alarmed (steps): unsupported_number 197, repeated_permanent_call 26, repeated_failed_call 17, unsupported_id 15

## Notes

- The 105 mistakes come from 25 clean parent runs, so mistakes of one parent are not independent. The intervals resample whole parents for that reason.
- The model sees only what a live system sees: the tool and its class, the position in the run, whether each argument appears in the task or in earlier results, errors and repeated calls. Fault records, task-checker messages and the agent's thought text are never inputs.
- Wrong numbers (R1) and wrong identifiers (T1) are taken from earlier text by construction, so a grounding feature cannot tell them from a right value. A weak score for those types is expected, not a defect.
- A corrupted memory (M1, M2) starts at its planted step, but the action there need not be wrong. The re-read check can see it, because it compares the memory with the world; the model, which sees only the action, mostly cannot.
- Probabilities are calibrated at the data's own mistake rate. The simulator moves them to another fault frequency (`rebase_prior`) before using them.
- Not measured here: a language-model judge and a second-model check (no GPU time was left for their verdicts). The simulator draws their hit and false-alarm rates instead.
