# FAR-Evo confirmation on fresh runs (ADR 0027, ADR 0028 section 6)

**H1: consistent with.** On the fresh runs the frozen policy's pooled worst-case failure is 7.5%, the strongest simple strategy that may ask a person's is 8.9%: a difference of -1.35 points (95% interval -4.31 to +0.26, covering both the registered interval and the one that draws whole parent families); the estimate is below zero but the interval includes zero.

The verdict rule (ADR 0028, section 6, with amendment 1j): supported if the upper end of the interval is below zero and neither cost nor harm is higher than the comparator's by more than 1% (cost) and 10% (harm); consistent with if the estimate is below zero and the interval includes zero; not supported otherwise.

The freeze (SHA-256 `45a34502bc271e44...`, 2026-12-25T13:52:30+00:00) was made before the fresh runs were opened: cell abs-aware-v2, rule B, nsga2, measured world.

## What the fresh runs hold

9 tasks, 56 clean runs (32 successes), 106 planted runs, 64 planted failures, 61 of them with restarts, from 23 parent runs. The smallest true difference this test could detect (80% power) is about 3.3 points of worst-case failure. Left out: bug_triage (no planted runs), data_cleanup (no planted runs), grade_book (no planted runs).

## The comparison

| strategy | worst-case failure | mean failure | cost (calls) | harm | people asked per task | worst task |
|---|---|---|---|---|---|---|
| frozen policy | 7.5% | 2.4% | 12.40 | 0.079 | 0.026 | 3.9% |
| strongest simple | 8.9% | 3.0% | 12.46 | 0.093 | 0.018 | 5.7% |
| judge rollback | 13.0% | 4.4% | 12.44 | 0.098 | 0.000 | 7.6% |

Differences (frozen policy minus strongest simple strategy), 95% intervals:

| measure | estimate | interval |
|---|---|---|
| worst-case failure | -0.0135 | -0.0431 to +0.0026 |
| mean failure | -0.0054 | -0.0154 to +0.0002 |
| cost | -0.0582 | -0.2161 to +0.0434 |
| harm | -0.0139 | -0.0466 to +0.0000 |

The interval in the headline covers two: the registered one (tasks, then runs) at -4.31 to +0.26 points, and one that draws whole parent families of planted runs at -3.44 to +0.10 points (25 families, 106 planted runs). Runs copied from one parent are not independent.

Against judge-guided rollback (study 1's method): -5.45 points (-8.00 to -2.73). **Secondary hypothesis H1b: supported** (the interval is below zero and neither cost nor harm is higher beyond the margin).

Tasks where the frozen policy is more than 2 points worse than the simple strategy: none.

## Per task (worst-case failure)

| task | frozen policy | simple strategy | planted failures |
|---|---|---|---|
| expense_report | 10.3% | 10.7% | 10 |
| incident_response | 8.5% | 17.0% | 2 |
| inventory_reorder | 12.7% | 12.7% | 5 |
| lab_protocol | 5.8% | 5.3% | 8 |
| library_fines | 8.8% | 11.8% | 13 |
| meeting_scheduler | 6.8% | 5.9% | 4 |
| order_fulfilment | 5.7% | 6.4% | 5 |
| research_digest | 12.0% | 13.4% | 13 |
| travel_booking | 4.8% | 4.8% | 4 |

## H5: does the simulator rank the policies as the fresh runs do?

Panel of 10 policies, Spearman correlation of predicted and fresh:

* worst-case failure: +0.99 (fresh minus predicted, on average +2.00 points)
* mean failure: +1.00 (fresh minus predicted, on average +0.67 points)
* cost: +0.33 (fresh minus predicted, on average +0.489 calls)

| policy | predicted worst-case | fresh worst-case |
|---|---|---|
| frozen policy | 6.2% | 7.5% |
| strongest simple | 7.4% | 8.9% |
| judge rollback | 10.4% | 13.0% |
| fold 1 policy | 6.0% | 7.7% |
| fold 2 policy | 9.7% | 11.9% |
| fold 3 policy | 8.9% | 10.7% |
| fold 4 policy | 10.9% | 13.4% |
| best of judge rollback | 10.4% | 13.0% |
| best of recovery rule with no checks | 7.4% | 8.9% |
| best of best fixed policy | 10.3% | 12.8% |

## Do the assumptions of the policy hold on new runs?

Rescue rates (share of resumed runs that pass): from or before the mistake 59.4% when the policy was built, 64.3% now; after it, without a refresh 15.5% then, 8.9% now; with a refresh 25.6% then, 25.3% now.

Budget fidelity: not applicable (absolute thresholds).

## The policy that was frozen

* Before reads: no check.
* Before writes that a snapshot can undo: no check.
* Before writes that a counter-action can undo: a re-read check when the risk is at least 0.24.
* Before actions that leave a trace: no check.
* Before actions that cannot be undone: no check.
* After a stop or a failure: go back to the best allowed step, using the risk model to say where the mistake was (cost weight 0.41), refresh the agent's memory first.
* Ask a person when the chance of rescue is below 0.26.
* If the resumed run fails too: start again from the beginning if that is allowed.

The fresh runs are new runs of the same tasks, so this confirms the policy on new runs, not on new tasks.
