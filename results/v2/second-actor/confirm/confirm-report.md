# FAR-Evo confirmation on fresh runs (ADR 0027, ADR 0028 section 6)

**H1: consistent with.** On the fresh runs the frozen policy's pooled worst-case failure is 4.4%, the strongest simple strategy that may ask a person's is 5.5%: a difference of -1.10 points (95% interval -2.74 to +0.00, covering both the registered interval and the one that draws whole parent families); the estimate is below zero but the interval includes zero.

The verdict rule (ADR 0028, section 6, with amendment 1j): supported if the upper end of the interval is below zero and neither cost nor harm is higher than the comparator's by more than 1% (cost) and 10% (harm); consistent with if the estimate is below zero and the interval includes zero; not supported otherwise.

The freeze (SHA-256 `45a34502bc271e44...`, 2026-12-25T13:52:30+00:00) was made before the fresh runs were opened: cell abs-aware-v2, rule B, nsga2, measured world.

## What the fresh runs hold

4 tasks, 81 clean runs (66 successes), 186 planted runs, 82 planted failures, 62 of them with restarts, from 26 parent runs. The smallest true difference this test could detect (80% power) is about 2.0 points of worst-case failure.

## The comparison

| strategy | worst-case failure | mean failure | cost (calls) | harm | people asked per task | worst task |
|---|---|---|---|---|---|---|
| frozen policy | 4.4% | 1.2% | 12.10 | 0.044 | 0.024 | 1.7% |
| strongest simple | 5.5% | 1.7% | 12.14 | 0.046 | 0.014 | 3.1% |
| judge rollback | 8.2% | 2.8% | 12.18 | 0.049 | 0.000 | 4.2% |

Differences (frozen policy minus strongest simple strategy), 95% intervals:

| measure | estimate | interval |
|---|---|---|
| worst-case failure | -0.0110 | -0.0274 to +0.0000 |
| mean failure | -0.0049 | -0.0120 to +0.0000 |
| cost | -0.0327 | -0.0794 to +0.0000 |
| harm | -0.0015 | -0.0037 to +0.0000 |

The interval in the headline covers two: the registered one (tasks, then runs) at -2.74 to +0.00 points, and one that draws whole parent families of planted runs at -2.64 to +0.00 points (47 families, 186 planted runs). Runs copied from one parent are not independent.

Against judge-guided rollback (study 1's method): -3.88 points (-6.16 to -1.13). **Secondary hypothesis H1b: supported** (the interval is below zero and neither cost nor harm is higher beyond the margin).

Tasks where the frozen policy is more than 2 points worse than the simple strategy: none.

## Per task (worst-case failure)

| task | frozen policy | simple strategy | planted failures |
|---|---|---|---|
| lab_protocol | 5.6% | 6.8% | 31 |
| library_fines | 6.2% | 9.4% | 31 |
| meeting_scheduler | 1.3% | 1.3% | 2 |
| order_fulfilment | 5.1% | 5.1% | 18 |

## H5: does the simulator rank the policies as the fresh runs do?

Panel of 10 policies, Spearman correlation of predicted and fresh:

* worst-case failure: +0.73 (fresh minus predicted, on average -1.93 points)
* mean failure: +0.78 (fresh minus predicted, on average -0.62 points)
* cost: +0.87 (fresh minus predicted, on average +0.196 calls)

| policy | predicted worst-case | fresh worst-case |
|---|---|---|
| frozen policy | 6.2% | 4.4% |
| strongest simple | 7.4% | 5.5% |
| judge rollback | 10.4% | 8.2% |
| fold 1 policy | 6.0% | 4.3% |
| fold 2 policy | 9.7% | 8.6% |
| fold 3 policy | 8.9% | 7.7% |
| fold 4 policy | 10.9% | 7.7% |
| best of judge rollback | 10.4% | 8.2% |
| best of recovery rule with no checks | 7.4% | 5.5% |
| best of best fixed policy | 10.3% | 8.2% |

## Do the assumptions of the policy hold on new runs?

Rescue rates (share of resumed runs that pass): from or before the mistake 59.4% when the policy was built, 83.3% now; after it, without a refresh 15.5% then, 9.5% now; with a refresh 25.6% then, 26.2% now.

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
