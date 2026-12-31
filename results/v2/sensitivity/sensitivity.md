# H4: how much the result rests on what was assumed

The record was searched in the **measured** world. Worlds compared: assumed, measured; `assumed` is the reference. Development data only; no fresh run was used.

## The worlds

| Quantity | assumed | measured |
|---|---|---|
| fault frequency | 0.01 to 0.30 | 0.01 to 0.30 |
| second hit | 0.50 to 0.95 | 0.33 to 0.51 |
| second false alarm | 0.01 to 0.10 | 0.11 to 0.17 |
| judge exact | 0.35 to 0.65 | 0.26 to 0.46 |
| task check miss | 0.00 to 0.10 | 0.00 to 0.10 |
| human resolves | 0.70 to 1.00 | 0.33 to 1.00 |

## Does the ranking of the panel change?

* **assumed against measured.** Kendall's tau over the panel: worst-case failure: +0.91, mean failure: +1.00, cost: +0.86, harm: +0.77. Frozen policy minus strongest simple strategy, worst-case failure: -1.5 points against -1.2 points; the verdict keeps its sign.

## Worst-case failure of the panel, by world

| Policy | assumed | measured |
|---|---|---|
| frozen policy | 5.0% | 6.2% |
| strongest simple | 6.4% | 7.4% |
| judge rollback | 10.2% | 10.4% |
| fold 1 policy | 4.2% | 6.0% |
| fold 2 policy | 9.6% | 9.7% |
| fold 3 policy | 8.8% | 8.9% |
| fold 4 policy | 10.2% | 10.9% |
| best of judge rollback | 10.2% | 10.4% |
| best of recovery rule with no checks | 6.4% | 7.4% |
| best of best fixed policy | 10.2% | 10.3% |

## Break-even: how often a person who is asked must put things right

Frozen policy minus strongest simple strategy, in points of worst-case failure (negative: the frozen policy is better).

| People resolve | assumed | measured |
|---|---|---|
| 0.0 | -0.6 | -0.6 |
| 0.1 | -0.7 | -0.7 |
| 0.2 | -0.7 | -0.7 |
| 0.3 | -0.8 | -0.8 |
| 0.4 | -1.0 | -1.0 |
| 0.5 | -1.1 | -1.1 |
| 0.6 | -1.2 | -1.2 |
| 0.7 | -1.4 | -1.4 |
| 0.8 | -1.4 | -1.4 |
| 0.9 | -1.6 | -1.6 |
| 1.0 | -1.7 | -1.7 |

* assumed: the frozen policy is better at every level tried.
* measured: the frozen policy is better at every level tried.

Reading it: if the verdict keeps its sign and the break-even level lies outside the range a person could plausibly reach, the result does not hinge on that assumption. If it does hinge, the report says so beside the result.
