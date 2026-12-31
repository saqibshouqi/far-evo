# Where the frozen policy loses: adversarial worlds (exploratory)

The record was searched in the **measured** world. The box holds the worlds: assumed, measured. A point of the box fixes every uncertain quantity; each point is replayed over 60 random futures, the same draws at every point. The metric is the failure rate (mean failure). Development data only; no fresh run was used. Differences are the frozen policy minus the strongest simple strategy that may ask, in points of failure rate (negative: the frozen policy is better).

## The box

| Quantity | assumed | measured | box |
|---|---|---|---|
| fault frequency | 0.01 to 0.30 | 0.01 to 0.30 | 0.01 to 0.30 |
| second hit | 0.50 to 0.95 | 0.33 to 0.51 | 0.33 to 0.95 |
| second false alarm | 0.01 to 0.10 | 0.11 to 0.17 | 0.01 to 0.17 |
| judge exact | 0.35 to 0.65 | 0.26 to 0.46 | 0.26 to 0.65 |
| task check miss | 0.00 to 0.10 | 0.00 to 0.10 | 0.00 to 0.10 |
| human resolves | 0.70 to 1.00 | 0.33 to 1.00 | 0.33 to 1.00 |

At the middle of the box the frozen policy fails 1.2% of the time, the strongest simple strategy 1.5% and judge-guided rollback 2.2% (difference -0.28 points).

## Tornado: one quantity at a time

| Quantity | from | to | difference at the low end | at the high end | swing |
|---|---|---|---|---|---|
| fault frequency | 0.01 | 0.30 | -0.05 | -1.55 | 1.50 |
| human resolves | 0.33 | 1.00 | -0.21 | -0.36 | 0.15 |
| task check miss | 0.00 | 0.10 | -0.29 | -0.27 | 0.02 |
| second hit | 0.33 | 0.95 | -0.28 | -0.28 | 0.00 |
| second false alarm | 0.01 | 0.17 | -0.28 | -0.28 | 0.00 |
| judge exact | 0.26 | 0.65 | -0.28 | -0.28 | 0.00 |

## A cloud of worlds

In **400 of 400** worlds spread evenly over the box the frozen policy has the lower failure rate. The difference has median -0.27 points; 90% of the worlds lie between -1.36 and -0.06 (extremes -1.87 and -0.04).

## The adversary

**The world where the frozen policy does worst** (found in 608 evaluations): fault frequency 0.01, second hit 0.75, second false alarm 0.13, judge exact 0.63, task check miss 0.10, human resolves 0.33. There the frozen policy fails 0.3%, the strongest simple strategy 0.3% and judge-guided rollback 0.4%; the difference is -0.04 points.

**The world where it does best** (found in 608 evaluations): fault frequency 0.30, second hit 0.41, second false alarm 0.03, judge exact 0.35, task check miss 0.00, human resolves 1.00. There the frozen policy fails 3.8%, the strongest simple strategy 5.9% and judge-guided rollback 12.0%; the difference is -2.04 points.

## Prediction 8 (registered in ADR 0028, amendment 1g)

The prediction was: the largest swing of the difference is the people's rate (human_resolves). The largest swing is **fault frequency**, so it **did not hold**.

Reading it: these are worlds of a simulator built from the recorded runs. They show which assumptions the comparison is most sensitive to and how far they would have to move to reverse it; they do not say how likely any of those worlds is.
