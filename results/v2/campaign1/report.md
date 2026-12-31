# FAR-Evo v2, campaign 1: the eight cells on held-out tasks (development)

Every number below is **development**: a policy was chosen in each cell on the training tasks of each fold and scored on the tasks that fold held out, with the assumed ranges for what cannot be measured. Nothing here is a confirmation (ADR 0028, section 3). The strongest simple strategy that may ask a person is chosen in each cell's own world.

## Rule A (lowest worst-case failure)

| cell | evolved | simple | difference (95% interval) | worst task, evolved | damaged tasks | checks per fold |
|---|---|---|---|---|---|---|
| abs-plain-v1 | 6.6% | 6.9% | -0.28 pts (-1.64 to +3.09) | 11.5% | data_cleanup, grade_book, library_fines | [4, 5, 3, 3] |
| abs-plain-v2 | 6.9% | 6.9% | -0.05 pts (-1.31 to +3.28) | 11.5% | data_cleanup, grade_book, library_fines | [3, 2, 1, 0] |
| abs-aware-v1 | 6.6% | 6.9% | -0.31 pts (-1.76 to +3.94) | 4.0% | data_cleanup, grade_book, expense_report | [4, 5, 2, 4] |
| abs-aware-v2 | 6.0% | 6.9% | -0.94 pts (-2.65 to +1.56) | 3.9% | data_cleanup, grade_book | [2, 2, 3, 0] |
| qua-plain-v1 | 9.9% | 6.9% | +2.95 pts (-1.16 to +15.80) | 39.4% | grade_book, order_fulfilment | [1, 2, 0, 1] |
| qua-plain-v2 | 9.7% | 6.9% | +2.76 pts (-1.60 to +15.76) | 39.4% | grade_book, order_fulfilment | [1, 1, 1, 0] |
| qua-aware-v1 | 10.1% | 6.9% | +3.13 pts (-1.06 to +15.85) | 39.2% | grade_book, order_fulfilment | [2, 1, 0, 0] |
| qua-aware-v2 | 9.9% | 6.9% | +2.97 pts (-1.16 to +15.73) | 39.0% | grade_book, order_fulfilment | [1, 1, 0, 0] |

## Rule B (lowest worst-task failure)

| cell | evolved | simple | difference (95% interval) | worst task, evolved | damaged tasks | checks per fold |
|---|---|---|---|---|---|---|
| abs-plain-v1 | 7.3% | 6.9% | +0.40 pts (-1.40 to +4.69) | 14.8% | grade_book, library_fines | [4, 5, 3, 4] |
| abs-plain-v2 | 7.4% | 6.9% | +0.42 pts (-1.66 to +5.73) | 16.9% | grade_book, library_fines | [4, 2, 2, 1] |
| abs-aware-v1 | 5.6% | 6.9% | -1.33 pts (-3.08 to +0.80) | 3.6% | grade_book | [3, 4, 3, 4] |
| abs-aware-v2 | 5.7% | 6.9% | -1.24 pts (-2.89 to +0.63) | 3.3% | grade_book, expense_report | [2, 3, 2, 2] |
| qua-plain-v1 | 6.3% | 6.9% | -0.62 pts (-2.02 to +1.13) | 4.5% | grade_book | [2, 0, 2, 2] |
| qua-plain-v2 | 9.4% | 6.9% | +2.49 pts (-1.85 to +15.61) | 39.4% | grade_book, order_fulfilment | [2, 1, 2, 2] |
| qua-aware-v1 | 9.4% | 6.9% | +2.46 pts (-1.95 to +15.63) | 39.0% | grade_book, order_fulfilment | [2, 2, 1, 2] |
| qua-aware-v2 | 9.9% | 6.9% | +3.00 pts (-1.17 to +15.70) | 39.0% | grade_book, order_fulfilment | [1, 1, 1, 2] |

A task is **damaged** when the evolved policy's worst-case failure exceeds the simple strategy's by more than 2 points. ADR 0026's policy damaged 2 tasks of 10.

## The registered predictions (ADR 0028, section 7)

**P1** (qua beats abs on the held-out worst task, at least 3 of 4 folds, in at least three quarters of the pair-and-rule combinations): **did not hold** (0 of 8).

| pair | folds won by qua |
|---|---|
| A: qua-plain-v1 vs abs-plain-v1 | 1 of 4 |
| A: qua-aware-v1 vs abs-aware-v1 | 2 of 4 |
| A: qua-plain-v2 vs abs-plain-v2 | 1 of 4 |
| A: qua-aware-v2 vs abs-aware-v2 | 0 of 4 |
| B: qua-plain-v1 vs abs-plain-v1 | 2 of 4 |
| B: qua-aware-v1 vs abs-aware-v1 | 1 of 4 |
| B: qua-plain-v2 vs abs-plain-v2 | 1 of 4 |
| B: qua-aware-v2 vs abs-aware-v2 | 1 of 4 |

**P2** (v2 cells choose at most 3 checks at the median, v1 cells at least 4): **did not hold**.

* rule A: median 1.0 active classes in the v2 cells, 2.0 in the v1 cells
* rule B: median 2.0 active classes in the v2 cells, 2.5 in the v1 cells

**P3** (qua-aware-v2 beats abs-plain-v1 by at least one point of pooled worst-case failure): **did not hold**.

* rule A: abs-plain-v1 6.6%, qua-aware-v2 9.9% (gain -3.25 points)
* rule B: abs-plain-v1 7.3%, qua-aware-v2 9.9% (gain -2.60 points)

**P4** (the strongest simple strategy that may ask is within two points of the best cell's policy): **held**.

* rule A: best cell abs-aware-v2, evolved 6.0%, simple 6.9% (simple minus evolved +0.94 points)
* rule B: best cell abs-aware-v1, evolved 5.6%, simple 6.9% (simple minus evolved +1.33 points)

Prediction 5 (NSGA-II on random keys against mixed NSGA-II) needs the bake-off of campaign 2.

## The policies chosen in each cell

* abs-plain-v1, rule A:
  * fold 1: `umu-m | lambda 0.48 theta 0.18 no refresh the risk model go half way further back`
  * fold 2: `muumu | lambda 0.54 theta 0.17 no refresh the risk model stop`
  * fold 3: `-rrm- | lambda 0.51 theta 0.17 no refresh the risk model start again from the beginning if that is allowed`
  * fold 4: `-rur- | lambda 0.52 theta 0.16 no refresh the risk model and an LLM judge together go half way further back`
* abs-plain-v1, rule B:
  * fold 1: `umu-m | lambda 0.48 theta 0.18 no refresh the risk model go half way further back`
  * fold 2: `muuuu | lambda 0.17 theta 0.16 no refresh the risk model stop`
  * fold 3: `urr-- | lambda 0.56 theta 0.17 no refresh the risk model start again from the beginning if that is allowed`
  * fold 4: `m-urm | lambda 0.50 theta 0.16 no refresh the risk model go half way further back`
* abs-plain-v2, rule A:
  * fold 1: `u-uu- | lambda 0.50 theta 0.18 no refresh the risk model go half way further back`
  * fold 2: `mu--- | lambda 0.54 theta 0.16 no refresh the risk model stop`
  * fold 3: `--r-- | lambda 0.51 theta 0.17 no refresh the risk model start again from the beginning if that is allowed`
  * fold 4: `----- | lambda 0.53 theta 0.16 no refresh the risk model and an LLM judge together start again from the beginning if that is allowed`
* abs-plain-v2, rule B:
  * fold 1: `-rmrr | lambda 0.31 theta 0.18 no refresh the risk model and an LLM judge together stop`
  * fold 2: `--ur- | lambda 0.16 theta 0.16 no refresh the risk model stop`
  * fold 3: `--ru- | lambda 0.56 theta 0.17 no refresh the risk model start again from the beginning if that is allowed`
  * fold 4: `m---- | lambda 0.54 theta 0.24 refresh the risk model go half way further back`
* abs-aware-v1, rule A:
  * fold 1: `urru- | lambda 0.50 theta 0.18 no refresh the risk model go half way further back`
  * fold 2: `murrm | lambda 0.52 theta 0.17 no refresh the risk model stop`
  * fold 3: `---uu | lambda 0.41 theta 0.16 no refresh the risk model and an LLM judge together stop`
  * fold 4: `r-umr | lambda 0.49 theta 0.16 no refresh the risk model start again from the beginning if that is allowed`
* abs-aware-v1, rule B:
  * fold 1: `-mru- | lambda 0.50 theta 0.18 no refresh the risk model start again from the beginning if that is allowed`
  * fold 2: `r-urr | lambda 0.15 theta 0.16 no refresh the risk model stop`
  * fold 3: `r-r-u | lambda 0.81 theta 0.16 no refresh the risk model and an LLM judge together start again from the beginning if that is allowed`
  * fold 4: `urrr- | lambda 0.28 theta 0.25 refresh the risk model and an LLM judge together stop`
* abs-aware-v2, rule A:
  * fold 1: `--ru- | lambda 0.37 theta 0.30 refresh the risk model start again from the beginning if that is allowed`
  * fold 2: `m-u-- | lambda 0.49 theta 0.17 no refresh the risk model stop`
  * fold 3: `-ruu- | lambda 0.42 theta 0.17 no refresh the risk model and an LLM judge together stop`
  * fold 4: `----- | lambda 0.53 theta 0.16 no refresh the risk model and an LLM judge together start again from the beginning if that is allowed`
* abs-aware-v2, rule B:
  * fold 1: `--ru- | lambda 0.37 theta 0.30 refresh the risk model start again from the beginning if that is allowed`
  * fold 2: `r-uu- | lambda 0.06 theta 0.26 refresh the risk model stop`
  * fold 3: `-rr-- | lambda 0.88 theta 0.16 no refresh the risk model and an LLM judge together start again from the beginning if that is allowed`
  * fold 4: `--rm- | lambda 0.58 theta 0.24 refresh the risk model stop`
* qua-plain-v1, rule A:
  * fold 1: `--u-- | lambda 0.49 theta 0.18 no refresh the risk model go half way further back`
  * fold 2: `--uu- | lambda 0.13 theta 0.15 no refresh the risk model go half way further back`
  * fold 3: `----- | lambda 0.39 theta 0.16 no refresh the risk model and an LLM judge together stop`
  * fold 4: `u---- | lambda 0.27 theta 0.25 refresh the risk model and an LLM judge together stop`
* qua-plain-v1, rule B:
  * fold 1: `--uu- | lambda 0.24 theta 0.18 no refresh the risk model and an LLM judge together stop`
  * fold 2: `----- | lambda 0.16 theta 0.15 no refresh the risk model stop`
  * fold 3: `m--m- | lambda 0.53 theta 0.16 no refresh the risk model start again from the beginning if that is allowed`
  * fold 4: `m--m- | lambda 0.92 theta 0.24 refresh the risk model go half way further back`
* qua-plain-v2, rule A:
  * fold 1: `--u-- | lambda 0.34 theta 0.30 refresh the risk model go half way further back`
  * fold 2: `--u-- | lambda 0.14 theta 0.15 no refresh the risk model stop`
  * fold 3: `---m- | lambda 0.53 theta 0.17 no refresh the risk model start again from the beginning if that is allowed`
  * fold 4: `----- | lambda 0.53 theta 0.16 no refresh the risk model and an LLM judge together start again from the beginning if that is allowed`
* qua-plain-v2, rule B:
  * fold 1: `--uu- | lambda 0.26 theta 0.18 no refresh the risk model and an LLM judge together stop`
  * fold 2: `--u-- | lambda 0.04 theta 0.16 no refresh the risk model stop`
  * fold 3: `m--m- | lambda 0.54 theta 0.17 no refresh the risk model start again from the beginning if that is allowed`
  * fold 4: `m--m- | lambda 0.63 theta 0.24 refresh the risk model go half way further back`
* qua-aware-v1, rule A:
  * fold 1: `--uu- | lambda 0.34 theta 0.30 refresh the risk model go half way further back`
  * fold 2: `--u-- | lambda 0.12 theta 0.25 refresh the risk model stop`
  * fold 3: `----- | lambda 0.43 theta 0.16 no refresh the risk model and an LLM judge together stop`
  * fold 4: `----- | lambda 0.35 theta 0.25 refresh the risk model and an LLM judge together stop`
* qua-aware-v1, rule B:
  * fold 1: `--rr- | lambda 0.37 theta 0.30 refresh the risk model stop`
  * fold 2: `--uu- | lambda 0.16 theta 0.15 no refresh the risk model stop`
  * fold 3: `---m- | lambda 0.64 theta 0.16 no refresh the risk model and an LLM judge together stop`
  * fold 4: `u--m- | lambda 0.49 theta 0.16 no refresh the risk model start again from the beginning if that is allowed`
* qua-aware-v2, rule A:
  * fold 1: `--u-- | lambda 0.33 theta 0.30 refresh the risk model go half way further back`
  * fold 2: `--u-- | lambda 0.15 theta 0.26 refresh the risk model stop`
  * fold 3: `----- | lambda 0.39 theta 0.16 no refresh the risk model and an LLM judge together stop`
  * fold 4: `----- | lambda 0.46 theta 0.16 no refresh the risk model and an LLM judge together stop`
* qua-aware-v2, rule B:
  * fold 1: `--r-- | lambda 0.33 theta 0.30 refresh the risk model stop`
  * fold 2: `--u-- | lambda 0.15 theta 0.26 refresh the risk model stop`
  * fold 3: `---m- | lambda 0.56 theta 0.16 no refresh the risk model start again from the beginning if that is allowed`
  * fold 4: `m--r- | lambda 0.49 theta 0.16 no refresh the risk model start again from the beginning if that is allowed`
