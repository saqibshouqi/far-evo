# FAR-Evo v2, campaign 2: the algorithm bake-off in cell abs-aware-v2 (development)

Every algorithm has the same runs and the same budget on every fold. Hypervolume is measured on objectives rescaled by each fold's pooled reference front (larger is better); IGD+ against that front (smaller is better). Values are the median over the runs, then the median over the folds.

| algorithm | hypervolume | IGD+ | folds with the best hypervolume | front size | seconds per run |
|---|---|---|---|---|---|
| nsga2 | 1.239 | 0.022 | 1 of 4 | 386 | 74 |
| nsga2rk | 1.241 | 0.020 | 3 of 4 | 386 | 66 |
| nsga3 | 1.228 | 0.017 | 0 of 4 | 350 | 66 |
| sms | 1.237 | 0.018 | 0 of 4 | 406 | 239 |
| moead | 1.013 | 0.111 | 0 of 4 | 20 | 108 |
| random | 1.060 | 0.111 | 0 of 4 | 165 | 126 |
| hill | 1.135 | 0.061 | 0 of 4 | 110 | 100 |
| greedy | 1.100 | 0.079 | 0 of 4 | 133 | 97 |

Pairs that differ after Holm's correction (112 tests per indicator, 5% level), hypervolume:

| fold | pair | A12 (chance the first is larger) | adjusted p |
|---|---|---|---|
| 1 | nsga2 vs moead | 1.00 | 0.0000 |
| 1 | nsga2 vs random | 1.00 | 0.0000 |
| 1 | nsga2 vs hill | 0.96 | 0.0000 |
| 1 | nsga2 vs greedy | 0.99 | 0.0000 |
| 1 | nsga2rk vs nsga3 | 0.84 | 0.0060 |
| 1 | nsga2rk vs moead | 1.00 | 0.0000 |
| 1 | nsga2rk vs random | 1.00 | 0.0000 |
| 1 | nsga2rk vs hill | 0.98 | 0.0000 |
| 1 | nsga2rk vs greedy | 0.99 | 0.0000 |
| 1 | nsga3 vs moead | 1.00 | 0.0000 |
| 1 | nsga3 vs random | 1.00 | 0.0000 |
| 1 | nsga3 vs hill | 0.97 | 0.0000 |
| 1 | nsga3 vs greedy | 0.99 | 0.0000 |
| 1 | sms vs moead | 1.00 | 0.0000 |
| 1 | sms vs random | 1.00 | 0.0000 |
| 1 | sms vs hill | 0.99 | 0.0000 |
| 1 | sms vs greedy | 1.00 | 0.0000 |
| 1 | moead vs hill | 0.05 | 0.0001 |
| 1 | moead vs greedy | 0.17 | 0.0094 |
| 1 | random vs hill | 0.00 | 0.0000 |
| 1 | random vs greedy | 0.01 | 0.0000 |
| 1 | hill vs greedy | 0.86 | 0.0030 |
| 2 | nsga2 vs moead | 1.00 | 0.0000 |
| 2 | nsga2 vs random | 1.00 | 0.0000 |
| 2 | nsga2 vs hill | 1.00 | 0.0000 |
| 2 | nsga2 vs greedy | 1.00 | 0.0000 |
| 2 | nsga2rk vs nsga3 | 0.88 | 0.0015 |
| 2 | nsga2rk vs moead | 1.00 | 0.0000 |
| 2 | nsga2rk vs random | 1.00 | 0.0000 |
| 2 | nsga2rk vs hill | 1.00 | 0.0000 |
| 2 | nsga2rk vs greedy | 1.00 | 0.0000 |
| 2 | nsga3 vs sms | 0.16 | 0.0060 |
| 2 | nsga3 vs moead | 1.00 | 0.0000 |
| 2 | nsga3 vs random | 1.00 | 0.0000 |
| 2 | nsga3 vs hill | 1.00 | 0.0000 |
| 2 | nsga3 vs greedy | 1.00 | 0.0000 |
| 2 | sms vs moead | 1.00 | 0.0000 |
| 2 | sms vs random | 1.00 | 0.0000 |
| 2 | sms vs hill | 1.00 | 0.0000 |
| 2 | sms vs greedy | 1.00 | 0.0000 |
| 2 | moead vs hill | 0.00 | 0.0000 |
| 2 | moead vs greedy | 0.00 | 0.0000 |
| 2 | random vs hill | 0.00 | 0.0000 |
| 2 | random vs greedy | 0.00 | 0.0000 |
| 3 | nsga2 vs moead | 1.00 | 0.0000 |
| 3 | nsga2 vs random | 1.00 | 0.0000 |
| 3 | nsga2 vs hill | 0.94 | 0.0001 |
| 3 | nsga2 vs greedy | 0.99 | 0.0000 |
| 3 | nsga2rk vs moead | 1.00 | 0.0000 |
| 3 | nsga2rk vs random | 1.00 | 0.0000 |
| 3 | nsga2rk vs hill | 0.92 | 0.0002 |
| 3 | nsga2rk vs greedy | 0.99 | 0.0000 |
| 3 | nsga3 vs moead | 1.00 | 0.0000 |
| 3 | nsga3 vs random | 1.00 | 0.0000 |
| 3 | nsga3 vs hill | 0.99 | 0.0000 |
| 3 | nsga3 vs greedy | 1.00 | 0.0000 |
| 3 | sms vs moead | 1.00 | 0.0000 |
| 3 | sms vs random | 1.00 | 0.0000 |
| 3 | sms vs hill | 1.00 | 0.0000 |
| 3 | sms vs greedy | 1.00 | 0.0000 |
| 3 | moead vs hill | 0.01 | 0.0000 |
| 3 | moead vs greedy | 0.07 | 0.0001 |
| 3 | random vs hill | 0.00 | 0.0000 |
| 3 | random vs greedy | 0.11 | 0.0009 |
| 3 | hill vs greedy | 0.87 | 0.0020 |
| 4 | nsga2 vs moead | 1.00 | 0.0000 |
| 4 | nsga2 vs random | 1.00 | 0.0000 |
| 4 | nsga2 vs hill | 0.99 | 0.0000 |
| 4 | nsga2 vs greedy | 0.99 | 0.0000 |
| 4 | nsga2rk vs nsga3 | 0.87 | 0.0020 |
| 4 | nsga2rk vs moead | 1.00 | 0.0000 |
| 4 | nsga2rk vs random | 1.00 | 0.0000 |
| 4 | nsga2rk vs hill | 1.00 | 0.0000 |
| 4 | nsga2rk vs greedy | 1.00 | 0.0000 |
| 4 | nsga3 vs sms | 0.14 | 0.0030 |
| 4 | nsga3 vs moead | 1.00 | 0.0000 |
| 4 | nsga3 vs random | 1.00 | 0.0000 |
| 4 | nsga3 vs hill | 0.97 | 0.0000 |
| 4 | nsga3 vs greedy | 0.97 | 0.0000 |
| 4 | sms vs moead | 1.00 | 0.0000 |
| 4 | sms vs random | 1.00 | 0.0000 |
| 4 | sms vs hill | 1.00 | 0.0000 |
| 4 | sms vs greedy | 1.00 | 0.0000 |
| 4 | moead vs random | 0.00 | 0.0000 |
| 4 | moead vs hill | 0.00 | 0.0000 |
| 4 | moead vs greedy | 0.00 | 0.0000 |
| 4 | random vs hill | 0.00 | 0.0000 |
| 4 | random vs greedy | 0.00 | 0.0000 |

**Prediction 5** (NSGA-II on random keys within 5% of mixed NSGA-II's hypervolume in at least 3 of the 4 folds): **held** (4 of 4).

* fold 1: random keys 1.265, mixed 1.255 (ratio 1.008)
* fold 2: random keys 1.347, mixed 1.337 (ratio 1.007)
* fold 3: random keys 1.217, mixed 1.222 (ratio 0.996)
* fold 4: random keys 1.056, mixed 1.039 (ratio 1.017)

## The policy each algorithm yielded, on held-out tasks

Pooled worst-case failure of the policy chosen from the algorithm's candidates, against the strongest simple strategy that may ask a person (95% interval of the difference).

Rule A:

| algorithm | evolved | simple | difference | damaged tasks |
|---|---|---|---|---|
| nsga2 | 6.0% | 6.9% | -0.94 pts (-2.65 to +1.56) | data_cleanup, grade_book |
| nsga2rk | 9.3% | 6.9% | +2.36 pts (-2.65 to +15.98) | grade_book, order_fulfilment |
| nsga3 | 6.7% | 6.9% | -0.22 pts (-1.49 to +1.94) | data_cleanup, grade_book |
| sms | 6.2% | 6.9% | -0.69 pts (-2.24 to +1.61) | data_cleanup, grade_book |
| moead | 5.8% | 6.9% | -1.13 pts (-2.51 to +0.51) | grade_book |
| random | 7.3% | 6.9% | +0.34 pts (-0.96 to +1.98) | grade_book, lab_protocol |
| hill | 6.6% | 6.9% | -0.32 pts (-1.32 to +1.18) | grade_book |
| greedy | 6.1% | 6.9% | -0.84 pts (-1.71 to +0.09) | none |

Rule B:

| algorithm | evolved | simple | difference | damaged tasks |
|---|---|---|---|---|
| nsga2 | 5.7% | 6.9% | -1.24 pts (-2.89 to +0.63) | grade_book, expense_report |
| nsga2rk | 8.7% | 6.9% | +1.75 pts (-3.25 to +15.46) | grade_book, order_fulfilment |
| nsga3 | 6.0% | 6.9% | -0.96 pts (-2.34 to +0.66) | grade_book |
| sms | 9.2% | 6.9% | +2.22 pts (-2.56 to +15.51) | grade_book, order_fulfilment |
| moead | 5.9% | 6.9% | -1.00 pts (-2.49 to +0.75) | grade_book |
| random | 7.1% | 6.9% | +0.17 pts (-1.16 to +1.89) | grade_book, lab_protocol |
| hill | 7.1% | 6.9% | +0.12 pts (-1.22 to +1.84) | grade_book, lab_protocol |
| greedy | 6.1% | 6.9% | -0.84 pts (-1.71 to +0.09) | none |

