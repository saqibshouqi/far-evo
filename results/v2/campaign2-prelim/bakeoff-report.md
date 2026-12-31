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
