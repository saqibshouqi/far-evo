# FAR-Evo v2, campaign3: the algorithm bake-off in cell abs-aware-v2 (development)

Every algorithm has the same runs and the same budget on every fold. Hypervolume is measured on objectives rescaled by each fold's pooled reference front (larger is better); IGD+ against that front (smaller is better). Values are the median over the runs, then the median over the folds.

| algorithm | hypervolume | IGD+ | folds with the best hypervolume | front size | seconds per run |
|---|---|---|---|---|---|
| tpe | 1.178 | 0.068 | 0 of 4 | 147 | 334 |
| nsga2 | 1.297 | 0.028 | 4 of 4 | 157 | 9 |
| random | 1.107 | 0.098 | 0 of 4 | 82 | 10 |

Pairs that differ after Holm's correction (12 tests per indicator, 5% level), hypervolume:

| fold | pair | A12 (chance the first is larger) | adjusted p |
|---|---|---|---|
| 1 | tpe vs nsga2 | 0.01 | 0.0022 |
| 1 | nsga2 vs random | 1.00 | 0.0022 |
| 2 | tpe vs nsga2 | 0.16 | 0.0453 |
| 2 | tpe vs random | 1.00 | 0.0022 |
| 2 | nsga2 vs random | 1.00 | 0.0022 |
| 3 | tpe vs nsga2 | 0.07 | 0.0066 |
| 3 | nsga2 vs random | 1.00 | 0.0022 |
| 4 | tpe vs nsga2 | 0.01 | 0.0022 |
| 4 | nsga2 vs random | 1.00 | 0.0022 |
