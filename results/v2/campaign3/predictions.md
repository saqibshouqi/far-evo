# Campaign 3: the Bayesian comparator (ADR 0028, amendment 1d), exploratory

* Prediction 6 (NSGA-II's median hypervolume above TPE's in at least 3 of 4 folds): **held** (4 of 4 folds).
* Prediction 7 (TPE's above random search's in at least 3 of 4 folds): **held** (4 of 4 folds).

| fold | NSGA-II | TPE | random | NSGA-II above TPE | TPE above random |
|---|---|---|---|---|---|
| 1 | 1.335 | 1.227 | 1.199 | yes | yes |
| 2 | 1.259 | 1.192 | 0.937 | yes | yes |
| 3 | 1.197 | 1.089 | 1.075 | yes | yes |
| 4 | 1.364 | 1.164 | 1.139 | yes | yes |

Hypervolumes are median values over the 10 runs of a fold, on the footing of campaign 3's own pooled reference front, so they
are not comparable with campaign 2's.
