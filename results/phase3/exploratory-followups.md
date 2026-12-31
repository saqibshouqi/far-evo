# Exploratory follow-ups to the phase 3 result

Computed from `policy-results.json` (sha256 1bf4e718932a3242, written by analysis code `feaa919e4cacecce`) and the campaign in `phase3`; 1000 bootstrap draws.

Not part of the protocol of ADR 0026; nothing was chosen from these numbers. Held-out tasks, four folds pooled as in the main test. Intervals are 95% bootstrap intervals of the worst-case failure rate minus the comparison policy's (negative: better). Strongest simple strategy: 10.5% worst-case failure, cost 11.96.

## 1. Which part of the recovery rule carries the gain?

Each search's chosen policy, with one thing removed at a time.

| search | variant | worst-case failure | mean failure | cost | people asked per task | against the strongest simple strategy |
|---|---|---|---|---|---|---|
| NSGA-II (the evolved policy) | as chosen | 8.5% | 4.4% | 12.58 | 0.036 | -0.019 (-0.055 to +0.056) |
| NSGA-II (the evolved policy) | no checks | 6.3% | 2.1% | 11.94 | 0.019 | -0.042 (-0.073 to -0.016) |
| NSGA-II (the evolved policy) | no checks, no judge | 6.5% | 2.2% | 11.93 | 0.018 | -0.040 (-0.072 to -0.014) |
| NSGA-II (the evolved policy) | no checks, nobody asked | 10.7% | 3.6% | 11.97 | 0.000 | +0.002 (-0.008 to +0.015) |
| NSGA-II (the evolved policy) | no checks, no judge, nobody asked | 10.7% | 3.6% | 11.96 | 0.000 | +0.003 (-0.007 to +0.015) |
| random search | as chosen | 6.1% | 2.0% | 11.94 | 0.018 | -0.044 (-0.073 to -0.020) |
| random search | no checks | 6.1% | 2.0% | 11.94 | 0.018 | -0.044 (-0.073 to -0.020) |
| random search | no checks, no judge | 6.2% | 2.1% | 11.94 | 0.018 | -0.042 (-0.073 to -0.019) |
| random search | no checks, nobody asked | 10.3% | 3.4% | 11.97 | 0.000 | -0.002 (-0.013 to +0.012) |
| random search | no checks, no judge, nobody asked | 10.4% | 3.5% | 11.97 | 0.000 | -0.001 (-0.013 to +0.013) |
| hill climbing | as chosen | 6.8% | 3.0% | 12.63 | 0.018 | -0.037 (-0.061 to +0.004) |
| hill climbing | no checks | 5.9% | 2.0% | 11.94 | 0.019 | -0.046 (-0.074 to -0.024) |
| hill climbing | no checks, no judge | 6.4% | 2.1% | 11.93 | 0.018 | -0.040 (-0.071 to -0.016) |
| hill climbing | no checks, nobody asked | 10.2% | 3.4% | 11.98 | 0.000 | -0.003 (-0.011 to +0.006) |
| hill climbing | no checks, no judge, nobody asked | 10.3% | 3.5% | 11.97 | 0.000 | -0.001 (-0.010 to +0.007) |
| greedy search | as chosen | 7.4% | 3.3% | 12.64 | 0.020 | -0.030 (-0.061 to +0.021) |
| greedy search | no checks | 6.4% | 2.2% | 11.92 | 0.019 | -0.040 (-0.068 to -0.019) |
| greedy search | no checks, no judge | 7.2% | 2.4% | 11.91 | 0.017 | -0.033 (-0.063 to -0.008) |
| greedy search | no checks, nobody asked | 10.6% | 3.6% | 11.95 | 0.000 | +0.002 (-0.005 to +0.010) |
| greedy search | no checks, no judge, nobody asked | 10.9% | 3.7% | 11.94 | 0.000 | +0.005 (-0.005 to +0.016) |

## 2. A simple strategy that may also ask people

The pre-registered simple strategies never ask a person. Here the recovery-rule grid (90 policies) and the fixed-policy grid (128) are crossed with the human thresholds 0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5 and the best is chosen on each fold's training tasks by the evolved policy's rule, within the 0.02 people limit.

| policy | worst-case failure | mean failure | cost | harm | people asked per task | against the strongest simple strategy | against the simple strategy that may ask |
|---|---|---|---|---|---|---|---|
| strongest simple strategy | 10.5% | 3.5% | 11.96 | 0.059 | 0.000 |  |  |
| strongest simple strategy that may also ask people | 8.0% | 2.7% | 11.94 | 0.059 | 0.012 | -0.025 (-0.059 to -0.001) |  |
| NSGA-II (the evolved policy), no checks | 6.3% | 2.1% | 11.94 | 0.063 | 0.019 | -0.042 (-0.073 to -0.016) | -0.017 (-0.030 to -0.004) |
| NSGA-II (the evolved policy), as chosen | 8.5% | 4.4% | 12.58 | 0.082 | 0.036 | -0.019 (-0.055 to +0.056) | +0.006 (-0.018 to +0.073) |

The simple strategy that may ask people, as chosen on each fold's training tasks:

* fold 1: cost weight 0.4, both estimator, refresh, fallback stop, human threshold 0.3, checks: none
* fold 2: cost weight 0.1, risk estimator, no refresh, fallback stop, human threshold 0.15, checks: none
* fold 3: cost weight 0.05, judge estimator, no refresh, fallback stop, human threshold 0, checks: none
* fold 4: cost weight 0.05, judge estimator, no refresh, fallback stop, human threshold 0, checks: none
