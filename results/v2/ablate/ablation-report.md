# Which part of the frozen policy carries the gain (exploratory)

Freeze record `45a34502bc271e44`, cell abs-aware-v2, rule B, world measured. Scored on the 10 recorded tasks (404 runs, 319 planted), the same futures as the record's panel. Differences are in percentage points of worst-case failure (the mean of the worst tenth of futures); a negative number means fewer failures. Intervals: the registered bootstrap widened to cover a bootstrap of whole parent families. Development data, nothing here is a test.

The frozen policy against the strongest simple strategy that may ask: -1.20 (-2.48 to -0.34) points.

## What differs

| setting | frozen policy | strongest simple |
|---|---|---|
| check before writes that a counter-action can undo | a re-read check at risk 0.24 | no check |
| cost weight for choosing how far back to resume | 0.41 | 0.40 |
| chance of rescue below which a person is asked | 0.26 | 0.26 |

## The checks, or the recovery rule?

The settings fall in two blocks: the checks, and everything else (how far back to resume, when to ask a person, the memory refresh). Each cell is what it does to worst-case failure to have the frozen policy's block instead of the simple strategy's, changing only that block.

| block | starting from the simple strategy | starting from the frozen policy |
|---|---|---|
| checks | -0.50 (-1.78 to +0.03) | -0.41 (-1.47 to +0.04) † |
| recovery | -0.79 (-1.60 to -0.20) † | -0.70 (-1.50 to -0.14) |

## Each setting on its own

The same, one setting at a time. The second column is the frozen policy minus the frozen policy with that setting changed back. A setting that matters from one start but not the other interacts with the others. † marks a change whose policy asks more people than the limit of 0.02 per run, so it is not an allowed policy; the settings that change how many people are asked (when to ask, the memory refresh) trade against each other through that limit and are best read together. The last column averages only over pairs of allowed policies.

| setting | starting from the simple strategy | starting from the frozen policy | average over allowed starts |
|---|---|---|---|
| check before writes that a counter-action can undo | -0.50 (-1.78 to +0.03) | -0.41 (-1.47 to +0.04) † | -0.50 |
| cost weight for choosing how far back to resume | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) | +0.00 |
| chance of rescue below which a person is asked | -0.79 (-1.60 to -0.20) † | -0.70 (-1.50 to -0.14) | -0.70 |

Among the changes that keep the simple strategy within the limit, the one that lowers its failure most is the check before writes that a counter-action can undo, at -0.50 (-1.78 to +0.03) points.

## Failures rescued and successes broken

The share of runs of each kind that end in failure, averaged over the futures and unweighted over runs. It is not the pooled failure rate of the other tables, which weights the runs by how often a mistake is planted. The simulator replays the clean successes and the planted runs, so a clean run that failed on its own is not among them. Read the first row as the share of the planted failures that are still failures at the end (one minus it is the share rescued) and the second as the share of runs that would have succeeded that the policy breaks. Lower is better in both rows.

| kind of run | runs | frozen policy | strongest simple | judge rollback |
|---|---|---|---|---|
| planted runs that fail on their own | 154 | 44.15% | 55.98% | 82.40% |
| runs that succeed on their own | 250 | 0.13% | 0.00% | 0.00% |

## Every mixture

'Allowed' means it asks at most 0.02 people per run on average, the limit every searched policy had to keep.

| mixture | worst-case failure | against the frozen policy | cost | harm | people asked per run | allowed |
|---|---|---|---|---|---|---|
| strongest simple | 7.43% | +1.20 (+0.34 to +2.48) | 11.92 | 0.059 | 0.016 | yes |
| simple strategy with the frozen policy's checks | 6.93% | +0.70 (+0.14 to +1.50) | 11.97 | 0.057 | 0.015 | yes |
| simple strategy with the frozen policy's cost weight for choosing how far back to resume | 7.43% | +1.20 (+0.34 to +2.48) | 11.92 | 0.058 | 0.016 | yes |
| simple strategy with the frozen policy's chance of rescue below which a person is asked | 6.64% | +0.41 (-0.04 to +1.47) | 11.91 | 0.058 | 0.020 | no |
| simple strategy with the frozen policy's check before writes that a counter-action can undo and cost weight for choosing how far back to resume | 6.93% | +0.70 (+0.14 to +1.50) | 11.96 | 0.057 | 0.015 | yes |
| simple strategy with the frozen policy's check before writes that a counter-action can undo and chance of rescue below which a person is asked | 6.23% | +0.00 (+0.00 to +0.00) | 11.96 | 0.056 | 0.020 | yes |
| simple strategy with the frozen policy's recovery | 6.64% | +0.41 (-0.04 to +1.47) | 11.91 | 0.057 | 0.020 | no |
| frozen policy | 6.23% | - | 11.96 | 0.056 | 0.020 | yes |

## Other policies and the upper bounds

The oracle rows know where the mistake is: they bound what better attribution or better checks could give, and no real policy can reach them. They are not held to the people-asked limit.

| policy | worst-case failure | against the frozen policy | cost | harm | people asked per run |
|---|---|---|---|---|---|
| judge rollback | 10.37% | +4.14 (+2.32 to +5.89) | 11.96 | 0.059 | 0.000 |
| frozen policy, knowing the mistake step when it recovers | 4.42% | -1.81 (-3.08 to -0.81) | 11.94 | 0.052 | 0.026 |
| frozen policy, stopping exactly at the mistake | 3.44% | -2.79 (-3.99 to -1.55) | 11.96 | 0.028 | 0.011 |
| frozen policy, with both oracles | 1.99% | -4.24 (-5.64 to -2.94) | 11.96 | 0.024 | 0.000 |
| strongest simple, knowing the mistake step when it recovers | 4.58% | -1.66 (-2.85 to -0.68) | 11.90 | 0.055 | 0.028 |
