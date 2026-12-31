# FAR-Evo second actor: results of the single analysis (ADR 0030)

Model Qwen/Qwen3-14B-AWQ (thinking), seed 6000017, store d12b968a09cb44d2. 81 clean runs, 186 fault runs, 2070 resume runs. Tasks: lab_protocol, library_fines, meeting_scheduler, order_fulfilment.

A descriptive replication, not a second confirmation. Intervals resample parent runs (2,000 draws, seed 6,000,017).

## X1: do planted mistakes cause failure?

| | Applied planted-mistake runs | Failed | Share (95% interval) | Parents | Bar | Verdict |
|---|---|---|---|---|---|---|
| Qwen/Qwen3-14B-AWQ | 186 | 82 | 44% (37% to 51%) | 47 | at least 10% | **holds** |
| Qwen3-8B, same tasks (recorded runs) | 162 | 79 | 49% (41% to 56%) | 43 | | |

## X2: failure share by mistake type (descriptive; Wilson intervals, which ignore parent clusters)

| Type | Second actor: failed / applied | Share (95% interval) | Qwen, same tasks: failed / applied | Share |
|---|---|---|---|---|
| R1 | 16 / 35 | 46% (30% to 62%) | 19 / 30 | 63% |
| T1 | 11 / 34 | 32% (19% to 49%) | 11 / 29 | 38% |
| P1 | 5 / 47 | 11% (5% to 23%) | 8 / 43 | 19% |
| M1 | 23 / 23 | 100% (86% to 100%) | 15 / 17 | 88% |
| M2 | 27 / 47 | 57% (43% to 70%) | 26 / 43 | 60% |

## X3 (primary): does the sealed risk model rank the planted-mistake steps?

185 planted steps from 47 parent runs, 4 tasks; 2061 steps in the pool (ADR 0025's pool and label).

| Model | AUC (95% interval) |
|---|---|
| Trees fitted on the Qwen data (sealed) | 0.883 (0.858 to 0.905) |
| Position only (same data) | 0.715 (0.680 to 0.751) |
| Trees minus position | 0.168 (0.136 to 0.202) |

**Carries over** (lower end of the trees' interval above 0.5): **yes**. **Beyond position** (lower end of the difference above 0): **yes**. Qwen: trees AUC 0.804 (0.751 to 0.854), position only 0.685 (0.644 to 0.729), difference +0.119 (ADR 0025, held-out tasks).

## X4: the re-read checks on corrupted memory

| | Plain re-read | Write-aware re-read | Qwen recorded: plain / write-aware |
|---|---|---|---|
| Memory-corruption mistakes found | 69 of 69 (100%) | 57 of 69 (83%) | 111 of 117 / 95 of 117 |
| Alarms on clean successful steps before the first write | 0 of 338 | 0 of 338 | 0 / 0 |
| ... after the first write | 282 of 455 (62%) | 38 of 455 (8%) | 51% / 5% |

**X4a (plain: at least 90% found, none before the first write): holds.** **X4b (write-aware: at least 70% found, at most 15% after the first write): holds.**

## X5 (exploratory): the frozen policy on the second actor's runs, in the Qwen-measured world

26 parent runs; tasks used: lab_protocol, library_fines, meeting_scheduler, order_fulfilment. Worst-case failure: frozen policy 4%, strongest simple strategy 5%, judge-guided rollback 8%.

Frozen minus strongest simple: -1.1 (-2.7 to 0.0) points. Frozen minus judge-guided rollback: -3.9 (-6.2 to -1.1) points. Smallest effect these runs could detect: 2.0 points.

Exploratory: no hypothesis, and the words supported and confirmed are not used.

## X6 (exploratory): do natural failures show in the risk score?

* Qwen/Qwen3-14B-AWQ: 81 clean runs, 15 failed. AUC of the highest score 0.631 (0.459 to 0.782); of the run's length 0.313 (0.154 to 0.469); score minus length 0.318 (0.064 to 0.558).
* Qwen3-8B recorded runs: 191 clean runs, 106 failed. AUC of the highest score 0.520 (0.444 to 0.594); of the run's length 0.614 (0.542 to 0.690); score minus length -0.094 (-0.189 to -0.004).

## What may be said (ADR 0030, section 8 and Amendment 3)

* 'Holds', 'carries over' and 'found' only for X1, X3 and X4 under their decision rules; X2, X5 and X6 are exploratory.
* This actor is of the same family and runs in the same thinking mode as Qwen3-8B. Its size and weight format differ, and it was tested on the tasks it passed in its own trial (a selected, easier subset), so no difference is attributed to one cause. It is a second size of one family, not a second family.
