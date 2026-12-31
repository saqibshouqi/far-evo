# ADR 0025: FAR-Evo's risk model and checks are judged on tasks they never saw, against a position-only baseline

**Status:** accepted (FAR-Evo phase 2, modules M2 and M3, 23 Dec 2026). The protocol below was written **before the first
run on the frozen data**; anything changed after that run is listed under "Changes after the first real run".

## Context

FAR-Evo's genetic search decides, per class of action, when to run a check and how far to roll back. It needs two things
the stored runs do not contain: a **risk score** for each proposed action (how likely it is the planted mistake, from what
a live system can see) and a **verdict** from each cheap check at each step. The score triggers checks and, divided by its
sum over a failed run's steps, gives the chance that each step was the mistake, the `Pr(k)` of the recovery rule.

Two risks need guarding against. A model can look good because planted mistakes sit at predictable steps (a **position**
effect), not because it sees anything wrong. And a score can be inflated if the model, its settings or its calibration
saw the tasks it is judged on.

## Decision

* **Rows.** Every step of every clean run and of every planted run whose edit was applied, read through `farevo.view`
  (`farevo steps`). A planted run's steps before its fork point are copies of its parent's, marked `own = False`, so
  nothing is counted twice. Restart runs are not rows.
* **What a model learns from.** Own rows with an action, of successful clean runs and of every applied planted run.
  Natural failures are left out: their mistake step is unknown. **Label:** 1 only at the planted mistake step
  (`injected_step`); every other step is 0, including the steps after the mistake and the parent's step at the same place.
* **Inputs, fixed now** (`farevo.features.FEATURE_NAMES`, 32 numbers): the position (step, share of the budget used,
  steps left); the proposed tool's class (R, C, K, P, I, or unknown); what came before (reads, writes, trace-leaving and
  irreversible calls, errors, whether the last call failed, steps since a write, distinct tools, length of the last
  result); the arguments (how many, of which kind); how many of them appear in the task or in an earlier result; and
  repeats (exact repeat, repeat of the previous step, earlier calls of the same tool, parameters that changed or are
  new). **Never inputs:** the fault record, the agent's thought text (the injector rewrites it), task-checker messages and
  subgoal flags, the model's original reply, timing. A test deletes the whole fault table, rewrites every stored thought
  and requires every feature and check verdict to stay identical (`tests/test_steptable.py`).
* **Folds.** The ten tasks that have planted mistakes are split into held-out groups of 3, 3, 2 and 2 by a seeded shuffle
  (seed 4,000,037). Four models per kind are fitted, each without one group. `bug_triage` and `inventory_reorder` have no
  clean successes, so no planted mistakes: they are scored by the mean of the four models and enter no metric.
* **Models.** `position` (gradient-boosted trees on the three position numbers only), `logistic` (standardised logistic
  regression) and `gbt` (scikit-learn `HistGradientBoostingClassifier`, no early stopping). Settings come from a small
  grid chosen by log-loss under 5-fold cross-validation **grouped by task inside the training tasks**
  (logistic alpha 0.3 to 30; trees: depth 2 to 4, learning rate 0.05 or 0.1, 60 or 150 rounds). Optuna, optional in the
  proposal, is not used.
* **Calibration.** A sigmoid (Platt) fitted on those out-of-fold scores of the training tasks. Isotonic is available as a
  sensitivity check (`--calibration isotonic`). Probabilities are clipped to [0.0001, 0.9999]. They hold at the data's own
  mistake rate; `rebase_prior` moves them to another fault frequency (log-odds shift) for the simulator.
* **Scores kept for the simulator** (`risk-scores.csv`): for each fold, a score for every row: out-of-fold on that
  fold's training tasks and held-out on its test tasks. A policy evolved on training tasks is therefore never judged on
  scores a model made for rows it had learned from.
* **Metrics, on held-out tasks only.**
  1. AUC, average precision, Brier score, calibration error (before and after calibrating).
  2. **Paired accuracy:** the planted step against the same step of its clean parent (same position, same earlier
     history); ties count half. The position model scores exactly 50% by construction.
  3. **Locating the mistake in a failed planted run:** `Pr(k)` is each step's score over the run's steps; report the
     share of cases where the top step is the mistake, where it is at or before it, and the probability on the mistake,
     against "always the last step" and "every step equally likely". Ties share the credit.
  4. By fault type, by fold, permutation importance of the trees, mistake rate by action class.
  5. **Checks** (`rule`, `re-read`, from the stored runs, no model call): hit rate at mistake steps by fault type, false
     alarms at steps of clean successful runs by action class and by whether the agent had written anything yet, alarms
     after the mistake, read-only calls per check.
* **Intervals.** 95% percentile intervals from 1,000 two-level bootstrap draws: tasks with replacement, then parent runs
  with replacement inside each drawn task, because the rows and the planted runs of one parent are not independent.
  Differences between models use the same draws.
* **The claim that matters.** "The learned model finds mistakes beyond where they are planted" is made only if the lower
  end of the interval for (model minus position) AUC is above zero. Otherwise it is reported as not shown. No claim
  that one learned model beats the other is made unless that difference's interval excludes zero.
* **The two checks.** The *rule check* alarms on an identifier not found in the task or any earlier result, a number
  not found there unless it is a whole number below 10, a repeated call to a hard-to-undo tool (classes K, P, I), and a
  just-failed call repeated unchanged. The *re-read check* repeats the earlier successful read-only calls on the world
  as it is now and alarms if any remembered result differs (study 1's `refresh_memory`, unchanged). The re-read check
  therefore finds a corrupted memory by construction, and also alarms when the agent's own writes changed what a read
  returns: that false alarm is measured, not assumed away.
* **Not measured.** A language-model judge and a second-model check need GPU time that is no longer available (the
  collection is frozen). The simulator draws their hit and false-alarm rates.
* **Safe by construction.** The frozen file is only ever opened through `Store.open_readonly` (`immutable`, no journal
  file, no write); a test confirms a read-only file's bytes and modification time are unchanged by `farevo steps`.
  scikit-learn and numpy are an optional `analysis` extra, so the Kaggle install (`uv sync --no-dev`) is unchanged, and a
  test confirms importing the command line does not import them.

## What had been seen before writing this

About a dozen planted runs were read step by step, in the mock campaign and in the frozen data, to design the features: an
identifier fault takes its wrong value from an earlier result, a number fault likewise, a skipped step is an exact repeat
of the last read, a memory fault starts in memory and the action at its first step need not be wrong. No model score,
check hit rate or false-alarm rate had been computed on the frozen data.

## Predictions, stated so that the results cannot be explained after the fact

* The position model is above chance (AUC above 0.5), because faults are planted at chosen steps.
* The learned models do best on the skipped step (P1, a repeat) and worst on wrong numbers and identifiers (R1, T1) and
  on corrupted memory (M1, M2): the values are taken from earlier text, so no grounding feature can flag them, and the
  action at a memory fault's first step is the agent's own. The rule check should therefore hit rarely.
* The re-read check hits nearly every memory fault, and its false-alarm rate is near zero before the agent's first write
  and high after it.
* Calibration error after calibrating is small (below 0.01) on held-out tasks.

## Consequences

* New code in `src/farevo/`: `features.py`, `checks.py`, `steptable.py`, `risk.py`, `riskeval.py`, `riskreport.py`, the commands
  `farevo steps` and `farevo risk`, `Store.open_readonly`, and 87 new tests (153 in all). Nothing in the first study's package changes, no model is called, nothing is spent, and the stored data are untouched (the code hash of
  `farevo` changes; it is not part of the data fingerprint).
* The simulator (phase 3) reads `risk-scores.csv` and the check verdicts from `steps.csv`.
* With 141 planted failures from 67 parent runs on ten tasks, the intervals are wide and cluster-aware by design.

## Results (frozen data, 23 Dec 2026)

Code version `a11bffd365a38017`; step table from `farevo-frozen.sqlite` (SHA-256 `addc6937…66c2`). 6,288 step rows from
191 clean and 319 planted runs; 3,015 steps learned from, with 318 planted mistakes from 81 parent runs on ten tasks (one
planted step has no action, so it cannot be scored); mistakes are 10.5% of the steps. Files: `results/phase2/`
(reports and numbers), and `data/final/` (step table, scores for the simulator; rebuilt by the commands in
`docs/reproduce.md`).

**Primary run (the protocol above, seed 4,000,037).**

| Model | AUC (95% interval) | Planted step ranked above its clean twin | Names the mistake in a failed run |
|---|---|---|---|
| Position only | 0.685 (0.644 to 0.729) | 50.0% by construction | 14.0% (2.1 to 32.7) |
| Logistic regression | 0.765 (0.694 to 0.832) | 61.6% (54.6 to 67.9) | 24.7% (12.8 to 37.1) |
| Gradient-boosted trees | 0.804 (0.751 to 0.854) | 65.4% (61.9 to 69.3) | 33.1% (22.4 to 43.4) |

Naming the mistake is judged on 154 failed planted runs; by chance it is 9.4%, "always the last step" gets 1.3%.
**The claim that matters:** gradient-boosted trees minus position-only is +0.119 AUC (0.078 to 0.160), so the claim is
made for the trees. Logistic regression minus position is +0.081 (-0.006 to 0.144): **not shown** under the rule fixed
above, although its average-precision gain is clear (+0.186, 0.097 to 0.291).

**Sensitivity (run after the primary result; not part of the protocol).** Same step table, one thing changed each time.

| Analysis | Trees AUC | Trees minus position | Logistic minus position |
|---|---|---|---|
| Primary | 0.804 | +0.119 (0.078 to 0.160) | +0.081 (-0.006 to 0.144) |
| Isotonic calibration | 0.788 | +0.104 (0.061 to 0.147) | +0.077 (-0.001 to 0.136) |
| Another fold split (seed 4,000,038) | 0.833 | +0.149 (0.124 to 0.170) | +0.141 (0.103 to 0.175) |
| Leave one task out (10 folds) | 0.824 | +0.136 (0.107 to 0.162) | +0.128 (0.086 to 0.165) |

The trees beat the position baseline in all four. Logistic regression does so in two and is borderline in two, so the
split of tasks matters; the pooled AUC of the trees ranges from 0.79 to 0.83.

**Where the gain comes from (AUC against all non-mistake steps, primary run).**

| Fault type | Mistakes | Position only | Logistic | Trees |
|---|---|---|---|---|
| P1 skipped step | 81 | 0.52 | 0.96 | **0.97** |
| M1 corrupted memory | 37 | 0.83 | 0.77 | 0.84 |
| M2 corrupted memory | 80 | 0.77 | 0.69 | 0.75 |
| R1 wrong number | 59 | 0.68 | 0.73 | 0.72 |
| T1 wrong identifier | 61 | 0.70 | 0.64 | 0.71 |

Nearly all of the gain over position comes from the skipped step, which the injector builds as an exact repeat of the
last read (`repeat_exact` is the feature the trees rely on most: AUC falls by 0.13 when it is shuffled). For the other
four types the trees are within 0.04 of position alone. Position itself is strong for corrupted memory because that fault
starts about half way through a run.

**The checks (steps of the stored runs).**

| | Hit rate at the mistake | False alarms, clean steps | Before the first write | After it |
|---|---|---|---|---|
| Rule check | 15.4% (49 of 318) | 14.4% (138 of 956) | 7.1% (27 of 378) | 19.2% (111 of 578) |
| Re-read check | 58.8% (187 of 318) | 31.0% (296 of 956) | 0.0% (0 of 378) | 51.2% (296 of 578) |

The rule check does not separate mistakes from other steps (hit rate and false-alarm rate are close) except for the
corrupted-number fault M1 (48.6%). The re-read check finds 111 of the 117 corrupted memories; the 6 it misses all
corrupted the result of a write (`add_line`, `log_prep`, `publish_digest`), which a read-only repeat cannot check. Its
false alarms are zero before the agent's first write and about half the steps after it, because the agent's own writes
make earlier reads stale; by action class they are 16% (R), 36% (C), 27% (K), 80% (P) and 66% (I), since the last two
classes come late in a run. Cost: 3.9 read-only calls per check on average.

**Calibration.** Held-out steps: the trees say 10.8% are mistakes and 10.5% are; every task is within 3.1 points. By score
bin the largest gaps are in the sparse top bins (0.30 to 0.50: 35.5% predicted, 47.8% observed, 90 steps; above 0.50:
76.4% against 67.0%, 91 steps). Calibration error is 0.013 (position), 0.023 (logistic) and 0.020 (trees).

**Predictions against results.**

| Prediction | Result |
|---|---|
| Position above chance | Yes: 0.685 |
| Best on the skipped step, worst on R1, T1, M1, M2; rule check hits rarely | Yes: 0.97 on P1, trees within 0.04 of position on the rest; the rule check hit 15.4% |
| Re-read hits nearly every memory fault; near zero false alarms before the first write, high after | Yes: 111 of 117; 0 of 378; 51.2% |
| Calibration error below 0.01 | **No:** 0.013 to 0.023. The averages and the tasks are well calibrated, the sparse high-score bins are not |

**What it means.**
* A small model that sees only the live view finds planted mistakes better than position alone (trees, +0.12 AUC), but
  almost only skipped steps. For wrong values and corrupted memory the proposed action carries little information. This
  is the honest answer to RQ2 for the planted faults, and it is a statement about these injectors: a skipped step is an
  exact repeat by construction.
* Study 1's judge named the exact step in 18 of 35 injected failures (51%; 87% for wrong decisions, 25% for corrupted
  memory). The trees name it in 33% of 154 failed planted runs. The data, tasks, actor and clue removal differ, and no
  judge was run on these data, so this is orientation and not a comparison.
* The re-read check is informative before the first write and nearly uninformative after it, and the rule check is a weak
  separator everywhere. The search must therefore be free to choose a check per class, and the simulator takes the hit and
  false-alarm rates by class from `risk-results.json`. A re-read at the world as it was when each read was made would
  have no such false alarms but needs a snapshot per step (study 1 keeps them); it is not built.
* Limits: 318 mistakes from 81 parents, wide intervals, and a split-dependent logistic result; only the planted step is a
  positive label, natural failures are excluded, and no judge or second-model verdicts exist.

## Changes after the first real run

1. A baseline "always the first step" was added to the table that locates the mistake. Naming an early step is "at or
   before the mistake" every time, so that column cannot be read alone (position-only 79.9% and the trees 75.3% against
   100% for always-first); the exact-hit and probability columns carry the comparison. Report only.
2. A calibration table (predicted against observed, by score bin and by task) was added to the report, after the
   calibration prediction was missed. Report only.
3. The code hash was added to `risk-results.json`, and every output was regenerated once with the final code. All 511
   numbers of the first run were identical, as was the scores file, so no result changed.
4. The three sensitivity analyses were run after the primary result and are labelled as such.

## Note on this copy

This is the copy of the record that ships with the code. Compared with the file as it was written on the dates above, it differs in three
ways only: wording that named people or accounts, the time zone of the sessions (where one is named it is now UTC+5:30), or how the work
was organised; file paths (the `evo/` prefix is gone, and the first study's package lives in `testbed/`, as a subset: see
`testbed/README.md`); and this note. No number, hash, rule, prediction or verdict was changed. The recorded-runs databases and the
search-run folders are not in the repository; `data/STORES.md` lists them with their SHA-256 values. Hash values of the original files, and
the prefix checks described in the text, refer to the original files: see `docs/provenance/registration-ledger.md` and
`docs/provenance/release-edits.md`.
