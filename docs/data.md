# Data dictionary

Two layers: the **recorded-runs database** (SQLite; not in the repository, see [`data/STORES.md`](../data/STORES.md)) and the
**tables** written from it (CSV and JSON; in [`data/`](../data/README.md)). Everything after phase 1 reads the tables; the
analyses that open the database do so read-only.

## The recorded-runs database

One SQLite file per configuration (model, sampling settings, seed, prompt and parser versions, task versions, study-1 tree hash,
engine version). `meta` holds that fingerprint; a run recorded under a different one is refused.

| Table | Holds |
|---|---|
| `meta` | key and value; the fingerprint |
| `sessions` | one row per session: start and end time and an `info` record (versions, minutes used) |
| `jobs` | every unit of work (clean run, planted run, restart): a deterministic `id`, `kind`, task, block and stage in the plan, the `state_key` and `replicate` of a restart, its `spec`, `seed`, `status`, attempts and last error |
| `runs` | one row per finished run: task and task version, seed, `parent_run_id` and `fork_step` (planted runs and restarts), `refresh`, `fault_id` and whether it was `applied`, `state_key` and `replicate`, how it ended (`termination`), `success`, failed subgoals, final answer, step count, live model calls, token counts, `session_id` |
| `steps` | one row per step of a run: `run_id`, `step_index` and the step's record (thought, action, result) |
| `checkpoints` | the state before each step (`run_id`, `step_index`, record), so that a run can be restarted there |
| `calls` | every model call (`run_id`, `step_index`) with its compressed prompt and reply |
| `faults` | the ground truth of each planted mistake: `id`, `parent_run_id`, `code`, `spec` (what was changed) and `notes` |
| `resume_points` | each restart point: `source_run_id`, `boundary` (the step restarted before), `refresh`, the `state_key` it reaches, how many read-only calls the refresh repeated, and the `edits` applied |

How to read it:

* **Outcomes of a restart**: join `resume_points.state_key` to `runs.state_key`. Identical restarts from different failures share
  their samples, and for the start state the clean runs are samples too, so do not join through a run's parent.
* **What the agent saw**: use `farevo.view.memory_seen` and `farevo.view.live_view`. The live view holds the task, the memory and
  the proposed action, never the fault record or the model's original reply; checks and the risk model must use it.
* **Optimise/score split**: the repeat number of each sample is stored, so that policies can be evolved on one half of the
  repeats and scored on the other.

## The tables

### `steps.csv` (`farevo steps`)

One row per step of every clean run and every applied planted run. A planted run's first steps are copies of its parent's and
are marked `own = False`; fit and score on `own` rows only, or the parent's steps count once per planted mistake.

| Column | Meaning |
|---|---|
| `run_id`, `task_id`, `kind`, `parent_run_id`, `fault_code` | which run; `kind` is `clean` or `fault`; the parent and the fault code are empty for a clean run |
| `step`, `own`, `has_action` | the step number; whether the run stored this step itself; whether the reply held an action (otherwise it cannot be the mistake) |
| `action_class` | R, C, K, P or I (reversibility class of the proposed tool); empty without an action |
| `mistake`, `post_mistake` | the label: this step is the planted mistake; a step after it. Kept apart from the features |
| `run_success`, `run_steps` | whether the run passed the task check, and its length |
| `rule_alarm`, `rule_reasons` | the rule check's verdict and its reason codes joined by `|` |
| `reread_alarm`, `reread_calls`, `reread_changed` | the re-read check's verdict, how many read-only calls it repeated, and how many remembered observations no longer matched |
| `f_*` (32 columns) | the features (below) |

**The 32 features** (`f_step` to `f_n_new_params`): position (`step`, `budget_used`, `steps_left`); the proposed action's class
(`cls_R` ... `cls_I`, `no_class`); what came before (`prev_reads`, `prev_writes`, `prev_P`, `prev_I`, `prev_errors`,
`last_failed`, `steps_since_write`, `distinct_tools_prev`, `last_obs_len`); the arguments (`n_args`, `n_numbers`, `n_ids`,
`n_words`); whether the arguments appear in the task or an earlier result (`n_ungrounded`, `frac_ungrounded`, and the same for
numbers, ids and words); repeated calls and changed arguments (`repeat_exact`, `repeat_prev_step`, `n_prev_same_tool`,
`n_changed_params`, `n_new_params`). The agent's thought text is deliberately not used.

### `outcomes.csv` (`farevo outcomes`)

What happened each time a failed run was resumed, one row per stored sample. The simulator reads this table instead of the
database.

| Column | Meaning |
|---|---|
| `table` | `point` (a failed run restarted before step `boundary`) or `root` (a clean run, which is also a sample of restarting from the beginning) |
| `task_id`, `source_run_id`, `source_kind` | the task, the failed run the restart came from, and its kind |
| `boundary`, `refresh`, `rereads` | the step restarted before; whether the agent's memory was refreshed first; how many read-only calls the refresh repeated |
| `state_key`, `replicate` | the state the restart began from (restarts reaching the same state share samples) and the repeat number |
| `success`, `live_calls`, `blocking` | whether the resumed run passed; the model calls it made; the permanent (partly or wholly irreversible) steps it executed |

### `risk-scores.csv` (`farevo risk`, `risk-apply`, `risk-crossfit`)

A calibrated score for every step: `run_id`, `step`, `own`, `task_id`, `fold` (the fold that held this step's task out),
`mistake`; then `position`, `logistic`, `gbt` (the score from the fold that held the task out, i.e. a model that never saw the
task); then `<model>_fold<k>` for each model and fold (the model of fold *k*; within a fold's column the rows of that fold's
training tasks carry out-of-fold scores, so a policy fitted on them is never judged on scores made for rows its model had
learned from). `risk-scores-search.csv` (in `data/v2/crossfit/`) is the same file with the model columns replaced by scores of
the kind fresh runs get.

### `reread-aware.csv`, `reread-links.json` (`farevo reread-aware`)

`run_id`, `step`, `plain_alarm` (the plain re-read check), `aware_alarm` (the write-aware check), `changed` and `unexplained`
(whether a remembered observation changed, and whether nothing the agent did since the read explains it). The links file holds
what was learned from clean runs: which read tools a write tool can change.

### Records

| File | Holds |
|---|---|
| `steps.json`, `outcomes.json` | the store's name and SHA-256, the code hash, row counts (and the feature list) |
| `risk-results.json`, `risk-report.md` | every number of a risk run (AUCs with intervals, calibration, by type, by task, the checks' hit and false-alarm rates) and its settings (seed, folds, library versions) |
| `campaign.json` | a search campaign's plan: the budget, the cells and algorithms, the data hashes, the code hash of the frozen source copy |
| `policy-results.json`, `chosen-policies.json`, `fronts.csv` | the phase-3 analysis: every number, the chosen policy of each fold in genes and words, every front |
| `freeze.json` | the frozen policy, the strongest simple strategy and the settings they were chosen under; its hash is registered |
| `confirm-results.json`, `second-actor-results.json` | the confirmation numbers; see the [results page](results.md) |
