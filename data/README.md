# Data

This folder holds the **derived tables and small records** every analysis reads. The recorded-runs databases (three SQLite
files, 87 to 183 MB each) and the search-run folders are too large for the repository; they are listed with their SHA-256 in
[`STORES.md`](STORES.md). Every table here can be rebuilt from them with the commands below, and the tests and the demo run
without them.

Column meanings are in [`docs/data.md`](../docs/data.md); how each file was produced is in
[`docs/reproduce.md`](../docs/reproduce.md).

| Folder or file | Phase, record | Holds | Made by |
|---|---|---|---|
| `final/steps.csv`, `.json` | 2, ADR 0025 | one row per step of every clean run and every applied planted run, with its 32 features, both checks' verdicts and the label (is it the planted mistake?); the `.json` names the store and its checksum | `farevo steps --store STORE` |
| `final/outcomes.csv`, `.json` | 3, ADR 0026 | what happened every time a failed run was resumed (one row per sample), and the clean runs as restarts from the beginning | `farevo outcomes --store STORE` |
| `final/primary/` | 2, ADR 0025 | the risk-model run the other phases use: report, every number, and a score for every step from every fold's model | `farevo risk` (sigmoid calibration, four folds, seed 4,000,037) |
| `final/isotonic/`, `final/loto/`, `final/seed2/` | 2, ADR 0025 | the same run with isotonic calibration, leaving one task out at a time (10 folds), and a second seed (4,000,038) | `farevo risk` with `--calibration isotonic`, `--folds`, `--seed` |
| `phase3/` | 3, ADR 0026 | `campaign.json` (the plan, hashes and settings of the phase-3 searches) and the Optuna tuning of each fold | `farevo search` |
| `v2/campaign1` to `campaign5/` | v2, ADR 0028 | each search campaign's `campaign.json`: plan, settings, code hash of the frozen source copy it ran from | `farevo search2` |
| `v2/campaign2-plan-before-final.json`, `campaign2-stopped-qua-aware-v2/` | v2, ADR 0028 | the plan of campaign 2 before its final form, and the record of the cell that was stopped | `farevo search2` |
| `v2/reread-aware.csv`, `reread-links.json` | v2, ADR 0028 | the write-aware re-read verdicts and the learned links between writes and reads | `farevo reread-aware` |
| `v2/crossfit/` | v2, ADR 0028 amendment 1h | risk scores of the kind fresh runs get (each run scored by models fitted without its family of runs) | `farevo risk-crossfit` |
| `v2/riskmodel/` | v2, ADR 0027 | the sealed risk models (`risk-models.pkl`) and their description; the hash is registered | `farevo risk-fit` |
| `v2/freeze/freeze.json` | v2, ADR 0027 | the frozen policy, the strongest simple strategy and the settings they were chosen under; the hash is registered | `farevo freeze` |
| `v2/measured/` | v2, ADR 0029 | the raw replies of the measurement session (second-model verdicts, two judges' guesses, restarts with a note) and its settings | Kaggle notebook `kaggle/farevo_measure.ipynb` |
| `v2/snapshot1-clean-runs.txt`, `.json` | v2, ADR 0027 amendment 1 | the clean runs that existed at Snapshot 1's cut, with the store's and the list's hashes | `scripts/snapshot_cut.py` |
| `v2/fresh-sessions-log.md`, `second-actor-sessions-log.md` | v2, ADR 0027, 0030 | per session: job counts and engine health (counts only; no scores) | written from the sessions' status output |
| `fresh-snapshot1/` | v2, ADR 0028 | the tables the Snapshot 1 confirmation was run on (steps, outcomes, write-aware verdicts, risk scores) and its log | `scripts/confirm_fresh.sh` |
| `second-actor/` | v2, ADR 0030 | the same tables for the second actor's runs, and the log of its single analysis | `scripts/second_actor_confirm.sh` |

Not in the repository (listed in [`STORES.md`](STORES.md)): `farevo-frozen.sqlite` (the recorded runs of the first actor),
the fresh-run store of the final snapshot, the second actor's store, and the search-run folders (`phase3/runs/`,
`v2/campaign*/runs/`, and the frozen source copies the campaigns ran from).

## Rules

* Nothing in `data/` is edited by hand. A table is rewritten only by the command that makes it.
* The three registered files (`v2/freeze/freeze.json`, `v2/riskmodel/risk-models.pkl`, `v2/riskmodel/risk-model.json`) are
  byte-identical to the files whose hashes were recorded before the fresh runs were opened; `scripts/verify_release.py` checks
  them.
* Some files keep their original Windows line endings, because their hashes are registered; `.gitattributes` leaves `data/`,
  `results/` and `demo-data/` untouched for that reason.
