# Scripts

Everything the `farevo` command line does not do itself: the one-shot analyses, the checks and the helpers. Run them from the
repository root. The Python scripts use the standard library or `farevo` only; the shell scripts take `PY` and `FAREVO` from
the environment and otherwise use `.venv` (`.venv/Scripts` on Windows, `.venv/bin` elsewhere).

## Release checks and generated files

| Script | Does | Run |
|---|---|---|
| `verify_release.py` | checks that this repository is what it says it is: the code hash, the registered files' hashes, the testbed and demo-data manifests, task versions against the lock file, the guard strings the pipelines look for, file sizes and links; with `--stores DIR` also the recorded-runs databases | `python -I scripts/verify_release.py [--stores DIR]` |
| `make_results_summary.py` | writes [`docs/results.md`](../docs/results.md) from the JSON files under `results/` | `python -I scripts/make_results_summary.py` (`--check` to test) |
| `make_demo_data.py` | writes the four small tables of `demo-data/` and their checksums from `data/` | `python scripts/make_demo_data.py` |
| `regenerate_tables.sh` | rebuilds the step, outcome and write-aware tables from the recorded-runs database and compares them byte for byte with `data/` (about 20 seconds) | `bash scripts/regenerate_tables.sh STORE` |
| `regenerate_results.sh` | re-runs every analysis that needs only the shipped tables (risk model, sealed scores, the confirmations, X5, X6, H4, the ablation, the adversary search) and compares 29 output files with `results/` and `data/` (25 byte for byte, the four phase 2 results files apart from the code hash they name; about eight minutes, `QUICK=1` about three; no database needed) | `bash scripts/regenerate_results.sh [OUT]` |

## The confirmations (run once each, on sealed data)

| Script | Does | Record |
|---|---|---|
| `confirm_fresh.sh` | the confirmation on fresh runs in one go: tables, sealed risk scores, then `farevo confirm` (H1, H1b, H5). Refuses to start unless the freeze record's hash is in ADR 0027, and refuses a second run of the same snapshot (`ALLOW_RERUN=1` for a disclosed rerun). `REHEARSAL=1` tests the plumbing with the recorded runs standing in for fresh ones; nothing it prints is a result | ADR 0027, 0028 |
| `second_actor_confirm.sh` | the single analysis of the second actor's runs: tables, the frozen policy's numbers (X5), the natural-failure check (X6) and the report (X1 to X6). Same guards; also checks that ADR 0030 holds the hashes of the three analysis files | ADR 0030 |
| `second_actor_report.py` | assembles X1 to X6 from the tables the wrapper builds; every threshold and interval is the one the record fixed | ADR 0030 |
| `natural_failure_check.py` | X6: does the highest risk score of a clean run separate the runs that later fail, beyond the run's length? | ADR 0030 |

`second_actor_report.py` and `natural_failure_check.py` are byte-identical to the files whose hashes ADR 0030 registered.
`second_actor_confirm.sh` was edited to run on any system (the shell and path lines); ADR 0030's last section gives the hash of
the shipped file, which is the one its guard checks.

## Counts and helpers (read only; no rate, no score)

| Script | Does |
|---|---|
| `fresh_counts.py` | engine-health counts of the sealed fresh database (sessions, jobs, runs by kind, planted failures with restarts, parents) and the minimum detectable effect they imply |
| `second_actor_counts.py` | the trial table with the registered rule applied, and counts of the collection store |
| `snapshot_cut.py` | lists the clean runs that exist at a snapshot's cut, with the hashes of the store and the list |
| `replication_filter.py` | drops every row rooted at a clean run in that list, so that only parents that came later are judged |

## Scoring and exploratory scripts

| Script | Does | Record |
|---|---|---|
| `score_measure_predictions.py` | scores the six predictions of ADR 0029 exactly as worded | ADR 0029 |
| `score_campaign3.py` | scores predictions 6 and 7 of ADR 0028 from campaign 3's bake-off | ADR 0028, amendment 1d |
| `phase3_followups.py` | exploratory follow-ups to the held-out result: which part of the recovery rule carries the gain, and a simple strategy that may also ask people | ADR 0026 |
| `rule_alarm_rates.py` | development look: how often the rule check alarms on ordinary actions of each class, per task | ADR 0028 |
