# Release edits

This repository was prepared from the working repository of the study. Most files are byte-identical copies; the rest were edited
only where a file named people, accounts or the way the work was organised, carried a machine-specific path, or depended on code
that is not shipped. The [ledger](registration-ledger.md) lists every file with its status; this page says what the edits were
and how they were checked.

## What is identical

* **The package.** All 49 files of [`src/farevo`](../../src/farevo) are byte-identical, so the code hash is the registered one,
  `f4d3bea537d71e78`. One docstring in `src/farevo/demo.py` (line 1) uses a word that the rest of the repository avoids; it stays
  because changing it would change the hash that the freeze record, the decision records and the result files quote.
* **The first study's code.** 68 of the 69 Python files in [`testbed/src/far`](../../testbed/README.md) and `py.typed`.
* **Every registered result and sealed input**: the freeze record, the sealed risk models, the measured world, the lock file, the
  analysis scripts of the second actor and their tests. [`scripts/verify_release.py`](../../scripts/verify_release.py) checks
  them against their registered hashes.
* **The results and the data tables**: all 65 files under `results/` that come from the study, the other 55 unchanged files
  under `data/` (the step, outcome and risk-score tables, the freeze record, the sealed models, the raw replies of the measurement
  session and the two analysis logs), and the four tables of `demo-data/`.

## What was edited

| Where | Edit |
|---|---|
| decision records 0024 to 0030 | see the next section |
| `scripts/confirm_fresh.sh`, `scripts/second_actor_confirm.sh` | run on any system: the tools come from `PY` and `FAREVO` or from the project environment (`.venv/Scripts` or `.venv/bin`), the decision records are found under `docs/decisions/`, and a missing recorded-runs database gets its own message. The guards, the order of steps and every command of the analysis are unchanged. The registered `second_actor_confirm.sh` had SHA-256 `a1ff3eff656b17cfd324e4cb0ecd96afa2c60e4a611b177d2b733855bf6bbce2`; the shipped file's is in the release note of ADR 0030, where the script's own guard looks for it |
| `scripts/make_demo_data.py`, `demo-data/README.md`, `scripts/phase3_followups.py` | one sentence and one usage line |
| `kaggle/farevo_second_actor.ipynb`, `farevo_second_actor_round2.ipynb`, `make_second_actor_notebook.py` | markdown and comment wording; the code cells of both notebooks are identical to the originals (compared after parsing them) |
| `kaggle/build_bundle.py` | packs this repository's layout (`testbed/` instead of the first study's `backend/`) under the folder name `evo/` that the notebooks look for; the secret checks and the manifest are as before |
| `tests/test_bundle_cli.py`, `tests/test_second_actor_notebook.py` | the bundle layout and file names of this repository |
| `tests/test_demo.py`, `tests/test_v1_regression.py`, `tests/test_adversary.py` | a docstring, a path in a docstring, one blank line |
| `tests/test_measure_notebook.py` | the stand-in for Kaggle's folders rewrites its paths in one pass, so the tests also run where the temporary folder lies under `/tmp/` (as on Linux), where nine of them failed before; nothing the tests check has changed |
| `pyproject.toml`, `uv.lock` | named `far-evo`; the first study's package is the local folder `testbed/`; its web and database dependencies are gone. The versions of every other package are those of the original lock file |
| `testbed/src/far/services/forking.py` | the two functions that read the first study's database (`load_fork`, `_planned_fault`) and the import they need are removed; every function FAR-Evo calls is unchanged |
| `docs/reference/task-catalog.md` | the rows and sections of the household-task environment (not shipped) removed; the 15 versions listed equal the lock file |
| `data/**/campaign*.json` | folder names of the machine the search ran on replaced by repository-relative paths; every hash field untouched |
| `data/v2/*-sessions-log.md` | wording and paths; every count untouched |

## What was added

Files with no original in the working repository (the [ledger](registration-ledger.md) marks them "added"):

* the documents: the root `README.md`, the pages of `docs/`, the README of each folder, and `docs/results.md`, which
  [`scripts/make_results_summary.py`](../../scripts/make_results_summary.py) generates from the result files;
* [`scripts/verify_release.py`](../../scripts/verify_release.py) and `tests/test_release.py`, which check the hashes, manifests,
  links and sizes;
* the project files (`LICENSE`, `Makefile`, `.gitignore`, `.gitattributes`, `.editorconfig`, the CI workflow) and the files of
  `testbed/` that describe it;
* [`dashboard/`](../../dashboard/README.md) and `tests/test_dashboard.py`: a one-page dashboard of the results. It sits outside
  `src/farevo`, so the code hash does not move, and it reads only result files; its test checks that every number on it is
  printed in [results.md](../results.md).

## What was left out

Everything listed under "Left out" in the [ledger](registration-ledger.md): the three databases and the search-run folders (they
are in the [data bundle](../../data/STORES.md)), run logs and rehearsal outputs, the first study's other modules (web service,
database layer, the household-task environment), one test that needs that database layer, tools that prepare documents and
archives, and the registration files.

## The decision records

Seven records (0024 to 0030) were edited by rule, and each ends with a "Note on this copy".

1. People and accounts are described by role ("the first account", "the second account", "another person's account"); no
   account names, no personal names.
2. Remarks about who did what, how the work was organised, deadlines and publication plans were rewritten in the impersonal
   ("the analysis reads only counts") or removed. Where a registered rule carried its reason in the same sentence, the rule was
   kept and the reason dropped.
3. Times that named a place now say UTC+5:30; wording in the first person is impersonal.
4. Paths follow this repository: the `evo/` prefix is gone, the first study's package is `testbed/src/far`, and mentions of the
   first study's web service and front end were removed.
5. A final section says how the copy differs from the file as written, and, in ADR 0030, which scripts ship byte for byte and
   which was edited.

**The check that nothing numeric changed.** For each record, every number, hash and table row of the original was compared with
the copy. The values that occur in an original and not in its copy are three Kaggle download file names (`results (8).zip`,
`results (16).zip`, `results (18).zip`) and the year and page limit named in a publication-venue sentence that was removed. The values that occur
only in a copy are those of `UTC+5:30`, `SHA-256` and the release notes themselves, plus the shipped script's hash in ADR 0030.
Table rows differ only where the wording or a path inside them changed (1 row in ADR 0026, 6 in ADR 0027, 12 in ADR 0030, none in
the others). Every changed paragraph was read.

## How the copy was checked

* `ruff`, strict `mypy` and the whole test suite pass on this repository in a clean environment, with none of the databases.
* The result files that can be rebuilt without a GPU (phase 2 and its variants, the sealed scores, the two confirmations, X5, X6,
  H4, the ablation, the adversary search, the measured world, the tables of the recorded runs) were rebuilt from the shipped
  tables and databases and compared with the shipped files; see [reproduce.md](../reproduce.md), level 3.
* `scripts/confirm_fresh.sh` and `scripts/second_actor_confirm.sh` were run end to end on the released files, with the three
  databases, in a git working copy (with `ALLOW_RERUN=1`, as [reproduce.md](../reproduce.md) describes) and again in rehearsal
  mode. Every table and result file came out byte for byte as shipped; only the two logs (new lines appended) and the run-time
  field of four small JSON files differ.
* A commit and a clone of the repository, with and without `core.autocrlf`, give files byte-identical to this folder
  (`.gitattributes` keeps the recorded files as they are).
* The notebooks' code cells were compared with the originals, and the Kaggle code bundle built from this repository passes the
  checks of `tests/test_bundle_cli.py`.
* The whole tree, every file name and the data bundle were scanned for personal names and accounts, e-mail addresses, machine
  paths and institution names; the scanner is not shipped.
