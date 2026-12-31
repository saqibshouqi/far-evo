# Registration ledger

How the files of this repository relate to the files of the study they were taken from, and to the hashes that were written
down before each registered analysis was run. The machine-readable copy, with every shipped file, is
[`registration-ledger.json`](registration-ledger.json). Hashes are SHA-256 of the raw bytes; the first 16 characters are shown
here and the JSON has them in full. "At release" means 30 Dec 2026.

## 1. The registration files

Before the fresh runs were opened, and again before the second actor's runs were analysed, the protocol was written into the
decision records and the SHA-256 of every record, script, notebook and sealed input involved was written into a plain text
file, with the time. Six such files exist. They are not part of this repository. R2 and R6 were sent unchanged to a third party
at about 06:30 on 30 Dec 2026, before either single analysis ran (ADR 0027, amendment 1). R2 supersedes R1, and R6 supersedes
R3, R4 and R5, which are kept as earlier witnesses.

| ID | Original name | SHA-256 | Written (UTC) | Fixes | Status |
|---|---|---|---|---|---|
| R1 | `registration-hashes-2026-12-26.txt` | `db011fa500db2ee6…` | 2026-12-26 02:29:53 | decision records 0026 to 0029, the freeze record, the measured world, the sealed risk models and the confirmation script, before any fresh run was opened | superseded by R2 |
| R2 | `registration-hashes-2026-12-27.txt` | `b7e75537e9e89e53…` | 2026-12-27 05:22:55 | as R1, with the confirmation script's replication step and three helper scripts added; the recorded-runs database | sent unchanged to a third party on 30 Dec 2026 at about 06:30, before the first analysis |
| R3 | `registration-hashes-second-actor-2026-12-27.txt` | `65dfbbbcdba4b3fc…` | 2026-12-27 17:01:51 | decision record 0030 (second actor) with Amendment 1, the second-actor notebook and its builder, before any second-actor run | superseded by R6 |
| R4 | `registration-hashes-second-actor-2026-12-28.txt` | `ada7b8646c4b38cf…` | 2026-12-28 02:43:07 | decision record 0030 with Amendment 2 (round 2 of the trial), the round-2 notebook and the files that apply the registered rule | superseded by R6 |
| R5 | `registration-hashes-second-actor-2026-12-28-round2.txt` | `d005ae03c7e69979…` | 2026-12-28 06:36:31 | decision record 0030 with Amendment 3 (the second actor is chosen), the three scripts of the single analysis and their test, before any collection run | superseded by R6 |
| R6 | `registration-hashes-second-actor-2026-12-29.txt` | `87b9d1e17d38af91…` | 2026-12-29 11:57:28 | decision record 0030 with Amendment 4 and the sessions log, before the single analysis of the second actor was run | sent unchanged to a third party on 30 Dec 2026 at about 06:30, before the second-actor analysis |

## 2. The registered files and their copies here

| File | In | Registered SHA-256 | Copy here | Registered text is the start of the original at release |
|---|---|---|---|---|
| `docs/decisions/0026-far-evo-simulator-and-policy-search.md` | R1, R2, R3, R4, R5, R6 | `ca8e11d11d7b3de3…` | edited | the whole file |
| `docs/decisions/0027-far-evo-fresh-sealed-confirmation-data.md` | R1, R2, R3, R4, R5, R6 | `ae8fd9efa6740379…` | edited | yes (first 12,394 bytes) |
| `docs/decisions/0028-far-evo-v2-protocol.md` | R1, R2, R3, R4, R5, R6 | `654fd822c1b3a587…` | edited | yes (first 63,750 bytes) |
| `docs/decisions/0029-far-evo-measurements.md` | R1, R2, R3, R4, R5, R6 | `7172fa465c026e88…` | edited | the whole file |
| `docs/decisions/0030-far-evo-second-actor.md` | R3 | `39403af949de963f…` | edited | yes (first 17,846 bytes) |
| `docs/decisions/0030-far-evo-second-actor.md` | R4 | `ad44c97bdb1136c2…` | edited | yes (first 25,030 bytes) |
| `docs/decisions/0030-far-evo-second-actor.md` | R5 | `a94fd8b14a485d1b…` | edited | yes (first 33,548 bytes) |
| `docs/decisions/0030-far-evo-second-actor.md` | R6 | `9978b7a02a47a228…` | edited | yes (first 36,148 bytes) |
| `data/farevo-frozen.sqlite` | R1, R2, R3, R4, R5, R6 | `addc693738ce30d9…` | not shipped | n/a (binary or not text) |
| `data/v2/freeze/freeze.json` | R1, R2, R3, R4, R5, R6 | `988110d122145586…` | identical | the whole file |
| `data/v2/riskmodel/risk-model.json` | R1, R2, R3, R4, R5, R6 | `b0bbde308376521c…` | identical | the whole file |
| `data/v2/riskmodel/risk-models.pkl` | R1, R2, R3, R4, R5, R6 | `f644a0be7707685d…` | identical | n/a (binary or not text) |
| `data/v2/second-actor-sessions-log.md` | R6 | `0dca49638406fdfb…` | edited | yes (first 8,468 bytes) |
| `code bundle uploaded to Kaggle` | R3, R4, R5, R6 | `6359e01065bc54ca…` | not shipped | n/a (binary or not text) |
| `kaggle/farevo_second_actor.ipynb` | R3, R4, R5, R6 | `c0c6afbf257771ff…` | edited | the whole file |
| `kaggle/farevo_second_actor_round2.ipynb` | R4, R5, R6 | `f797f8c6deafaa51…` | edited | the whole file |
| `kaggle/make_second_actor_notebook.py` | R3 | `1f853d65efcb1052…` | edited | no (an earlier version; a later registration file lists the next one) |
| `kaggle/make_second_actor_notebook.py` | R4, R5, R6 | `733ec1d000422999…` | edited | the whole file |
| `results/v2/measured/measured-world.json` | R1, R2, R3, R4, R5, R6 | `873bb827c21f4e35…` | identical | the whole file |
| `results/v2/second-actor/x6b-qwen-recorded.json` | R5, R6 | `bd3e8248b3fe2963…` | identical | the whole file |
| `scripts/confirm_fresh.sh` | R1 | `520a11d62e125c1a…` | edited | no (an earlier version; a later registration file lists the next one) |
| `scripts/confirm_fresh.sh` | R2, R3, R4, R5, R6 | `f835c4712f654035…` | edited | the whole file |
| `scripts/fresh_counts.py` | R2, R3, R4, R5, R6 | `686ec60b0d0a3cfd…` | identical | the whole file |
| `scripts/natural_failure_check.py` | R5, R6 | `27c1b8544d41a471…` | identical | the whole file |
| `scripts/replication_filter.py` | R2, R3, R4, R5, R6 | `80c9b9d7d7b21944…` | identical | the whole file |
| `scripts/second_actor_confirm.sh` | R5, R6 | `a1ff3eff656b17cf…` | edited | the whole file |
| `scripts/second_actor_counts.py` | R4, R5, R6 | `5274ff9e6eb5a14f…` | identical | the whole file |
| `scripts/second_actor_report.py` | R5, R6 | `db672db74887946b…` | identical | the whole file |
| `scripts/snapshot_cut.py` | R2, R3, R4, R5, R6 | `64871e4811dc8445…` | identical | the whole file |
| `tests/test_second_actor_analysis.py` | R5, R6 | `4da7364568308bf2…` | identical | the whole file |
| `tests/test_second_actor_notebook.py` | R4, R5, R6 | `0702daa690a8b7e7…` | edited | the whole file |
| `tests/test_second_actor_scripts.py` | R4, R5, R6 | `a7d9f2fe2aa4562e…` | identical | the whole file |
| `S1 output zip` | R6 | `cbdf8f0d43044154…` | not shipped (output of a Kaggle session) |  |
| `S1 output, farevo.sqlite (50,122,752 bytes)` | R6 | `61fa6c4ee727e092…` | not shipped (output of a Kaggle session) |  |
| `S1 output, vllm.log (1,360,276 bytes)` | R6 | `39122745e111cc84…` | not shipped (output of a Kaggle session) |  |
| `S2 output zip` | R6 | `3f9568766bdceea2…` | not shipped (output of a Kaggle session) |  |
| `S2 output, farevo.sqlite (90,464,256 bytes)` | R6 | `d12b968a09cb44d2…` | not shipped (output of a Kaggle session) |  |
| `S2 output, vllm.log (1,289,236 bytes)` | R6 | `bfa22ee7ff7f29cb…` | not shipped (output of a Kaggle session) |  |
| `round-1 output zip` | R4, R5, R6 | `2f299818f218d474…` | not shipped (output of a Kaggle session) |  |
| `round-1 output, trial-granite-8b.sqlite (4,239,360 bytes)` | R4, R5, R6 | `7f5b6e14355c4c3f…` | not shipped (output of a Kaggle session) |  |
| `round-1 output, trial-r1-llama-8b.sqlite (1,343,488 bytes)` | R4, R5, R6 | `974cc59274093c26…` | not shipped (output of a Kaggle session) |  |
| `round-1 output, vllm-granite-8b.log (152,186 bytes)` | R4, R5, R6 | `ac7c84ecd9507b96…` | not shipped (output of a Kaggle session) |  |
| `round-1 output, vllm-olmo3-7b-think.log (9,839 bytes)` | R4, R5, R6 | `3a3119f453a9ee35…` | not shipped (output of a Kaggle session) |  |
| `round-1 output, vllm-r1-llama-8b.log (113,550 bytes)` | R4, R5, R6 | `b80f102dfabdf9cb…` | not shipped (output of a Kaggle session) |  |
| `round-2 output zip` | R5, R6 | `487398a767e4d883…` | not shipped (output of a Kaggle session) |  |
| `round-2 output, serve-olmo3-7b-think-r2.json (179 bytes)` | R5, R6 | `ebc6d28919262e83…` | not shipped (output of a Kaggle session) |  |
| `round-2 output, serve-qwen3-14b-awq.json (92 bytes)` | R5, R6 | `cdf46762110e3877…` | not shipped (output of a Kaggle session) |  |
| `round-2 output, serve-r1-llama-8b-raw.json (163 bytes)` | R5, R6 | `cdddbec586c6755f…` | not shipped (output of a Kaggle session) |  |
| `round-2 output, trial-olmo3-7b-think-r2.sqlite (98,304 bytes)` | R5, R6 | `eaba64fac63ce80e…` | not shipped (output of a Kaggle session) |  |
| `round-2 output, trial-qwen3-14b-awq.sqlite (3,313,664 bytes)` | R5, R6 | `a6cf7f80117a789c…` | not shipped (output of a Kaggle session) |  |
| `round-2 output, trial-r1-llama-8b-raw.sqlite (2,011,136 bytes)` | R5, R6 | `c02a8ba90ef8e6f5…` | not shipped (output of a Kaggle session) |  |
| `round-2 output, vllm-glm4-9b-1.log (4,295 bytes)` | R5, R6 | `d653b79175a9e0f1…` | not shipped (output of a Kaggle session) |  |
| `round-2 output, vllm-olmo3-7b-think-r2-1.log (638,998 bytes)` | R5, R6 | `f279ae9d458c9fef…` | not shipped (output of a Kaggle session) |  |
| `round-2 output, vllm-qwen3-14b-awq-1.log (206,890 bytes)` | R5, R6 | `73675b6d95d0a7f8…` | not shipped (output of a Kaggle session) |  |
| `round-2 output, vllm-r1-llama-8b-raw-1.log (918,572 bytes)` | R5, R6 | `cb63f8a661f99bc9…` | not shipped (output of a Kaggle session) |  |

*identical*: the file here has the registered hash, and `scripts/verify_release.py` checks it. *edited*: the original was
edited for release (section 3) and its hash cannot be reproduced here; the decision records are only ever appended to, so the
registered text is the start of the original. *not shipped*: the file is too large or not part of the method (section 4).

### Other registered values

| In | What | SHA-256 |
|---|---|---|
| R1, R2, R3, R4, R5, R6 | freeze record hash (the sha256 field inside freeze.json) | `45a34502bc271e443c7a28decc192142cef0d33847698399c0a801085db61bf3` |
| R1 | fresh-run database after session C | `a5a059ffa1e677c234867ef7899eafbcc2b3dd51ebe4f5e7e7f4d9707f123ae8` |
| R2 | fresh-run database after session E | `939ebf57dd33c7a6ff355bf345100eab711d7d70f392cb39a30c1b108f2e722f` |
| R3, R4, R5, R6 | fresh-run database after session F | `522ec4c3627a666d6491a4421744a089c9acecb6e30db58bdc82ad70e5412e30` |

## 3. Every shipped file against its original

| Area | Original | Identical | Edited | New here | Left out |
|---|---|---|---|---|---|
| the package `farevo` | `evo/src/farevo` | 49 | 0 | 0 | 0 |
| the first study's package (subset) | `backend/src/far` | 69 | 1 | 0 | 87 |
| tests | `evo/tests` | 37 | 6 | 2 | 2 |
| scripts | `evo/scripts` | 9 | 4 | 5 | 3 |
| Kaggle notebooks and builders | `evo/kaggle` | 2 | 4 | 1 | 0 |
| demo data | `evo/demo-data` | 5 | 1 | 0 | 0 |
| derived tables and small records | `evo/data` | 55 | 10 | 2 | 2652 |
| results | `evo/results` | 65 | 0 | 1 | 9 |
| decision records, task lock and catalogue, project files | `docs/, evo/pyproject.toml, evo/uv.lock` | 1 | 10 | 0 | 0 |
| documents, README, licence, CI, manifests, generated results page, the dashboard | | | | 41 | |

`src/farevo` is byte-identical to the original, so its code hash is the registered one, `f4d3bea537d71e78`. The first study's
package is a subset; `testbed/MANIFEST.sha256` lists all of its files with the original and shipped hashes.

### Files edited for release

| File here | What changed |
|---|---|
| `data/phase3/campaign.json` | folder names of the machine the search ran on replaced by repository-relative paths; every hash field untouched |
| `data/v2/campaign1/campaign.json` | folder names of the machine the search ran on replaced by repository-relative paths; every hash field untouched |
| `data/v2/campaign2/campaign.json` | folder names of the machine the search ran on replaced by repository-relative paths; every hash field untouched |
| `data/v2/campaign2-plan-before-final.json` | folder names of the machine the search ran on replaced by repository-relative paths; every hash field untouched |
| `data/v2/campaign2-stopped-qua-aware-v2/campaign.json` | folder names of the machine the search ran on replaced by repository-relative paths; every hash field untouched |
| `data/v2/campaign3/campaign.json` | folder names of the machine the search ran on replaced by repository-relative paths; every hash field untouched |
| `data/v2/campaign4/campaign.json` | folder names of the machine the search ran on replaced by repository-relative paths; every hash field untouched |
| `data/v2/campaign5/campaign.json` | folder names of the machine the search ran on replaced by repository-relative paths; every hash field untouched |
| `data/v2/fresh-sessions-log.md` | wording (people, accounts, time zone) and paths; every count untouched |
| `data/v2/second-actor-sessions-log.md` | wording (people, accounts, time zone) and paths; every count untouched |
| `demo-data/README.md` | one sentence points to docs/data.md instead of an external document |
| `docs/decisions/0024-far-evo-data-engine.md` | wording (people, accounts, how the work was organised), time zone (UTC+5:30), paths, and a release note at the end |
| `docs/decisions/0025-far-evo-risk-model-and-checks.md` | wording (people, accounts, how the work was organised), time zone (UTC+5:30), paths, and a release note at the end |
| `docs/decisions/0026-far-evo-simulator-and-policy-search.md` | wording (people, accounts, how the work was organised), time zone (UTC+5:30), paths, and a release note at the end |
| `docs/decisions/0027-far-evo-fresh-sealed-confirmation-data.md` | wording (people, accounts, how the work was organised), time zone (UTC+5:30), paths, and a release note at the end |
| `docs/decisions/0028-far-evo-v2-protocol.md` | wording (people, accounts, how the work was organised), time zone (UTC+5:30), paths, and a release note at the end |
| `docs/decisions/0029-far-evo-measurements.md` | wording (people, accounts, how the work was organised), time zone (UTC+5:30), paths, and a release note at the end |
| `docs/decisions/0030-far-evo-second-actor.md` | wording (people, accounts, how the work was organised), time zone (UTC+5:30), paths, and a release note at the end |
| `docs/reference/task-catalog.md` | the rows and sections of the tasks that are not shipped removed; the 15 versions listed equal the lock file |
| `kaggle/build_bundle.py` | packs the layout of this repository (testbed/ instead of the first study's backend/); same checks for secrets and the same manifest |
| `kaggle/farevo_second_actor.ipynb` | markdown and comment wording only; the code cells are identical (checked by parsing them) |
| `kaggle/farevo_second_actor_round2.ipynb` | markdown and comment wording only; the code cells are identical (checked by parsing them) |
| `kaggle/make_second_actor_notebook.py` | wording in the text it writes into the two notebooks above |
| `pyproject.toml` | named far-evo; the first study's package is the local folder testbed/; mypy covers src/farevo, tests and kaggle; the database-parity test marker is gone |
| `scripts/confirm_fresh.sh` | runs on any system (tools from PY and FAREVO or the project environment), finds the records under docs/decisions/, no machine paths |
| `scripts/make_demo_data.py` | one sentence points to docs/data.md instead of an external document |
| `scripts/phase3_followups.py` | the path in its usage line |
| `scripts/second_actor_confirm.sh` | runs on any system (tools from PY and FAREVO or the project environment), finds the records under docs/decisions/, no machine paths |
| `testbed/src/far/services/forking.py` | the two database functions and the database import removed (see testbed/README.md) |
| `tests/test_adversary.py` | one blank line (import order) |
| `tests/test_bundle_cli.py` | the bundle layout and the file names of this repository |
| `tests/test_demo.py` | one docstring |
| `tests/test_measure_notebook.py` | the stand-in for Kaggle's folders rewrites its paths in one pass, so the tests also run where the temporary folder lies under /tmp/ (Linux) |
| `tests/test_second_actor_notebook.py` | the bundle layout and the file names of this repository |
| `tests/test_v1_regression.py` | one docstring |
| `uv.lock` | the first study's package is the local folder testbed/ and its three web and database dependencies are gone; the versions of every other package are unchanged |

What was removed or reworded in the decision records, and the checks that nothing numeric changed, are in
[`release-edits.md`](release-edits.md).

## 4. Left out

| What | Files | Size | Where it is |
|---|---|---|---|
| database: the recorded runs of the first actor (and 2 identical copies made by plumbing tests) | 3 | 192 MB | data bundle, `addc693738ce30d9…` (see `data/STORES.md`) |
| database: the fresh runs of the final snapshot | 1 | 111 MB | data bundle, `522ec4c3627a666d…` (see `data/STORES.md`) |
| database: the second actor's runs | 1 | 90 MB | data bundle, `d12b968a09cb44d2…` (see `data/STORES.md`) |
| frozen source copies of the v2 searches | 176 | 2 MB | data bundle |
| other | 2 | 1 KB | not shipped |
| rehearsal outputs (plumbing tests; not results) | 45 | 8 MB | not shipped |
| run logs | 19 | 2 MB | not shipped |
| search runs | 2,406 | 287 MB | data bundle (see `data/STORES.md`) |
| first study's package: files that FAR-Evo does not import | 87 | | see `testbed/MANIFEST.sha256` |
| `tests/test_parity.py`, and three helper scripts and one test that prepare documents and archives | 5 | | not part of the method; the parity test needs the first study's database layer |
| code bundle uploaded to Kaggle (`farevo-bundle.zip`) | 1 | 516 KB | rebuilt by `kaggle/build_bundle.py`; original hash `6359e01065bc54ca…` |
| code bundle uploaded to Kaggle (`farevo-bundle-4.zip`) | 1 | 732 KB | rebuilt by `kaggle/build_bundle.py`; original hash `453fed30c6c9f03d…` |
| the six registration files | 6 | | section 1 |

