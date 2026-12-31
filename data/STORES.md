# The recorded-runs databases and the search runs

The repository holds the code, every derived table and every result. The raw files below are too large for it, so they are
published separately as a **data bundle** of five zip files (about 256 MB). Each file is identified by its SHA-256; the decision
records quote the same values, and `scripts/verify_release.py --stores data` checks them.

> **Download:** the data bundle is published at the anonymous link given with the paper. *(The link is added here once the bundle
> is uploaded.)*

## The three databases

SQLite files, one per collection. A run is a *clean* run, a *planted-mistake* run (kind `fault`) or a *restart* (kind `resume`).
What the tables hold is in the [data dictionary](../docs/data.md); how they were collected is in
[data collection](../docs/data-collection.md).

| File inside the zip | What it holds | Runs | Seed | Bytes | SHA-256 |
|---|---|---|---|---|---|
| `farevo-frozen.sqlite` | the recorded runs of the first actor, Qwen3-8B (phase 1, frozen on 23 Dec 2026; ADR 0024) | 5,021: 191 clean, 319 planted-mistake, 4,511 restarts | 4,000,037 | 191,676,416 | `addc693738ce30d90f56f9d6e096d10b8dac4437ec8422094bbcb6af504366c2` |
| `fresh-final.sqlite` | the fresh runs of the final snapshot, collected after the policy was frozen (ADR 0027) | 2,505: 77 clean, 106 planted-mistake, 2,322 restarts | 5,000,011 | 110,592,000 | `522ec4c3627a666d6491a4421744a089c9acecb6e30db58bdc82ad70e5412e30` |
| `second-actor.sqlite` | the second actor's runs, Qwen3-14B-AWQ on four tasks (ADR 0030) | 2,337: 81 clean, 186 planted-mistake, 2,070 restarts | 6,000,017 | 90,464,256 | `d12b968a09cb44d27ca354f8184748f094d7f73db7220323f6cd68bcb95e1cbc` |

The first database is the one the policy search, the risk model and the measurements were built on; the pipelines refuse to run
if its SHA-256 differs. All three carry the fingerprint that pins what the data mean (task versions, prompt and parser
versions, seed, actor); `verify_release.py --stores` compares it with the 12 task versions in
[`docs/reference/task-versions.lock.json`](../docs/reference/task-versions.lock.json).

**Put them in `data/`:**

```bash
unzip farevo-frozen.sqlite.zip -d data
unzip fresh-final.sqlite.zip -d data
unzip second-actor.sqlite.zip -d data
uv run python scripts/verify_release.py --stores data      # SHA-256 and fingerprint of each file
```

**What needs them** (see [reproduce](../docs/reproduce.md) level 3):

| Command | Needs |
|---|---|
| `bash scripts/regenerate_tables.sh data/farevo-frozen.sqlite` | the first database |
| `farevo measure-report --store data/farevo-frozen.sqlite ...` | the first database |
| `bash scripts/confirm_fresh.sh data/fresh-final.sqlite` | `farevo-frozen.sqlite` and `fresh-final.sqlite` |
| `bash scripts/second_actor_confirm.sh data/second-actor.sqlite` | `farevo-frozen.sqlite` and `second-actor.sqlite` |

Every analysis opens a database read-only or works on a copy; nothing writes to the recorded runs. `*.sqlite` files are ignored
by git.

## The search runs

| File | Files inside | Unpacked | What it holds |
|---|---|---|---|
| `search-runs.zip` | 2,406 | 287 MB | one JSON file per search run: phase 3 (`data/phase3/runs`), the version 2 campaigns 1 to 5 (`data/v2/campaign*/runs`) and the stopped campaign 2 (`data/v2/campaign2-stopped-qua-aware-v2/runs`, which includes 8 empty lock files of the jobs that were running when it was stopped) |
| `v2-frozen-src.zip` | 176 | 2.3 MB | the frozen copies of `src/farevo` that campaigns 1 to 4 ran from (`data/v2-frozen-src/campaign1` to `campaign4`) |

The tables and reports that summarise the search runs are in the repository, so the runs themselves are needed only to redo the
evaluation of the searches (level 4 of [reproduce](../docs/reproduce.md)). Unpack at the repository root; the paths inside the
zips start with `data/`. Both folders are ignored by git.

```bash
unzip search-runs.zip && unzip v2-frozen-src.zip
sha256sum -c search-runs.sha256 && sha256sum -c v2-frozen-src.sha256      # every file, one line each
```

## The bundle's files

`CHECKSUMS.sha256` in the bundle lists the SHA-256 of every file below (`sha256sum -c CHECKSUMS.sha256`).

| File | Bytes | SHA-256 |
|---|---|---|
| `farevo-frozen.sqlite.zip` | 95,718,773 | `f8e8228ee2412ee500fe49205509290e620011c9b0be8feb28fc5f39bc7bd02c` |
| `fresh-final.sqlite.zip` | 58,534,096 | `88322a3e86679dbe5754c298b850df40e8ff2a16759f6aa57409c16690d6107e` |
| `second-actor.sqlite.zip` | 43,134,313 | `3294d397729ba19e7d1f3cf8e3df1f6ce7979f37d24c4e4e67efc7ae29bbcdae` |
| `search-runs.zip` | 58,501,267 | `ed1b9b20e8811f606b34f68c72c1f69181067e99e204c7d5baf776c7f6401cb2` |
| `v2-frozen-src.zip` | 747,977 | `a0c3994de038e38d05a25b20967d2bd5a6d2683a8366a9934034ad4da603358b` |
| `search-runs.sha256` | 281,028 | `0175ab43de99277a4383c54bbed27ca4320caf80616b70b10f96ddb92849aa9d` |
| `v2-frozen-src.sha256` | 19,880 | `738ec62efef3e1a2ec615ddca269198e01c8c27cf9713c45c1915db01618f66b` |

## What is not published

The plumbing tests made two identical copies of the first database; the rehearsal outputs and the run logs are not results; the
Kaggle output archives of the sessions hold the same database files together with the model-server logs, and are not republished. [`docs/provenance/registration-ledger.md`](../docs/provenance/registration-ledger.md)
(section 4) lists everything left out and why. The 12 task versions and every number the records quote can be rechecked from what
is in the repository and the files above.
