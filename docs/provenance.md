# Provenance

What ties the numbers in this repository to the files that produced them, and what was fixed before what was seen.

## 1. Fixed before it was seen

A confirmation means something only if the test was decided before its data were looked at. Every registered test in this study
was handled the same way:

1. The protocol (the data, the rule that picks the policy, the comparison, the predictions with their probabilities) was written
   into a [decision record](decisions/README.md) **before** the data were opened. Records are never rewritten; later facts go into
   dated amendments at the end.
2. The SHA-256 of every record, script, notebook and sealed input involved was written into a plain text file together with the
   time (a *registration file*).
3. That file was sent, unchanged, to a third party before the analysis ran.
4. The analysis ran **once**, from a script that refuses to start until its own hash is written in the record, and refuses a
   second run on the same data.

| When (UTC+5:30) | What happened | Fixed in |
|---|---|---|
| 16 to 17 Dec | the data engine decided; a model trial chose the actor | [ADR 0024](decisions/0024-far-evo-data-engine.md) |
| 23 Dec | the recorded runs were frozen (5,021 runs); the risk-model protocol was written before its first run on them | [ADR 0024](decisions/0024-far-evo-data-engine.md), [0025](decisions/0025-far-evo-risk-model-and-checks.md) |
| 23 to 24 Dec | the first policy search and its held-out test (not confirmed) | [ADR 0026](decisions/0026-far-evo-simulator-and-policy-search.md) |
| 24 Dec | version 2 registered: the fresh data (new seed, sealed), the design, the measurements; each written before the first run it governs | [ADR 0027](decisions/0027-far-evo-fresh-sealed-confirmation-data.md), [0028](decisions/0028-far-evo-v2-protocol.md), [0029](decisions/0029-far-evo-measurements.md) |
| 25 Dec, 19:22 | the policy was frozen; the freeze record's hash was written down | [ADR 0027](decisions/0027-far-evo-fresh-sealed-confirmation-data.md), [0028](decisions/0028-far-evo-v2-protocol.md) |
| 27 to 29 Dec | the second actor registered, tried and collected; five registration files written | [ADR 0030](decisions/0030-far-evo-second-actor.md) |
| 30 Dec, about 06:30 | the two registration files that supersede the others were sent to a third party; then Snapshot 1 and the second actor's runs were each analysed once | [ADR 0027](decisions/0027-far-evo-fresh-sealed-confirmation-data.md), [0028](decisions/0028-far-evo-v2-protocol.md), [0030](decisions/0030-far-evo-second-actor.md) |

The six registration files, what each fixed and which were superseded are in the [ledger](provenance/registration-ledger.md).

## 2. What you can check here

```bash
uv run python scripts/verify_release.py                 # about a second; no data needed
uv run python scripts/verify_release.py --stores DIR    # also the three databases, if you have them (data/STORES.md)
```

| Check | What it compares |
|---|---|
| code hash | `farevo_source_hash()` of `src/farevo` is `f4d3bea537d71e78`, the value in the freeze record |
| registered files | 14 files (the freeze record, the sealed risk models, the measured world, the lock file, the analysis scripts and their tests) are byte for byte what was registered |
| hashes the records quote | the 8 result files whose SHA-256 ADR 0028 and ADR 0030 quote right after the two single analyses (the Snapshot 1 and second-actor confirmations and their logs) are byte for byte those files |
| freeze record, sealed models | the record's own hash is `45a34502bc271e443c7a28decc192142cef0d33847698399c0a801085db61bf3`; the risk-model description names the hash of `risk-models.pkl` |
| guard strings | ADR 0027 holds the freeze record's hash and the snapshot-1 list's; ADR 0030 holds the hashes of the three analysis files; both pipelines carry the recorded-runs database's hash: exactly what the scripts look for before they run |
| manifests | `testbed/MANIFEST.sha256` (every file of the first study's package: copied, reduced or left out) and `demo-data/MANIFEST.sha256` |
| task versions | the 12 core tasks' versions equal the lock file, as `farevo doctor` checks; the versions in the [task catalogue](reference/task-catalog.md) equal it too |
| ledger | the files marked identical in the [ledger](provenance/registration-ledger.md) are still byte-identical to the study's originals |
| sizes, links, paths | no file of 8 MB or more; every relative link and heading anchor resolves; every repository path named in a document exists |
| databases (`--stores`) | the SHA-256 of each; the fingerprint stored inside each (seed, study-1 tree hash `db6bed429281fd6b`, task versions). [`data/STORES.md`](../data/STORES.md) names the same three hashes |

[Reproducing the results](reproduce.md) goes one step further: it rebuilds every table and every registered result from these
files and compares them, byte for byte, with the shipped copies.

## 3. Which code made which file

The package changed while the study ran, and every result file names the hash of the code that produced it:

| Stage | Hash named | In |
|---|---|---|
| risk model, phase 2 | `a11bffd365a38017` | `results/phase2/*/risk-results.json` |
| policy searches, phase 3 | `a714ae27c37cef8e` | `data/phase3/campaign.json`; [`results/phase3/provenance/`](../results/phase3/provenance/README.txt) lists every source file |
| held-out analysis, phase 3 | `feaa919e4cacecce` | `results/phase3/policy-results.json` |
| v2 campaigns 1, 2, 3, 4 and 5 | `02eb0dfeee2a3ed1`, `6639e0d147c497ca`, `0b3e13395dfebc08`, `db42e5b191a36b28` (4 and 5) | `data/v2/campaign*/campaign.json` |
| sealed risk models | `3c4a4261754ddcf3` | `data/v2/riskmodel/risk-model.json` |
| the freeze | names the search code, the model code and `f4d3bea537d71e78` | `data/v2/freeze/freeze.json` |
| the confirmations and the second actor | `f4d3bea537d71e78` | `results/v2/confirm-snapshot1/`, `results/v2/second-actor/` |

`src/farevo` here carries the last hash and is byte-identical to the package the freeze names. The stages that
[reproduce.md](reproduce.md) re-runs (level 3) give the same numbers on this code as on the code they name; the searches of
phase 3 and of the v2 campaigns ran from frozen copies of their day's source and were not repeated for this release.

## 4. What cannot be re-checked here

* **The registration files and the original decision records.** They name people and places, so they are not part of this
  repository. The [ledger](provenance/registration-ledger.md) lists each registered file with its registered SHA-256, says
  whether the copy here is identical or edited, and, for the edited ones, that the registered text is the start of the original
  (decision records are only ever appended to). Anyone given the originals can confirm that, and the third party holds the two
  files that were sent.
* **The databases.** Too large for a repository; [`data/STORES.md`](../data/STORES.md) gives each SHA-256, and
  `verify_release.py --stores` checks them.
* **The first study's tree hash.** The databases record `db6bed429281fd6b`, a hash over all 154 Python files of the first study's
  package. Only the 69 files FAR-Evo imports are here, so the hash cannot be recomputed; the 12 task versions, which depend only
  on files that are copied unchanged, still verify, and [`testbed/MANIFEST.sha256`](../testbed/MANIFEST.sha256) lists all 154.

## 5. What was edited for this release

Wording that named people, accounts or the way the work was organised, the time zone, paths, and a release note at the end of
each decision record. No number, hash, rule, prediction or verdict was changed. [Release edits](provenance/release-edits.md) says
what was edited and how that was checked.
