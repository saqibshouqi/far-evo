# ADR 0027: FAR-Evo's confirmation data are collected with a new seed and stay sealed until the v2 policy is frozen

**Status:** accepted (FAR-Evo v2, 24 Dec 2026, written at 16:40 local time, **before the first session that produces these
data was started**). It fixes how the data are collected and when they may be looked at. The v2 method and its tests are in
a later record (ADR 0028), which is written before any v2 search is run and before these data are opened.

## Context

Phase 3's pre-registered test was **not confirmed** (ADR 0026), and its diagnosis (two checks that fail on unseen tasks, a
gain that comes from asking people, assumed check and people rates) points to a better method. That method (v2) is being
designed by someone who has already seen how every held-out task behaved under the v1 policies. Held-out tasks that have
been looked at at the level of single tasks are no longer a clean test of a design built to repair exactly what they
showed. Reusing them would be adaptive overfitting, however careful the rules. A claim about v2 needs runs that no design
decision has touched.

The collection engine of phase 1 is deterministic from its configuration. Every run's sampling seed, every planted-fault
site and the order of tasks come from one campaign seed, which is part of the stored fingerprint of a database. A new
seed therefore gives new runs from the same engine, the same tasks and the same actor.

## Decision

1. **Same engine, new seed.** The data are collected with the code bundle that produced the frozen data
   (`farevo-bundle-3`, built 20 Dec 2026: study-1 tree hash `db6bed429281fd6b`, FAR-Evo source hash `9198cb48238f48fc`), the
   same actor (Qwen3-8B, thinking on, temperature 0.6, the command line's default with thinking on), the same `main` preset
   (40 clean runs per task, two repeats of each restart point first) and the same caps (22 planted failures per task, 6
   for meeting_scheduler, 2 natural failures per task), and **campaign seed 5,000,011**. Every session
   of one database uses the same seed; a different database uses a different one. The frozen file
   (`data/farevo-frozen.sqlite`) is never written.
2. **Who computes.** Sessions run on Kaggle accounts whose owners start them themselves. The output of each session is
   handed over as a zip file. No credentials are shared.
3. **Sealed.** Until the v2 policy is frozen, no policy is scored on these data, and no rescue rate, failure rate or any
   other statistic about how a policy or a check behaves is computed from them. Allowed: engine-health counts (sessions,
   runs by kind, how many planted failures have restarts, per-session logs, the model gate's pass or fail line), because
   they decide only whether to collect more and not what to build.
4. **Freeze.** The freeze is the moment the v2 policy and every setting that a v2 evaluation needs (thresholds, model files,
   risk-model files, selection rule) are written to disk and their SHA-256 hashes are recorded **in this record, below,
   before** the data are opened. After the freeze nothing is refitted on these data. One exception, which ADR 0028 states in
   full: a deployed system may compute unlabelled summaries of its own logs (for example the distribution of risk scores
   of a task's clean runs), so v2 may do the same on these data's clean runs, with no labels and no failure information.
5. **Confirmation is only this.** Everything done on the frozen data (including every fold, bake-off and sensitivity
   analysis) is **development**. Only the analysis of the sealed data, run once after the freeze with the test fixed in
   ADR 0028, may be called a confirmation.
6. **When collection stops.** By time and quota only (the last GPU session that ends before Monday 28 Dec 2026, noon), never
   because of what the data show.
7. **Combining with the frozen data.** A job id does not contain the seed (`farevo.jobs.job_id`), so a clean run of the same
   task and repeat has the same id in both databases. The two databases are therefore never merged as files, and any
   pooled analysis prefixes every run id with its database's seed first.
8. **Power.** The minimum detectable effect is stated in ADR 0028 from the number of independent parent runs once the counts
   are known (counts only), and a result that is not powered for it is reported as "consistent with", not as confirmed.

## Freeze record

**Written Friday 25 Dec 2026, 19:23 UTC+5:30 (the record's own time stamp is 13:52:30 UTC), before any run of the fresh
database was opened.** At this moment the first fresh-data session (another person's Kaggle account, started 25 Dec at about
11:20 UTC+5:30, seed 5,000,011) was still running; its output had not been downloaded, and nothing from it had been
read except the start-up log lines (the checks of the code bundle, the seed and the empty restore, 480 jobs queued).

| What | Value |
|---|---|
| Freeze record | `data/v2/freeze/freeze.json` (read-only), produced by `farevo freeze --campaign data/v2/campaign5 --cell abs-aware-v2 --rule B --risk-model data/v2/riskmodel/risk-model.json` |
| **Record hash (the `sha256` inside the record, which `farevo confirm` and `scripts/confirm_fresh.sh` check)** | `45a34502bc271e443c7a28decc192142cef0d33847698399c0a801085db61bf3` |
| SHA-256 of the file's bytes | `988110d122145586f61a85198b59e9ae6899dd59027d223c005d3d586bf6fd11` (30,748 bytes) |
| Cell, rule, algorithm | `abs-aware-v2` (absolute thresholds, write-aware re-read check, v2 objectives), selection rule B, NSGA-II with the mixed encoding |
| Selection rule | ADR 0028, amendment 1b (rule B, and item 1: the measured world is frozen when it exists before Sat 26 Dec 18:00), amendment 1h (final search on within-task cross-fit scores), amendment 1j (cost and harm margins of the verdict) |
| World of the final search | **measured** (`results/v2/measured/measured-world.json`, SHA-256 `873bb827c21f4e35f5a19de79e814707dc829e26cf6158ad79af5feb36e4992e`; ADR 0029, section 4 and its results). It existed from 25 Dec 18:50, so the rule chose it without reading any result |
| Final search | campaign 5, `data/v2/campaign5`: 100 jobs, 20 runs of 10,000 evaluations on every task and on each of the four folds, code of the frozen source copy `db42e5b191a36b28`, scores `daae76318695b0cd7d2bf8ae0618484e8b61520346ad6fbbd0e1aa7f6a2b5dbc` |
| Code that wrote the record | `farevo` source hash `f4d3bea537d71e78`; study-1 tree hash `db6bed429281fd6b` |
| Sealed risk model | `data/v2/riskmodel/risk-models.pkl`, SHA-256 `f644a0be7707685d4defb5a3e4c6f41d8c7e1e33d20570a0534255b69325094b` (`models_sha256` in `risk-model.json`, whose own file hash is `b0bbde308376521cee7ef12dcb2ee93c9b211fbac7174b5be7e33e2c8b3e9c62`); fitted on all 5,021 recorded runs (steps file `4ce90b349e6e6286143fd070a7a340627369631486bc1b0d43ec3c4ab7f3650e`) |
| Other inputs | outcomes `f8dd15a3a3b9e04af944f57dbc23f7655bf3ce1737f7c961c0b69ea9ac1150e7`, write-aware re-read table `4d4aa6bebafb7684ad96f221ba333d9c1a09f13a64bd4f587471a18ba40a266b` |
| Recorded runs | `data/farevo-frozen.sqlite`, SHA-256 `addc693738ce30d90f56f9d6e096d10b8dac4437ec8422094bbcb6af504366c2` (unchanged) |

**The frozen policy, in words.** Before reads, snapshot-undoable writes, traced actions and irreversible actions: no check.
Before writes that a counter-action can undo: a re-read check when the risk is at least 0.24. After a failure: go back to the
best allowed step, using the risk model to say where the mistake was (cost weight 0.41), refreshing the agent's memory first.
Ask a person when the chance of rescue is below 0.26. If the resumed run fails too: start again from the beginning if allowed.

**The strongest simple strategy that may ask** (the comparator of H1): the same recovery rule with no checks at all (cost
weight 0.40, memory refreshed, ask below 0.26). The two policies therefore differ by one re-read check and 0.01 of cost weight.

**What the recorded data predict** (200 futures of the measured world over every recorded task; development data, not a
result): worst-case failure 6.23% for the frozen policy, 7.43% for the strongest simple strategy and 10.37% for judge-guided
rollback; people asked 0.0196 against 0.0159 per task (limit 0.02). The registered test is H1 and H1b of ADR 0028; the
minimum detectable effect and the predictions for H1, H1b and H5 are written in ADR 0028 (amendment 2) before the data are
opened, from counts only.

## Consequences

* The v2 claim can be as strong as the fresh data allow, and no stronger. The frozen data keep their role (phases 1 to 3,
  development of v2).
* Early sessions of a new database yield fewer planted failures (clean runs come first), so the sealed set is smaller
  than the frozen one unless several sessions are run.
* A mistake in this record (for example a session started with the wrong seed) is corrected by a new record, not by an edit.

## Amendment 1 (Sat 26 Dec 2026, 07:46 UTC+5:30): two named snapshots, so that collection can go on after the first analysis. Written before any fresh run was opened; only counts have been read

**Why.** After three fresh-data sessions the engine-health counts are 26 planted failures with restarts, from 9 clean parent
runs (session B: 12 failures from 5 parents; session C: 14 more, 9 parents). The yield per session (about 14 failures and
about 4 new parents) is lower than the 20 to 30 failures assumed on 24 Dec, because the engine finishes every clean run's whole
block (its planted mistakes and all their restarts) before it opens new clean runs. By the stop that item 6 fixes (Mon 28 Dec,
noon) this gives about 30 parents. ADR 0028 (amendment 2) states the minimum detectable effect as about 1.5 x sqrt(67 / F)
points for F parents, so about 2.2 points, against 1.2 points predicted for H1. The comparison with the best simple strategy is
therefore likely to read "consistent with" on that snapshot, however good the policy is. More runs from the same chain are
the only honest way to narrow the interval. The first analysis cannot wait for them, but a later one can.

**Decision.** Item 6 gains a second stop. Nothing else in this record, and nothing in ADR 0028, changes.

1. **Two snapshots of one database** (seed 5,000,011, the same code bundle `farevo-bundle-3`, the same settings and caps, one
   chain of sessions, one session at a time):
   * **Snapshot 1:** every session that ended before **Mon 28 Dec 2026, 12:00 UTC+5:30** (item 6 as written).
   * **Snapshot 2:** every session that ends before **Tue 5 Jan 2027, 12:00 UTC+5:30**. It contains Snapshot 1.
2. **Collection stays blind.** Between the snapshots, sessions are stopped only by time and quota, as in item 6. Whether
   another session runs, on which account, and with which settings may not depend on any result from Snapshot 1 (it is
   not changed if the interim result looks good or looks bad). Until Snapshot 1 is opened only counts are read.
3. **Analyses.** The registered tests of ADR 0028 (H1, H1b, H5, with the margins and the predictions of amendment 2) are run
   **once on Snapshot 1** by `bash scripts/confirm_fresh.sh` (its result is called *interim* if collection goes on after it) and **once on Snapshot 2** (the primary result). A third, secondary analysis uses only the
   parents that were not in Snapshot 1 (the *replication part*), because Snapshot 2 contains Snapshot 1 and the two are
   therefore not independent. All three are reported, with a statement of which one is primary. The minimum detectable effect is
   restated from the counts of each snapshot before that snapshot is opened.
4. **No change after the first look.** The policy, the comparators, the statistic, the margins, the registered predictions
   and the analysis code stay as they are. A bug found in the analysis code is fixed, its diff is disclosed, and the analysis
   is rerun on every snapshot already opened.
5. **If the snapshots disagree**, both are reported. If no session runs after Snapshot 1, Snapshot 2 is Snapshot 1 and the
   replication part is empty.

**Not changed.** The seed, the engine, the caps, the sealing of everything except counts, the rule that a pooled analysis with
the frozen data prefixes run ids (item 7), and the rule that a mistake in this record is corrected by a new record.

### Note to Amendment 1 (Wed 30 Dec 2026, 06:32 UTC+5:30): the cut of Snapshot 1. Written after the cut (Mon 28 Dec, 12:00) and before Snapshot 1 was opened; only counts, run ids, run kinds and tasks have been read

* **The store at the cut** is the output of session F, the fifth session of the chain (sessions B to F; F ended on Sun 27 Dec 2026 at 21:42 UTC+5:30, 16:12 UTC), SHA-256 `522ec4c3627a666d6491a4421744a089c9acecb6e30db58bdc82ad70e5412e30`. All five sessions ended before the cut (Mon 28 Dec 2026, 12:00). No session of this chain has been started since: session G, planned for 27 Dec, was skipped in favour of the second actor (ADR 0030), whose sessions S1 and S2 ran on 28 and 29 Dec.
* **Counts** (`scripts/fresh_counts.py`, engine-health numbers only): 77 clean runs, 106 planted-mistake runs and 2,322 restarts; 64 planted failures, 61 of them with at least one restart, from 23 clean parent runs; no job with an error text, no job tried more than once, no duplicate run id. The minimum detectable effect for H1 is restated in the note to ADR 0028, amendment 2: 2.6 points.
* **The cut list.** `scripts/snapshot_cut.py` wrote `data/v2/snapshot1-clean-runs.txt`: the 77 clean run ids at the cut, SHA-256 `ce7d48b10fe4738c9e13e934b9ac832da95ebcd05e00e284227d34f07cfa6408`. The replication part (amendment 1, item 3) is every row rooted at a clean run that is not in this list.
* **Later sessions.** Item 2 of amendment 1 applies. On Tue 29 Dec 2026 at 17:23, before any Snapshot 1 result existed, it was decided (ADR 0030, amendment 4) that no further runs are made on Kaggle unless one is really needed. No session of this chain is planned, and none is to be started because of a Snapshot 1 result. By item 5 of amendment 1, if none runs, Snapshot 2 is Snapshot 1 and the replication part is empty. A session started later for reasons of time and quota alone would end after the cut and belong to Snapshot 2 only.
* **The analysis.** At about 06:30 on Wed 30 Dec 2026 both registration files had been sent, unchanged, to a third party: `registration-hashes-2026-12-27.txt` (SHA-256 `b7e75537e9e89e53f22130fb48ce849aa92eddd41fe5c54ec6016d54a58591f6`; the policy, the Snapshot 1 plan and the Qwen chain) and `registration-hashes-second-actor-2026-12-29.txt` (SHA-256 `87b9d1e17d38af91528d59097020b4778233d03844f3dcc5c24ac98c5b10a32a`; the second-actor collection, which replaces the 28 Dec file). Both files were hashed again at 06:30 and are the files written on 27 Dec at 10:53 and on 29 Dec at 17:27 (they are not part of this repository; see `docs/provenance/registration-ledger.md`). `SNAPSHOT=1 bash scripts/confirm_fresh.sh` is run on this store, once, after this note is written. The result is called interim only if a later session runs; if none does, Snapshot 2 is Snapshot 1 (item 5) and this is the primary result as well.

### Note to Amendment 1 (Wed 30 Dec 2026, 06:43 UTC+5:30): Snapshot 1 was opened and analysed once

Snapshot 1 was opened on Wed 30 Dec 2026 at 06:32 (until then only counts, run ids, run kinds and tasks had been read) and
analysed once with `SNAPSHOT=1 bash scripts/confirm_fresh.sh`. The result is in ADR 0028 ("Result of the confirmation on Snapshot 1"):
H1 "consistent with", H1b "supported", H5 held, and one of the four registered predictions (people asked per run) missed. No
session has run since the cut and none is planned (ADR 0030, amendment 4), so by item 5 Snapshot 1 is also Snapshot 2 and the primary result unless a session is run before Tue 5 Jan 12:00; the replication part is empty and no `replication` analysis
is made. Item 2 still applies, in this reading: a session started now would no longer be blind to the Snapshot 1 result, so any run
made because of it would be a separate, openly post-hoc extension and not part of Snapshot 2.

## Note on this copy

This is the copy of the record that ships with the code. Compared with the file as it was written on the dates above, it differs in three
ways only: wording that named people or accounts, the time zone of the sessions (where one is named it is now UTC+5:30), or how the work
was organised; file paths (the `evo/` prefix is gone, and the first study's package lives in `testbed/`, as a subset: see
`testbed/README.md`); and this note. No number, hash, rule, prediction or verdict was changed. The recorded-runs databases and the
search-run folders are not in the repository; `data/STORES.md` lists them with their SHA-256 values. Hash values of the original files, and
the prefix checks described in the text, refer to the original files: see `docs/provenance/registration-ledger.md` and
`docs/provenance/release-edits.md`.
