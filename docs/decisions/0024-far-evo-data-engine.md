# ADR 0024: FAR-Evo's data engine is a separate package that records outcomes with a local open model

**Status:** accepted (FAR-Evo phase 1, gate G1, 16 Dec 2026).

## Context

FAR-Evo, the extension of the first study, evolves the rule book for when an agent is checked and how far it is
rolled back. It is scored on recorded runs: what happened from each restart point of each failed run, sampled several
times. Phase 1 needs a runner that collects those records with an open model on Kaggle's free GPUs, survives session
limits and weekly quotas, spends nothing, and cannot disturb the finished study.

## Decision

* **A separate package, `farevo`** (`src/farevo`). It imports study 1's code (`far`) as a path dependency and edits none of
  it, so the code tree hash stays `db6bed429281fd6b`. It has its own environment and lock file.
* **One SQLite file per configuration.** A finished run and the jobs that follow from it are written in one transaction, so
  stopping at any moment leaves only complete records. The file records a fingerprint (model and sampling settings, seed,
  prompt, parser and task versions, `far` tree hash, engine version) and refuses runs that differ. The plan (how much to
  collect) is not part of it, so a pilot file can be topped up to the main campaign.
* **Fixed job ids; restarts keyed by state.** Running again adds only what is missing. A restart is identified by the state
  it starts from (settings, task, prompt, world) and its repeat number, so identical restarts from different failures share
  their samples, and every clean run is a sample of "restart from the beginning". Each repeat has its own seed.
* **Faults as in study 1, with two changes.** One eligible site per fault code is drawn at random per successful clean run
  (study 1 took a fixed site), and a wrong-identifier fault now also changes the identifier in the agent's stated reasoning,
  removing the clue study 1's judge could read.
* **Restarts follow study 1's rollback rule**, checked against the stored prompt before every restart. Optional memory
  refresh repeats the successful read-only calls on the restored world and replaces the observations that changed: the
  deployable counterpart of study 1's oracle memory repair. Three repeats before the planted mistake, two after it and on
  natural failures, with separate per-task caps for planted and natural failures.
* **Zero spend by construction.** The client accepts only a model server on the same machine and sends no key. The server is
  vLLM 0.32.0 (the last release built for CUDA 12.9), with Qwen3-8B in float16 split over two T4s and thinking off; the
  model commit is recorded and reloaded in later sessions.
* **A live view for later modules.** Checks and the risk model must read runs through `farevo.view`, which shows the task,
  the memory and the proposed action, never the fault record, the model's original reply or timing.

## Consequences

* The new actor differs from study 1's, so findings are replications, not continuations (FAR-Evo's RQ1).
* A refreshed memory shows the world as it is now: an observation made before a later change is replaced by the current
  value. That is what a deployed agent could do; its value is for the search to measure.
* Analyses must join restarts by state: `resume_points.state_key` to `runs.state_key` (plus clean runs for the start
  state), not through a run's parent.
* Parity with study 1 was checked, read only: all 455 recovery runs without memory repair rebuild exactly, both the prompt
  and the restored world (the test needs study 1's database and is not part of this repository).
* Model-call estimates come from an offline simulation with the mock model and are rough until the pilot measures the real
  one. The checks, risk model, simulator, search and dashboard (modules M2 to M6) are later phases.
* The first Kaggle smoke test (16 Dec, Qwen3-8B, thinking off) ran 200 runs on two T4s with every reply parsed, but the
  model failed all three tasks by reasoning mistakes. A `trial` preset therefore compares model settings (thinking mode,
  and a 4-bit 14B model) on clean runs before the pilot; the choice is still open. The gate's agreement test now reports
  "not enough data" when every restart ends the same way, since such pairs cannot disagree.
* **Trial result (17 Dec): Qwen3-8B with thinking on** is the actor. It passed at least 2 of 3 runs on 7 of 11 judged
  tasks, against 5 of 12 (14B, thinking on) and 4 of 12 (14B, thinking off). The proposal's gate asks for 8 tasks, so
  this is borderline and is judged again on the main run. The main run starts with two repeats instead of three, to
  buy more failures within the GPU quota; repeats can be added later. Engine version 2: a reply cut off mid-reasoning
  is no answer (before, its text was parsed and kept in the agent's memory).
* **Main run, sessions 1 to 6 (17 to 21 Dec, 2 x T4, 8.1 to 8.6 hours each, 4,598 runs; the final figures are in the last two points).** Sessions 2 to 6 each continued
  from the previous session's file and left every earlier run byte-identical, so gate G1 (parallel runs, resume across
  sessions) is met. After session 6, planted faults caused a failure in 133 of 277 cases (48 percent), so that
  model-gate test passes. The clean-run test is missed and the actor stays, because the trial found no better setting
  among those tested that fits the GPUs: 5 of 12 tasks passed at least 60 percent of their runs (81 of 183 runs overall,
  44 percent; bug_triage and inventory_reorder passed none, grade_book 1 of 15). Repeats: restarts from the same state
  agreed in 80.3 percent of 2,069 pairs (95 percent interval 77.8 to 82.9 over parent runs, chance level 60), against a
  bar of 80. That test sits on the bar and moves across it (80.6 after session 3, 79.8 after session 4, 80.2 after
  session 5), which is sampling error. Restarts at or before the planted mistake succeed about 6 times in 10 and agree
  in 63 percent of pairs, so a single state's success is a probability, not a fixed outcome.
* **Cost and the per-task caps.** Ten tasks supply planted failures (133, from 63 different parent runs, 127 of them
  with restarts), so the cap on planted failures with restarts was raised from 13 to 22 (15 percent of the 150 target)
  for session 4; restarts already stored or queued were unchanged, because the plan is not in the fingerprint and
  planning is idempotent. library_fines, the task whose faults fail most often (26 of 40) and whose restarts are
  cheap (0.24 million tokens a failure), reached the cap of 22 in session 6, so its last 4 failures have none. A
  failed run costs 28 restart runs and 0.39 million tokens on average, and restarts are 86 percent of all tokens.
  meeting_scheduler is the outlier: its restarts often loop to the step limit (144 of 336 did) and cost 1.6 million
  tokens per failure (6 planted and 1 natural), so their restarts used 39 percent of session 4 and 35 percent of
  session 5. Planted failures per session: 20, 14, 31, 19, 19, 30 (24 of the last with restarts).
* **meeting_scheduler capped at 6 planted failures with restarts (20 Dec, from session 6).** The plan has a new
  setting, `max_planted_failures_by_task`, and the planner reads it through `Plan.planted_cap`. Its fault runs still
  happen and their failures are still recorded; they get no restarts beyond the six it had. The 36 restarts already
  queued for its sixth failure still ran. The choice is reversible: lifting the cap queues the restarts held back
  (tested). Result in session 6: its restarts took 11 percent of the session (only the 36 queued ones) instead of
  35 to 39 percent, and the session recorded 30 planted failures against 19 in each of the two before. The price is
  a smaller share for the task that costs most to restart: 6 of the final planted failures instead of an estimated
  10. Two of its failures in session 6 have no restarts, as designed.
* **Server memory differed in session 6.** vLLM's graph-memory profiling reserved more in that container, so the
  cache held 67,968 tokens instead of 78,064 (same 0.95 setting). Speed (152 tokens a second with 32 requests in
  flight) and the run results were not affected.
* **Session 7 and the freeze (21 and 23 Dec).** Session 7 was a short one (3.1 hours, because 4 h 23 min of the weekly
  quota were left) with the same code as session 6. It added 423 runs and left all 4,598 earlier runs identical; the
  server was healthy (172 tokens a second with 32 requests in flight, no gaps, no preemptions, no failed requests, a
  clean shutdown). It started with 42 queued planted-mistake runs, so it found 21 planted failures (6.7 an hour, against
  2.2 to 3.7 in sessions 3 to 6); 14 of them have restarts and 7 are library_fines failures past its cap. With
  `SESSION_MINUTES = 240` it used about 3 h 15 min of quota by the account's meter, because the notebook holds back 55
  minutes for runs in flight and the report, which the short resume runs did not need. On 23 Dec the decision was to stop
  collecting rather than wait for the quota reset on 26 Dec. The 1 h 8 min of quota left would, after the fixed start
  and finish of a session, have bought about 3 to 4 more failures, not the 9 needed for 150.
* **Final data (frozen 23 Dec).** 5,021 runs in seven sessions. Planted mistakes: 319 runs, 154 failures (48 percent), of
  which 141 have restarts: library_fines 22, lab_protocol 20, incident_response 18, data_cleanup 18, order_fulfilment 18,
  travel_booking 14, research_digest 12, expense_report 10, meeting_scheduler 6, grade_book 3. They come from 67
  different clean parent runs and 10 tasks (bug_triage and inventory_reorder supply none), by type M1 22, M2 46, P1 17,
  R1 30, T1 26. That is 94 percent of the proposal's target of 150 and above its floor of 120. The other 13 failures
  (library_fines 11, meeting_scheduler 2) are past their caps. Natural failures: 106, of which 24 have restarts. Restart
  runs: 4,511 (1,252 succeeded; 28.6 percent from planted failures, 22.8 percent from natural ones). Only two failures
  have unfinished restart samples, one planted (lab_protocol, 2 of 18 restart points) and one natural
  (meeting_scheduler, 20 of 22); analyses should use only restart points with all their planned samples. Left unrun:
  27 restart jobs, 18 planted-mistake runs and 289 clean blocks. Gate: the clean-run test is still missed (5 of 12
  tasks at 60 percent or more; 85 of 191 runs, 44.5 percent; bug_triage and inventory_reorder 0 of 16, grade_book 1 of
  16) and the actor stays; planted faults cause failure in 154 of 319 runs (48 percent), a pass; repeated restarts agree
  in 1,819 of 2,255 pairs (80.7 percent; 95 percent interval over 90 parent runs 78.2 to 83.1, chance level 59.9),
  a pass whose interval includes the bar of 80. At or before the mistake, pairs agree in 63.0 percent (success 63.4);
  after it, in 85.4 percent (success 19.1). For the later modules: 10 tasks supply planted failures, so leave three
  tasks out four times becomes four folds of 3, 3, 2 and 2 tasks (at worst the three largest tasks held out leave 81
  failures to learn from), and parent runs are the unit of analysis. The frozen file is
  `data/farevo-frozen.sqlite` (191,676,416 bytes, read-only, not in the repository, see `data/STORES.md`; SHA-256
  `addc693738ce30d90f56f9d6e096d10b8dac4437ec8422094bbcb6af504366c2`); the Kaggle output of that session holds the same
  file and the server log.

## Note on this copy

This is the copy of the record that ships with the code. Compared with the file as it was written on the dates above, it differs in three
ways only: wording that named people or accounts, the time zone of the sessions (where one is named it is now UTC+5:30), or how the work
was organised; file paths (the `evo/` prefix is gone, and the first study's package lives in `testbed/`, as a subset: see
`testbed/README.md`); and this note. No number, hash, rule, prediction or verdict was changed. The recorded-runs databases and the
search-run folders are not in the repository; `data/STORES.md` lists them with their SHA-256 values. Hash values of the original files, and
the prefix checks described in the text, refer to the original files: see `docs/provenance/registration-ledger.md` and
`docs/provenance/release-edits.md`.
