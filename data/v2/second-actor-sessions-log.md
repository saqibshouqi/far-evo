# Second actor (seed 6,000,017, Qwen3-14B-AWQ with thinking): engine-health log, counts only

Written after each collection session by reading only what ADR 0030, section 6 (level 2) allows: sessions, jobs by kind and state,
runs by kind, planted failures, those with a restart of their own, parent runs, per-task counts, errors and retries, the share of
runs ended by `parse_failure_limit`. No success or failure rate of a planted-mistake run, no score and nothing about a policy or
a check has been read. "Restarted" is the engine's definition (the failure has a restart run of its own), as in
`fresh-sessions-log.md`. The store of the trial, this store and the Qwen chain's store are never merged.

| After session | Ran (UTC+5:30) | Store file (SHA-256) | Clean | Fault | Restart runs | Planted failures | Restarted | Parents | Errors / retries |
|---|---|---|---|---|---|---|---|---|---|
| 1 (S1) | 28 Dec 13:14 to 21:17 | `61fa6c4ee727e092b4ac0b224708cb921504e72b088ae2e25d05f0df24c0375d` | 32 | 99 | 1,212 | 44 | 38 | 15 | 0 / 0 |
| 2 (S2) | 29 Dec 00:10 to 08:44 | `d12b968a09cb44d27ca354f8184748f094d7f73db7220323f6cd68bcb95e1cbc` | 81 | 186 | 2,070 | 82 | 62 | 26 | 0 / 0 |

Notes

* S1 ran with `PRESET = "main"`, `MODEL = "Qwen/Qwen3-14B-AWQ"`, `THINKING = True`, `SERVE_ARGS = []`, the four tasks of Amendment 3
  (lab_protocol, library_fines, meeting_scheduler, order_fulfilment), `FIRST_SESSION = True`, `SEED = 6_000_017`,
  `SESSION_MINUTES = 540`, code bundle `farevo-bundle-3` (source hash 9198cb48238f48fc). The store's fingerprint holds seed
  6000017 and model Qwen/Qwen3-14B-AWQ (revision 31c69efc2946); only the four tasks appear in its runs. The start-check log lines were not part of the handover; the store and the server log were checked instead.
* Output zip (25,608,001 bytes, SHA-256 `cbdf8f0d430441548e717f098e7d8fb6527f8faf999aba2bc598160b5eb51e9a`):
  `farevo.sqlite` (50,122,752 bytes) and `vllm.log` (SHA-256 `39122745e111cc846a4faeedd5e9cc05357827535429be8851412200b969afd1`).
  Zip test OK; SQLite integrity check ok; 1,343 runs, no duplicate run id; no job with an error text and none tried twice;
  none of the 1,343 runs ended by `parse_failure_limit`.
* Per task, clean runs / planted failures: lab_protocol 8 / 22, library_fines 8 / 15, meeting_scheduler 8 / 0, order_fulfilment 8 / 7.
  Per task, planted failures with a finished restart: lab_protocol 18, library_fines 15, meeting_scheduler 0, order_fulfilment 5.
  The plan's cap is 22 planted failures with restarts per task (meeting_scheduler 6), so this plan cannot give more than
  3 x 22 + 6 = 72 of them. lab_protocol's 22 failures all have restart jobs (18 finished, 4 pending): its cap is reached and it
  can add no more. library_fines (15) and order_fulfilment (7, of which 2 wait for their restarts) have room for 7 and 15 more;
  meeting_scheduler has had no planted failure so far (cap 6). Natural failures with restart jobs (cap 2 per task): library_fines 2,
  meeting_scheduler 1, order_fulfilment 2.
* The session ended with 295 jobs queued: 166 restart jobs (lab_protocol 98, order_fulfilment 68), 128 clean runs (32 per task, blocks 99
  to 475) and 1 planted-mistake job (order_fulfilment). Replanning added 0 jobs. The next job is a restart job in block 93.
* Restart rehearsal on a copy (a one-off helper script, not shipped, that builds the notebook's own `farevo run` arguments with the parser and the actor
  settings of the engine): with seed 6000017 and the four tasks it is accepted and repeats nothing; with seed 6000018 the store
  refuses (FingerprintMismatch, "different settings (seed)"); with the task list left empty, replanning would add 320 clean jobs of
  the other eight tasks to this store, so the README of every session checks the `--tasks` part of the `farevo run` line.
* Server log: Qwen/Qwen3-14B-AWQ, float16, tensor parallel 2, max model length 32,768, GPU memory use 0.95; no preemption; 2,896
  statistics lines, median 32 running requests and no waiting request; median generation 172 tokens/s with at least 20 requests
  running (195 in the round-2 trial); the highest KV-cache use was 56.7 percent. It shows the two FlashAttention-2 notices (the T4
  does not support version 2; harmless) and, at 15:47:09 UTC, the normal shutdown (SIGTERM from `farevo stop`), whose last lines
  are an `EngineDeadError` trace printed by the API server as the engine process is stopped.
* Registered rule of ADR 0030, section 5: 15 parent runs is fewer than 16, so the next session (S2) goes to the second actor.
  The rule is applied again on the counts after S2 to decide S3 and a short session on the second account.

Session 2 (S2), read on 29 Dec from 17:25, after the decision recorded in ADR 0030 Amendment 4 (17:23, before the database was opened)

* S2 ran with the notebook of S1 and `FIRST_SESSION = False`, the output of S1 attached as the dataset `farevo-data-x1`. The start-check lines were not part of the handover; the store and the server log were checked instead. The store holds one fingerprint (seed 6000017, model
  Qwen/Qwen3-14B-AWQ, revision 31c69efc2946), two session rows, and only the four tasks. The first run of S2 finished at 18:41:52 UTC and
  the last at 03:14:15 UTC (29 Dec 00:11 to 08:44 UTC+5:30, 8 h 33 min); the server log runs from 18:36:39 to 03:14:17 UTC.
* Output zip (46,297,099 bytes, SHA-256 `3f9568766bdceea2a2cfef6024e04942de8baa9d60a6633787ca603138c07237`, downloaded
  17:18): `farevo.sqlite` (90,464,256 bytes) and `vllm.log` (1,289,236 bytes, SHA-256
  `bfa22ee7ff7f29cb0ce6a6598b87f53ad721e63accc37a7e51fc9052838fbba6`). Zip test OK; SQLite integrity check ok; 2,337 runs, no duplicate
  run id; no job with an error text and none tried twice; 3 of the 2,337 runs ended by `parse_failure_limit` (all three are restart runs of
  S2; S1 had none), the format-health number.
* S1's store is a prefix of S2's (a one-off helper script, not shipped): of S1's 1,343 runs, 100 fault rows and 1,162 resume points, none is missing or
  changed in S2's file, and every job that S1 had finished is finished in S2's. S2 itself added 49 clean runs, 87 planted-mistake runs and 858
  restart runs.
* Per task, planted failures / with a restart job / with a finished restart / parent runs with a restarted failure: lab_protocol 31 / 22 / 22 / 8,
  library_fines 31 / 22 / 22 / 8, meeting_scheduler 2 / 2 / 2 / 2, order_fulfilment 18 / 18 / 16 / 8; total 82 / 64 / 62 / 26. Clean runs per task:
  20, 21, 20, 20. Natural failures with restart jobs: lab_protocol 2, library_fines 2, meeting_scheduler 1, order_fulfilment 2 (7).
  The plan's cap of 22 planted failures with restarts per task (meeting_scheduler 6) is reached for lab_protocol and library_fines, and not for
  meeting_scheduler (2 of 6) or order_fulfilment (18 of 22); the plan can still give at most 3 x 22 + 6 = 72.
* The session ended with 238 jobs queued: 79 clean runs (blocks 243 to 475), 71 planted-mistake jobs (blocks 173 to 241) and 88 restart jobs
  (blocks 165 to 221: 68 for two order_fulfilment planted failures and 20 for lab_protocol natural failures). These stay in the file. No
  restart rehearsal was made: there is no session after S2.
* Server log (a one-off helper script, not shipped; aggregate lines only): Qwen/Qwen3-14B-AWQ, float16, tensor parallel 2, max model length 32,768, GPU memory use 0.95;
  no preemption, no traceback; 3,079 statistics lines, median 32 running requests, never a waiting request, median generation 163 tokens/s
  with at least 20 requests running (172 in S1, 195 in the round-2 trial); the highest KV-cache use was 67.6 percent. The only ERROR lines
  are the two FlashAttention-2 notices of the T4 (harmless, as in S1); the 498 warnings are the load-time bfloat16-to-float16 weight casts
  (6 x 80) and two notes on communicators the T4 pair does not support; the log ends with the normal shutdown (SIGTERM from `farevo stop`).
* Registered rule of ADR 0030, section 5, applied to the counts: 26 parent runs is not fewer than 16, so its branch is "the Qwen chain". ADR 0030
  Amendment 4 (written before the database was opened) says that this branch is not taken, and that a further second-actor session would be run
  only if S2's file were unusable (a) or the store had fewer than 16 parent runs (b). Neither holds (integrity ok, S1 unchanged inside it;
  26 parent runs), so **S2 is the last collection session**. No Qwen-chain session is run. Level 3 (`second_actor_confirm.sh`, once) is next.

## Level 3 (Wed 30 Dec 06:34 to 06:37): the single analysis ran

* At about 06:30 the two registration files (`registration-hashes-2026-12-27.txt` and `registration-hashes-second-actor-2026-12-29.txt`, see
  `docs/provenance/registration-ledger.md`) had been sent unchanged to a third party; then `bash scripts/second_actor_confirm.sh` ran once on a copy of S2's store (SHA-256 `d12b968a09cb44d27ca354f8184748f094d7f73db7220323f6cd68bcb95e1cbc`):
  exit 0, 06:34:38 to 06:37:08; the three analysis files still had the hashes registered in ADR 0030, Amendment 3. The results are in
  `results/v2/second-actor/` and are written up in ADR 0030 ("Results"). Snapshot 1 of the Qwen chain was analysed in the same minutes (ADR 0028,
  "Result of the confirmation on Snapshot 1").
* In the original files (the copies in this repository were edited for release, see `docs/provenance/release-edits.md`) the registration can be checked as a prefix: the first 8,468 bytes of this log have SHA-256 `0dca49638406fdfbb1332774391b5fa120c831347241274e85231b654dfaaaf8` (the value in the 29 Dec file); the first 36,148 bytes of
  ADR 0030 have `9978b7a02a47a2285c965236686eeafd937a9abede7690018a4b550da2c74c5e`; the first 12,394 bytes of ADR 0027 and the first 63,750 bytes of ADR 0028 have the values
  of the 27 Dec file (`ae8fd9ef...` and `654fd822...`). Everything after those lengths was appended on 30 Dec.
* Collection is finished. No Kaggle session is planned (ADR 0030, Amendment 4).
