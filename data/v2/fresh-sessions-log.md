# Fresh data (seed 5,000,011): engine-health log, counts only

Written after each session by reading only what ADR 0027 allows (sessions, jobs, runs by kind, planted failures, planted
failures with a restart of their own, parent runs, per-task counts, errors and retries). No success or failure rate, and
nothing about a policy or a check, has been read. "Restarted" below is the engine's definition (the failure has a restart run
of its own); the analysis tables count a failure whose restart outcomes were shared through an identical state as well, so
the analysis count can be one or two higher (on the recorded data: 140 by the engine's definition, 141 in the analysis).

| After session | Ran (UTC+5:30) | Store file (SHA-256) | Clean | Fault | Restart runs | Planted failures | Restarted | Parents | Errors / retries |
|---|---|---|---|---|---|---|---|---|---|
| 1 (B) | 25 Dec 11:21 to 19:59 | `8776f148b46cb1a2c852a4f8aeaaa0af7981aecf9de8a0ffbcdb76157a6e0b53` | 32 | 25 | 410 | 12 | 12 | 5 | 0 / 0 |
| 2 (C) | 25 Dec 21:11 to 26 Dec 05:43 | `a5a059ffa1e677c234867ef7899eafbcc2b3dd51ebe4f5e7e7f4d9707f123ae8` | 32 | 41 | 933 | 28 | 26 | 9 | 0 / 0 |
| 3 (D) | 26 Dec 10:07 to 18:25 | `1b0f1af36692b2875fb21d0352bdc277828c8ca95eb213c3fd9b7b7f2ddb5d1d` | 32 | 54 | 1,353 | 35 | 35 | 12 | 0 / 0 |
| 4 (E) | 27 Dec 02:00 to 10:38 | `939ebf57dd33c7a6ff355bf345100eab711d7d70f392cb39a30c1b108f2e722f` | 53 | 87 | 1,928 | 52 | 50 | 18 | 0 / 0 |
| 5 (F) | 27 Dec 13:04 to 21:42 | `522ec4c3627a666d6491a4421744a089c9acecb6e30db58bdc82ad70e5412e30` | 77 | 106 | 2,322 | 64 | 61 | 23 | 0 / 0 |

Notes
* Sessions 2 to 5 were run one at a time, with `FIRST_SESSION = False`, `SEED = 5_000_011`,
  `SESSION_MINUTES = 540`, code bundle `farevo-bundle-3`, and the previous session's store as the only data input.
* Every handover was rehearsed on a copy: a restart repeats no run, and a wrong seed is refused by the store.
* Session 3 started with 882 queued jobs and opened no new clean run (32 before and after): the engine finishes the restarts
  of the failures it already has before it opens new clean runs. It ended with 191 restart jobs and 448 clean runs queued.
  Session 4 started with those 639 jobs, opened 21 new clean runs, and ended with 136 restart jobs and 427 clean runs queued.
  Session 5 started with 564 queued jobs, opened 24 new clean runs (53 before, 77 after), and ended with 86 restart jobs,
  29 planted-mistake jobs and 403 clean runs queued (518).
* Session 5's store holds every run, planted mistake and resume point of session 4's store unchanged (2,068 runs, 88 faults and
  1,892 resume points compared row by row; none missing or changed), and every job that was finished before is still finished.
  Its server log has the same two FlashAttention-2 notices as session 4's (the T4 does not support version 2; harmless) and the
  normal shutdown warning, and no preemption or failed request.
* The minimum detectable effect (ADR 0028, amendment 2) for F = 18 parents is 3.0 points and for F = 23 parents (after
  session 5) 2.6 points; the predicted effect for H1 is 1.2.
* Session times are the stores' own UTC timestamps converted to UTC+5:30.
