# ADR 0030: FAR-Evo second actor: does the evidence carry over to another model? Trial and collection registered before any run

**Status:** accepted (27 Dec 2026, night, **before the first second-actor run**). Amendments are appended at the end, dated,
and never edit the text above them. The rule that picks the second actor (section 3) and the predictions (sections 4 and 7)
are registered here, before any reply of a second-actor model has been read.

## Context

Everything measured so far belongs to one agent, Qwen3-8B with thinking on, on 12 tasks: the share of planted mistakes that
cause failure (48%), the agreement of repeated restarts (80.7%), the risk model's AUC (0.80) and the frozen policy's gain.
The first question a reviewer asks is whether any of it holds for another model. A second actor was requested on
27 Dec, with hard limits: 30 hours on one Kaggle account, 4.5 hours on another person's, and nothing running after the weekly
quota reset (Sat 2 Jan, 05:30 UTC+5:30).

A hosted model through an API is **not used**. The free tier of the router this project has used allows 20 requests a
minute and 50 a day (more only after buying credits, which the zero-spend rule forbids); the 36-run trial below alone needs
about 700 calls and one GPU session makes thousands. The Gemini lane is used up, the live-call ledger stands at 6,213 of
6,215 (ceiling 6,300), and `farevo` refuses any server that is not local (`require_local` in `src/farevo/llm.py`) on
purpose, so using one would also mean changing frozen code.

**What is not changed:** the engine and its Kaggle code bundle (`farevo-bundle-3`, the one the Qwen chain runs), the freeze
record of ADR 0027 (policy, risk models, rule), ADRs 0024 to 0029, the sealed Qwen fresh data (seed 5,000,011), the frozen
recorded data, and the code hash `f4d3bea537d71e78` of `src/farevo`. Everything new is a notebook, scripts and this record.

## Decision

### 1. What this is and what it is not

A **descriptive replication** on a second model, not a second confirmation. It estimates three things on that model, each with
an interval: how much planted mistakes hurt, whether the risk model fitted on the Qwen data alone still ranks the mistake
steps, and whether the write-aware re-read check still finds corrupted memory. It also reports, as exploratory, how the frozen
policy would fare and whether the risk score separates natural failures. No second-actor datum is used to fit, tune or choose
anything about the policy, the risk models or the checks. The only choices made from second-actor data are the model and
the task list, and they are made by the rule in section 3 from a separate trial with a different seed.

### 2. The trial (the first session, about 3.5 hours)

Each setting is served in turn on the two T4s and runs the 36 clean runs of the `trial` preset (3 per task, all 12 tasks, no
planted mistakes) with trial seed 6,000,003, in a store of its own, for at most 40 minutes plus up to 15 minutes for the runs
in flight. A server not ready after 12 minutes is given up and the next setting starts, so one model that will not load costs
at most 15 minutes and not the others. The table is printed after each setting by `farevo compare`.

| Setting | Model | Mode | Why it is on the list | Known risk |
|---|---|---|---|---|
| `granite-8b` | ibm-granite/granite-3.3-8b-instruct | no thinking, JSON mode | another lab; ungated; already served on this stack (as the checker of ADR 0029, 100% readable replies) | agent skill unknown; probably passes fewer tasks |
| `r1-llama-8b` | deepseek-ai/DeepSeek-R1-Distill-Llama-8B | thinking, `--reasoning-parser deepseek_r1` | Llama architecture, ungated; its template puts the opening think tag in the prompt, so the parser is needed | weaker at the JSON action format; long reasoning may hit the 4,096-token cap |
| `olmo3-7b-think` | allenai/Olmo-3-7B-Think | thinking, same parser | fully open, Apache-2.0, newest | no chat template in its tokenizer settings (it may be a separate file); 24 of 32 layers use sliding windows on a T4: it may not start |

All three are a different family from Qwen. They are of similar size (7 to 8 billion parameters), which is what fits two T4s
in 16-bit weights.

### 3. The rule that picks the second actor (fixed before the trial's results are read)

1. **Table.** The trial's `farevo compare` rows. A task passes if at least 60% of its clean runs succeed, judged on at least
   3 finished runs (the bar the engine's gate already uses: 2 of 3). A task with fewer than 3 finished runs does not count.
2. **Choice.** The setting with the most passing tasks. Ties: more clean runs passed, then the shorter estimated time of a
   main run in the table.
3. **Minimum.** At least 4 passing tasks. The collection uses exactly the tasks that passed.
4. **One format re-run.** If the best two settings together lose more than half of their unsuccessful clean runs to unreadable
   replies (the run ended by `parse_failure_limit`: a format problem, not skill), the setting with the larger share may be run
   again once on the trial preset and the trial seed, with serve arguments changed after reading its log, for at most
   1 hour on whichever account has the quota (the second account's 4.5 hours are kept for this). Both rows are reported. The re-run
   row replaces the first only if it passes more tasks.
5. **Fallback.** If no setting reaches 4 passing tasks: Qwen3-14B-AWQ with thinking (5 of 12 tasks passed in the 17 Dec trial
   of ADR 0024), collected on the tasks it passed there. It is the same family, so it counts as a second **size**, not a second
   family, and the report says so.
6. **No second actor.** If the fallback cannot run either, there is no collection. The trial table is then the second-actor
   evidence: "three 8-billion-parameter models from other labs pass N of 12 tasks on this harness."

### 4. Predictions for the trial (registered before it runs)

| Id | Prediction | Basis |
|---|---|---|
| T1 | At least one setting passes 4 or more tasks | Qwen3-8B with thinking passed 7 of the 11 judged tasks in the 17 Dec trial and 4 of 12 without thinking; similar sizes |
| T2 | No setting passes as many tasks as Qwen3-8B did (7) | the prompt and the reply parser were developed with Qwen |
| T3 | At least one setting fails to start or loses more than half of its runs to unreadable replies | untested serving paths: the reasoning parser, Olmo's sliding windows and missing template |

### 5. The collection (the rest of the week)

Same engine and bundle as the Qwen chain (`farevo-bundle-3`), preset `main`, only the chosen tasks (`--tasks`), the chosen
model and mode, seed **6,000,017**, **one new store** (the store's fingerprint includes the model and the seed, so it can never
mix with the Qwen chain's), one session at a time, each continuing the last session's store. Planted mistakes, restarts, caps
and the choice of parents are as for the Qwen chain (ADR 0024).

| Session | Account | Hours | Planned (UTC+5:30) |
|---|---|---|---|
| Trial | first account's | about 3.5 | Sun 27 Dec about 23:30 |
| S1 (new store, `FIRST_SESSION = True`) | first account's | 9 | Mon 28 Dec about 09:00 |
| S2 (S1's output attached) | first account's | 9 | Mon 28 Dec about 18:30 |
| S3 | first account's | up to 8 | Wed 30 to Thu 31 Dec |
| Short session | the second account's | up to 4 | Wed 30 to Thu 31 Dec |

Before each session the account's meter is read and `SESSION_MINUTES` is set to hours left x 60 minus 40 (at most 540).

**Where S3 and the short session go (counts only, after S2).** If the second-actor store has fewer than 16 parent runs with at
least one restarted planted failure (the engine's definition, as in `data/v2/fresh-sessions-log.md`), both go to the second
actor. With fewer than about 16 the interval of X3 could not exclude 0.5 for an AUC near 0.7. Otherwise they go to the Qwen
chain (unchanged notebook, seed 5,000,011), where they count towards Snapshot 2 of ADR 0027.

**Stopping rule: time and quota only.** Nothing starts after Thu 31 Dec 18:00; nothing runs after Sat 2 Jan 05:30. No rate,
interval or result decides whether to continue.

### 6. What may be read, and when

| Level | What | When |
|---|---|---|
| 0 | log lines, file names, sizes, hashes | any time |
| 1 | the trial stores: the `farevo compare` table, runs by ending reason per setting, a few raw replies to diagnose a format problem | the trial's clean runs have no planted mistakes and are not sealed |
| 2 | the collection store: sessions, jobs by kind and state, runs by kind, planted failures, those with a restart, parent runs, per-task counts, errors and retries, the share of runs ended by `parse_failure_limit` (a format-health number) | after each session |
| 3 | everything, through `second_actor_confirm.sh`, **once** | after the last second-actor session has ended and passed level 2, Fri 1 Jan at the latest |

`farevo status` and `farevo gate` are not run on the collection store before level 3. The stores of the trial, the collection
and the Qwen chain are never merged.

### 7. What is measured (level 3), with the predictions registered now

Intervals are 95% percentile intervals from 2,000 draws that resample **parent runs** with replacement (one level: there are
too few tasks for ADR 0025's two-level draw), seed 6,000,017.

| Id | Question | Prediction and decision rule |
|---|---|---|
| X1 | Do planted mistakes cause failure in at least 10% of the planted-mistake runs where the mistake was applied (the engine's model-gate bar)? Qwen: 154 of 319, 48% | Holds if the point estimate is at least 10% |
| X2 | The same share by mistake type (R1, T1, P1, M1, M2) next to Qwen's on the same tasks | Descriptive, no test. A type with fewer than 5 applied runs is marked "too few" |
| X3 (primary) | Does the sealed risk model, fitted on the Qwen data alone (the models file whose hash is in the freeze record, no refit), rank the second actor's planted-mistake steps above its other steps? Same label and AUC as ADR 0025's primary run (all steps of clean and planted runs, 1 on the planted step), position-only model as the yardstick | Predicted AUC about 0.70, below Qwen's 0.80, above position-only in the point estimate. **Decision: "carries over" if the lower end of the AUC interval is above 0.5.** "Beyond position" only if the lower end of (model minus position) is above 0, as in ADR 0025 |
| X4 | Does the write-aware re-read check find at least 80% of the memory-corruption mistakes (M1, M2), with no alarm before the agent's first write? Qwen: 111 of 117, none | Holds if both. With fewer than 10 such mistakes: "too few" |
| X5 (exploratory) | Frozen policy against the strongest simple strategy and judge-guided rollback on the second actor's runs, in the Qwen-measured world (ADR 0028's comparisons through `farevo confirm`) | Reported with the number of parent runs. No hypothesis; the words "supported" and "confirmed" are not used |
| X6 (exploratory) | Natural failures: does the highest step score of a clean run separate runs that fail from runs that pass, beyond the run's length? (a) the second actor's clean runs; (b) the Qwen development data (frozen data, scores cross-fitted by task, so no run is scored by a model that saw its task); runs resampled within task | Predicted AUC above 0.5 in both; "beyond length" only if the lower end of (score minus run length) is above 0 |

X6(b) uses only the recorded data and may be run as soon as its script exists; it is registered here before it is run.

### 8. How the results may be worded

* The second actor is called "a descriptive replication on N parent runs of <model>, with <the tasks>". All three trial rows are
  reported, not only the chosen one. The model, the mode, the family and the size differ from Qwen all at once, so no difference
  is attributed to one of them.
* "Holds", "carries over" and "found" are used only for X1, X3 and X4 under their decision rules. X2, X5 and X6 are described
  with their intervals and called exploratory.
* If the collection holds fewer than 12 parent runs the analysis still runs once, and the wording is "too few parent runs to say".
* The Qwen results (ADRs 0025 to 0028) are not restated or weakened by anything here; a second actor that does worse is a limit
  of generality, and the report says so in those words.

### 9. Scripts, fixed and hashed before the collection data is opened

`scripts/second_actor_counts.py` (level 1 and 2 counts, passing tasks, ending reasons), `second_actor_confirm.sh` (the
`confirm_fresh.sh` pipeline with its own folders and a guard that this record exists; it refuses to run twice; `REHEARSAL=1`
for plumbing tests), `second_actor_report.py` (X1 to X5), `natural_failure_check.py` (X6), and their tests. Their SHA-256
values are appended to this record in a dated note before any level 3 reading, and the notebook and its builder are in
`registration-hashes-second-actor-2026-12-27.txt` (not part of this repository). A rehearsal on a mock-model store and on the frozen data proves the
plumbing before any real second-actor store exists.

## Consequences

* **What it can show.** Whether the three measured properties hold for a second model, with honest intervals. It cannot show
  that the policy generalises: tens of failures from a handful of parent runs are not enough for that, and the report will not
  say so.
* **Threats, stated now.** (1) The second actor is the best of three on a 36-run trial, so it is the most capable candidate and
  not a typical one. (2) Model family, size, mode and reply format differ from Qwen's at once. (3) Tasks are chosen by a
  3-run pass rate, so they are the ones this model handles; Qwen's set differs, so comparisons by type use the shared tasks.
  (4) The prompt, the reply parser and the faults were developed with Qwen. (5) Planted mistakes are synthetic; X6 is the
  only check against natural failures.
* **Snapshot 1.** Nothing in the first analysis waits on this: Snapshot 1 uses the Qwen chain only.
* **Reporting.** The second actor is one compact table and a few sentences, as an external-validity add-on.
* **Cost.** Nothing is spent. The only quota used is that of the two Kaggle accounts, each run started by its holder pressing
  Run themself. No credential is used or stored.
* **If this record must change.** Any change to the rule, the tasks, the stopping rule or an X is an amendment, dated and
  appended, written before the data it affects is read.

## Amendment 1 (27 Dec 2026, night, after the first hash file and before any second-actor run): X4 is split in two, and the pools are named

Nothing below uses a second-actor datum. The reference values are read from the recorded Qwen runs (development data, not
sealed), with a throwaway script, so that the decision rules are set against numbers that exist.

1. **X4 mixed up two checks.** The "111 of 117, none" quoted in section 7 is the *plain* re-read check of ADR 0025. The check the
   frozen policy uses is the *write-aware* one (ADR 0028), which finds fewer corruptions because it explains some changes by an
   earlier write of the agent. On the recorded Qwen runs:

   | Check | Memory-corruption mistakes (M1, M2) found, of those with an action | Alarms before the agent's first write (clean successful runs) | Alarms after the first write (same runs) |
   |---|---|---|---|
   | Plain re-read | 111 of 117 (95%) | 0 of 378 steps | 296 of 578 (51%) |
   | Write-aware re-read | 96 of 117 (82%) | 0 of 378 steps | 28 of 578 (4.8%) |

   **X4a (plain)** holds if at least 90% of the second actor's corruption mistakes are found and no alarm is raised before the
   agent's first write. **X4b (write-aware)** holds if at least 70% are found and at most 15% of the steps after the first write of
   clean successful runs raise an alarm. With fewer than 10 corruption mistakes either one is "too few". The thresholds sit 5 and
   12 points below the Qwen values because a Wilson interval on 10 to 30 mistakes is about plus or minus 15 points wide. Section 7's
   X4 is replaced by these two; it was never run.
2. **The pool of X3 and X6 is ADR 0025's:** the steps a run stored itself, that hold an action, of successful clean runs and of
   planted-mistake runs (`Dataset.pool` in `src/farevo/risk.py`). The label is the planted step. The model of the claim is the
   gradient-boosted trees (`gbt`); `position` is the yardstick. The parent run is the cluster, and the clean parent's own steps
   belong to the same cluster as its planted runs.
3. **X6 in detail.** A clean run's score is the highest `gbt` score over its own steps with an action. "Fails" means the clean run
   did not succeed. The yardstick is the run's number of steps. Intervals resample runs with replacement within each task (2,000
   draws, seed 6,000,017). For (b) the scores are the `gbt` column of `data/final/primary/risk-scores.csv`: each task's rows are
   scored by a model fitted without that task.
4. **What the operator's log shows.** The engine's own `farevo run` prints the status and the gate of its store at the end of every
   session, in the Kaggle log (the Qwen chain's sessions do the same). That log belongs to the account's holder. Section 6 binds the
   person doing the analysis: only the log lines the holder pastes are read, only the start-up lines named in the upload README are
   requested, and the holder is asked not to paste the end-of-session summary of a collection session before level 3. The notebook's own last cell
   prints no status and no gate.
5. **Everything else in this record stands**, including the reading levels of section 6.

## Amendment 2 (28 Dec 2026, morning, after round 1 of the trial and before any round-2 run): what round 1 found, and a second round of the trial

No collection store exists yet and nothing below uses a second-actor datum: the trial stores hold clean runs only and are not sealed (section 6, level 1).

1. **What round 1 found** (trial seed 6,000,003, 36 clean runs per setting, read with `scripts/second_actor_counts.py trial`; the SHA-256 of the output zip is `2f299818f218d47481404cb02b71ff5f12e731de6f0e55697049585bbef1f454`, the hashes of its files are in the hash file of 28 Dec):

   | Setting | Tasks passing | Runs passed | Ended by | Calls per run (median, most) | Time |
   |---|---|---|---|---|---|
   | granite-8b | 0 of 12 | 1 of 36 | final answer 26, step limit 10 | 17, 30 | 6 min |
   | r1-llama-8b (parser `deepseek_r1`) | 0 of 12 | 0 of 36 | unreadable replies 36 | 3, 11 | 13 min |
   | olmo3-7b-think (parser `deepseek_r1`) | did not start | | | | |

   By section 3 no setting reaches 4 passing tasks. T1 did not hold, T2 held (trivially: nothing passed even one task) and T3 held. The format re-run test of item 4: the best two settings lost 36 of their 71 unsuccessful runs (50.7%) to unreadable replies, which is more than half, so one re-run is allowed, for r1-llama-8b.

2. **What was read.** Per run: the ending reason, the numbers of steps and calls, tokens per call, and the final answers of five finished Granite runs (to see whether they were readable: they were, and wrong). The trial stores hold no per-step replies, so no raw reply of R1 or Olmo has been read.

3. **What the code and the vLLM v0.32.0 documentation say about the two failures** (read in the code and the documentation, not measured):
   * **R1.** The engine's reply reader takes only the server's `content` field. With `--reasoning-parser deepseek_r1` the parser of vLLM v0.32.0 (non-streaming) returns the whole output as reasoning and nothing as `content` when the output has no closing think tag, and also when generation stops right after it (docs.vllm.ai v0.32.0, `api/vllm/reasoning/basic_parsers`). R1's template opens the reasoning in the prompt (section 2), so a reply without a closing tag is plausible; the reader then sees an empty reply and counts a parse failure. If that is what happened, the 100% is partly the doing of the serve setting and not only of the model. It is not verified until raw replies are seen.
   * **Olmo.** The server stopped while starting, before any reply: that parser needs both think tags to be single entries of the tokenizer's vocabulary, and Olmo 3 writes them as plain text. vLLM v0.32.0 ships a parser module for Olmo 3 (`olmo3_reasoning_parser`); the pages read do not print the name to pass on the command line, so `olmo3` is an expectation. The failure is a serve choice, not the model's; the model produced nothing.
   * **Granite.** All its replies were readable. It is a skill limit; no serve argument changes it, and it is not run again.

4. **Round 2** (`kaggle/farevo_second_actor_round2.ipynb`, built by the same script as the first notebook, same code bundle, same trial seed; the first notebook is unchanged and remains the collection notebook). Each setting runs the 36 clean runs of the trial preset in a store of its own, in this order, other families first:

   | Setting | Model | Mode | Server arguments, tried in this order | Reason |
   |---|---|---|---|---|
   | glm4-9b | zai-org/GLM-4-9B-0414 | no thinking, JSON mode | none | another family and lab, added because round 1 left no model of another family that reads and acts; the project's readme says this size did not get the agent training of the larger model, so it is expected to be weak |
   | r1-llama-8b-raw | deepseek-ai/DeepSeek-R1-Distill-Llama-8B | thinking | no reasoning parser; `--enable-log-requests --enable-log-outputs` (both exist in v0.32.0) keep the replies in the server log | **the one format re-run** of item 4, with serve arguments changed after reading the log and the code |
   | olmo3-7b-think-r2 | allenai/Olmo-3-7B-Think | thinking | (1) `--reasoning-parser olmo3` and the logging flags; (2) if the server refuses that, the logging flags only | a repair of a start that failed, not a re-run after a result: it never produced a reply |
   | qwen3-14b-awq | Qwen/Qwen3-14B-AWQ | thinking | none | **the registered fallback** (item 5). The list of tasks it passed on 17 Dec was not kept, only the count (5 of 12, ADR 0024), and the collection needs the tasks, so it is measured on the trial seed |

5. **The rule stands**, with one clarification that follows the order of its items 3 and 5: among the settings of other families, the one with the most passing tasks is chosen if it reaches 4 (ties as in item 2); the fallback is chosen only if none of them reaches 4; if the fallback does not either, there is no collection and the trial table is the evidence (item 6). All rows of both rounds are reported. A re-run row replaces the first only if it passes more tasks (item 4); with the clarification above, the ranking does this by itself. `second_actor_counts.py trial` applies exactly this.

6. **A difference to report if R1 or Olmo is chosen.** Without a reasoning parser (R1), and when the parser passes a reply without a closing tag on as content (Olmo), the reply reader scans the whole text, reasoning included, for the first valid action. For Qwen the reader removes closed think blocks and treats unfinished reasoning as no answer, so for these models it is more lenient. It would become part of the second actor's definition and is reported with its results.

7. **Threats, updated.** Threat (1) becomes: the second actor is the best of up to five models (Granite, R1, Olmo, GLM-4, Qwen3-14B-AWQ) on 36-run trials, so it is the most capable candidate and not a typical one.

8. **Predictions for round 2** (registered now; beliefs, not facts):

   | Id | Prediction | Registered probability |
   |---|---|---|
   | T4 | Qwen3-14B-AWQ with thinking passes 4 or more tasks | 85% (5 of 12 on 17 Dec) |
   | T5 | no other-family setting of round 2 (GLM-4-9B, R1 without the parser, Olmo) passes 4 or more tasks, so the fallback is used | 70% |
   | T6 | R1 without the parser loses fewer than half its runs to unreadable replies | 55% |
   | T7 | Olmo-3-7B-Think starts (with the parser or without) and finishes its 36 runs | 65% |

9. **Quota and schedule.** Round 2 runs on the first account: about 2 to 3.5 hours, at most about 4.7 hours by the notebook's own limits (four settings, up to 12 minutes to start and 55 to run each, one more start attempt for Olmo). The first collection session starts after the table is read. The stopping rule (nothing starts after Thu 31 Dec 18:00, nothing runs after Sat 2 Jan 05:30), the reading levels of section 6, the collection's seed and the code bundle are unchanged. The second account is not needed for round 2 and stays in reserve.

10. **Fixed with this amendment** (hashes in `registration-hashes-second-actor-2026-12-28.txt`, which is not part of this repository): the round-2 notebook, its builder, `second_actor_counts.py` with the rule above, and the tests of both. The files of round 1 are unchanged.

## Amendment 3 (28 Dec 2026, 12:05 UTC+5:30, after round 2 of the trial and before any collection run): what round 2 found, the second actor, and the analysis scripts

No collection store exists yet and nothing below uses a second-actor datum: the trial stores hold clean runs only and are not
sealed (section 6, level 1).

1. **What round 2 found** (trial seed 6,000,003, 36 clean runs per setting; the output zip has the SHA-256
   `487398a767e4d883fc8c92ad05a516446f2a41f0e3ebff3ce20c48e0b6bb9524`; read with `scripts/second_actor_counts.py trial` on the stores of both rounds):

   | Setting | Tasks passing | Runs passed | Ended by | Time |
   |---|---|---|---|---|
   | glm4-9b | did not start | | the server refused to load it: "The model type 'glm4' does not support float16. Reason: Numerical instability" | seconds |
   | r1-llama-8b-raw (no reasoning parser) | 0 of 12 | 0 of 36 | unreadable replies 36 | 18 min |
   | olmo3-7b-think-r2 (`--reasoning-parser olmo3`) | no run finished | 0 of 0 | the 55 minutes allowed ran out; 28 replies had finished | 55 min |
   | qwen3-14b-awq (thinking) | **4 of 12** | 15 of 36 | final answer 36 | 33 min |

   Qwen3-14B-AWQ, passes per task (3 clean runs each): lab_protocol 3, library_fines 3, meeting_scheduler 3, order_fulfilment 2
   (the four passing tasks, 60% or more); expense_report 1, grade_book 1, research_digest 1, travel_booking 1; bug_triage,
   data_cleanup, incident_response and inventory_reorder 0. Its 36 runs took 416 calls and 837,447 tokens in 1,954 seconds; 9 of
   its 416 replies needed repair and none was unreadable. On 17 Dec the same model passed 5 of 12 tasks (ADR 0024), so which
   tasks reach the bar is noisy: the four borderline tasks passed 1 of 3 runs here.

2. **What was read, and a correction.** Round 2 added two readings at level 1: the per-step replies stored in the R1 trial store
   (the step record has a `raw_text` field) and the server logs of R1 and Olmo (`--enable-log-outputs`). Item 2 of Amendment 2 said
   the trial stores hold no per-step replies; that was wrong, and the replies were read this time.

3. **Why the three other settings failed** (read, not guessed, except where it says so):
   * **R1, no parser.** All 133 stored replies (133 of 133) carry the byte-level tokenizer's marker characters, U+0120 where a
     space belongs and U+010A where a line break belongs (124 of 133 have the line-break marker): the server returned undecoded
     tokens, so a reply is not valid JSON even when the model wrote one. The same 100% loss happened with the parser in round 1,
     so the explanation of Amendment 2, item 3 (the parser returning the reply as reasoning) was not the cause, and T6 missed. Why
     the server returns such text for this model is not established and was not tested. Would a decoder repair have helped? The 133
     replies were decoded back offline (the standard byte-to-character table of the tokenizer) and read by the harness's own reply
     parser: 55 of 133 parse (22 as they are, 33 after repair) and 78 (59%) do not. More than half of the steps would still fail to
     give an action, so the runs would still hit the limit on unreadable replies. R1 is **not run again**.
   * **Olmo-3-7B-Think.** With `--reasoning-parser olmo3` the server started and answered, so the first choice of the registered
     order was right. It then finished 28 replies in 55 minutes (generation about 155 tokens a second, median, with at least 30
     requests running; the 14B model: 195), against the roughly 430 replies that 36 runs of about 12 steps need. Its log says the
     server used vLLM's generic Transformers backend for this model. No run finished. **Not run again.**
   * **GLM-4-9B.** vLLM refuses to serve this architecture in float16 and the engine serves in float16 because the T4s have no
     bfloat16. A change would mean a change in `src/farevo`, which the freeze keeps fixed. **Not run again.**

4. **The rule, applied** (Amendment 2, item 5): among settings of other families none reaches 4 passing tasks, so the registered
   fallback is chosen. **The second actor is Qwen3-14B-AWQ with thinking on, a second size (and a 4-bit weight format) of the
   family of the first actor, not a second family.** Section 8 and Amendment 2, item 7 apply: nothing may be written about other
   families from it. Scored predictions (beliefs registered in Amendment 2): T4 held (85%), T5 held (70%), T6 did not hold
   (55%), T7 did not hold (65%).

5. **The collection, as it will be started** (first notebook `kaggle/farevo_second_actor.ipynb`, unchanged):

   | Setting | Value |
   |---|---|
   | `PRESET` | `"main"` |
   | `MODEL` | `"Qwen/Qwen3-14B-AWQ"` |
   | `THINKING` | `True` |
   | `SERVE_ARGS` | `[]` |
   | `TASKS` | `["lab_protocol", "library_fines", "meeting_scheduler", "order_fulfilment"]` |
   | `SEED` | `6_000_017` (as in section 5) |
   | `FIRST_SESSION` | `True` for the first session, `False` after, with the previous output attached |
   | `SESSION_MINUTES` | hours left on the meter x 60 minus 40, at most 540 |

   Sessions, the rule for S3 and the short session, and the stopping rule are those of section 5. **The four tasks are the ones this
   model did best on in its own trial** (a selection on 3 runs each, with a trial seed that is not the collection seed), so every
   statement about the second actor is restricted to these four tasks, and the Qwen3-8B comparison rows use the same four tasks.
   X1 to X6 and their predictions are unchanged. Threat (1) of Amendment 2, item 7 now reads: the second actor is the best of
   five settings, a model of the same family, and it is judged on the tasks it passes best.

6. **The analysis scripts, fixed and hashed** (section 9 promised this note before any level 3 reading). They are final; any
   change from here on needs an amendment first:

   | File | SHA-256 |
   |---|---|
   | `scripts/second_actor_confirm.sh` (as registered; see the note at the end for the shipped file) | `a1ff3eff656b17cfd324e4cb0ecd96afa2c60e4a611b177d2b733855bf6bbce2` |
   | `scripts/second_actor_report.py` | `db672db74887946bb230f9756f8b54b621b560951960674ac2d5bd6184092e12` |
   | `scripts/natural_failure_check.py` | `27c1b8544d41a47183dcd89b8951891c302a1beea4fa803b330ed3af1def4129` |
   | `tests/test_second_actor_analysis.py` | `4da7364568308bf24b7b346591afe31341376e2ea51fc13803fba880147acb81` |
   | `results/v2/second-actor/x6b-qwen-recorded.json` | `bd3e8248b3fe2963bd561089575790660f19e71911a126b6947585d1e3d7e2a0` |

   The wrapper refuses to run for real unless this record holds the first three values, the freeze record and a store of seed
   6,000,017. One edit was made to the report script today, before the hash: its closing note on what may be said now names
   a second size of one family when the actor is a Qwen model (it said "model, mode, family and size differ", which is not true of
   this actor).

7. **The rehearsal** (`REHEARSAL=1`, the recorded Qwen runs standing in for a second actor, about 1.5 minutes, exit 0, files
   marked NOT-RESULTS) reproduced numbers already known from ADR 0025 and the measured world: 154 of 319 planted mistakes failed
   (48%, 81 parents), the plain re-read check found 111 of 117 memory corruptions with no alarm before the first write, and the
   frozen policy's worst-case failure rate minus the strongest simple strategy's was -1.2 points (-2.5 to -0.1). These are not second-actor results and are never quoted as such.

8. **X6(b), already known and negative.** On the recorded Qwen runs with cross-fitted scores (`x6b-qwen-recorded.json`), the highest
   risk score of a clean run separates the runs that later fail with AUC 0.520 (0.444 to 0.594), against 0.614 for the run's length
   alone; the difference is -0.094 (-0.189 to -0.004). A clean run's highest risk score does not beat its length at telling natural
   failures from passes. X6(a) on the second actor will be read against this.

9. **Quota.** Round 2 used about 2.3 hours of the first account's meter (the first server start was at 03:29 and the last store closed at
   05:31 UTC, plus start-up; the meter decides). With round 1 (33 minutes) about 3 hours of the 30 are gone.

10. **Fixed with this amendment** (hashes in `registration-hashes-second-actor-2026-12-28-round2.txt`, which is not part of this repository): this record, the
    three analysis scripts, their test file and the X6(b) file above. The notebooks, the builder, `second_actor_counts.py` and the
    bundle are unchanged since the fourth hash file.

## Amendment 4 (29 Dec 2026, 17:23 UTC+5:30, after session S2 had finished and before its database was opened): no further session unless one is really needed

Nothing below uses a datum from S2's database. Only level-0 things have been read (file names, sizes and hashes).

1. **What had happened.** S2 finished on the first account. The output zip (46,297,099 bytes, SHA-256
   `3f9568766bdceea2a2cfef6024e04942de8baa9d60a6633787ca603138c07237`) was downloaded at 17:18 and passes its zip test. It holds
   `farevo.sqlite` (90,464,256 bytes, SHA-256 `d12b968a09cb44d27ca354f8184748f094d7f73db7220323f6cd68bcb95e1cbc`; the store S1 left
   was 50,122,752 bytes) and `vllm.log` (1,289,236 bytes, SHA-256
   `bfa22ee7ff7f29cb0ce6a6598b87f53ad721e63accc37a7e51fc9052838fbba6`). This record up to the end of Amendment 3 has the SHA-256
   `a94fd8b14a485d1bbe59e646ba2a74a1c3b3ac05b26a68eaaed920213cc4f26d`, as in
   `registration-hashes-second-actor-2026-12-28-round2.txt`; this amendment is appended and changes nothing above it.

2. **The decision**, made before the database was opened: try not to run any more sessions on Kaggle, unless really needed. It is
   about quota and time. No count, rate, interval or result was involved, because none had
   been read.

3. **What it changes in section 5.**
   * The Qwen-chain branch of the S3 rule ("otherwise they go to the Qwen chain") is **not taken, whatever S2's counts are**. No
     Qwen-chain session (G or later) is planned.
   * A further second-actor session is run only if one of two cases that were registered before any data existed applies: (a) S2's
     file is not usable (it fails the integrity check, or the runs that S1 left are not all in it, unchanged); or (b) the rule of
     section 5 fires, that is, after S2 the store has fewer than 16 parent runs with at least one restarted planted failure. The
     session then goes to the second actor, with the notebook, tasks and seed of Amendment 3, item 5, on the account whose meter
     allows it, and it starts before Thu 31 Dec 18:00 or not at all.
   * In every other case S2 is the last collection session. Level 2 (counts only) is read once to tell the cases apart; level 3
     follows through `second_actor_confirm.sh`, once, as in section 6.

4. **What does not change.** The stopping rule (time and quota only: this amendment adds no result to it), X1 to X6 and their
   predictions, the analysis scripts and their hashes (Amendment 3, item 6), the reading levels and the wording rules of section 8.

## Results (Wed 30 Dec 2026, 06:34 to 06:37 UTC+5:30): the single analysis of level 3

**What ran.** `bash scripts/second_actor_confirm.sh` (from the repository root), once, on a copy of the collection store (S1 and S2 together,
SHA-256 `d12b968a09cb44d27ca354f8184748f094d7f73db7220323f6cd68bcb95e1cbc`, seed 6,000,017), after the two registration files
(`registration-hashes-2026-12-27.txt` and `registration-hashes-second-actor-2026-12-29.txt`, whose hashes are in
the note to ADR 0027, amendment 1, of the same morning) had been sent unchanged to a third party, at about 06:30. The wrapper's guards passed (the three
script hashes of Amendment 3, item 6, are in this record and the three files still have them; the freeze record is in ADR 0027;
the store's seed is 6,000,017; the frozen data file checks out). It ended with exit code 0 at 06:37:08; no script was changed and
no step was repeated. Files in `results/v2/second-actor/`: `second-actor-results.json` (SHA-256 `5aea8fc045f7ccf40806eadb8357cbec7d35d34151792cd6fea33f2c521f714b`),
`second-actor-report.md` (`da241df907f5862fa582ed56d87fb3bce776e2465c709828069b942b5b707be7`), `confirm/confirm-results.json` (`29c54feb024dba3f7514fd959064a94671ec365b29006690c9229ece642de175`), `x6a-second-actor.json` (`ee4acf75cdf56fa6327a0676fc97ede426fd8d164e08a08708bb38b529ff08ec`);
log `data/second-actor/second-actor.log` (`fcf5df0adb9f5001c770fba9a12a9403bf7a1d66b39b8e9abad0947c3cbc6961`).

**What the data hold** (Qwen3-14B-AWQ with thinking, four tasks: lab_protocol, library_fines, meeting_scheduler, order_fulfilment). 81 clean runs, 186 fault runs, 2070 resume runs; 186 planted-mistake
runs in which the mistake was applied, from 47 clean parent runs; 82 planted failures, 62 of them
with a restart, from 26 parent runs (the parents that count for X5; X1 and X3 count every clean parent that has a planted
run). Per ADR 0030, section 8, this is a descriptive replication on 26 parent runs of a second size of the first actor's
family, on four tasks.

| Id | Registered prediction | Result | By the registered rule |
|---|---|---|---|
| X1 | holds if the share is at least 10% | **82 of 186 planted-mistake runs failed: 44% (37% to 51%)**; Qwen3-8B on the same four tasks 79 of 162: 49% (41% to 56%) | holds |
| X2 | descriptive | by type, below | (no verdict) |
| X3 (primary) | AUC about 0.70, below Qwen's 0.80, above position-only in the point estimate; "carries over" if the lower end is above 0.5 | sealed trees **0.883 (0.858 to 0.905)**; position only 0.715 (0.680 to 0.751); trees minus position +0.168 (+0.136 to +0.202); 185 planted steps from 47 parent runs | **carries over: yes; beyond position: yes.** The number part of the prediction missed: 0.88 is above Qwen's 0.80, not below it |
| X4a | plain re-read finds at least 90% of corrupted-memory mistakes, no alarm before the first write | 69 of 69 found (100%); 0 of 338 alarms before the first write | holds |
| X4b | write-aware re-read finds at least 70%, at most 15% alarms after the first write | 57 of 69 found (83%); 38 of 455 alarms after the first write (8%) | holds |
| X5 (exploratory) | no hypothesis | worst-case failure: frozen policy 4.4%, strongest simple 5.5%, judge-guided rollback 8.2%; frozen minus simple -1.1 (-2.7 to +0.0) points, minus judge-guided -3.9 (-6.2 to -1.1); people asked per run 0.024 against 0.014; smallest detectable difference 2.0 points; 26 parent runs | no verdict word |
| X6 (exploratory) | AUC above 0.5 in both; "beyond length" only if the lower end of (score minus length) is above 0 | (a) second actor, 81 clean runs, 15 failed: highest score 0.631 (0.459 to 0.782), run length 0.313, score minus length +0.318 (+0.064 to +0.558); (b) Qwen3-8B recorded runs, 191 clean runs, 106 failed: 0.520 (0.444 to 0.594), run length 0.614, difference -0.094 (-0.189 to -0.004) | point estimates above 0.5 in both, both intervals include 0.5; "beyond length": (a) yes, (b) no |

X2, failed / applied by mistake type (Wilson intervals, which ignore parent clusters), next to Qwen3-8B on the same four tasks:

| Type | Second actor | Share (95% interval) | Qwen3-8B, same tasks | Share |
|---|---|---|---|---|
| R1 | 16 / 35 | 46% (30% to 62%) | 19 / 30 | 63% |
| T1 | 11 / 34 | 32% (19% to 49%) | 11 / 29 | 38% |
| P1 | 5 / 47 | 11% (5% to 23%) | 8 / 43 | 19% |
| M1 | 23 / 23 | 100% (86% to 100%) | 15 / 17 | 88% |
| M2 | 27 / 47 | 57% (43% to 70%) | 26 / 43 | 60% |

**Scored predictions.** X1 held. X3's decision rule held (the sealed model carries over and is better than position alone), but the
registered number did not: it said about 0.70 and below Qwen's 0.80, and the AUC is 0.88. X4a and X4b held. X6's weak
prediction (point estimates above 0.5 in both) held; X2 and X5 had no prediction to score.

**What these results can and cannot say** (section 8 applies). (1) The second actor is a second size, in a different weight
format, of the first actor's family, run on the four tasks it passed best in its own trial, so nothing here concerns another family
and no difference is attributed to one cause. (2) The sealed risk model was fitted on all of Qwen3-8B's 5,021 recorded runs, which
include these four tasks, so for X3 the tasks were known to it: it is a new actor on known tasks, not new tasks, and its AUC is not
comparable with the 0.80 of ADR 0025, which held whole tasks out. (3) X5 is on 26 parent runs and could detect a difference of about
2 points; its estimate is the same sign and size as Snapshot 1's, and no more is claimed. (4) X6(a) rests on 15 failed clean
runs, and the second actor's failed runs are shorter than its passing ones (length AUC 0.31), so "beyond length" says
little. (5) The Qwen columns of X4 are over every task of the recorded runs (117 corrupted-memory mistakes); the report counts 95 of 117 found by the
write-aware check, where Amendment 1's throwaway count said 96 of 117; the difference is one mistake and enters no decision rule, which uses
the second actor's numbers only. (6) Collection is finished (Amendment 4); no further second-actor session is planned.

## Note on this copy

This is the copy of the record that ships with the code. Compared with the file as it was written on the dates above, it differs in three
ways only: wording that named people or accounts, the time zone of the sessions (where one is named it is now UTC+5:30), or how the work
was organised; file paths (the `evo/` prefix is gone, and the first study's package lives in `testbed/`, as a subset: see
`testbed/README.md`); and this note. No number, hash, rule, prediction or verdict was changed. The recorded-runs databases and the
search-run folders are not in the repository; `data/STORES.md` lists them with their SHA-256 values. Hash values of the original files, and
the prefix checks described in the text, refer to the original files: see `docs/provenance/registration-ledger.md` and
`docs/provenance/release-edits.md`.

### The analysis scripts as shipped

`scripts/second_actor_report.py`, `scripts/natural_failure_check.py`, `tests/test_second_actor_analysis.py` and
`results/v2/second-actor/x6b-qwen-recorded.json` are byte-identical to the files registered in Amendment 3, item 6 (the hashes in that
table). `scripts/second_actor_confirm.sh` was edited for portability only: the tools come from `PY` and `FAREVO` or from the project
environment, the decision records are found under `docs/decisions/`, and a missing frozen file gets its own message. The registered file
had SHA-256 `a1ff3eff656b17cfd324e4cb0ecd96afa2c60e4a611b177d2b733855bf6bbce2`; the shipped file has SHA-256 `0dee57f39ee12f74cd599433451b1a91d9c67e1a164758446b91496066f45af3`. The
wrapper's guard asks only that the SHA-256 of the file it is run from appears in this record.
