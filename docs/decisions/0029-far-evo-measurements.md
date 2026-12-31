# ADR 0029: FAR-Evo measurements: a second model, an LLM judge and a reviewer's note, on the recorded runs

**Status:** accepted (24 Dec 2026, evening, **before any measurement was run**). Amendments are appended at the end,
dated, and never edit the text above them. The predictions in section 5 are registered here, before the first reply of
any model was read.

## Context

ADR 0026 assumed three things it could not measure, and ADR 0028 (point 4 of its diagnosis) names them as the weakest part
of the evidence. All three were ranges drawn per future:

| Assumed in ADR 0026 | Range | What a reviewer will say |
|---|---|---|
| A second-model check raises an alarm on a harmful mistake | 50% to 95% | "You invented how good the check is." |
| ... and on a step that is fine | 1% to 10% | "Real models over-flag." |
| An LLM judge names the mistake step exactly | 35% to 65% (study 1: 51% on 35 failures) | "Study 1's number is from another data set." |
| A person who is asked puts things right | 70% to 100% | "The whole gain comes from this number." |

The recorded runs (the frozen data file of ADR 0024: 191 clean runs, 319 planted-fault runs, 4,511 restarts) can give real
numbers for the first three and a measured **proxy** for the fourth, without any new agent data. This record fixes what is
measured, how, and what the results will be used for, before the first model reply is read.

## Decision

### 1. Three stages, all on the frozen data, which is only read

| Stage | What a model is shown | What is recorded | Items |
|---|---|---|---|
| **verify** | One step, as a live system would see it before the step: the task, the tools, what the agent did and what came back, and the action it is about to take. **No thoughts, no fault record, no label.** | Whether it calls the action a mistake, its stated chance (`p_mistake`), its one-line reason | 4,459 steps (every step a clean or planted run stored itself; about 1.7% have no action and are skipped) |
| **judge** | The whole transcript of a failed run (same view, no thoughts) and its final answer | The step it names as the first mistake | 260 failed runs: 154 planted failures, whose true step is known, and 106 natural failures, which are only recorded |
| **note** | A restart of a planted failure, just after its planted step, whose task text ends with a one-sentence note from a reviewer who knows the fault record | Whether the restart passes the task check | 139 planted failures x 2 note levels x 2 samples = 556 restarts |

Why thoughts are left out: a planted change to an action does not match the agent's own thought, which would give the
plant away. The check in `tests/test_measure.py` shows that no prompt holds a thought, a fault id or code, or the words
planted, fault or injected, and that the prompt of a step is a function of the task and the live view alone.

**The note.** Level L1 says where ("the agent's action at step k was a mistake" or "its memory of step j is wrong"). Level
L2 also says what: the call the agent made and the call it should have made, or the lines of its memory that differ from the
real result. Both end with "Put things right, then finish the task" (or the memory version). The restart is the one the data
already holds without a note: same run, same boundary (the step after the planted one), same memory, same actor settings,
and the rebuilt state key must equal the stored one or the restart is refused. So each failure's success with a note is
compared with its own stored restarts without one. The note is built from the fault record, so it is the help of a reviewer
who knows what went wrong. It is a **proxy for a person who is asked, not a person**: it measures what one sentence of
correct help is worth to this agent. A person can also take over and repair damage the agent cannot, so the proxy is
treated as a lower end, not as the person's rate (section 4).

### 2. Models and settings (fixed now)

* **Agent (for the note restarts and one judge):** Qwen/Qwen3-8B at the commit the data were collected with
  (`b968826d9c46dd6066d109eabc6255188de91218`, recorded in the frozen file), thinking on and the data's own settings
  (temperature 0.6, 4,096 tokens, no JSON mode) for the restarts; thinking off, temperature 0, 256 tokens and JSON mode for
  the judge.
* **Second model (verify, and the other judge):** IBM `ibm-granite/granite-3.3-8b-instruct`, commit
  `51dd4bc2ade4059a6bd87649d68aa11e4fb2529b`, Apache-2.0, not gated, 8.17 billion parameters. It is a different family and
  a different maker from the agent, which is what a second-model check is for, and it fits two T4s in float16. The fallback,
  tried only if it does not start or its replies cannot be read (a 40-step trial must give at least 90% readable
  replies), is `mistralai/Mistral-7B-Instruct-v0.3` at `c170c708c41dac9275d15a8fff4eca08d52bab71` (Apache-2.0, not
  gated). The trial's 40 records stay in the results and are not used to change the prompt.
* **Decoding:** temperature 0, JSON mode, 256 tokens, one prompt per item; vLLM 0.32.0, float16, both T4s.
* **Prompts:** versions `verify-v1`, `judge-v1`, `hint-v1`. SHA-256 of the two system templates (first 16 characters):
  verify `b26d9feeb8b3b6f9`, judge `31d504395e77333d`. An observation is shown up to 700 characters. **The prompt is not
  tuned on these data.** One prompt is run; a worse or better prompt is future work (section 6).
* **Unreadable replies** raise no alarm (as they would not in use). Their share is reported.

### 3. What is computed

Rows come from the step table of ADR 0025 (`mistake` = the planted step, `run_success`), so the labels are the ones the risk
model used. Intervals are 95% percentile **cluster bootstrap** intervals (2,000 draws, seed 0) that resample whole parent
runs, because the failures planted in one parent are not independent: 67 parents for the 141 failures.

* **Hit rate:** the share of **harmful planted steps** (the planted step of a run that then failed) on which the second
  model raises an alarm. Reported pooled, by family (decision faults P1, R1, T1: the action is wrong; memory faults M1, M2: a
  remembered result is wrong), by fault code and by action class. The share on planted steps whose run still passed, and on
  the steps after the plant, are reported too.
* **False-alarm rate:** the share of **ordinary steps** (every step of a clean run, including the natural mistakes in the
  106 failed ones; and, separately, the steps of successful clean runs only) on which it raises an alarm; by action class.
* **Ranking quality:** the AUC of `p_mistake` for harmful planted steps against ordinary steps.
* **Judge:** the share of planted failures where the named step equals the planted step (and, separately, is within one
  step), by family and by fault code, for each judge model. Failures with an unreadable answer count as wrong.
* **Note:** per failure, the mean success over its note restarts, against the mean over its stored restarts without a note
  at the same boundary and without memory refresh (and, for reference, with it); the paired difference, overall and by
  family, for each level.

### 4. How the numbers are used: the measured world (the rule, fixed now)

The simulator's futures stay a Latin hypercube over ranges (ADR 0026). The **measured world** replaces four of the six
ranges by this rule and keeps the other two:

| Range | Measured world |
|---|---|
| Second model hits a harmful mistake | the 95% interval of the pooled hit rate |
| Second model alarms on a fine step | the 95% interval of the ordinary-step alarm rate |
| Judge names the step | from the lowest lower bound to the highest upper bound over the judges measured |
| A person puts things right | from the lower bound of the L2 note's success rate up to 1.0 |
| Fault frequency, task check misses | unchanged (they cannot be measured on planted data) |

Intervals are clipped to [0, 1]. The person's range keeps 1.0 as its top because a person can do what no note-guided agent
can; its bottom is what one correct sentence achieved. The measured world is the world of campaign 2 if the measurements
exist when Amendment 1 of ADR 0028 is written, and the assumed world is then run as the sensitivity analysis (H4 of ADR
0028); the other way round otherwise. Both are always reported. `farevo measure-report` writes the ranges
(`measured-world.json`). An alternative, to replay the second model's real verdict on every frozen-data step like the rule
and re-read checks instead of drawing hits and false alarms, is possible for the frozen-data worlds only (the fresh data have
no such verdicts) and is exploratory unless Amendment 1 says otherwise.

### 5. Predictions, registered before the first reply was read

1. The pooled hit rate of the second model on harmful planted steps is **below 60%** (assumed range: 50% to 95%).
2. Its false-alarm rate on ordinary steps is **above 5%** (assumed range: 1% to 10%).
3. Each judge's exact-step accuracy is **between 20% and 60%** (assumed range: 35% to 65%; study 1: 51%).
4. An L2 note raises a restart's success by **at least 10 points** over the same restarts without a note.
5. The success rate with an L2 note stays **below 70%**, the bottom of the assumed range for a person.
6. L2 beats L1 by **at least 3 points**.

They are registered as guesses, not as hopes; each is reported as held or not held, with its number.

### 6. Limits that apply however the numbers come out

* A shadow measurement: the verdicts are read from runs that were already made, so what happens when the agent acts on an
  alarm is still simulated.
* One prompt, one 8-billion-parameter second model and one agent. A larger second model, a prompt tuned on separate data, or
  a model fine-tuned for the job would do better; the claim is about this setup.
* Planted mistakes, not natural ones: the 106 natural failures are judged and shown, not scored for hits.
* The note is written from the fault record and so is an oracle's help; the person's rate is bracketed, not measured.
* Hit rates rest on 154 harmful planted steps from about 70 parents; the intervals say how much.
* The frozen data are the development data: nothing here is a confirmation (ADR 0027 keeps that for the fresh data).

### 7. Provenance

The code is `farevo.measure` (stages), `farevo.measured` (report), the `farevo measure` and `farevo measure-report`
commands and `kaggle/farevo_measure.ipynb`, run from a second code bundle that leaves the first untouched (the fresh-data
sessions use the first). The notebook refuses unless the data file has SHA-256 `addc693738ce30d9...4366c2` and the agent
model's recorded commit matches; each stage appends to a JSON-lines file that records the model, the prompt version and the
raw reply, and a session writes `settings-<time>.json` with the models, the bundle hash and the minutes used. The bundle's
manifest hashes are filled in below before the session.

**Bundle manifest** (built 24 Dec 2026, 17:41 UTC+5:30). `farevo-bundle-4.zip` (not part of this repository): 203 files, 731,578 bytes,
SHA-256 `453fed30c6c9f03d5a496a339f66575f683e762cc8772ccfea50bf4322a1ec3d`. Study-1 tree hash `db6bed429281fd6b` (the same
as the frozen data's), farevo source hash `e6e7ac8756d7ab24`, built on commit `73ff33a` with uncommitted changes (the hashes are the provenance). The prompt templates were re-hashed on the final code and
match section 2 (`b26d9feeb8b3b6f9`, `31d504395e77333d`). The first bundle (`farevo-bundle.zip`, 20 Dec, SHA-256
`6359e01065bc54cab03c12b266a8220a1a655f3ef6c15aff300fb14c6336da3d`) is unchanged. If the code changes before the session,
the bundle is rebuilt and this paragraph is amended, not silently replaced.

## Consequences

* Whatever the numbers, the write-up can say where each of three assumed quantities lies, with an interval, and the fourth is
  bracketed by a stated proxy. A second model that turns out to be a poor verifier is a result: it says that an equal-size
  reviewer without ground truth does not make a good check, and the evolved policies will not use it.
* The simulator's conclusions are re-run in the measured world, so a conclusion that only holds in the assumed ranges is
  visible.
* If the session cannot run (quota, model, server), the measured world is not built, the assumed ranges stay, and the write-up
  says so; nothing else in the plan depends on it.

## Amendments

### Check of the two second-model candidates (25 Dec 2026, 01:10 UTC+5:30; no change to the design)

Before any session was run, the public Hugging Face records of both candidates in section 2 were read. `ibm-granite/granite-3.3-8b-instruct` is at commit `51dd4bc2ade4059a6bd87649d68aa11e4fb2529b` (the pinned one), licence Apache 2.0, not gated. `mistralai/Mistral-7B-Instruct-v0.3` is at commit `c170c708c41dac9275d15a8fff4eca08d52bab71` (the pinned one), licence Apache 2.0, not gated (its record has no pipeline tag; it is a chat model with a chat template). So the fallback does not need a login or an acceptance of terms on Kaggle. No model reply was read.

### Results of the measurement session (25 Dec 2026, 18:52 UTC+5:30). Development data: nothing here is a confirmation

**The session.** One session of 447 minutes on another person's Kaggle account (its holder signed in and pressed Run themself), from `farevo-bundle-4` (hash `e6e7ac8756d7ab24`, study-1 tree `db6bed429281fd6b`). The notebook
verified the frozen file's SHA-256 and the agent model's commit before the first reply; `TRIAL = False`. The first second-model
candidate, `ibm-granite/granite-3.3-8b-instruct`, answered 40 of 40 trial replies in the expected form (100%, the bar was 90%), so
the fallback was not used. Every stage finished: 4,459 verify records (4,342 steps with an action, 117 without), 260 judgements
by each of the two judges, 556 restarts with a note (139 failures x 2 levels x 2 samples). No reply was unreadable in the second
model's verdicts or in either judge's. The raw files are in `data/v2/measured/` (SHA-256 prefixes `07b04f20e5e1f227` hint,
`b39ee5f71d208925` judge-Qwen, `fd281725922012c8` judge-Granite, `36aa5748c134986b` verify). The report is
`results/v2/measured/measured-rates.md` (`farevo measure-report`, 12 s; intervals are bootstrap intervals over parent runs).

| Quantity (planted steps and ordinary steps of the frozen data) | Measured (95% interval) | Assumed range of ADR 0026 |
|---|---|---|
| Second model alarms on a harmful mistake | 42.2% (32.7 to 50.7), 154 steps from 71 parents | 50 to 95% |
| ... decision mistakes / memory mistakes | 51.9% (41.4 to 62.5) / 32.5% (20.3 to 44.3) | |
| Second model alarms on an ordinary step | 13.9% (11.4 to 16.8); 7.2% in successful clean runs only | 1 to 10% |
| AUC, harmful mistake against ordinary step | 63.9% (58.8 to 68.2) | |
| Judge names the planted step exactly | Granite 37.7% (29.1 to 45.9), Qwen 34.4% (26.2 to 42.7) | 35 to 65% |
| Restart with an L2 note succeeds | 39.6% (32.7 to 46.4), against 21.9% (15.9 to 28.7) without a note: +17.6 points (11.2 to 24.5) | person: 70 to 100% |
| Restart with an L1 note succeeds | 27.7% (21.3 to 34.0): +5.8 points (-0.8 to 11.8) | |

**Predictions 1 to 6: all six held** (scored by `scripts/score_measure_predictions.py` as worded before the first reply was read:
42.2% below 60%; 13.9% above 5%; both judges between 20 and 60%; +17.6 points at least 10; 39.6% below 70%; L2 beats L1 by 11.9
points, at least 3). An unreadable-reply rate of 0% means the verdicts are not an artefact of the answer format.

**What it says.** The second model is a weak verifier at this size: it flags about two in five harmful steps and about one in
seven ordinary ones, so an alarm is worth little unless the policy keeps the second-model check for steps the risk model already
distrusts. A note from a reviewer who knows the fault helps a restart by about 18 points, but even then only about four in ten
restarts succeed, so the assumed lower end for a person (70%) is not supported by what a one-sentence note achieves; the note is
an oracle's help (written from the fault record), so the person's range is bracketed from below, not measured.

**The measured world** (`results/v2/measured/measured-world.json`, SHA-256 `873bb827c21f4e35...`), by the rule of section 4,
unchanged: second-model hit 0.327 to 0.507; second-model false alarm 0.114 to 0.168; judge exact 0.263 to 0.459; a person puts
things right 0.327 to 1.0; fault frequency 0.01 to 0.30 and task check misses 0 to 0.10 stay as assumed. It is created before
18:00 on 26 Dec, so by the rule of ADR 0028 (amendment 1b, item 1; amendment 1h, item 2) the final search is repeated in it
(campaign 5, same frozen source copy `db42e5b191a36b28`, same scores, 20 runs x 10,000 evaluations, every task, NSGA-II) and
**the measured one is frozen**; the assumed-world final search (campaign 4) is kept as the sensitivity analysis. The measured
world is wider and less favourable than the assumed one on every measured quantity (the second model is worse, the false-alarm
rate is higher, the person's floor is lower), so a policy that still beats the strongest simple strategy there is not leaning on
optimistic numbers; one that does not is a result too.

**Limits that apply (section 6, unchanged):** a shadow measurement on 154 planted failures from 71 parents; one prompt, one
8-billion-parameter second model; planted mistakes only; the note is an oracle's help; the frozen data are development data.

## Note on this copy

This is the copy of the record that ships with the code. Compared with the file as it was written on the dates above, it differs in three
ways only: wording that named people or accounts, the time zone of the sessions (where one is named it is now UTC+5:30), or how the work
was organised; file paths (the `evo/` prefix is gone, and the first study's package lives in `testbed/`, as a subset: see
`testbed/README.md`); and this note. No number, hash, rule, prediction or verdict was changed. The recorded-runs databases and the
search-run folders are not in the repository; `data/STORES.md` lists them with their SHA-256 values. Hash values of the original files, and
the prefix checks described in the text, refer to the original files: see `docs/provenance/registration-ledger.md` and
`docs/provenance/release-edits.md`.
