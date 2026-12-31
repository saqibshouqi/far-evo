# How the data were collected

All model runs happened on Kaggle's free GPUs (two T4s per notebook, up to nine hours a session, a weekly quota), serving an open
model with vLLM 0.32.0 on the same machine. Nothing was spent and no API key exists anywhere in the project: `farevo` refuses
any model server that is not local. The notebooks are in [`kaggle/`](../kaggle/README.md).

## The first actor: the recorded runs (development data)

**Choosing the model.** A trial (17 Dec) ran three settings on clean runs only, before anything was planted or restarted:
Qwen3-8B with thinking on passed at least 2 of 3 runs on 7 of 11 judged tasks, against 5 of 12 for Qwen3-14B-AWQ with thinking
and 4 of 12 without. That is one task short of the proposal's model gate (8 tasks), so it is reported as borderline; the
clean-run test is missed in the final data too (5 of 12 tasks at 60% or more, 85 of 191 clean runs), and the actor stays because
the trial found no better setting (ADR 0024).

**The campaign.** The `main` preset: 12 tasks with 40 clean runs each; for every successful clean run, one mistake of each of
the five types planted at a random eligible step; for every failed run (planted or natural, up to a cap per task), a restart
before every step, as it was and with the memory refreshed, each repeated two or three times; up to about 52,000 model
calls. A bigger preset tops up the same database, runs are never repeated, and blocks finish in order, so a campaign stopped early
still holds complete data. `meeting_scheduler` has a lower cap (6 planted failures with restarts) because its failures loop to the
step limit and its restarts cost about four times as much as the others'.

| Preset | For | Tasks x clean runs | Failed runs restarted per task (planted + natural) | Repeats | Model calls, about |
|---|---|---|---|---|---|
| `trial` | which setting can do the tasks? | 12 x 3 | none | | 600 |
| `smoke` | does it work here? | 3 x 1 | 1 + 1 | 2 + 2 | 800 |
| `pilot` | the model gate | 12 x 5 | 1 + 0, no memory refresh | 2 + 2 | 4,500 |
| `main` | the campaign | 12 x 40 | 22 + 2 (6 + 2 for `meeting_scheduler`) | 2 + 2 | under 52,000 |

**What was collected** (seven sessions, frozen on 23 Dec, seed 4,000,037; ADR 0024): 5,021 runs. 319 planted-mistake runs, 154
failures (48%), 141 of them with restarts, from 67 parent runs on 10 tasks; 106 natural failures, 24 with restarts; 4,511 restart
runs, 1,252 of which succeeded. Repeated restarts agree in 80.7% of 2,255 pairs (95% interval 78.2 to 83.1 over 90 parent runs;
chance is 59.9%). Resuming from or before the mistake succeeded 59.4% of the time; after it, 15.5% without a memory refresh and
25.6% with one. The collection stopped on 23 Dec for lack of quota, 9 failures short of the target of 150
and above its floor of 120.

## The fresh runs (confirmation data)

Same engine, same code bundle (built 20 Dec; study-1 tree hash `db6bed429281fd6b`, FAR-Evo source hash `9198cb48238f48fc`),
same actor and preset, **campaign seed 5,000,011**. Five sessions, one at a time, each started with the previous session's
database attached; the store refuses a different seed. They stayed sealed: only engine-health counts were read until the policy was
frozen and the analysis run (ADR 0027).

| Session | Clean runs | Planted failures | Restarted | Parent runs |
|---|---|---|---|---|
| after 1 | 32 | 12 | 12 | 5 |
| after 2 | 32 | 28 | 26 | 9 |
| after 3 | 32 | 35 | 35 | 12 |
| after 4 | 53 | 52 | 50 | 18 |
| after 5 (Snapshot 1) | 77 | 64 | 61 | 23 |

The session log with the hashes of every store file is [`data/v2/fresh-sessions-log.md`](../data/v2/fresh-sessions-log.md). A
fresh session yielded about 13 planted failures and 5 parent runs on average (a session opens new clean runs only after it has
finished the restarts of the failures it already has), which is why the minimum detectable effect, 3.3 points, is stated from the counts.

## The measurement session

One session of 447 minutes on the recorded runs, from a separate code bundle and the frozen database (attached read-only, checked
by SHA-256). Granite-3.3-8B read 4,342 steps; two judges named the first mistake of 260 failed runs; 556 restarts were run with a
reviewer's note (ADR 0029). Not one reply was unreadable.

## The second actor

Qwen3-14B-AWQ with thinking on, four tasks (`lab_protocol`, `library_fines`, `meeting_scheduler`, `order_fulfilment`), seed
6,000,017, its own database.

* **Trial, two rounds (28 Dec).** Round 1 (three candidates) found no usable model: Granite-3.3-8B passed 1 of 36 clean runs,
  DeepSeek-R1-Distill-Llama-8B 0 of 36 and Olmo-3-7B-Think did not start. Round 2 (four candidates) found GLM-4-9B cannot be served
  on the T4s, R1 again lost all 36 runs, Olmo finished no run in 55 minutes, and Qwen3-14B-AWQ with thinking passed 4 of 12 tasks.
  By the rule registered before the trial it is the second actor (ADR 0030, amendments 2 and 3).
* **Collection (28 to 29 Dec).** Two sessions gave 81 clean runs, 186 fault runs, 82 planted failures (62 with restarts) from 26
  parent runs. The log is [`data/v2/second-actor-sessions-log.md`](../data/v2/second-actor-sessions-log.md); ADR 0030,
  amendment 4, records the decision that no further session is needed.

## Environment

| | |
|---|---|
| Hardware | 2 x NVIDIA T4 (Kaggle), tensor-parallel 2, float16 |
| Serving | vLLM 0.32.0 (CUDA 12.9 build), 32 requests in flight, about 150 to 195 generated tokens a second, max model length 32,768 |
| Agent environment | Python 3.12, the versions in `uv.lock`, installed by `uv sync --frozen` |
| Analysis | Python 3.12.6; numpy 2.5.5, scikit-learn 1.10.0, scipy 1.18.1, pymoo 0.6.2, optuna 5.1.0 (the versions recorded in the result files) |
| Models | Qwen/Qwen3-8B (revision `b968826d9c46dd6066d109eabc6255188de91218`), Qwen/Qwen3-14B-AWQ, ibm-granite/granite-3.3-8b-instruct (`51dd4bc2ade4059a6bd87649d68aa11e4fb2529b`) |

Collection sessions ran from the code bundle that produced the recorded runs. Analysis code was changed afterwards (the code hash
of this repository is `f4d3bea537d71e78`), and every result records the code hash it ran on; see [provenance](provenance.md).
