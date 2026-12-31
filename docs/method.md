# Method

How the pipeline works, stage by stage, in the order the data flow. For what was decided before each result was seen, see the
[protocol](protocol.md); for where each stage lives in the code, the [architecture](architecture.md).

## 1. Record: planted mistakes and restarts (phase 1, ADR 0024)

* **The agent** is study 1's hand-rolled ReAct loop. The model is Qwen3-8B with thinking on, served locally by vLLM; nothing
  leaves the machine. The 12 core tasks are small in-process worlds with tools, subgoals and a success check
  ([testbed](testbed.md)).
* **Clean runs.** Each task is run many times (40 in the full campaign) with its own seed.
* **Planted mistakes.** A successful clean run is copied up to a chosen step; at that step one of five faults is applied
  (wrong number, wrong identifier, a skipped step, two kinds of corrupted memory), and the agent carries on. One eligible site
  per fault code is drawn at random per run. The planted step is the ground truth. A run in which the mistake is applied
  and the task then fails is a *planted failure*; one that recovers on its own is a *self-corrected* run.
* **Restarts.** For each failed run (planted or natural) the agent is restarted before every step: *as it was*, and with its
  memory *refreshed* (earlier observations replaced by what re-reading the world gives now). Each restart is repeated two or
  three times, with its own seed. A restart is named by the state it starts from, so identical restarts from different
  failures share their samples, and every clean run is also a sample of "restart from the beginning".
* The result is one SQLite file per configuration. It holds the agent's prompts, every step, every fault record and every
  restart, and refuses a run recorded under a different model, seed, prompt or task version.

## 2. Score: features, checks and the risk model (phase 2, ADR 0025)

* **Features.** Each step is described by 32 numbers a live system could compute from what the agent saw: its position and the
  share of the step budget used, the class of the proposed tool, what came before, the arguments, whether each argument appears
  in the task or an earlier result, and repeats. The agent's reasoning text and the fault record are never used.
* **Reversibility classes** of an action: **R** replayable (reads), **C** checkpoint-reversible (a snapshot can undo it),
  **K** compensatable (a counter-action can undo it), **P** partially reversible (leaves a trace), **I** irreversible.
* **Two cheap checks.** The *rule check* applies fixed rules and makes no model call. The *re-read check* repeats earlier
  read-only calls on the world as it is now and alarms if what the agent remembers has changed. It finds a corrupted memory by
  construction, and it also alarms when the agent's own writes changed what a read returns. Version 2 adds a **write-aware**
  re-read check that alarms only for a change that nothing the agent did since the read explains (what explains a change is
  learned from clean runs). A third check, a *second model* that reads the proposed action, is not computed on the recorded
  runs; its rates are drawn in the simulator and later measured ([section 8](#8-measure-what-had-been-assumed-adr-0029)).
* **Risk model.** Three models give each step a score: position only (step number and budget used), a logistic regression and
  gradient-boosted trees. Whole tasks are held out (four folds of 3, 3, 2 and 2 of the ten tasks that have planted mistakes);
  tuning and calibration (sigmoid) use the training tasks only. The score divided by its sum over the steps of a failed run
  gives the chance that each step was the mistake, the quantity the recovery rule needs.

## 3. A policy: 15 numbers

| Genes | Choose | Values |
|---|---|---|
| 1 to 5 | the check run before an action of class R, C, K, P or I | none, rule, re-read, second model |
| 6 to 10 | how risky the action must look before that check runs | version 1: an absolute risk score; version 2: a *level*, the quantile of the risk of the task's ordinary actions of that class |
| 11 | how much to weigh cost against the chance of rescue when choosing how far back to resume | a weight |
| 12 | the chance of rescue below which a person is asked | a probability |
| 13 | whether to refresh the agent's memory before resuming | yes or no |
| 14 | where the estimate of the mistake step comes from | the risk model, an LLM judge, or both |
| 15 | what to do if the resumed run fails too | stop, restart from the beginning, or go half way further back |

After a stop or a failure the **recovery rule** resumes at the allowed boundary (one with no permanent step at or after it) that
best trades the chance of rescue against the calls needed, using gene 11. A policy can be written in plain words; `farevo
policies` writes the chosen ones that way (see `results/phase3/policy-report.md`).

## 4. Replay: the simulator (phase 3, ADR 0026)

Replaying a policy needs no model call, because every step, every check verdict and what happens after each restart is recorded.

* A **future** fixes the share of runs that contain a mistake and the quality of what was not recorded: a second-model check's
  hit and false-alarm rates, an LLM judge's chance of naming the mistake step, the task check's miss rate and the chance that a
  person resolves a case. Futures come from a Latin hypercube over ranges (**assumed** in version 1, **measured** in version 2).
  The rule and re-read checks are not drawn: their recorded verdicts are used.
* **Replay (Algorithm 1).** For each clean or planted run, step through it: a check that alarms stops the run before the action;
  after a stop or failure the recovery rule picks a boundary and the recorded sample of that restart gives the outcome; a
  fallback may follow. Where nothing was recorded (about 40% of lookups) a pooled rate is drawn, a stated modelling assumption.
* **Cost** counts model calls (a check, a judge reading, a repeated read at 0.1, every resumed step). **Harm** counts permanent
  steps taken in an attempt that failed. People asked are counted per task and limited to 0.02 on average.
* Policies are searched on training tasks with one half of the repeats, re-scored on training tasks with the other half, and
  judged on the held-out tasks with fresh futures.

## 5. Search (ADR 0026, 0028)

* **Objectives.** Version 1 minimises worst-case failure (the mean failure rate of the worst tenth of futures, CVaR 90), mean
  cost and mean harm, with the people limit as a constraint. Version 2 adds the failure rate of the worst task and the number
  of action classes that have a check.
* **Algorithms.** NSGA-II (mixed variables, tuned with Optuna on the training tasks), and for comparison random search,
  multi-start hill climbing, a greedy one-gene-at-a-time search, the 1,024 check assignments, NSGA-II on random keys, NSGA-III,
  SMS-EMOA, MOEA/D and a Bayesian (TPE) comparator. Search quality is hypervolume and IGD+, with Holm-corrected rank-sum tests
  and the A12 effect size.
* **Choosing one policy from a front.** Take the union of a fold's final fronts, keep the feasible policies that cost and harm no
  more than judge-guided rollback on the re-scoring world, then pick by **rule A** (lowest worst-case failure) or **rule B**
  (lowest failure of the worst task). Version 2 uses rule B.
* **Designs ("cells")** are named `<abs|qua>-<plain|aware>-<v1|v2>`: how a risk gene is read (absolute score, or share of the
  task's own actions), which re-read check is used (plain or write-aware) and which goals are searched (three or five).

## 6. Baselines

The **simple strategies** are settings of the same 15 genes: restart; judge-guided rollback (study 1's method); a second-model
check before every action that leaves a trace or cannot be undone, with judge-guided rollback; the recovery rule with no checks;
and the best fixed policy. In version 2 each may also ask a person below a threshold, so that the comparison is fair to a policy
that does. **The strongest simple strategy** is the one with the lowest worst-case failure on the training tasks among those that
cost and harm no more than judge-guided rollback. Oracle bounds (rollback that knows the mistake step; checks that know which
steps are harmful) show how close a policy gets to perfect knowledge.

## 7. Freeze and confirm (ADR 0027, 0028)

The design was fixed from development data; then **one** policy (cell `abs-aware-v2`, rule B, NSGA-II, measured world) and the
risk models were written to disk and their SHA-256 values recorded in the decision record, **before** the fresh runs were
opened. The fresh runs (new seed, same engine, tasks and actor) were kept sealed: only counts were read until the freeze. The
registered test then ran once: H1 (frozen policy against the strongest simple strategy), H1b (against judge-guided rollback) and
H5 (does the simulator rank the policies as the fresh runs do). A second model, run on four tasks, tested whether the evidence
carries over (X1 to X6, ADR 0030).

## 8. Measure what had been assumed (ADR 0029)

One session on the recorded runs measured the three rates the simulator had to assume and a fourth proxy: a second model of
another family (Granite-3.3-8B) reads every recorded step and says whether to stop; two LLM judges (the second model and the
agent's own model) name the first mistake of each failed run; and restarts are repeated with a one-sentence reviewer's note of two
levels. The measured intervals replaced the assumed ranges in version 2's futures.
