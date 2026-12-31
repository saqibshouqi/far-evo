# Overview

## The problem, in one example

An LLM agent is given a small office task with tools: *"Patron P-204 returned several items. Work out each overdue fine, record
it, apply the 400-cent payment she made today, email her a receipt, and report her remaining balance."* At step 4 the agent
writes a wrong fine. It does not notice. Ten steps later it emails the receipt, which cannot be unsent, and the task check
fails.

Two kinds of decision could have saved the run:

| Decision | Options | The trade-off |
|---|---|---|
| **When to check an action before it runs** | no check; a *rule check* (fixed rules, no model call); a *re-read check* (repeat earlier reads on the world as it is now); a *second-model check* | a check costs calls and sometimes raises a false alarm; skipping it risks a permanent mistake |
| **How far to roll back after a failure** | restart from the beginning; resume at the step where the mistake was made (if it can be found); ask a person | going back far is safe but wasteful, and impossible after an irreversible action; going back a little needs to know *where* the mistake was |

A person can write rules for these ("always re-read before emailing"). FAR-Evo asks whether a **search** finds a better rule
book, and whether it is better on tasks and runs the search never saw.

## What FAR-Evo does

1. **Record.** Run 12 small tasks with an open model, break one step of a successful run (five kinds of mistake), and let the
   agent carry on. For every failed run, restart it from every earlier step, several times. This produces a table of *what
   happens if you resume from step k*. (Phase 1.)
2. **Score.** Describe every step by features a live system could see, run two cheap checks on it, and fit a **risk model**
   that says how likely the proposed action is the mistake. It is judged on whole tasks it never saw, against a baseline that
   only knows the position in the run. (Phase 2.)
3. **Simulate.** A *policy* is 15 numbers: which check before which class of action, how risky an action must look before the
   check runs, how far back to roll back, when to ask a person, and what to do if the resumed run fails too. Replaying a policy
   over the recorded runs, in many sampled futures (how often mistakes happen, how well checks work), gives its failure rate,
   cost and harm without calling a model. (Phase 3.)
4. **Search.** NSGA-II (with other searches for comparison) evolves policies that trade off worst-case failure, cost and
   harm; the best policy is chosen by a rule fixed in advance and judged on tasks the search never saw. (Phase 3.)
5. **Repair, measure, freeze, confirm.** The first judgement was negative. Version 2 measured what the simulator had only
   assumed (a second model's accuracy, an LLM judge's accuracy, what a reviewer's note does for a restart), repaired the design,
   froze one policy, and judged it **once** on fresh runs collected afterwards under a new seed and kept sealed until then
   (Version 2). A second model then ran the same tasks to check the evidence does not belong to one model.

```
 recorded runs ──► describe + check + risk model ──► replay simulator ──► search ──► chosen policy
 (Qwen3-8B,        (phase 2, ADR 0025)               (phase 3, ADR 0026)  (NSGA-II    │
  planted faults,                                           ▲            and others)  │ frozen, hash recorded
  restarts)                                                 │                         ▼
        measured: second model, judge, reviewer's note ─────┘          fresh runs (new seed, sealed) ──► confirm (H1, H1b, H5)
        (ADR 0029)                                                                  └──► second actor (X1 to X6)
```

## What it found

The [results page](results.md) has every number, generated from the result files. In short:

* A small risk model finds the mistaken step better than position alone on tasks it never saw (AUC 0.804 against 0.685), but the
  gain comes almost entirely from skipped steps.
* The first search did **not** beat the strongest simple strategy on unseen tasks (the registered test was not confirmed),
  because on two of the ten unseen tasks the evolved policy does clearly worse than the simple strategy, and what gain remains
  comes from asking a person, whose success rate had to be assumed.
* Measuring the assumed rates, repairing the design, freezing a policy and judging it once on fresh runs gave a policy whose
  estimate is below the strongest simple strategy's (-1.35 points of worst-case failure) but whose interval includes zero
  ("consistent with"), and a clear improvement over judge-guided rollback (the first study's method; "supported"). The
  simulator ranked policies as the fresh runs did.
* A second model on four tasks: planted mistakes cause failure about as often, the sealed risk model carries over and beats
  position alone, and the re-read checks behave as predicted.

## Who this is for

* **A reader of the paper**: start with the [results](results.md), then the [method](method.md) and the
  [protocol](protocol.md) (what was registered before each result was seen).
* **A reviewer checking claims**: [`provenance.md`](provenance.md) lists the hashes that tie the registered records to the
  files, and `python scripts/verify_release.py` checks them.
* **Someone who wants to run it**: the two-minute [demo](reproduce.md#1-the-demo-two-minutes-no-data-no-gpu), then
  [reproduce](reproduce.md).
* **Someone who wants to extend it**: [architecture](architecture.md) and [testbed](testbed.md).

## Terms used in the records

| Term | Meaning |
|---|---|
| Study 1 | the earlier work this builds on: the agent, the 12 tasks and the fault planter, shipped as a subset in [`testbed/`](../testbed/README.md) |
| The proposal | the design document that set the questions below; its module names M1 to M6 and the 15-gene chromosome appear in the records. M1 data engine, M2 features and checks, M3 risk model, M4 risk simulator, M5 genetic optimiser (NSGA-II), M6 decision and validation (the selection rule, the held-out test and the dashboard views; the [dashboard](../dashboard/README.md) is a separate, read-only page of the results). (`farevo demo` also prints the labels M7 and M8 for its last two steps, which are not modules of the proposal) |
| RQ1 to RQ4 | the proposal's questions: RQ1 a replication of study 1's findings with a different actor; RQ2 how well a risk model finds the mistaken step; RQ3 does a searched policy beat the strongest simple strategy on tasks it never saw; RQ4 when does evolution pay (against other searches, against optimising checks and recovery separately, and as the risk model gets worse) |
| Planted mistake | one step of a successful run is altered by a fault planter; the run then continues, and the ground truth is known |
| Parent run | the clean run a planted run was copied from; runs that share a parent are not independent, so intervals resample parents |
| Held out | whole tasks the model or search never saw |
| Fresh runs | new runs of the same tasks under a new seed, kept sealed until the policy was frozen |
| Development data | everything used to build or tune the method; never called a confirmation |
