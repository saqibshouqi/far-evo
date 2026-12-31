# Limitations

What the evidence in this repository can and cannot support. The decision records state the same limits where each result is
reported (ADR 0028 section 10, ADR 0030 section 8); this page collects them in one place.

## What the confirmation shows, and what it does not

* **Fresh runs, not fresh tasks.** The fresh runs are new runs of the same tasks with the same actor under a new seed. They
  confirm the policy on new runs; they say nothing about new tasks. Phase 3 is the test on unseen tasks, and it was not confirmed.
* **A narrow margin, resolved only as far as the counts allow.** The fresh data hold 23 parent runs (25 families of planted
  runs); the smallest difference they could detect with 80% power is 3.3 points of worst-case failure. The estimate is
  -1.35 points with an interval that includes zero, so the registered word is "consistent with": the runs cannot separate the
  frozen policy from the strongest simple strategy, and they do not say it is no better. The note written before the analysis
  stated a smaller detectable effect (2.6 points); the interval came out about a quarter wider than the rule assumed.
* **The gain leans on asking a person.** The frozen policy asked more people on the fresh runs than predicted (0.0256 per run
  against at most 0.025) and more than the strongest simple strategy (0.0185). The ablation on the recorded runs already
  said that 0.7 to 0.8 points of the policy's 1.2-point gain come from asking people closer to the limit (the check itself
  accounts for 0.4 to 0.5), so the H1 estimate should be read with care. Why the asking
  rate rose was not examined.
* **The comparison against judge-guided rollback is clearer** (H1b "supported"), but most of that gain is shared with the
  strongest simple strategy, which also asks a person.

## The data

* **One actor family.** The recorded and fresh runs are Qwen3-8B with thinking on. The second actor is Qwen3-14B-AWQ: a second
  size of the same family, in a different weight format, run on the four tasks it passed best in its own trial (a selected,
  easier subset). It is not a second family, so no difference between the two actors is attributed to one cause, and nothing here
  concerns another family. Candidate models from other families did not pass the trial (ADR 0030).
* **Synthetic tasks, planted mistakes.** The twelve tasks are small simulated worlds built for this work, and the mistakes are
  injected by fixed rules at known steps. What a risk model learns from them is a statement about these injectors: most of
  the gain over position alone is recognising a skipped step (a repeat of the previous action) and, for wrong values, wrong
  identifiers and corrupted memory, the proposed action alone says little. Natural failures are few (106 in the recorded runs, 24
  with restarts) and are analysed separately; the check on them (X6) is weak.
* **Few tasks and few parents.** Only ten of the twelve tasks supply planted mistakes (two never succeed), nine in the final
  snapshot. The recorded failures come from 67 parent runs, the fresh ones from 23 and the second actor's from 26. Runs copied
  from one parent are not independent, so every interval resamples parents, and they are wide.
* **The actor is weak.** It passes at least 60% of its clean runs on only five of the twelve tasks, which limits both what can
  be planted and what recovery can recover.
* **Sealed model, known tasks.** The sealed risk model was fitted on all of Qwen3-8B's recorded runs, including the second
  actor's four tasks, so its AUC there is a new actor on known tasks and is not comparable with the held-out-task AUC.

## The simulator

* **Some rates were assumed, then measured on modest samples.** Phase 3 drew a second-model check's hit and false-alarm rates,
  an LLM judge's accuracy and a person's success from assumed ranges. Version 2 replaced the first three by measured intervals
  (a second model flags 42% of harmful planted steps and 14% of ordinary ones; judges name the exact step 34% to 38% of the time),
  and a person's success rate is still not measured (no person was asked): it is bracketed from below by the success of a
  restart with a reviewer's note, a proxy, up to 1. The report shows each result without the
  assumptions (ablation A4) and the break-even rate at which a person's help would matter.
* **A recorded replay, not a live run.** Where an outcome was not recorded (about 40% of lookups in phase 3) the simulator draws a pooled
  rate, a stated modelling assumption. Cost counts model calls, not time or tokens; a repeated read costs a tenth of a call.
* **Predictions of the simulator carry over to fresh runs in rank, not in level:** its numbers were about two points too low.

## Method choices that limit generality

* One risk-model family (gradient-boosted trees on 32 features), no text of the agent's reasoning; one search budget per
  algorithm; one 15-gene policy language.
* The comparison with other searches is at a fixed budget and one configuration of each (including the Bayesian comparator): it
  does not show that another optimiser could not do as well.
* The worst-case failure rate is the mean of the worst tenth of sampled futures; other risk measures would rank policies
  differently.

## Reproducibility limits

* The recorded runs cannot be regenerated token for token: re-collecting runs the same engine, tasks and settings and gives new
  samples; no claim is made that GPU sampling is reproducible. Every analysis of the recorded runs *is* reproducible from the
  stored databases (see [reproduce](reproduce.md)).
* The databases are not in the repository (size); their checksums are, and the derived tables are.
* The testbed is a subset of the first study's package, so the stored hash of that package cannot be recomputed here (see
  [`testbed/README.md`](../testbed/README.md)); task versions still verify.
