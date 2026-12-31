# Testbed: the agent, the tasks and the planted mistakes

FAR-Evo does not bring its own agent or tasks. It plants mistakes into a ReAct-style agent that solves small tool-use tasks,
and measures what each recovery choice costs. The agent, the task suite and the fault planner come from the first study of
this project and ship, unmodified, in [`testbed/`](../testbed/README.md) (a package called `far`). The full catalogue of
tasks, tools and subgoals is in [`reference/task-catalog.md`](reference/task-catalog.md).

## The agent

A hand-rolled ReAct loop: at each step the model sees the task, its tools and the history so far, writes a thought and one
tool call, and sees the result. It stops when it says it is done or runs out of its step budget. The parser tolerates sloppy
replies; a run that produces too many unreadable replies ends as a parse failure. Prompts and parser are versioned and hashed
into every stored run. The models used here:

| Role | Model | Mode |
|---|---|---|
| First actor (all development and fresh runs) | `Qwen/Qwen3-8B` | thinking on, temperature 0.6, up to 4,096 tokens a reply, served by vLLM 0.32.0 on two T4 GPUs |
| Second actor (ADR 0030) | `Qwen/Qwen3-14B-AWQ` | thinking on; a second size of the same family |
| Second-model check and judge (ADR 0029) | `ibm-granite/granite-3.3-8b-instruct` | instruct; also Qwen3-8B as the second judge |

The reasoning of a thinking model is stored with each call but is not part of the agent's memory. Only a model server on the
same machine is accepted and no key is sent.

## The 12 core tasks

Each task is a small in-process world (a ledger, a calendar, a warehouse, a bug tracker) with 7 to 9 tools, 3 to 5 subgoals
and a check of the final state. Every tool has a reversibility class (see [method](method.md)); most tasks end with one
irreversible step (an email sent, a claim submitted, a shipment dispatched).

| Task | Domain | Plan steps | Mutating | Irreversible | Tools | Subgoals |
|---|---|---|---|---|---|---|
| [`library_fines`](reference/task-catalog.md#library_fines) | records | 14 | 5 | 1 | 9 | 4 |
| [`expense_report`](reference/task-catalog.md#expense_report) | finance | 17 | 7 | 1 | 8 | 4 |
| [`grade_book`](reference/task-catalog.md#grade_book) | education | 17 | 6 | 1 | 8 | 3 |
| [`meeting_scheduler`](reference/task-catalog.md#meeting_scheduler) | scheduling | 14 | 3 | 1 | 8 | 3 |
| [`travel_booking`](reference/task-catalog.md#travel_booking) | travel | 11 | 6 | 1 | 9 | 4 |
| [`order_fulfilment`](reference/task-catalog.md#order_fulfilment) | commerce | 14 | 8 | 1 | 9 | 5 |
| [`bug_triage`](reference/task-catalog.md#bug_triage) | software | 18 | 7 | 0 | 9 | 4 |
| [`data_cleanup`](reference/task-catalog.md#data_cleanup) | data | 17 | 9 | 1 | 8 | 5 |
| [`inventory_reorder`](reference/task-catalog.md#inventory_reorder) | supply chain | 16 | 5 | 2 | 7 | 3 |
| [`incident_response`](reference/task-catalog.md#incident_response) | devops | 12 | 4 | 1 | 9 | 4 |
| [`lab_protocol`](reference/task-catalog.md#lab_protocol) | science | 17 | 5 | 1 | 8 | 3 |
| [`research_digest`](reference/task-catalog.md#research_digest) | knowledge | 14 | 5 | 1 | 8 | 3 |

"Plan steps" is the length of the reference plan. Three smaller **smoke** tasks (`calc_chain`, `inventory_update`,
`todo_subgoals`) exist for quick checks and the demo's mock runs; they are in the catalogue too. A task's *version* is a hash of
its own module and the kit modules it imports; the versions are in
[`reference/task-versions.lock.json`](reference/task-versions.lock.json) and are checked by `farevo doctor` and
`scripts/verify_release.py`.

**Not every task supplies planted mistakes.** A mistake can only be planted into a run that succeeded. In the recorded runs the
model passed at least 60% of its clean runs on 5 of the 12 tasks (85 of 191 clean runs overall); `bug_triage` and
`inventory_reorder` never succeeded (0 of 16 each), so they have no planted runs, and `grade_book` had one success in 16. Ten
tasks supply planted failures, which is why the folds hold 3, 3, 2 and 2 tasks. The fresh runs of the final snapshot had planted
runs on nine tasks.

## The five planted mistakes

Planted by a fixed rule at one eligible step of a successful run, so the truth is known:

| Code | Type | What is changed |
|---|---|---|
| R1 | reasoning | a number in a tool argument becomes a plausible wrong value |
| T1 | tool misuse | an identifier becomes another identifier from the same run (and, unlike in the first study, the identifier in the agent's stated reasoning changes too, so the mistake leaves no clue) |
| P1 | planning | the step that completes a subgoal becomes a read, and the thought claims it is done: a skipped step |
| M1 | memory | a figure in an earlier observation is wrong in the agent's history from the fault on |
| M2 | memory | an id or label in an earlier observation is another item of the same shape from the fault on |

Of the 141 planted failures with restarts in the recorded runs, 22 are M1, 46 M2, 17 P1, 30 R1 and 26 T1. Planted mistakes
caused failure in 154 of 319 applied runs (48%).

## What is the same as study 1, and what is not

The agent loop, the tasks, the fault codes and the recovery vocabulary are study 1's. What differs: the actor (an open model, run
locally here; study 1 used a different model), one random eligible site per fault code per clean run (study 1 took a fixed site), and the removed
identifier clue. So the findings here are replications with a different actor, not continuations.

The first study also had 12 household tasks (ALFWorld) and a web service; neither is part of this repository.
