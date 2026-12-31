# Documentation

Start with the [overview](overview.md); every page after that answers one question. The root [README](../README.md) has the
two-minute demo.

## In reading order

| Page | Answers |
|---|---|
| [Overview](overview.md) | What problem does FAR-Evo address, what did it do, and what did it find? |
| [Method](method.md) | How does the pipeline work, stage by stage: record, score, simulate, search, repair, confirm? |
| [Protocol](protocol.md) | What was fixed before each result was seen, and which words may a result carry? |
| [Results](results.md) | What came out? Every number, generated from the result files, with each registered prediction scored as worded. |
| [Dashboard](../dashboard/README.md) | What do the results look like on one page, and how do I present them? |
| [Limitations](limitations.md) | What can the evidence not support? |

## To check and rerun

| Page | Answers |
|---|---|
| [Provenance](provenance.md) | What ties the numbers to the files that made them, and what can be re-checked here? |
| [Reproduce](reproduce.md) | How do I rerun it, at five levels from a two-minute demo to collecting new data? |
| [Data collection](data-collection.md) | How were the runs collected (free GPUs, one open model, the session chain)? |
| [Data dictionary](data.md) | What do the database and the tables hold, column by column? |

## To build on

| Page | Answers |
|---|---|
| [Architecture](architecture.md) | Which module does what, and how does the data flow? |
| [Testbed](testbed.md) | What are the agent, the 12 tasks and the five kinds of planted mistake? |
| [Task catalogue](reference/task-catalog.md) | Every task, tool and subgoal. |

## Records

| Folder | Holds |
|---|---|
| [`decisions/`](decisions/README.md) | the seven decision records (ADR 0024 to 0030): each decision, its reason, the predictions registered before the result, and the result |
| [`provenance/`](provenance/registration-ledger.md) | the ledger of every file against its original, and the list of edits made for this release ([`release-edits.md`](provenance/release-edits.md)) |
| [`reference/`](reference/task-versions.lock.json) | the lock file of the 12 task versions and the generated task catalogue |
