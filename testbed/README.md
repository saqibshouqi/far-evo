# testbed: the tasks and the agent FAR-Evo runs on

FAR-Evo does not bring its own agent or its own tasks. It plants faults into a ReAct-style agent that solves small
tool-use tasks, and it measures what each recovery choice costs. The agent, the task suite and the fault planner come from
the first study of this project (a Python package called `far`). This folder is the part of that package which FAR-Evo
imports, installable as `far` (`src/far`).

## What is here

| Part | Where | What it gives FAR-Evo |
|---|---|---|
| Agent loop | `src/far/agent/` | the hand-rolled ReAct loop, tolerant reply parser, versioned prompts and step hooks |
| Tasks | `src/far/envs/` | 12 core tasks and 3 smoke tasks (tiny, for demos), each a small in-process world with tools, subgoals and a success check |
| Fault planting | `src/far/faults/` | where each fault can be planted in a clean run (codes `R1`, `T1`, `P1`, `M1`, `M2`), fixed rules for the wrong values, and an open-loop pre-screen |
| Model access | `src/far/llm/` | an OpenAI-compatible provider (used with a local vLLM server), a deterministic mock, replay of one stored reply, retry and rate limits |
| Fork and recovery helpers | `src/far/services/forking.py`, `src/far/recovery/` | check that a fork reproduces its parent's prompt, and pick which step boundary a recovery may use |
| Data models | `src/far/domain/` | steps, checkpoints, model calls and the fault description |

## How it was cut down

The first study's package has 154 Python files and also holds a web API, a MongoDB storage layer and an ALFWorld client.
FAR-Evo never calls those, so they are not shipped. The kept set is the transitive import closure of `src/farevo`,
`tests/`, `scripts/` and `kaggle/` (69 Python files, 345 KB).

- 68 files are **byte-identical copies** of the originals.
- `src/far/services/forking.py` is a **reduced copy**. Its storage-backed `load_fork` and the helper `_planned_fault` need
  the MongoDB layer, so they are left out; `check_prefix` and `fork_steps`, which FAR-Evo uses, are unchanged.
- [`MANIFEST.sha256`](MANIFEST.sha256) lists all 154 original Python files (plus `py.typed` and two non-code files) with
  the SHA-256 of the original and of the shipped file and one of the words `copied`, `reduced` or `not-shipped`.

Two consequences:

- **Task versions still verify.** A task's version is a hash of its own module and the kit modules it imports, and all of
  those are byte-identical copies. `farevo doctor` and `python scripts/verify_release.py` compare the 12 core versions with
  [`docs/reference/task-versions.lock.json`](../docs/reference/task-versions.lock.json) (the lock file has to stay there:
  `far.envs.versioning` looks for it in `docs/reference/` of the repository root, relative to its own location).
- **The stored `far_tree_hash` cannot be recomputed.** Every recorded session carries a hash over all 154 original files
  (`db6bed429281fd6b`). A subset cannot reproduce it. It is only checked when a new session is bound to a store
  (`farevo run`), never by the analyses.

`far.envs.registry.TaskRegistry.default()` also lists ALFWorld tasks and imports modules that are not shipped, so do not call
it. FAR-Evo builds its registry with `farevo.config.core_registry()`.

## Rules for this folder

The files under `src/far` are never edited, so that the manifest stays true. A change to the tasks is a new task version and a
new recorded campaign, not an edit here.
