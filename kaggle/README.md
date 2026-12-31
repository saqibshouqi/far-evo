# Kaggle notebooks

Everything that needs a GPU ran as Kaggle notebooks on two T4 GPUs (free tier), serving an open model locally with vLLM 0.32.0.
No paid service and no API key is involved: `farevo` accepts only a model server on the same machine and sends no key.

| File | Does | Seed | Record |
|---|---|---|---|
| `farevo_kaggle.ipynb` | the data engine: the model trial (`PRESET = "trial"`), then collection sessions (`"main"`) with study 1's agent. Used for the recorded runs and, with another seed, for the fresh runs | 4,000,037 (recorded, the code's default), 5,000,011 (fresh) | ADR 0024, 0027 |
| `farevo_measure.ipynb` | the measurement: a second model's verdict on every recorded step, two LLM judges' guesses, restarts with a reviewer's note. Reads the recorded runs read-only | n/a | ADR 0029 |
| `farevo_second_actor.ipynb` | the second actor: a trial of three candidate models, then collection sessions with the chosen one | 6,000,003 (trial), 6,000,017 (collection) | ADR 0030 |
| `farevo_second_actor_round2.ipynb` | the second round of that trial (four more candidates, including the registered fallback) | 6,000,003 | ADR 0030, amendments 2 and 3 |
| `make_second_actor_notebook.py` | writes the two second-actor notebooks from one template, so they cannot drift apart | | |
| `build_bundle.py` | builds the code upload (below) | | |

## The code upload

The notebooks run the code from a zip that you upload to Kaggle as a **private dataset**:

```bash
python kaggle/build_bundle.py            # writes dist/farevo-bundle.zip, about 0.7 MB, code only
```

The zip holds `manifest.json` and a folder `evo/` (the folder keeps that name because the notebooks look for it) with
`pyproject.toml`, `uv.lock`, `src/farevo`, `testbed/` and the task-version lock file. `manifest.json` records the code hash of
`farevo`, the hash of the testbed's source tree and the time of the build. `build_bundle.py` packs only the listed paths and
refuses databases, `.env` and key files, and any file whose content looks like a key. A test (`tests/test_bundle_cli.py`)
builds a bundle and checks that its manifest matches the code it contains.

## Running a notebook

1. Phone verification is needed once to get GPUs on Kaggle. Upload the zip as a private dataset, import the notebook as a
   private notebook, attach the dataset, set the accelerator to **GPU T4 x2** and turn **internet on** (it installs vLLM and
   downloads the model).
2. Set the first code cell (see each notebook's first markdown cell) and use **Save & Run All**. The notebooks install two
   separate environments, run `farevo doctor`, serve the model, and stop themselves before their time limit so that the output
   is saved.
3. To continue a database in a later session, attach the previous session's output (Add Input, your notebook's output), set
   `FIRST_SESSION = False` and keep the same seed. Finished runs are never repeated. Never merge databases made with different
   seeds, models or settings: the store refuses a different configuration.
4. After about ten minutes the log must show the code and, for the measurement, the data it is using
   (`Code from /kaggle/input/...`, `Recorded runs from .../farevo-frozen.sqlite`, `The frozen file checks out`). If it names
   anything else, stop the run.

**Model trial first.** `PRESET = "trial"` runs each candidate setting on three clean runs of all 12 tasks and prints a table;
the rule that picks the model is written in the decision record (ADR 0024 for the first actor, ADR 0030, section 3, for the
second). Then set `MODEL`, `THINKING` (and, for the second actor, `SERVE_ARGS` and `TASKS`) and use `PRESET = "main"`.

**Fresh data must stay sealed.** Notebooks that read recorded runs (`farevo_measure.ipynb`) must not have any fresh-run data
attached; nobody scores a policy on fresh runs before it is frozen (ADR 0027). Only counts are read until the single analysis.

## What a new collection means for the hashes

The recorded runs carry a fingerprint that includes a hash of the first study's whole package (`db6bed429281fd6b`). This
repository ships only the part of it that FAR-Evo imports (see [`testbed/README.md`](../testbed/README.md)), so a new
collection records a different hash and starts a **new database**; it cannot be merged into the recorded stores. The analyses
(`steps`, `outcomes`, `risk`, the policy search and the confirmations) open stores read-only and are not affected, and the
measurement notebook checks the recorded database by its SHA-256.

## Checks without a GPU

`tests/test_bundle_cli.py` (the bundle and the first notebook), `tests/test_measure_notebook.py` and
`tests/test_second_actor_notebook.py` run the notebooks' cells with a recording shell and check that each command they would
run is accepted by the `farevo` command line. The mock model (`farevo run --preset smoke --provider mock-flaky-30`) runs the
whole engine on a laptop; see [`docs/reproduce.md`](../docs/reproduce.md).
