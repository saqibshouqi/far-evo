# Demo data

Four tables written from the recorded runs (5,021 runs of Qwen3-8B on 12 task worlds; see
[`docs/data.md`](../docs/data.md)). They are all `farevo demo` needs; it never opens the recorded-runs database.

| File | What it holds |
|---|---|
| `steps.csv` | one row per step of every clean run and every run with a planted mistake: 32 features and the label |
| `risk-scores.csv` | the risk model's score for every step, from the model of the fold that never saw that step's task |
| `outcomes.csv` | what happened each time a failed run was restarted from a given step |
| `reread-aware.csv` | the verdict of the write-aware re-read check on every step |

`MANIFEST.sha256` holds their checksums (`sha256sum -c MANIFEST.sha256` on Linux or macOS;
`Get-FileHash -Algorithm SHA256` on Windows). Regenerate with `python scripts/make_demo_data.py`.
