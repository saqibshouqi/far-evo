"""Copy the four small files that `farevo demo` needs into `demo-data/` and write their checksums.

    python scripts/make_demo_data.py

The demo does not touch the recorded-runs database. It starts from four tables that the earlier phases wrote from it:

* `steps.csv`: one row per step of every clean run and every run with a planted mistake (32 features, the label);
* `risk-scores.csv`: the risk model's score for every step, from the model of the fold that never saw its task;
* `outcomes.csv`: what happened every time a failed run was restarted from a given step;
* `reread-aware.csv`: the verdict of the write-aware re-read check on every step.

Each file is copied byte for byte, so the demo reads exactly what the full pipeline read.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

SOURCES = {
    "steps.csv": "data/final/steps.csv",
    "risk-scores.csv": "data/final/primary/risk-scores.csv",
    "outcomes.csv": "data/final/outcomes.csv",
    "reread-aware.csv": "data/v2/reread-aware.csv",
}

README = """# Demo data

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
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    target = root / "demo-data"
    target.mkdir(exist_ok=True)
    lines = []
    for name, source in SOURCES.items():
        origin = root / source
        if not origin.is_file():
            print(f"missing: {origin}")
            return 2
        data = origin.read_bytes()
        (target / name).write_bytes(data)
        lines.append(f"{sha256(target / name)}  {name}")
        print(f"{name}: {len(data):,} bytes from {source}")
    (target / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (target / "README.md").write_text(README, encoding="utf-8", newline="\n")
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
