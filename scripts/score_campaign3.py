"""Score the two predictions of ADR 0028, amendment 1d, from campaign 3's bake-off (reads only).

The rules were written down before campaign 3 ran, and are applied as written:

* prediction 6: NSGA-II's median hypervolume is higher than TPE's in at least 3 of the 4 folds;
* prediction 7: TPE's median hypervolume is higher than random search's in at least 3 of the 4 folds.

A tie counts as not higher. Usage: python score_campaign3.py results/v2/campaign3/bakeoff.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

NEEDED = 3
ALGORITHMS = ("nsga2", "tpe", "random")


def score(bakeoff: dict[str, Any]) -> dict[str, Any]:
    missing = [a for a in ALGORITHMS if a not in bakeoff["algorithms"]]
    if missing:
        raise SystemExit(f"the bake-off lacks {', '.join(missing)}: this is not campaign 3")
    folds: dict[str, Any] = {}
    for fold, info in sorted(bakeoff["folds"].items()):
        hv = {a: float(info["hypervolume"][a]["median"]) for a in ALGORITHMS}
        folds[fold] = {
            **hv,
            "nsga2_above_tpe": hv["nsga2"] > hv["tpe"],
            "tpe_above_random": hv["tpe"] > hv["random"],
        }
    six = sum(f["nsga2_above_tpe"] for f in folds.values())
    seven = sum(f["tpe_above_random"] for f in folds.values())
    return {
        "folds": folds,
        "prediction_6": {"count": six, "holds": six >= NEEDED},
        "prediction_7": {"count": seven, "holds": seven >= NEEDED},
    }


def to_markdown(result: dict[str, Any]) -> str:
    def word(p: dict[str, Any]) -> str:
        return f"**{'held' if p['holds'] else 'did not hold'}** ({p['count']} of {len(result['folds'])} folds)"

    lines = [
        "# Campaign 3: the Bayesian comparator (ADR 0028, amendment 1d), exploratory",
        "",
        f"* Prediction 6 (NSGA-II's median hypervolume above TPE's in at least {NEEDED} of 4 folds): {word(result['prediction_6'])}.",
        f"* Prediction 7 (TPE's above random search's in at least {NEEDED} of 4 folds): {word(result['prediction_7'])}.",
        "",
        "| fold | NSGA-II | TPE | random | NSGA-II above TPE | TPE above random |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {fold} | {f['nsga2']:.3f} | {f['tpe']:.3f} | {f['random']:.3f} | "
        f"{'yes' if f['nsga2_above_tpe'] else 'no'} | {'yes' if f['tpe_above_random'] else 'no'} |"
        for fold, f in result["folds"].items()
    ]
    lines += [
        "",
        "Hypervolumes are median values over the 10 runs of a fold, on the footing of campaign 3's own pooled reference front, so they",
        "are not comparable with campaign 2's.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    path = Path(argv[1])
    result = score(json.loads(path.read_text(encoding="utf-8")))
    (path.parent / "predictions.json").write_text(
        json.dumps(result, indent=1) + "\n", encoding="utf-8"
    )
    (path.parent / "predictions.md").write_text(to_markdown(result), encoding="utf-8")
    print(to_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
