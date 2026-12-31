"""Score the six predictions registered in ADR 0029, section 5, from the measurement report.

    python scripts/score_measure_predictions.py results/v2/measured/measured-rates.json

It reads the file that `farevo measure-report` wrote and writes `predictions.json` and `predictions.md` next to it. Each
prediction is scored exactly as it was worded before the first reply was read; nothing is reworded here. A prediction whose
inputs are missing is reported as "not scored", never as held.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:.1f}%"


def points(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:+.1f} points"


def get(report: dict[str, Any], *path: str) -> Any:
    node: Any = report
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def verdict(held: bool | None) -> str:
    return "not scored" if held is None else ("held" if held else "did not hold")


def score(report: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    hit = get(report, "second", "hit_harmful", "estimate")
    out.append(
        {
            "number": 1,
            "wording": "The pooled hit rate of the second model on harmful planted steps is below 60%.",
            "measured": pct(hit),
            "held": None if hit is None else hit < 0.60,
        }
    )

    false_alarm = get(report, "second", "false_alarm_ordinary", "estimate")
    out.append(
        {
            "number": 2,
            "wording": "Its false-alarm rate on ordinary steps is above 5%.",
            "measured": pct(false_alarm),
            "held": None if false_alarm is None else false_alarm > 0.05,
        }
    )

    judges = {name: get(j, "exact", "estimate") for name, j in (report.get("judge") or {}).items()}
    known = {name: v for name, v in judges.items() if v is not None}
    out.append(
        {
            "number": 3,
            "wording": "Each judge's exact-step accuracy is between 20% and 60%.",
            "measured": ", ".join(f"{name}: {pct(v)}" for name, v in known.items()) or "n/a",
            "held": None if not known else all(0.20 <= v <= 0.60 for v in known.values()),
        }
    )

    gain = get(report, "hint", "L2", "difference", "estimate")
    out.append(
        {
            "number": 4,
            "wording": "An L2 note raises a restart's success by at least 10 points over the same restarts without a note.",
            "measured": points(gain),
            "held": None if gain is None else gain >= 0.10,
        }
    )

    with_l2 = get(report, "hint", "L2", "with_note", "estimate")
    out.append(
        {
            "number": 5,
            "wording": "The success rate with an L2 note stays below 70%, the bottom of the assumed range for a person.",
            "measured": pct(with_l2),
            "held": None if with_l2 is None else with_l2 < 0.70,
        }
    )

    with_l1 = get(report, "hint", "L1", "with_note", "estimate")
    both = with_l2 is not None and with_l1 is not None
    out.append(
        {
            "number": 6,
            "wording": "L2 beats L1 by at least 3 points.",
            "measured": points(with_l2 - with_l1) if both else "n/a",
            "held": (with_l2 - with_l1 >= 0.03) if both else None,
        }
    )
    return out


def markdown(scored: list[dict[str, Any]]) -> str:
    lines = [
        "# Registered predictions of ADR 0029, scored",
        "",
        "Each is scored as worded before the first reply was read.",
        "",
        "| # | Prediction | Measured | Verdict |",
        "|---|---|---|---|",
    ]
    for row in scored:
        lines.append(
            f"| {row['number']} | {row['wording']} | {row['measured']} | {verdict(row['held'])} |"
        )
    held = sum(1 for r in scored if r["held"] is True)
    missed = sum(1 for r in scored if r["held"] is False)
    skipped = sum(1 for r in scored if r["held"] is None)
    lines += ["", f"{held} held, {missed} did not hold, {skipped} not scored."]
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    source = Path(argv[1])
    report = json.loads(source.read_text(encoding="utf-8"))
    scored = score(report)
    (source.parent / "predictions.json").write_text(json.dumps(scored, indent=2), encoding="utf-8")
    text = markdown(scored)
    (source.parent / "predictions.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
