"""A short end-to-end run of FAR-Evo for a reader with no GPU and no model server (the coursework demonstration).

It reads the four compact tables that the recorded runs were reduced to (the step features, the risk model's scores, what
happened when failed runs were resumed, and the write-aware re-read verdicts), builds the world of one fold of the
leave-tasks-out protocol, evolves policies with NSGA-II on a small budget, chooses one by a rule of ADR 0028, and scores it,
the strongest simple strategy that may ask a person and judge-guided rollback on tasks the search never saw.

It writes ``demo-results.json`` (every number) and ``demo-report.html`` (one self-contained page: a chart, the policy in
plain words, the held-out scores). It is a demonstration of the method, **not** the study: one fold, one search of a few
thousand evaluations and no intervals. The study's results come from ``farevo search2``, ``evaluate2`` and ``confirm``.
"""

from __future__ import annotations

import hashlib
import html
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from farevo.baselines import simple_candidates_ask
from farevo.campaign2 import CELLS
from farevo.freeze import words_for
from farevo.policy import JUDGE_ROLLBACK
from farevo.protocol import (
    build_material,
    by_task,
    pool,
    read_folds,
    replay_folds,
    strongest_simple,
    unique,
)
from farevo.rereadaware import read_override
from farevo.search import Evaluator, GeneSpace, NsgaSettings, nsga2
from farevo.sim import Score, SimSettings, score
from farevo.simdata import load_inputs
from farevo.v2eval import METRICS, RULES, choose_from_metrics

FILES = {
    "steps": "steps.csv",
    "scores": "risk-scores.csv",
    "outcomes": "outcomes.csv",
    "aware": "reread-aware.csv",
}
DEFAULT_RULE = "B"
Say = Callable[[str], None]
NOTE = (
    "A demonstration of the method on one fold with a small search budget and no confidence intervals. "
    "Do not quote these numbers: the study's results use 20 runs of 10,000 evaluations on four folds, with intervals."
)


@dataclass(frozen=True)
class DemoSettings:
    fold: int = 1
    evaluations: int = 4_000
    population: int = 60
    seed: int = 7
    rule: str = DEFAULT_RULE
    cell: str = "abs-aware-v2"  # the design that ADR 0028, Amendment 1b, freezes

    def __post_init__(self) -> None:
        if self.rule not in RULES:
            raise ValueError(f"the rule is one of {', '.join(RULES)}, not {self.rule!r}")
        if self.cell not in CELLS:
            raise ValueError(f"unknown cell {self.cell!r}")
        if self.evaluations < self.population:
            raise ValueError("the budget must cover at least one generation")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data_files(data: Path, *, need_aware: bool) -> dict[str, Path]:
    files = {name: data / file for name, file in FILES.items()}
    missing = [f.name for n, f in files.items() if (n != "aware" or need_aware) and not f.is_file()]
    if missing:
        raise FileNotFoundError(f"{data} lacks {', '.join(missing)}")
    return files


def _row(s: Score) -> dict[str, float]:
    """The numbers of a score that the page and the results file use, under the names of ``Score``."""
    return {
        "cvar_fail": s.cvar_fail,
        "mean_fail": s.mean_fail,
        "mean_cost": s.mean_cost,
        "mean_harm": s.mean_harm,
        "mean_ask": s.mean_ask,
        "worst_task_fail": s.worst_task_fail,
        "n_checks": float(s.n_checks),
    }


def run_demo(data: Path, out: Path, settings: DemoSettings, say: Say = print) -> dict[str, Any]:
    """The whole method on a small scale; writes the two output files and returns the results."""
    cell = CELLS[settings.cell]
    sim: SimSettings = cell.settings()
    files = data_files(data, need_aware=cell.reread == "aware")
    started = time.perf_counter()

    say("1. Reading the recorded runs (M1) and the risk model's scores (M3)")
    override = read_override(files["aware"]) if cell.reread == "aware" else None
    inputs = load_inputs(files["steps"], files["scores"], files["outcomes"], override)
    folds = read_folds(files["scores"])
    if settings.fold not in folds:
        raise ValueError(f"fold {settings.fold} does not exist; the folds are {sorted(folds)}")
    material = build_material(inputs, folds, settings.fold)
    say(
        f"   {len(inputs.runs)} runs; searching on {len(material.train)} tasks, "
        f"testing on {len(material.held_out)} the search never sees: {', '.join(material.held_out)}"
    )

    say(
        f"2. Evolving policies with NSGA-II ({settings.evaluations} evaluations, five goals) (M5, M6)"
    )
    t = time.perf_counter()
    evaluator = Evaluator(material.search, settings=sim, suite=cell.suite)
    result = nsga2(
        evaluator,
        GeneSpace(),
        settings.evaluations,
        settings.seed,
        NsgaSettings(pop_size=settings.population),
        every=500,
    )
    search_seconds = time.perf_counter() - t
    candidates = unique(result.policies)
    say(f"   {len(candidates)} non-dominated policies found in {search_seconds:.0f} s")

    say(f"3. Choosing one by rule {settings.rule} on fresh futures of the training tasks")
    metrics = np.array(
        [[getattr(score(p, material.rescore, sim), m) for m in METRICS] for p in candidates],
        dtype=np.float64,
    ).reshape(-1, len(METRICS))
    choice = choose_from_metrics(candidates, metrics, material.rescore, sim, settings.rule)

    say("4. Finding the strongest simple strategy that may also ask a person (M7)")
    t = time.perf_counter()
    simple = strongest_simple(material.rescore, sim, simple_candidates_ask())
    simple_seconds = time.perf_counter() - t

    say("5. Scoring all three on the held-out tasks (M8)")
    test = material.test
    scored = {
        "evolved": score(choice.policy, test, sim),
        "simple": score(simple.policy, test, sim),
        "judge_rollback": score(JUDGE_ROLLBACK, test, sim),
    }
    pooled = pool({settings.fold: test})
    per_task = {
        name: by_task(
            pooled, replay_folds({settings.fold: policy}, {settings.fold: test}, sim), sim
        )
        for name, policy in (
            ("evolved", choice.policy),
            ("simple", simple.policy),
            ("judge_rollback", JUDGE_ROLLBACK),
        )
    }
    results: dict[str, Any] = {
        "kind": "farevo-demo",
        "note": NOTE,
        "settings": asdict(settings),
        "data": {
            "files": {name: digest(path) for name, path in files.items() if path.is_file()},
            "train": list(material.train),
            "held_out": list(material.held_out),
            "runs": len(inputs.runs),
        },
        "search": {
            "evaluations": result.evaluations,
            "front": len(candidates),
            "seconds": round(search_seconds, 1),
            "simple_seconds": round(simple_seconds, 1),
        },
        "chosen": {
            "genes": choice.policy.genes(),
            "label": choice.policy.label(),
            "words": words_for(choice.policy, sim),
            "from_search": choice.from_search,
            "candidates": choice.candidates,
            "eligible": choice.eligible,
        },
        "simple": {
            "name": simple.name,
            "label": simple.policy.label(),
            "words": words_for(simple.policy, sim),
        },
        "rescored": {
            "evolved": _row(choice.score),
            "simple": _row(simple.score),
            "judge_rollback": _row(choice.reference),
        },
        "held_out_scores": {name: _row(s) for name, s in scored.items()},
        "per_task": per_task,
        "front": [
            {
                "cost": float(m[METRICS.index("mean_cost")]),
                "worst": float(m[METRICS.index("cvar_fail")]),
            }
            for m in metrics
        ],
        "seconds": round(time.perf_counter() - started, 1),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "demo-results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out / "demo-report.html").write_text(render_html(results), encoding="utf-8")
    say(f"Done in {results['seconds']:.0f} s. Open {out / 'demo-report.html'} in a browser.")
    return results


# -- the page ---------------------------------------------------------------------------------------------------------------
INK = "#1d2330"
MUTED = "#5b6475"
ACCENT = "#36458F"  # headings only: the project's colour, not a data colour
GREY = "#9aa3b2"  # the other policies on the front
# The first three slots of a validated categorical palette (all-pairs colour-blind separation passes; orange and aqua are
# under 3:1 on white, so each series also has its own shape, a legend, a label at its mark and the table below the chart).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SERIES = (
    ("evolved", "Evolved policy (chosen)", "chosen policy", BLUE, "circle"),
    ("simple", "Strongest simple strategy that may ask", "simple + asking", ORANGE, "diamond"),
    ("judge_rollback", "Judge-guided rollback", "judge rollback", AQUA, "square"),
)


def _percent(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def _marker(shape: str, x: float, y: float, colour: str, size: float = 7.0) -> str:
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{size:.1f}" fill="{colour}" stroke="#fff" stroke-width="2"/>'
    if shape == "diamond":
        d = size * 1.25
        points = f"{x:.1f},{y - d:.1f} {x + d:.1f},{y:.1f} {x:.1f},{y + d:.1f} {x - d:.1f},{y:.1f}"
        return f'<polygon points="{points}" fill="{colour}" stroke="#fff" stroke-width="2"/>'
    return (
        f'<rect x="{x - size:.1f}" y="{y - size:.1f}" width="{2 * size:.1f}" height="{2 * size:.1f}" '
        f'fill="{colour}" stroke="#fff" stroke-width="2"/>'
    )


def _chart(results: Mapping[str, Any]) -> str:
    """Cost (x) against worst-case failure (y) on the training tasks: the front, the chosen policy and the baselines."""
    width, height, left, right, top, bottom = 760, 420, 64, 150, 24, 56
    front: list[tuple[float, float]] = [
        (float(p["cost"]), float(p["worst"])) for p in results["front"]
    ]
    marks = {name: results["rescored"][name] for name, *_ in SERIES}
    xs: list[float] = [x for x, _ in front] + [float(m["mean_cost"]) for m in marks.values()]
    ys: list[float] = [y for _, y in front] + [float(m["cvar_fail"]) for m in marks.values()]
    x0, x1 = min(xs), max(xs)
    y0, y1 = 0.0, max(ys)
    pad_x, pad_y = (x1 - x0) * 0.06 or 0.5, y1 * 0.08 or 0.01

    def sx(v: float) -> float:
        return left + (v - (x0 - pad_x)) / ((x1 + pad_x) - (x0 - pad_x)) * (width - left - right)

    def sy(v: float) -> float:
        return height - bottom - (v - y0) / ((y1 + pad_y) - y0) * (height - top - bottom)

    out = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-labelledby="chart-title chart-desc" '
        f'xmlns="http://www.w3.org/2000/svg" font-family="system-ui, sans-serif" font-size="12">',
        '<title id="chart-title">Worst-case failure against cost on the training tasks</title>',
        '<desc id="chart-desc">Each grey dot is a non-dominated policy found by the search; lower and further left is better. '
        "The chosen policy, the strongest simple strategy and judge-guided rollback are marked.</desc>",
    ]
    for i in range(5):  # the grid and the y axis
        v = y0 + (y1 + pad_y - y0) * i / 4
        out.append(
            f'<line x1="{left}" x2="{width - right}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="#e3e6ec"/>'
            f'<text x="{left - 8}" y="{sy(v) + 4:.1f}" text-anchor="end" fill="{MUTED}">{100 * v:.0f}%</text>'
        )
    for i in range(5):  # the x axis
        v = (x0 - pad_x) + ((x1 + pad_x) - (x0 - pad_x)) * i / 4
        out.append(
            f'<text x="{sx(v):.1f}" y="{height - bottom + 18}" text-anchor="middle" fill="{MUTED}">{v:.1f}</text>'
        )
    out.append(
        f'<text x="{(left + width - right) / 2:.0f}" y="{height - 12}" text-anchor="middle" fill="{INK}">'
        "cost: model calls per run</text>"
        f'<text transform="translate(16 {(top + height - bottom) / 2:.0f}) rotate(-90)" text-anchor="middle" '
        f'fill="{INK}">worst-case failure rate</text>'
    )
    for x, y in front:
        out.append(
            f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" fill="{GREY}" fill-opacity="0.75">'
            f"<title>policy on the front: cost {x:.2f}, worst-case failure {_percent(y)}</title></circle>"
        )
    for name, label, short, colour, shape in SERIES:
        m = marks[name]
        x, y = sx(m["mean_cost"]), sy(m["cvar_fail"])
        out.append(
            f"<g>{_marker(shape, x, y, colour)}"
            f'<text x="{x + 12:.1f}" y="{y + 4:.1f}" fill="{INK}" stroke="#fff" stroke-width="3" paint-order="stroke">{html.escape(short)}</text>'
            f"<title>{html.escape(label)}: cost {m['mean_cost']:.2f}, worst-case failure {_percent(m['cvar_fail'])}</title></g>"
        )
    # a legend at the right, with the same shapes (colour is never the only cue)
    for i, (_, label, _short, colour, shape) in enumerate(SERIES):
        ly = top + 18 + i * 44
        out.append(_marker(shape, width - right + 16, ly, colour, 6.0))
        words = html.escape(label).split(" ")
        lines, line = [], ""
        for w in words:
            if len(line) + len(w) > 17 and line:
                lines.append(line)
                line = w
            else:
                line = f"{line} {w}".strip()
        lines.append(line)
        for j, text in enumerate(lines[:3]):
            out.append(
                f'<text x="{width - right + 30}" y="{ly + 4 + 14 * j:.0f}" fill="{INK}">{text}</text>'
            )
    out.append(f'<circle cx="{width - right + 16}" cy="{top + 18 + 3 * 44}" r="3" fill="{GREY}"/>')
    out.append(
        f'<text x="{width - right + 30}" y="{top + 22 + 3 * 44}" fill="{INK}">Other policies</text>'
        f'<text x="{width - right + 30}" y="{top + 36 + 3 * 44}" fill="{INK}">on the front</text>'
    )
    out.append("</svg>")
    return "".join(out)


def _score_table(results: Mapping[str, Any]) -> str:
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label, *_ in SERIES)
    rows = (
        ("Worst-case failure rate", "cvar_fail", _percent),
        ("Mean failure rate", "mean_fail", _percent),
        ("Cost (model calls per run)", "mean_cost", lambda v: f"{v:.2f}"),
        ("Harm (permanent steps in failed attempts)", "mean_harm", lambda v: f"{v:.3f}"),
        ("People asked per task", "mean_ask", lambda v: f"{v:.3f}"),
        ("Action classes with a check", "n_checks", lambda v: f"{v:.0f}"),
    )
    body = ""
    for label, key, fmt in rows:
        cells = "".join(
            f"<td>{fmt(results['held_out_scores'][name][key])}</td>" for name, *_ in SERIES
        )
        body += f"<tr><th scope='row'>{label}</th>{cells}</tr>"
    return f"<table><thead><tr><th></th>{head}</tr></thead><tbody>{body}</tbody></table>"


def _task_table(results: Mapping[str, Any]) -> str:
    tasks = results["data"]["held_out"]
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label, *_ in SERIES)
    body = ""
    for task in tasks:
        cells = "".join(
            f"<td>{_percent(results['per_task'][name][task]['worst-case failure'])}</td>"
            for name, *_ in SERIES
        )
        body += f"<tr><th scope='row'>{html.escape(task)}</th>{cells}</tr>"
    return f"<table><thead><tr><th>Worst-case failure on a held-out task</th>{head}</tr></thead><tbody>{body}</tbody></table>"


def _words(lines: Sequence[str]) -> str:
    return "<ul>" + "".join(f"<li>{html.escape(line)}</li>" for line in lines) + "</ul>"


def render_html(results: Mapping[str, Any]) -> str:
    s = results["settings"]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FAR-Evo demonstration</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;color:{INK};max-width:60rem;margin:2rem auto;padding:0 1rem}}
h1{{font-size:1.5rem;margin:.2rem 0}} h2{{font-size:1.1rem;margin:1.6rem 0 .4rem;color:{ACCENT}}}
.note{{background:#fff7e6;border-left:4px solid {ORANGE};padding:.6rem .9rem;margin:1rem 0}}
table{{border-collapse:collapse;width:100%;margin:.5rem 0}} th,td{{padding:.3rem .6rem;border-bottom:1px solid #e3e6ec;text-align:right}}
th:first-child,td:first-child{{text-align:left}} thead th{{border-bottom:2px solid {ACCENT}}} tbody th{{font-weight:500}}
svg{{width:100%;height:auto}} .muted{{color:{MUTED};font-size:.9rem}} ul{{margin:.3rem 0 .3rem 1.2rem;padding:0}}
</style></head><body>
<h1>FAR-Evo demonstration</h1>
<p class="muted">Fold {s["fold"]}, {s["evaluations"]} evaluations of NSGA-II (population {s["population"]}, seed {s["seed"]}),
selection rule {html.escape(s["rule"])}, cell {html.escape(s["cell"])}; {results["search"]["front"]} non-dominated policies;
the whole run took {results["seconds"]:.0f} s.</p>
<div class="note">{html.escape(results["note"])}</div>
<h2>The search</h2>
{_chart(results)}
<p class="muted">Each grey dot is a policy the search found, scored on fresh futures of the {len(results["data"]["train"])} training tasks
(the front has five goals; it is shown on two of them). The rule picked the marked policy from those that cost no more and
harm no more than judge-guided rollback.</p>
<h2>The chosen policy in plain words</h2>
{_words(results["chosen"]["words"])}
<h2>On tasks the search never saw</h2>
<p class="muted">Held out: {html.escape(", ".join(results["data"]["held_out"]))}. Lower is better in every row.</p>
{_score_table(results)}
{_task_table(results)}
<h2>The strongest simple strategy that may ask a person</h2>
<p class="muted">{html.escape(results["simple"]["name"])}</p>
{_words(results["simple"]["words"])}
</body></html>
"""
