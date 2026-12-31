"""The dashboard's charts: each function takes facts and returns a figure (SVG, legend, data table).

One idea per chart, colours by role: blue is the study's own method or model, orange is the comparison it is judged against,
aqua is a third comparison. Every chart has a plain data table behind it, and every row or mark has a hover text.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import svg
from .facts import (
    CLASS_NAMES,
    MISTAKE_TYPES,
    MODEL_NAMES,
    SHORT_SEARCH,
    Est,
    Fresh,
    Measured,
    Risk,
    RunView,
    Search,
    Second,
    num,
    pc,
    pts,
    short_model,
    shown,
)
from .svg import Bar, Mark, Point, Ref, Row, esc, n, void


@dataclass(frozen=True)
class Figure:
    svg: str
    table: str
    legend: str = ""


def _pc0(t: float) -> str:
    return f"{100 * t:.0f}%"


def _signed0(t: float) -> str:
    return "0" if abs(t) < 1e-9 else shown(f"{t:+.0f}")


def _interval(e: Est, fmt: str = "{:.3f}") -> str:
    return f"{fmt.format(e.low)} to {fmt.format(e.high)}"


def _pts_interval(e: Est, digits: int = 2) -> str:
    return f"{pts(e.low, digits)} to {pts(e.high, digits)}"


# --------------------------------------------------------------------------------------------------------------------
# 1. spot the mistake
# --------------------------------------------------------------------------------------------------------------------

_MODEL_SLOT = {"gbt": 1, "position": 2, "logistic": 3}


def auc_models(risk: Risk) -> Figure:
    rows = []
    for m in risk.models:
        name = MODEL_NAMES[m.key]
        rows.append(
            Row(
                name,
                (
                    Mark(
                        m.auc.value,
                        m.auc.low,
                        m.auc.high,
                        _MODEL_SLOT[m.key],
                        label=num(m.auc.value),
                    ),
                ),
                f"{name}\nAUC {num(m.auc.value)}\n95% interval {_interval(m.auc)}",
                bold=m.key == "gbt",
            )
        )
    aria = "AUC of three models, with 95% intervals: " + "; ".join(
        f"{MODEL_NAMES[m.key]} {num(m.auc.value)} ({_interval(m.auc)})" for m in risk.models
    )
    chart = svg.dot_chart(
        rows,
        domain=(0.5, 0.9),
        step=0.1,
        fmt=lambda t: f"{t:.1f}",
        axis_title="AUC (0.5 = a coin flip, 1.0 = always right)",
        aria=aria,
        refs=(Ref(0.5, "chance"),),
        row_h=50,
    )
    table = svg.table(
        ["Model", "AUC", "95% interval", "Average precision"],
        [
            [MODEL_NAMES[m.key], num(m.auc.value), _interval(m.auc), num(m.average_precision.value)]
            for m in risk.models
        ],
    )
    return Figure(chart, table)


def auc_by_type(risk: Risk) -> Figure:
    rows = []
    for t in risk.types:
        label = MISTAKE_TYPES[t.code]
        rows.append(
            Row(
                label,
                (Mark(t.position, slot=2, shape="diamond"), Mark(t.trees, slot=1)),
                f"{label} ({t.code})\n{t.mistakes} planted mistakes\ntrees AUC {t.trees:.2f}, position only {t.position:.2f}\ndifference {shown(f'{t.gap:+.2f}')}",
                note=f"{t.code} · {t.mistakes} mistakes",
                link=True,
                bold=t.gap == max(x.gap for x in risk.types),
                label=shown(f"{t.gap:+.2f}"),
            )
        )
    aria = "AUC for trees and for position only, by type of planted mistake: " + "; ".join(
        f"{MISTAKE_TYPES[t.code]} {t.trees:.2f} against {t.position:.2f}" for t in risk.types
    )
    chart = svg.dot_chart(
        rows,
        domain=(0.5, 1.0),
        step=0.1,
        fmt=lambda t: f"{t:.1f}",
        axis_title="AUC for that type of mistake",
        aria=aria,
        refs=(Ref(0.5, "chance"),),
        row_h=54,
        right_pad=58,
    )
    table = svg.table(
        ["Type", "Mistakes", "Trees", "Position only", "Difference"],
        [
            [
                f"{t.code} {MISTAKE_TYPES[t.code]}",
                str(t.mistakes),
                f"{t.trees:.2f}",
                f"{t.position:.2f}",
                shown(f"{t.gap:+.2f}"),
            ]
            for t in risk.types
        ],
    )
    legend = svg.legend([(1, "circle", "Decision trees"), (2, "diamond", "Position only")])
    return Figure(chart, table, legend)


def risk_run(run: RunView, *, width: int = 1000, height: int = 300) -> Figure:
    """One recorded failed run: the risk score of each step, the planted mistake and the highest score marked."""
    left, right, top, bottom = 52, 16, 52, 44
    steps = run.steps
    count = len(steps)
    top_value = max(0.1, math.ceil(max(s.score for s in steps) * 10) / 10)
    tick = 0.05 if top_value <= 0.2 else 0.1
    band = (width - left - right) / count
    bar_w = min(46.0, band * 0.62)
    sy = svg.Scale(0.0, top_value, height - bottom, top)
    base = sy(0.0)
    out = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(_run_aria(run))}">'
    ]
    for t in svg.frange(0.0, top_value, tick):
        out.append(void("line", x1=left, y1=sy(t), x2=width - right, y2=sy(t), cls="gl"))
        out.append(
            svg.text(left - 9, sy(t) + 4, f"{t:.2f}" if tick < 0.1 else f"{t:.1f}", "tk", "end")
        )
    out.append(void("line", x1=left, y1=base, x2=width - right, y2=base, cls="axl"))
    rows = []
    for i, s in enumerate(steps):
        cx = left + band * (i + 0.5)
        bar_top = sy(s.score)
        cls = "m1" if s.scored else "m1 dim"
        out.append(
            void(
                "rect",
                x=cx - bar_w / 2,
                y=bar_top,
                width=bar_w,
                height=max(1.0, base - bar_top),
                rx=3,
                cls=f"{cls} pick" if s.mistake else cls,
            )
        )
        out.append(svg.text(cx, base + 17, str(i + 1), "tk", "middle"))
        lift = 0.0
        if s.mistake:
            out.append(
                svg.tag(
                    "path",
                    d=f"M{n(cx - 6.5)} {n(bar_top - 17)}H{n(cx + 6.5)}L{n(cx)} {n(bar_top - 5)}Z",
                    cls="p-tri",
                )
            )
            lift = 16.0
        if i == run.top_step:
            out.append(void("circle", cx=cx, cy=bar_top - 11 - lift, r=5.5, cls="p-ring"))
        kind = CLASS_NAMES.get(s.action_class, "no action")
        status = (
            "scored"
            if s.scored
            else (
                "copied from the clean parent run, not scored"
                if s.copied
                else "not scored (no action)"
            )
        )
        tip = f"Step {i + 1}: {kind}\nrisk score {s.score:.3f} ({status})"
        if s.mistake:
            tip += "\nthe planted mistake"
        if i == run.top_step:
            tip += "\nthe highest score of the run"
        out.append(
            void(
                "rect",
                x=cx - band / 2,
                y=top - 24,
                width=band,
                height=base - top + 24,
                cls="hit",
                data_tip=tip,
            )
        )
        rows.append(
            [
                str(i + 1),
                str(i),
                s.action_class or "-",
                f"{s.score:.3f}",
                status,
                "yes" if s.mistake else "",
            ]
        )
    out.append(
        svg.text(
            (left + width - right) / 2,
            height - 6,
            "step in the run (the agent's actions, in order)",
            "ttl",
            "middle",
        )
    )
    out.append(
        svg.tag(
            "text",
            esc("risk score"),
            x=0,
            y=0,
            cls="ttl",
            text_anchor="middle",
            transform=f"translate(13 {n((top + base) / 2)}) rotate(-90)",
        )
    )
    out.append("</svg>")
    table = svg.table(
        [
            "Step",
            "Step index in steps.csv",
            "Action class",
            "Risk score",
            "Status",
            "Planted mistake",
        ],
        rows,
    )
    return Figure("".join(out), table, _run_legend())


def _run_legend() -> str:
    def key(inner: str, label: str) -> str:
        swatch = svg.tag("svg", inner, viewBox="0 0 16 16", width=16, height=16, aria_hidden="true")
        return svg.tag("li", f"{swatch}<span>{esc(label)}</span>")

    items = (
        key(
            void("rect", x=2, y=2, width=12, height=12, rx=2, cls="m1"),
            "Scored step (the agent's own action)",
        ),
        key(
            void("rect", x=2, y=2, width=12, height=12, rx=2, cls="m1 dim"),
            "Not scored (copied from the clean run, or no action)",
        ),
        key(svg.tag("path", d="M2.5 3H13.5L8 13Z", cls="p-tri"), "Planted mistake"),
        key(void("circle", cx=8, cy=8, r=5, cls="p-ring"), "Highest score of the run"),
    )
    return svg.tag("ul", "".join(items), cls="legend")


def _run_aria(run: RunView) -> str:
    where = (
        "the highest-scored step is the mistake"
        if run.rank == 1
        else f"the mistake ranks {run.rank} of {run.scored} scored steps"
    )
    return (
        f"Risk score of each of the {len(run.steps)} steps of one failed run of the task {run.task}; "
        f"the mistake was planted at step {run.mistake_step + 1}; {where}."
    )


# --------------------------------------------------------------------------------------------------------------------
# 2. search
# --------------------------------------------------------------------------------------------------------------------


def search_lead(search: Search) -> Figure:
    bars = []
    rows = []
    for f in search.folds:
        lead = f.nsga2.median / f.best_other.median - 1
        runner = SHORT_SEARCH[f.best_other_name]
        bars.append(
            Bar(
                f"Fold {f.fold}",
                lead,
                1,
                shown(f"{100 * lead:+.1f}%"),
                f"Fold {f.fold} (unseen tasks: {', '.join(f.tasks)})\nNSGA-II {num(f.nsga2.median, 4)} against {num(f.best_other.median, 4)} for {runner}, the best of the others",
                note=f"ahead of {runner}",
            )
        )
        rows.append(
            [
                f"Fold {f.fold}",
                ", ".join(f.tasks),
                num(f.nsga2.median, 4),
                f"{SHORT_SEARCH[f.best_other_name].capitalize()} {num(f.best_other.median, 4)}",
                shown(f"{100 * lead:+.1f}%"),
            ]
        )
    top = (math.floor(max(b.value for b in bars) * 100 / 5) + 1) * 5 / 100
    chart = svg.bars_h(
        bars,
        domain=(0.0, top),
        step=0.05,
        fmt=_pc0,
        axis_title="NSGA-II's median hypervolume, above the best of the other searches",
        aria="NSGA-II's lead in median hypervolume over the best of the other searches, on each of four folds: "
        + "; ".join(
            f"fold {f.fold} {100 * (f.nsga2.median / f.best_other.median - 1):+.1f}%"
            for f in search.folds
        ),
        row_h=50,
    )
    table = svg.table(
        ["Fold", "Unseen tasks", "NSGA-II median", "Best of the others (median)", "Lead"], rows
    )
    return Figure(chart, table)


def search_front(search: Search) -> Figure:
    pts_ = [
        Point(c, w, f"cost {c:.2f} calls per run\nworst-case failure {pc(w)}", 1, "circle")
        for c, w in search.front
    ]
    costs = [c for c, _ in search.front]
    lo = math.floor(min(costs) * 2) / 2
    hi = math.ceil(max(costs) * 2) / 2
    chart = svg.scatter(
        pts_,
        x_domain=(lo, hi),
        y_domain=(0.0, 0.35),
        x_step=0.5,
        y_step=0.05,
        x_fmt=lambda t: f"{t:.1f}",
        y_fmt=_pc0,
        x_title="cost: model calls per run (lower is better)",
        y_title="worst-case failure (lower is better)",
        aria=f"Cost and worst-case failure of the {len(search.front)} best policies NSGA-II found on fold {search.front_fold}: policies that cost more fail less.",
        stairs=search.front,
        dot=3.4,
        height=340,
    )
    table = svg.table(
        ["Cost (model calls per run)", "Best worst-case failure at that cost or less"],
        [[f"{c:.2f}", pc(w)] for c, w in search.front],
    )
    return Figure(chart, table)


def first_test_bars(search: Search) -> Figure:
    e, s = search.evolved["worst-case failure"], search.simple["worst-case failure"]
    bars = [
        Bar("Evolved policy", e, 1, pc(e), f"Evolved policy\nworst-case failure {pc(e)}"),
        Bar(
            "Strongest simple strategy",
            s,
            2,
            pc(s),
            f"Strongest simple strategy\nworst-case failure {pc(s)}",
        ),
    ]
    chart = svg.bars_h(
        bars,
        domain=(0.0, 0.14),
        step=0.02,
        fmt=_pc0,
        axis_title="worst-case failure on the tasks the search never saw (lower is better)",
        aria=f"Worst-case failure on unseen tasks: evolved policy {pc(e)}, strongest simple strategy {pc(s)}.",
        row_h=44,
        name_w=168,
    )
    table = svg.table(
        ["", "Evolved policy", "Strongest simple strategy", "Difference (95% interval)"],
        [
            [
                "Worst-case failure",
                pc(e),
                pc(s),
                f"{pts(search.worst.value, 1)} ({_pts_interval(search.worst, 1)})",
            ],
            [
                "Mean failure",
                pc(search.evolved["mean failure"]),
                pc(search.simple["mean failure"]),
                f"{pts(search.mean.value, 1)} ({_pts_interval(search.mean, 1)})",
            ],
            [
                "Cost (calls per run)",
                f"{search.evolved['cost']:.2f}",
                f"{search.simple['cost']:.2f}",
                f"{search.cost.value:+.2f} ({search.cost.low:+.2f} to {search.cost.high:+.2f})",
            ],
            [
                "Harm",
                f"{search.evolved['harm']:.3f}",
                f"{search.simple['harm']:.3f}",
                f"{search.harm.value:+.3f} ({search.harm.low:+.3f} to {search.harm.high:+.3f})",
            ],
        ],
    )
    return Figure(chart, table)


def difference_chart(
    rows: list[tuple[str, Est, int, str]],
    *,
    domain: tuple[float, float],
    aria: str,
    axis_title: str,
    digits: int = 2,
) -> str:
    """Differences in points with their 95% intervals against zero. Each row is (name, estimate, colour slot, extra hover text)."""

    def pt(x: float) -> str:
        return shown(f"{100 * x:+.{digits}f}")

    chart_rows = [
        Row(
            name,
            (Mark(100 * e.value, 100 * e.low, 100 * e.high, slot, label=pt(e.value), above=True),),
            f"{name}\n{pt(e.value)} points (95% interval {pt(e.low)} to {pt(e.high)}){extra}",
        )
        for name, e, slot, extra in rows
    ]
    return svg.dot_chart(
        chart_rows,
        domain=domain,
        step=2.0,
        fmt=_signed0,
        axis_title=axis_title,
        aria=aria,
        refs=(Ref(0.0, "no difference"),),
        row_h=56,
        name_w=168,
    )


def first_test_difference(search: Search) -> str:
    return difference_chart(
        [("Evolved minus strongest simple", search.worst, 2, "")],
        domain=(-8.0, 8.0),
        aria=f"Difference in worst-case failure, evolved policy minus strongest simple strategy: {pts(search.worst.value, 1)} points, 95% interval {_pts_interval(search.worst, 1)}; the interval includes zero.",
        axis_title="points of worst-case failure (left of 0: the evolved policy fails less)",
        digits=1,
    )


def per_task(search: Search) -> Figure:
    top = math.ceil(max(max(t.evolved, t.simple) for t in search.tasks) * 20) / 20
    rows = []
    for t in search.tasks:
        worse = t.gap > 0.02
        rows.append(
            Row(
                t.task,
                (Mark(t.simple, slot=2, shape="diamond"), Mark(t.evolved, slot=1)),
                f"{t.task}\nevolved {pc(t.evolved)}, strongest simple {pc(t.simple)}\ndifference {shown(f'{100 * t.gap:+.1f}')} points",
                link=True,
                bold=worse,
                label=shown(f"{100 * t.gap:+.1f}") if worse else "",
            )
        )
    chart = svg.dot_chart(
        rows,
        domain=(0.0, top),
        step=0.1 if top > 0.3 else 0.05,
        fmt=_pc0,
        axis_title="worst-case failure on that task (lower is better)",
        aria="Worst-case failure of the evolved policy and the strongest simple strategy on each of ten unseen tasks. "
        + "The evolved policy is clearly worse on "
        + " and ".join(t.task for t in search.tasks if t.gap > 0.02)
        + ".",
        row_h=32,
        name_w=130,
        right_pad=50,
    )
    table = svg.table(
        ["Task", "Evolved policy", "Strongest simple strategy", "Difference (points)"],
        [[t.task, pc(t.evolved), pc(t.simple), shown(f"{100 * t.gap:+.1f}")] for t in search.tasks],
    )
    legend = svg.legend(
        [(1, "circle", "Evolved policy"), (2, "diamond", "Strongest simple strategy")]
    )
    return Figure(chart, table, legend)


# --------------------------------------------------------------------------------------------------------------------
# 3. measure
# --------------------------------------------------------------------------------------------------------------------


def measured_rates(measured: Measured) -> Figure:
    names = {
        "hit": ("Second model flags a harmful step", "hit rate"),
        "false alarm": ("Second model flags an ordinary step", "false alarms"),
        "with L2 note": (
            "A restart with a reviewer's note succeeds",
            "a one-sentence, level-2 note",
        ),
        "without note": ("The same restarts without a note succeed", ""),
    }
    rows = []
    table_rows = []
    for r in measured.rates:
        if r.name.startswith("judge "):
            label, note = f"Judge ({short_model(r.name[6:])}) names the exact mistaken step", ""
        else:
            label, note = names[r.name]
        e = r.estimate
        rows.append(
            Row(
                label,
                (Mark(e.value, e.low, e.high, 1, label=pc(e.value)),),
                f"{label}\n{pc(e.value)} (95% interval {pc(e.low)} to {pc(e.high)})\ncounted over {r.counted}",
                note=note,
            )
        )
        table_rows.append([label, pc(e.value), f"{pc(e.low)} to {pc(e.high)}", r.counted])
    chart = svg.dot_chart(
        rows,
        domain=(0.0, 0.6),
        step=0.1,
        fmt=_pc0,
        axis_title="measured rate, with its 95% interval",
        aria="Measured rates: "
        + "; ".join(
            f"{row.name} {pc(r.estimate.value)}"
            for row, r in zip(rows, measured.rates, strict=True)
        ),
        row_h=46,
        name_w=340,
        width=1000,
    )
    return Figure(
        chart, svg.table(["Quantity", "Measured", "95% interval", "Counted over"], table_rows)
    )


# --------------------------------------------------------------------------------------------------------------------
# 4. fresh runs
# --------------------------------------------------------------------------------------------------------------------

_STRATEGY = {
    "frozen": ("Frozen policy", 1, "circle"),
    "simple": ("Strongest simple strategy", 2, "diamond"),
    "judge": ("Judge-guided rollback", 3, "square"),
}


def fresh_bars(fresh: Fresh) -> Figure:
    bars = []
    for s in fresh.strategies:
        name, slot, _ = _STRATEGY[s.key]
        bars.append(
            Bar(
                name,
                s.worst,
                slot,
                pc(s.worst),
                f"{name}\nworst-case failure {pc(s.worst)}\nmean failure {pc(s.mean)}, cost {s.cost:.2f} calls, harm {s.harm:.3f}\npeople asked per run {s.people:.3f}",
            )
        )
    chart = svg.bars_h(
        bars,
        domain=(0.0, 0.16),
        step=0.02,
        fmt=_pc0,
        axis_title="worst-case failure on fresh runs (lower is better)",
        aria="Worst-case failure on fresh runs: "
        + "; ".join(f"{b.name} {b.label}" for b in bars)
        + ".",
        row_h=46,
        name_w=168,
    )
    table = svg.table(
        [
            "",
            "Worst-case failure",
            "Mean failure",
            "Cost (calls)",
            "Harm",
            "People asked per run",
            "Worst task",
        ],
        [
            [
                _STRATEGY[s.key][0],
                pc(s.worst),
                pc(s.mean),
                f"{s.cost:.2f}",
                f"{s.harm:.3f}",
                f"{s.people:.3f}",
                pc(s.worst_task),
            ]
            for s in fresh.strategies
        ],
    )
    return Figure(chart, table)


def fresh_forest(fresh: Fresh) -> Figure:
    rows = [
        ("Frozen minus strongest simple", fresh.vs_simple, 2, f'\n"{fresh.h1_verdict}"'),
        ("Frozen minus judge-guided rollback", fresh.vs_judge, 3, f'\n"{fresh.h1b_verdict}"'),
    ]
    chart = difference_chart(
        rows,
        domain=(-10.0, 4.0),
        aria=f"Difference in worst-case failure on fresh runs, frozen policy minus strongest simple strategy {pts(fresh.vs_simple.value)} points ({_pts_interval(fresh.vs_simple)}), and minus judge-guided rollback {pts(fresh.vs_judge.value)} ({_pts_interval(fresh.vs_judge)}).",
        axis_title="points of worst-case failure (left of 0: the frozen policy fails less)",
    )
    table = svg.table(
        [
            "Frozen policy minus",
            "Difference (points)",
            "95% interval",
            "Word by the registered rule",
        ],
        [
            [
                "Strongest simple strategy",
                shown(pts(fresh.vs_simple.value)),
                shown(_pts_interval(fresh.vs_simple)),
                fresh.h1_verdict,
            ],
            [
                "Judge-guided rollback",
                shown(pts(fresh.vs_judge.value)),
                shown(_pts_interval(fresh.vs_judge)),
                fresh.h1b_verdict,
            ],
        ],
    )
    return Figure(chart, table)


def h5_scatter(fresh: Fresh) -> Figure:
    named = {
        "frozen policy": ("Frozen policy", 1),
        "strongest simple": ("Strongest simple strategy", 2),
        "judge rollback": ("Judge-guided rollback", 3),
    }
    points = []
    for p in fresh.points:
        first = next((name for name in p.names if name in named), None)
        label, slot = named[first] if first else ("", 0)
        points.append(
            Point(
                p.predicted,
                p.fresh,
                f"{', '.join(p.names)}\npredicted {pc(p.predicted)}, fresh runs {pc(p.fresh)}",
                slot,
                "diamond" if slot == 2 else "square" if slot == 3 else "circle",
                label,
            )
        )
    points.sort(
        key=lambda p: p.slot != 0
    )  # the unnamed policies first, so the three named ones are drawn on top
    chart = svg.scatter(
        points,
        x_domain=(0.04, 0.16),
        y_domain=(0.04, 0.16),
        x_step=0.02,
        y_step=0.02,
        x_fmt=_pc0,
        y_fmt=_pc0,
        x_title="predicted by the simulator",
        y_title="seen on fresh runs",
        aria=f"Worst-case failure predicted by the simulator against seen on fresh runs for {fresh.panel} policies; they fall almost on one rising line (Spearman {fresh.spearman:+.2f}).",
        diagonal="same as predicted",
        height=360,
        width=560,
        dot=6.0,
    )
    table = svg.table(
        ["Policy", "Predicted", "Fresh runs"],
        [[", ".join(p.names), pc(p.predicted), pc(p.fresh)] for p in fresh.points],
    )
    return Figure(chart, table)


# --------------------------------------------------------------------------------------------------------------------
# 5. second model
# --------------------------------------------------------------------------------------------------------------------


def second_auc(second: Second) -> Figure:
    rows = [
        Row(
            "Trees (the sealed risk model)",
            (
                Mark(
                    second.x3_trees.value,
                    second.x3_trees.low,
                    second.x3_trees.high,
                    1,
                    label=num(second.x3_trees.value),
                ),
            ),
            f"Trees\nAUC {num(second.x3_trees.value)}\n95% interval {_interval(second.x3_trees)}",
            bold=True,
        ),
        Row(
            "Position in the run only",
            (
                Mark(
                    second.x3_position.value,
                    second.x3_position.low,
                    second.x3_position.high,
                    2,
                    label=num(second.x3_position.value),
                ),
            ),
            f"Position only\nAUC {num(second.x3_position.value)}\n95% interval {_interval(second.x3_position)}",
        ),
    ]
    chart = svg.dot_chart(
        rows,
        domain=(0.5, 1.0),
        step=0.1,
        fmt=lambda t: f"{t:.1f}",
        axis_title="AUC on the second model's planted mistakes",
        aria=f"AUC on the second model's runs: trees {num(second.x3_trees.value)} ({_interval(second.x3_trees)}), position only {num(second.x3_position.value)} ({_interval(second.x3_position)}).",
        refs=(Ref(0.5, "chance"),),
        row_h=50,
        name_w=190,
    )
    table = svg.table(
        ["Model", "AUC", "95% interval"],
        [
            ["Trees", num(second.x3_trees.value), _interval(second.x3_trees)],
            ["Position only", num(second.x3_position.value), _interval(second.x3_position)],
            ["Difference", num(second.x3_difference.value), _interval(second.x3_difference)],
        ],
    )
    return Figure(chart, table)


# --------------------------------------------------------------------------------------------------------------------
# the problem, drawn once (an illustration, not a recorded run)
# --------------------------------------------------------------------------------------------------------------------


def problem_strip() -> str:
    """Fourteen steps of a small task: a wrong figure at step 4, an email that cannot be unsent at step 14."""
    width, height = 1000, 160
    left, right, y = 40, 40, 66
    count = 14
    gap = (width - left - right) / (count - 1)
    xs = [left + i * gap for i in range(count)]
    out = [
        f'<svg class="chart wide" viewBox="0 0 {width} {height}" role="img" aria-label="'
        "An example task of fourteen steps. At step 4 the agent writes a wrong figure and does not notice. At step 14 it sends an email that cannot be recalled. "
        'Two decisions could have saved the run: check before an action, and choose how far to roll back.">'
    ]
    out.append(void("line", x1=xs[0], y1=y, x2=xs[-1], y2=y, cls="axl"))
    for i, x in enumerate(xs, start=1):
        if i == 4:
            out.append(void("circle", cx=x, cy=y, r=13, cls="p-bad"))
            out.append(
                svg.tag(
                    "path",
                    d=f"M{n(x - 5)} {n(y - 5)}L{n(x + 5)} {n(y + 5)}M{n(x + 5)} {n(y - 5)}L{n(x - 5)} {n(y + 5)}",
                    cls="p-x",
                )
            )
        elif i == 14:
            out.append(void("rect", x=x - 13, y=y - 13, width=26, height=26, rx=4, cls="p-bad"))
            out.append(
                svg.tag(
                    "path",
                    d=f"M{n(x - 6)} {n(y - 4)}H{n(x + 6)}V{n(y + 5)}H{n(x - 6)}ZM{n(x - 6)} {n(y - 4)}L{n(x)} {n(y + 1)}L{n(x + 6)} {n(y - 4)}",
                    cls="p-x",
                )
            )
        else:
            out.append(void("circle", cx=x, cy=y, r=11, cls="p-step"))
            out.append(svg.text(x, y + 4, str(i), "tk", "middle"))
    out.append(svg.text(xs[3], y - 38, "Step 4: the agent writes a wrong fine", "nm b", "middle"))
    out.append(svg.text(xs[3], y - 23, "and does not notice", "sub", "middle"))
    out.append(svg.text(xs[13], y - 38, "Step 14: the receipt is emailed", "nm b", "end"))
    out.append(svg.text(xs[13], y - 23, "an email cannot be unsent", "sub", "end"))
    out.append(
        svg.text(
            (xs[3] + xs[12]) / 2, y - 23, "ten steps pass with nobody noticing", "sub", "middle"
        )
    )
    # the two decisions
    out.append(
        void("path", d=f"M{n(xs[3])} {n(y + 20)}V{n(y + 34)}H{n(xs[3] + 150)}", cls="p-line")
    )
    out.append(
        svg.text(
            xs[3] + 158,
            y + 38,
            "Decision 2: roll back to step 4, or to the very start?",
            "nm",
            "start",
        )
    )
    out.append(
        void("path", d=f"M{n(xs[12])} {n(y + 20)}V{n(y + 62)}H{n(xs[12] - 150)}", cls="p-line")
    )
    out.append(
        svg.text(
            xs[12] - 158,
            y + 66,
            "Decision 1: check before an action, e.g. re-read the fines before the email?",
            "nm",
            "end",
        )
    )
    out.append("</svg>")
    return "".join(out)
