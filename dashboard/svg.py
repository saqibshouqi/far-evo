"""A small SVG chart toolkit: only what the dashboard's charts need, standard library only.

Every function returns a string of SVG (or HTML for legends and tables). Colours are never written here: marks carry a class
(``m1`` to ``m3`` for fills, ``k1`` to ``k3`` for strokes) and the stylesheet maps the classes to the theme, so one chart
serves the light and the dark page. Each row of a chart carries a ``data-tip`` text that the page's script shows on hover.
"""

from __future__ import annotations

import html
import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def n(x: float) -> str:
    """A coordinate with at most one decimal and no trailing zero."""
    s = f"{x:.1f}"
    if s in {"-0.0", "0.0"}:
        return "0"
    return s[:-2] if s.endswith(".0") else s


def _attrs(a: Mapping[str, object]) -> str:
    parts: list[str] = []
    for key, value in a.items():
        if value is None or value is False:
            continue
        name = "class" if key == "cls" else key.replace("_", "-")
        shown = n(value) if isinstance(value, float) else str(value)
        parts.append(f' {name}="{esc(shown)}"')
    return "".join(parts)


def tag(name: str, body: str = "", /, **a: object) -> str:
    return f"<{name}{_attrs(a)}>{body}</{name}>"


def void(name: str, /, **a: object) -> str:
    return f"<{name}{_attrs(a)}/>"


def text(x: float, y: float, s: str, cls: str, anchor: str = "start") -> str:
    return tag("text", esc(s), x=x, y=y, cls=cls, text_anchor=None if anchor == "start" else anchor)


def wrap(s: str, width: int) -> list[str]:
    """Break ``s`` into lines of at most ``width`` characters at spaces (a word longer than that stays whole)."""
    lines: list[str] = []
    line = ""
    for word in s.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        lines.append(line)
    return lines or [""]


@dataclass(frozen=True)
class Scale:
    """Maps a value in ``[lo, hi]`` onto the pixels ``start`` to ``end``."""

    lo: float
    hi: float
    start: float
    end: float

    def __call__(self, v: float) -> float:
        return self.start + (v - self.lo) / (self.hi - self.lo) * (self.end - self.start)


def frange(lo: float, hi: float, step: float) -> list[float]:
    """The multiples of ``step`` from ``lo`` that do not pass ``hi``."""
    count = math.floor((hi - lo) / step + 1e-9)
    return [lo + i * step for i in range(count + 1)]


# --------------------------------------------------------------------------------------------------------------------
# marks and legends
# --------------------------------------------------------------------------------------------------------------------


def marker(shape: str, cx: float, cy: float, slot: int, size: float = 6.0) -> str:
    """A filled mark with a ring in the surface colour, so overlapping marks stay readable."""
    cls = f"mk m{slot}"
    if shape == "square":
        return void(
            "rect", x=cx - size, y=cy - size, width=2 * size, height=2 * size, rx=1.5, cls=cls
        )
    if shape == "diamond":
        r = size + 1.8
        d = f"M{n(cx)} {n(cy - r)}L{n(cx + r)} {n(cy)}L{n(cx)} {n(cy + r)}L{n(cx - r)} {n(cy)}Z"
        return void("path", d=d, cls=cls)
    return void("circle", cx=cx, cy=cy, r=size, cls=cls)


def legend(items: Sequence[tuple[int, str, str]]) -> str:
    """HTML legend: ``(colour slot, shape, label)`` per entry. Used whenever a chart has two or more series."""
    keys = []
    for slot, shape, label in items:
        swatch = tag(
            "svg",
            marker(shape, 8, 8, slot, 5.0),
            viewBox="0 0 16 16",
            width=16,
            height=16,
            aria_hidden="true",
        )
        keys.append(tag("li", f"{swatch}<span>{esc(label)}</span>"))
    return tag("ul", "".join(keys), cls="legend")


def table(headers: Sequence[str], rows: Sequence[Sequence[str]], caption: str = "") -> str:
    """The data behind a chart, as an HTML table (cells are plain text and get escaped)."""
    head = "".join(tag("th", esc(h), scope="col") for h in headers)
    body = "".join(
        tag("tr", tag("th", esc(r[0]), scope="row") + "".join(tag("td", esc(c)) for c in r[1:]))
        for r in rows
    )
    cap = tag("caption", esc(caption)) if caption else ""
    return tag("table", f"{cap}{tag('thead', tag('tr', head))}{tag('tbody', body)}", cls="data")


# --------------------------------------------------------------------------------------------------------------------
# dot and interval rows (one row per thing compared)
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Mark:
    """One estimate on a row: a mark at ``value``, an optional interval, and an optional label beside it."""

    value: float
    low: float | None = None
    high: float | None = None
    slot: int = 1
    shape: str = "circle"
    label: str = ""
    above: bool = False  # put the label above the mark instead of beside the interval


@dataclass(frozen=True)
class Row:
    name: str
    marks: tuple[Mark, ...]
    tip: str
    note: str = ""  # a smaller second line under the name
    link: bool = False  # draw a line between the row's marks (a dumbbell)
    bold: bool = False
    label: str = ""  # one label for the whole row, beyond its right-most mark


@dataclass(frozen=True)
class Ref:
    """A dashed reference line (chance, zero) with a short label above the plot."""

    value: float
    label: str


def dot_chart(
    rows: Sequence[Row],
    *,
    domain: tuple[float, float],
    step: float,
    fmt: Callable[[float], str],
    axis_title: str,
    aria: str,
    refs: Sequence[Ref] = (),
    width: int = 560,
    name_w: int = 178,
    row_h: int = 44,
    right_pad: int = 16,
) -> str:
    lo, hi = domain
    top = 26 if refs else 8
    sx = Scale(lo, hi, name_w, width - right_pad)
    axis_y = top + row_h * len(rows)
    height = axis_y + 46
    out = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(aria)}">'
    ]
    for t in frange(lo, hi, step):
        x = sx(t)
        out.append(void("line", x1=x, y1=top, x2=x, y2=axis_y, cls="gl"))
        out.append(text(x, axis_y + 17, fmt(t), "tk", "middle"))
    out.append(void("line", x1=sx(lo), y1=axis_y, x2=sx(hi), y2=axis_y, cls="axl"))
    for ref in refs:
        x = sx(ref.value)
        out.append(void("line", x1=x, y1=top - 8, x2=x, y2=axis_y, cls="ref"))
        out.append(text(x, top - 12, ref.label, "refl", "middle"))
    chars = max(8, int((name_w - 16) / 6.7))
    for i, row in enumerate(rows):
        y0 = top + i * row_h
        cy = y0 + row_h / 2
        lines = [(s, "nm b" if row.bold else "nm") for s in wrap(row.name, chars)[:2]]
        if row.note:
            lines.append((row.note, "sub"))
        first = cy - (len(lines) - 1) * 7.5 + 4.5
        for k, (s, cls) in enumerate(lines):
            out.append(text(name_w - 14, first + 15 * k, s, cls, "end"))
        xs = [sx(m.value) for m in row.marks]
        if row.link and len(xs) > 1:
            out.append(void("line", x1=min(xs), y1=cy, x2=max(xs), y2=cy, cls="lk"))
        for m in row.marks:
            if m.low is not None and m.high is not None:
                a, b = sx(m.low), sx(m.high)
                out.append(void("line", x1=a, y1=cy, x2=b, y2=cy, cls=f"iv k{m.slot}"))
                for cap in (a, b):
                    out.append(
                        void("line", x1=cap, y1=cy - 5, x2=cap, y2=cy + 5, cls=f"iv k{m.slot}")
                    )
        for m in row.marks:
            out.append(marker(m.shape, sx(m.value), cy, m.slot))
        for m in row.marks:
            if not m.label:
                continue
            if m.above:
                out.append(text(sx(m.value), cy - 12, m.label, "vl", "middle"))
                continue
            right = sx(m.high if m.high is not None else m.value) + 11
            if right + 6.8 * len(m.label) > width - 2:
                out.append(
                    text(
                        sx(m.low if m.low is not None else m.value) - 11,
                        cy + 4.5,
                        m.label,
                        "vl",
                        "end",
                    )
                )
            else:
                out.append(text(right, cy + 4.5, m.label, "vl"))
        if row.label:
            ends = [sx(m.high if m.high is not None else m.value) for m in row.marks]
            starts = [sx(m.low if m.low is not None else m.value) for m in row.marks]
            if max(ends) + 12 + 7.2 * len(row.label) > width - 2:
                out.append(text(min(starts) - 12, cy + 4.5, row.label, "vl", "end"))
            else:
                out.append(text(max(ends) + 12, cy + 4.5, row.label, "vl"))
        out.append(void("rect", x=0, y=y0, width=width, height=row_h, cls="hit", data_tip=row.tip))
    out.append(text((name_w + width - right_pad) / 2, axis_y + 38, axis_title, "ttl", "middle"))
    out.append("</svg>")
    return "".join(out)


# --------------------------------------------------------------------------------------------------------------------
# horizontal bars (a size measured from zero)
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Bar:
    name: str
    value: float
    slot: int
    label: str
    tip: str
    note: str = ""


def _right_rounded(x: float, y: float, w: float, h: float, r: float) -> str:
    r = min(r, w, h / 2)
    return f"M{n(x)} {n(y)}H{n(x + w - r)}A{n(r)} {n(r)} 0 0 1 {n(x + w)} {n(y + r)}V{n(y + h - r)}A{n(r)} {n(r)} 0 0 1 {n(x + w - r)} {n(y + h)}H{n(x)}Z"


def bars_h(
    bars: Sequence[Bar],
    *,
    domain: tuple[float, float],
    step: float,
    fmt: Callable[[float], str],
    axis_title: str,
    aria: str,
    width: int = 560,
    name_w: int = 178,
    row_h: int = 46,
    bar_h: int = 24,
    right_pad: int = 70,
) -> str:
    lo, hi = domain
    top = 6
    sx = Scale(lo, hi, name_w, width - right_pad)
    axis_y = top + row_h * len(bars)
    height = axis_y + 46
    out = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(aria)}">'
    ]
    for t in frange(lo, hi, step):
        x = sx(t)
        out.append(void("line", x1=x, y1=top, x2=x, y2=axis_y, cls="gl"))
        out.append(text(x, axis_y + 17, fmt(t), "tk", "middle"))
    out.append(void("line", x1=sx(lo), y1=axis_y, x2=sx(lo), y2=top, cls="axl"))
    chars = max(8, int((name_w - 16) / 6.7))
    for i, bar in enumerate(bars):
        y0 = top + i * row_h
        cy = y0 + row_h / 2
        lines = [(s, "nm") for s in wrap(bar.name, chars)[:2]]
        if bar.note:
            lines.append((bar.note, "sub"))
        first = cy - (len(lines) - 1) * 7.5 + 4.5
        for k, (s, cls) in enumerate(lines):
            out.append(text(name_w - 14, first + 15 * k, s, cls, "end"))
        w = max(1.0, sx(bar.value) - sx(lo))
        out.append(
            void("path", d=_right_rounded(sx(lo), cy - bar_h / 2, w, bar_h, 4), cls=f"m{bar.slot}")
        )
        out.append(text(sx(bar.value) + 9, cy + 4.5, bar.label, "vl"))
        out.append(void("rect", x=0, y=y0, width=width, height=row_h, cls="hit", data_tip=bar.tip))
    out.append(text((name_w + width - right_pad) / 2, axis_y + 38, axis_title, "ttl", "middle"))
    out.append("</svg>")
    return "".join(out)


# --------------------------------------------------------------------------------------------------------------------
# scatter plots
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    tip: str
    slot: int = 1
    shape: str = "circle"
    label: str = ""


def scatter(
    points: Sequence[Point],
    *,
    x_domain: tuple[float, float],
    y_domain: tuple[float, float],
    x_step: float,
    y_step: float,
    x_fmt: Callable[[float], str],
    y_fmt: Callable[[float], str],
    x_title: str,
    y_title: str,
    aria: str,
    diagonal: str = "",
    stairs: Sequence[tuple[float, float]] = (),
    width: int = 560,
    height: int = 360,
    left: int = 62,
    right: int = 20,
    top: int = 12,
    bottom: int = 52,
    dot: float = 5.0,
) -> str:
    sx = Scale(x_domain[0], x_domain[1], left, width - right)
    sy = Scale(y_domain[0], y_domain[1], height - bottom, top)
    out = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(aria)}">'
    ]
    for t in frange(*x_domain, x_step):
        out.append(void("line", x1=sx(t), y1=top, x2=sx(t), y2=height - bottom, cls="gl"))
        out.append(text(sx(t), height - bottom + 17, x_fmt(t), "tk", "middle"))
    for t in frange(*y_domain, y_step):
        out.append(void("line", x1=left, y1=sy(t), x2=width - right, y2=sy(t), cls="gl"))
        out.append(text(left - 9, sy(t) + 4, y_fmt(t), "tk", "end"))
    out.append(
        void("line", x1=left, y1=height - bottom, x2=width - right, y2=height - bottom, cls="axl")
    )
    out.append(void("line", x1=left, y1=top, x2=left, y2=height - bottom, cls="axl"))
    if diagonal:
        lo = max(x_domain[0], y_domain[0])
        hi = min(x_domain[1], y_domain[1])
        out.append(void("line", x1=sx(lo), y1=sy(lo), x2=sx(hi), y2=sy(hi), cls="ref"))
        out.append(text(sx(hi) - 6, sy(hi) + 16, diagonal, "refl", "end"))
    if stairs:
        d = f"M{n(sx(stairs[0][0]))} {n(sy(stairs[0][1]))}"
        for (_, y_prev), (x1, y1) in itertools.pairwise(stairs):
            d += f"H{n(sx(x1))}V{n(sy(y1))}" if y1 != y_prev else f"H{n(sx(x1))}"
        out.append(void("path", d=d, cls="st k1"))
    for p in points:
        out.append(marker(p.shape, sx(p.x), sy(p.y), p.slot, dot))
        if p.label:
            out.append(text(sx(p.x) + dot + 6, sy(p.y) + 4, p.label, "vl"))
        out.append(void("circle", cx=sx(p.x), cy=sy(p.y), r=dot + 5, cls="hit", data_tip=p.tip))
    out.append(text((left + width - right) / 2, height - 10, x_title, "ttl", "middle"))
    out.append(
        tag(
            "text",
            esc(y_title),
            x=0,
            y=0,
            cls="ttl",
            text_anchor="middle",
            transform=f"translate(14 {n((top + height - bottom) / 2)}) rotate(-90)",
        )
    )
    out.append("</svg>")
    return "".join(out)
