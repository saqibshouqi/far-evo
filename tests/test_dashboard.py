"""The dashboard shows what the result files say, and works without a network.

These tests build the page in memory from the result files and read it back. They need no browser, no database and no
network. They check that the shipped page is current, that every number on it is one the results page prints, that every
verdict word agrees with the results page, that the page is built the way a reader needs it (one heading per slide, a text
alternative and a table for every chart), that it asks the network for nothing, and that its text colours are readable.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

from dashboard import svg, theme
from dashboard.__main__ import main
from dashboard.facts import Facts, load, num, pc, pts, shown
from dashboard.page import NAV, render

ROOT = Path(__file__).resolve().parents[1]
RESULTS = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
PAGE_FILE = ROOT / "dashboard" / "index.html"

#: The only files the dashboard reads (``dashboard/facts.py``).
INPUTS = (
    "data/final/primary/risk-scores.csv",
    "data/final/steps.csv",
    "data/v2/freeze/freeze.json",
    "results/phase2/primary/risk-results.json",
    "results/phase3/fronts.csv",
    "results/phase3/policy-results.json",
    "results/v2/measured/measured-rates.json",
    "results/v2/measured/predictions.json",
    "results/v2/confirm-snapshot1/confirm-results.json",
    "results/v2/second-actor/second-actor-results.json",
)


@pytest.fixture(scope="module")
def facts() -> Facts:
    return load(ROOT)


@pytest.fixture(scope="module")
def page(facts: Facts) -> str:
    return render(facts)


# ------------------------------------------------------------------------------------------------ the page is current


def test_the_shipped_page_is_what_the_result_files_give(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--check"]) == 0, capsys.readouterr().err


def test_building_twice_gives_the_same_bytes(facts: Facts, page: str) -> None:
    assert render(facts) == page
    assert render(load(ROOT)) == page


def test_the_page_follows_the_result_files(tmp_path: Path) -> None:
    """Nothing on the page is typed by hand: change a result file and the page changes with it."""
    for rel in INPUTS:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, tmp_path / rel)
    results = tmp_path / "results/phase2/primary/risk-results.json"
    data = json.loads(results.read_text(encoding="utf-8"))
    assert num(data["models"]["gbt"]["auc"]["value"]) == "0.804"
    data["models"]["gbt"]["auc"]["value"] = 0.6123
    results.write_text(json.dumps(data), encoding="utf-8")

    changed = render(load(tmp_path))
    assert 'data-v="0.612"' in changed
    assert 'data-v="0.804"' not in changed


# -------------------------------------------------------------------------------- numbers and words agree with results


def test_every_number_on_the_page_is_on_the_results_page(page: str) -> None:
    quoted = {html.unescape(v) for v in re.findall(r'<b class="fact" data-v="([^"]*)"', page)}
    decimals = {v for v in quoted if "." in v or "%" in v}
    assert len(decimals) >= 40, "the page should quote its numbers from the results page"
    missing = sorted(v for v in quoted if v not in RESULTS)
    assert not missing, f"numbers on the dashboard that the results page does not hold: {missing}"


def _verdicts(after: str) -> list[str]:
    """The last column of the first numbered table that follows the line starting with ``after``."""
    lines = RESULTS.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(after))
    found: list[str] = []
    for line in lines[start + 1 :]:
        if re.match(r"\| \d+ \|", line):
            found.append(line.rstrip().rstrip("|").rsplit("|", 1)[1].strip())
        elif found:
            break
    return found


def test_verdicts_match_the_results_page(facts: Facts) -> None:
    assert [p.verdict for p in facts.search.predictions] == _verdicts(
        "The registered predictions, scored as worded:"
    )
    assert [p.verdict for p in facts.measured.predictions] == _verdicts(
        "The measured ranges replace"
    )
    assert [p.verdict for p in facts.fresh.predictions] == _verdicts(
        "Registered predictions (ADR 0028, amendment 2)"
    )


def test_second_actor_verdicts_match_the_results_page(facts: Facts) -> None:
    s = facts.second
    yes = {True: "yes", False: "no"}
    expected = {
        "X1": "holds" if s.x1_holds else "does not hold",
        "X3 (primary)": f"carries over: {yes[s.x3_carries]}; beyond position: {yes[s.x3_beyond]}",
        "X4a": "holds" if s.x4a_holds else "does not hold",
        "X4b": "holds" if s.x4b_holds else "does not hold",
    }
    rows = {
        cells[0]: cells[-1]
        for cells in (
            [c.strip() for c in line.strip().strip("|").split("|")]
            for line in RESULTS.splitlines()
            if re.match(r"\| X\d", line)
        )
    }
    for name, verdict in expected.items():
        assert rows[name] == verdict, name


def test_snapshot_verdicts_use_the_registered_words(facts: Facts) -> None:
    assert facts.fresh.h1_verdict == "consistent with"
    assert facts.fresh.h1b_verdict == "supported"
    assert f'"{facts.fresh.h1_verdict}"' in RESULTS and f'"{facts.fresh.h1b_verdict}"' in RESULTS


def test_number_formats_match_the_results_page() -> None:
    assert pc(0.0846) == "8.5%"
    assert pts(-0.01353) == "-1.35"
    assert pts(0.0026) == "+0.26"
    assert num(0.8043) == "0.804"
    assert shown("-1.35 points, worst-case") == f"{chr(0x2212)}1.35 points, worst-case"


# ---------------------------------------------------------------------------------------------------- page structure


class _Outline(HTMLParser):
    """Collects what a reader or a screen reader depends on."""

    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []
        self.slides: list[tuple[str, str]] = []  # (section id, aria-labelledby)
        self.headings: dict[str, str] = {}
        self.h1 = 0
        self.nav: list[str] = []
        self.charts: list[dict[str, str | None]] = []
        self.cards: list[dict[str, int | str]] = []  # figure or run: what it holds
        self.html_lang = ""
        self._open: list[dict[str, int | str]] = []
        self._in_nav = False
        self._title = False
        self.title = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        if "id" in a:
            self.ids.append(a["id"])
        if tag == "html":
            self.html_lang = a.get("lang", "")
        elif tag == "title":
            self._title = True
        elif tag == "h1":
            self.h1 += 1
        elif tag == "section" and "slide" in a.get("class", "").split():
            self.slides.append((a["id"], a.get("aria-labelledby", "")))
        elif tag == "nav":
            self._in_nav = True
        elif tag == "a" and self._in_nav and a.get("href", "").startswith("#"):
            self.nav.append(a["href"][1:])
        elif tag == "figure" or (tag == "div" and a.get("class") == "run"):
            card: dict[str, int | str] = {"tag": tag, "charts": 0, "tables": 0}
            self.cards.append(card)
            self._open.append(card)
        elif tag == "svg" and "chart" in a.get("class", "").split():
            self.charts.append({"role": a.get("role"), "label": a.get("aria-label")})
            for card in self._open:
                card["charts"] = int(card["charts"]) + 1
        elif tag == "table":
            for card in self._open:
                card["tables"] = int(card["tables"]) + 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._title = False
        elif tag == "nav":
            self._in_nav = False
        elif tag == "figure":
            self._open = [c for c in self._open if c["tag"] != "figure"]

    def handle_data(self, data: str) -> None:
        if self._title:
            self.title += data


@pytest.fixture(scope="module")
def outline(page: str) -> _Outline:
    parsed = _Outline()
    parsed.feed(page)
    return parsed


def test_the_page_has_a_language_a_title_and_one_main_heading(outline: _Outline) -> None:
    assert outline.html_lang == "en"
    assert outline.title.strip() == "FAR-Evo results dashboard"
    assert outline.h1 == 1


def test_every_slide_is_in_the_navigation_in_order(outline: _Outline) -> None:
    names = [ident for ident, _ in NAV]
    assert [ident for ident, _ in outline.slides] == names
    assert outline.nav == names
    assert len(outline.ids) == len(set(outline.ids)), "ids must be unique"


def test_every_slide_is_labelled_by_its_own_heading(outline: _Outline) -> None:
    for ident, labelled_by in outline.slides:
        assert labelled_by == f"{ident}-h", ident
        assert labelled_by in outline.ids, ident


def test_every_chart_has_a_text_alternative(outline: _Outline) -> None:
    assert len(outline.charts) >= 20
    for chart in outline.charts:
        assert chart["role"] == "img"
        assert chart["label"] and len(str(chart["label"])) > 30, chart


def test_every_chart_comes_with_its_numbers(outline: _Outline, page: str) -> None:
    """A table of the plotted values sits behind each chart; the one illustration has none."""
    plain = [c for c in outline.cards if c["charts"] and not c["tables"]]
    assert len(plain) == 1, "only the example task is a drawing without data"
    assert "The problem, in one example" in page
    assert page.count("<table") == page.count("<details")


def test_the_run_picker_lists_exactly_the_runs_it_can_show(page: str) -> None:
    options = re.findall(r'<option value="(r\d+)">', page)
    runs = re.findall(r'<div class="run" data-run="(r\d+)"', page)
    assert options == runs and len(runs) == 10
    assert len(re.findall(r'<div class="run" data-run="r\d+" hidden>', page)) == 9


# ---------------------------------------------------------------------------------------- no network, one small file


def test_the_page_asks_the_network_for_nothing(page: str) -> None:
    outside = re.findall(
        r"(?i)https?:|//[a-z]|\bsrc\s*=|<link\b|<img\b|@import|\burl\(|\bfetch\(|XMLHttpRequest"
        r"|sendBeacon|WebSocket|\bimport\(",
        page,
    )
    assert outside == []


def test_the_page_is_one_small_file(page: str) -> None:
    assert len(page.encode("utf-8")) < 1_000_000
    # one stylesheet, one more inside <noscript>, and one script; nothing is loaded from elsewhere
    assert page.count("<style") == 2 and page.count("<script") == 1
    assert "\r" not in page, "LF line ends, so the page has the same bytes on every machine"
    assert PAGE_FILE.read_bytes() == page.encode("utf-8")


def test_the_dashboard_sources_use_lf_line_ends() -> None:
    """A clone must hold the same bytes as this folder, on Windows and on Linux alike."""
    sources = [
        p
        for p in (ROOT / "dashboard").rglob("*")
        if p.suffix in {".py", ".css", ".js", ".md", ".html"}
    ]
    assert len(sources) >= 11
    assert [p.name for p in sources if b"\r" in p.read_bytes()] == []


def test_the_page_still_reads_without_its_script(page: str) -> None:
    """Without the script the explorer lists all ten runs, so nothing is hidden for good."""
    assert "<noscript>" in page
    assert re.search(r"<noscript><style>[^<]*\.run\[hidden\][^<]*display\s*:\s*block", page)


def test_the_script_is_valid_javascript() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = ROOT / "dashboard" / "assets" / "app.js"
    done = subprocess.run(
        [node, "--check", str(script)], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


# ------------------------------------------------------------------------------------------------------------- colour


def _luminance(colour: str) -> float:
    def channel(i: int) -> float:
        c = int(colour[i : i + 2], 16) / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * channel(1) + 0.7152 * channel(3) + 0.0722 * channel(5)


def _contrast(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("tokens", [theme.LIGHT, theme.DARK], ids=["light", "dark"])
def test_text_is_readable_on_the_page_and_on_cards(tokens: dict[str, str]) -> None:
    for ground in ("surface", "bg"):
        assert _contrast(tokens["ink"], tokens[ground]) >= 7, ground
        assert _contrast(tokens["ink2"], tokens[ground]) >= 4.5, ground
        assert _contrast(tokens["link"], tokens[ground]) >= 4.5, ground


def test_the_chart_colours_are_the_three_that_were_checked() -> None:
    """Three colours passed the palette check for every pair, light and dark; a fourth did not.

    Changing one means running the check again (see dashboard/README.md).
    """
    assert theme.CHART_SLOTS == ("c1", "c2", "c3")
    assert [theme.LIGHT[s] for s in theme.CHART_SLOTS] == ["#257de0", "#f47230", "#00b894"]
    assert [theme.DARK[s] for s in theme.CHART_SLOTS] == ["#338ced", "#e76624", "#00a888"]
    assert set(theme.LIGHT) == set(theme.DARK)


def test_charts_take_their_colours_from_the_theme(page: str) -> None:
    """No colour is written into a chart: marks carry classes and the stylesheet maps them to the theme."""
    assert not re.search(r'(?:fill|stroke|style)="[^"]*#[0-9a-fA-F]{3,8}', page)
    style = page.split("<style>", 1)[1].split("</style>", 1)[0]
    defined = set(re.findall(r"--([a-z0-9-]+)\s*:", style))
    used = set(re.findall(r"var\(--([a-z0-9-]+)", style))
    assert set(theme.LIGHT) <= defined
    assert used <= defined, f"colours used but never defined: {sorted(used - defined)}"


# ---------------------------------------------------------------------------------------------------- chart toolkit


def test_coordinates_are_short() -> None:
    assert [svg.n(x) for x in (1.0, 0.5, -0.04, 12.34, -3.0)] == ["1", "0.5", "0", "12.3", "-3"]


def test_text_is_escaped() -> None:
    assert svg.esc('<b>"a" & b</b>') == "&lt;b&gt;&quot;a&quot; &amp; b&lt;/b&gt;"


def test_a_scale_maps_the_domain_onto_the_pixels() -> None:
    s = svg.Scale(0.5, 1.0, 100, 500)
    assert (s(0.5), s(0.75), s(1.0)) == (100, 300, 500)


def test_a_step_range_includes_both_ends() -> None:
    assert svg.frange(0.5, 1.0, 0.1) == pytest.approx([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])


def test_wrapping_breaks_at_spaces_and_keeps_long_words_whole() -> None:
    assert svg.wrap("one two three four", 9) == ["one two", "three", "four"]
    assert svg.wrap("extraordinarily", 5) == ["extraordinarily"]
    assert svg.wrap("", 5) == [""]


def test_a_dot_chart_has_a_hover_text_and_a_label_for_every_row() -> None:
    rows = [
        svg.Row("A", (svg.Mark(0.8, 0.7, 0.9),), "tip for A"),
        svg.Row("B", (svg.Mark(0.6, 0.5, 0.7, slot=2),), "tip for B"),
    ]
    out = svg.dot_chart(
        rows,
        domain=(0.5, 1.0),
        step=0.1,
        fmt=lambda v: f"{v:.1f}",
        axis_title="AUC",
        aria="two rows",
    )
    assert out.count('data-tip="') == 2
    assert 'data-tip="tip for A"' in out and 'data-tip="tip for B"' in out
    assert 'role="img"' in out and 'aria-label="two rows"' in out
    assert out.startswith("<svg") and out.endswith("</svg>")
