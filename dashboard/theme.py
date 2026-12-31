"""The dashboard's colours, defined once.

The three chart colours are the first three slots of a categorical palette that was checked for every pair of colours,
under simulated colour-blindness, against the surface they sit on (light and dark each have their own steps). Status colours
(good, warning, bad) are used only for the verdict chips and always come with an icon and a word, never alone.

``css_variables`` turns a token table into CSS custom properties; the build writes the light set as the default, the dark set
for ``data-theme="dark"`` and the dark set again for people whose system asks for dark mode and who have not chosen.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

LIGHT: Final[Mapping[str, str]] = {
    "bg": "#f9f9f9",  # the page
    "surface": "#ffffff",  # cards and charts
    "ink": "#191919",  # text
    "ink2": "#666666",  # axis labels, captions
    "grid": "#e7e7e7",  # hairlines and borders
    "link": "#1a62b4",
    "c1": "#257de0",  # blue: the study's own method or model
    "c2": "#f47230",  # orange: the comparison it is judged against
    "c3": "#00b894",  # aqua: a third comparison
    "good": "#0aac23",
    "warn": "#fbb315",
    "bad": "#dc3c3d",
}

DARK: Final[Mapping[str, str]] = {
    "bg": "#0b0b0b",
    "surface": "#191919",
    "ink": "#efefef",
    "ink2": "#9c9c9c",
    "grid": "#303030",
    "link": "#6fb0f4",
    "c1": "#338ced",
    "c2": "#e76624",
    "c3": "#00a888",
    "good": "#0aac23",
    "warn": "#fbb315",
    "bad": "#dc3c3d",
}

#: The categorical colours by slot, in the fixed order every chart uses.
CHART_SLOTS: Final = ("c1", "c2", "c3")


def css_variables(tokens: Mapping[str, str], indent: str = "  ") -> str:
    """``--bg:#f9f9f9;`` lines, one per token, for the inside of a CSS rule."""
    return "\n".join(f"{indent}--{name}:{value};" for name, value in tokens.items())


def stylesheet_tokens() -> str:
    """The three rules that carry the palette: light by default, dark by choice or by the system's setting."""
    light = css_variables(LIGHT)
    dark = css_variables(DARK)
    dark_system = css_variables(DARK, "    ")
    return (
        f":root{{\n{light}\n  color-scheme:light;\n}}\n"
        f':root[data-theme="dark"]{{\n{dark}\n  color-scheme:dark;\n}}\n'
        f"@media (prefers-color-scheme:dark){{\n  :root:not([data-theme]){{\n{dark_system}\n    color-scheme:dark;\n  }}\n}}\n"
    )
