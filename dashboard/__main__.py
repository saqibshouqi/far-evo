"""Build the dashboard.

    python -m dashboard            # write dashboard/index.html
    python -m dashboard --check    # exit 1 if dashboard/index.html is out of date

Run it from the repository root. It reads the result files, needs nothing beyond the standard library and makes no network
request; the page it writes is one self-contained file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .facts import ROOT, load
from .page import render

PAGE = Path("dashboard/index.html")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m dashboard", description=__doc__.splitlines()[0] if __doc__ else None
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if the page differs from what the result files give",
    )
    ap.add_argument(
        "--root", type=Path, default=ROOT, help="repository root (default: this repository)"
    )
    args = ap.parse_args(argv)
    html = render(load(args.root))
    page = args.root / PAGE
    if args.check:
        current = page.read_bytes().decode("utf-8") if page.exists() else ""
        if current != html:
            print(f"{PAGE} is out of date: run  python -m dashboard", file=sys.stderr)
            return 1
        print(f"{PAGE} is up to date")
        return 0
    page.write_text(html, encoding="utf-8", newline="\n")
    print(f"wrote {PAGE} ({len(html.encode('utf-8')) / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
