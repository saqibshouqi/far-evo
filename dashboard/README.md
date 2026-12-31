# Dashboard

One page that answers the study's questions with its own results. Open [`index.html`](index.html) in any browser, online or
offline: nothing is installed, nothing is loaded from the internet and nothing is sent anywhere.

![The answers slide: six cards, each with one number and a verdict](preview/answers.png)

*(A repository viewer shows `index.html` as source, not as a page. The pictures in [`preview/`](preview/) are screenshots of
the page at 1280 px wide; download the file and open it to see and use the real thing.)*

## What it shows

Nine slides, in the order of the study. Each one starts with its question and a one-sentence answer, then the evidence.

| Slide | It answers | Reads |
|---|---|---|
| **Overview** | What is the problem? | an illustration, no data |
| **Method** | How is the study built? | no data |
| **Answers** | What did it find, in six lines? | the headline number of each result slide |
| **Find the step** | Can a model tell which step went wrong? | `results/phase2/primary/risk-results.json`, `data/final/steps.csv`, `data/final/primary/risk-scores.csv` |
| **Search** | Can an evolutionary search find a better rule book? | `results/phase3/policy-results.json`, `results/phase3/fronts.csv` |
| **Measure** | Can the simulator's assumptions be measured? | `results/v2/measured/measured-rates.json`, `results/v2/measured/predictions.json` |
| **Fresh runs** | Does the frozen policy hold up on runs it never saw? | `results/v2/confirm-snapshot1/confirm-results.json`, `data/v2/freeze/freeze.json` |
| **Second model** | Do the results carry over to a second model? | `results/v2/second-actor/second-actor-results.json` |
| **Trust** | How do we know, and what can it not show? | the freeze record and the code hash |

Good news and bad news are shown the same way. A registered test that was not confirmed is marked with a cross and those words,
never hidden in a footnote.

## Presenting

Press **P**, or the *Present* button, to show one slide at a time at full width. The bottom bar says where you are.

| Key | Does |
|---|---|
| → or Space | next: scrolls a slide that is taller than the screen, then moves to the next slide |
| ← | back: scrolls up, then moves to the previous slide |
| Home, End | first, last slide |
| 1 to 9 | jump to that slide |
| P or Esc | leave |

In present mode the header keeps only the *Leave* and the light/dark buttons. The sun and moon button follows the computer's
setting until you choose, and then remembers your choice in this browser only.

![Present mode, showing one slide at a time](preview/present-mode.png)

## Reading a chart

- Under every chart, **Show the numbers** opens the table of the values plotted. The charts are drawings of those tables.
- Hover over a row for its exact numbers.
- Blue is the study's own method or model, orange the comparison it is judged against, aqua a third. The same colours mean the
  same things on every slide.
- A verdict is always a symbol and a word, never a colour alone: ✓ held, supported, holds; ≈ consistent with; ! partly held;
  ✕ did not hold, not confirmed.
- On **Find the step**, *Try it on a recorded run* lets you pick one of ten failed runs, one per task. For each it marks the
  step where the mistake was planted (▼) and the step the model scored highest (○). The run shown for a task is the first
  failed run by run id among those the risk model is scored on (one planted mistake, made by the agent itself, in a step
  that takes an action); none is hand-picked.
- The picture on **Overview** is an illustration based on one task, not a recorded run, and says so.

## Every number comes from the results

The page is generated, not drawn. `python -m dashboard` reads the ten result files above and writes `index.html`; no number is
typed into the text. Each one is wrapped so that a test can look it up:

- `tests/test_dashboard.py` checks that every number on the page is printed on [`docs/results.md`](../docs/results.md), that
  every verdict word agrees with it, that the shipped `index.html` is exactly what the result files give today, and that
  changing a result file changes the page.
- It also checks the structure a reader depends on: one heading per slide, a text alternative and a table for every chart,
  readable text colours in both themes, one small file, and no request to any server.

## Rebuild or change it

```bash
make dashboard                 # or: uv run python -m dashboard   (standard library only; run it from the repository root)
uv run python -m dashboard --check    # exit 1 if index.html is out of date
```

| File | Holds |
|---|---|
| `facts.py` | reads the result files into plain, typed facts, and the number formats |
| `charts.py` | turns facts into figures: an SVG, its table and its legend |
| `svg.py` | the small chart toolkit (dot charts, bars, scatter), standard library only |
| `page.py` | the words and the layout of each slide |
| `theme.py`, `assets/style.css` | the colours (light and dark) and the styles |
| `assets/app.js` | the theme switch, hover texts, the run picker and presenting mode; the page reads without it |

To reword a sentence, edit `page.py`; to change a number, change the result file it comes from (the page and
`docs/results.md` follow). After either, run `make dashboard` and the dashboard tests.

## Colours

The three chart colours were checked for every pair, in light and in dark, under normal vision and simulated colour-blindness;
a fourth colour did not pass, so no chart uses more than three. Orange and aqua on the white card have less than 3:1 contrast
with it, so no meaning rests on colour alone: marks are labelled or shaped differently, and a table follows every chart. Text
colours meet 4.5:1 or better in both themes, which `tests/test_dashboard.py` checks. To change a chart colour, run the palette
check again first.
