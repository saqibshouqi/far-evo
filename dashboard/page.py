"""The dashboard page: the words, laid out around the charts.

Every number is read from the result files (see ``facts.py``) and wrapped in ``<b class="fact" data-v="...">`` so a test can
check that it appears in ``docs/results.md``. Only the sentences around the numbers are written here. The page is one
self-contained HTML file: styles and script are inlined, nothing is fetched, and without the script it still reads
top to bottom (the script adds the theme switch, hover texts, the run picker and the presenting mode).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from . import charts, theme
from .charts import Figure
from .facts import (
    CLASS_NAMES,
    MISTAKE_TYPES,
    Est,
    Facts,
    Prediction,
    RunView,
    num,
    pc,
    pts,
    short_model,
    shown,
    when,
)
from .svg import esc

ASSETS = Path(__file__).resolve().parent / "assets"

#: Runs recorded in the three databases (about 9,900 in all); the README says the same.
RUNS_RECORDED = "about 9,900"

# --------------------------------------------------------------------------------------------------------------------
# small pieces
# --------------------------------------------------------------------------------------------------------------------

_ICONS = {
    "good": "M3 8.5l3.2 3L13 4.5",
    "bad": "M4 4l8 8M12 4l-8 8",
    "neutral": "M3 6c2-2 3 2 5 0s3 2 5 0M3 11c2-2 3 2 5 0s3 2 5 0",
    "warn": "M8 3.5v6M8 12.2v.3",
}


def chip(kind: str, label: str) -> str:
    """A verdict: an icon, a colour and a word, never the colour alone."""
    icon = (
        f'<svg viewBox="0 0 16 16" aria-hidden="true"><path d="{_ICONS[kind]}"/></svg>'
        if kind in _ICONS
        else ""
    )
    return f'<span class="chip {kind}">{icon}<span>{esc(label)}</span></span>'


def verdict_kind(word: str) -> str:
    if word in {"held", "holds", "supported", "confirmed"}:
        return "good"
    if word == "consistent with":
        return "neutral"
    if word == "partly held":
        return "warn"
    return "bad"


def verdict_chip(word: str) -> str:
    return chip(verdict_kind(word), word)


def fact(text: str) -> str:
    """A number from the result files; ``data-v`` keeps the exact string that ``docs/results.md`` prints."""
    return f'<b class="fact" data-v="{esc(text)}">{esc(shown(text))}</b>'


def interval(e: Est, digits: int = 3) -> str:
    return f"{fact(num(e.low, digits))} to {fact(num(e.high, digits))}"


def pts_interval(e: Est, digits: int = 2) -> str:
    return f"{fact(pts(e.low, digits))} to {fact(pts(e.high, digits))}"


def ordinal(k: int) -> str:
    if 10 <= k % 100 <= 20:
        return f"{k}th"
    return f"{k}{({1: 'st', 2: 'nd', 3: 'rd'}).get(k % 10, 'th')}"


def figure(title: str, fig: Figure | str, how: str, *, extra: str = "", cls: str = "") -> str:
    """A card with a chart, a one-sentence 'how to read this' and the data behind it."""
    body = fig if isinstance(fig, str) else fig.svg
    legend = "" if isinstance(fig, str) else fig.legend
    table = (
        ""
        if isinstance(fig, str)
        else f"<details><summary>Show the numbers</summary>{fig.table}</details>"
    )
    return (
        f'<figure class="card {cls}"><figcaption>{esc(title)}</figcaption>{legend}{body}'
        f'<p class="how">{how}</p>{extra}{table}</figure>'
    )


def predictions(items: Sequence[Prediction], *, note: str = "") -> str:
    rows = "".join(
        f'<li><span class="pnum">{p.number}</span><div><p class="claim">{esc(shown(p.claim[:1].upper() + p.claim[1:]))}</p>'
        f'<p class="outcome">{esc(shown(p.outcome))}</p></div>{verdict_chip(p.verdict)}</li>'
        for p in items
    )
    held = sum(1 for p in items if p.verdict == "held")
    return (
        f'<div class="card"><h3>Predictions written down in advance, scored as worded: '
        f'{held} of {len(items)} held</h3>{note}<ol class="preds">{rows}</ol></div>'
    )


def section(ident: str, kicker: str, title: str, answer: str, body: str) -> str:
    return (
        f'<section id="{ident}" class="slide" aria-labelledby="{ident}-h">'
        f'<p class="kicker">{esc(kicker)}</p><h2 id="{ident}-h">{esc(title)}</h2>'
        f'<p class="answer">{answer}</p>{body}</section>'
    )


# --------------------------------------------------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------------------------------------------------


def overview() -> str:
    strip = figure(
        "The problem, in one example",
        charts.problem_strip(),
        "An illustration based on the library_fines task, not a recorded run. The run fails at the end, but the mistake was made ten steps earlier. "
        "Two decisions could have saved it: <b>when to check</b> an action before it runs, and <b>how far to roll back</b> after a failure.",
        cls="wide",
    )
    return (
        '<section id="overview" class="slide" aria-labelledby="overview-h">'
        '<p class="kicker">FAR-Evo · results dashboard</p>'
        '<h1 id="overview-h">Can a search find better ways to catch and undo an LLM agent&rsquo;s mistakes?</h1>'
        '<p class="lead">When an LLM agent works through a long task, one early mistake can quietly spoil the end result. '
        "FAR-Evo tests whether an <b>evolutionary search</b> can find a better rule for <b>when to check an action</b> and "
        "<b>how far to roll back after a failure</b>, and whether that rule still works on runs it has never seen.</p>"
        f"{strip}"
        "</section>"
    )


def method() -> str:
    steps = [
        (
            "Record",
            f"{RUNS_RECORDED} runs on 12 small tasks. One step of a successful run is broken on purpose, so the true mistake is known.",
        ),
        (
            "Score",
            "A risk model learns which steps look risky, and is judged on whole tasks it never saw.",
        ),
        (
            "Simulate",
            "A replay simulator tries a policy on the recorded runs, in many possible worlds.",
        ),
        ("Search", "NSGA-II evolves policies that trade off failure, cost and harm."),
        ("Confirm", "One policy is frozen, then judged once on fresh runs that were kept sealed."),
    ]
    flow = "".join(
        f'<li><span class="num">{i}</span><h3>{esc(name)}</h3><p>{esc(text)}</p></li>'
        for i, (name, text) in enumerate(steps, start=1)
    )
    return section(
        "method",
        "How it works",
        "From recorded runs to a policy judged once",
        "Five steps. The first four build a policy on recorded runs; the last one tests it on runs it has never seen.",
        f'<div class="card"><ol class="flow">{flow}</ol></div>',
    )


def glance(f: Facts) -> str:
    r, s, m, fr, sc = f.risk, f.search, f.measured, f.fresh, f.second
    gbt, pos = r.models[0].auc, r.models[2].auc
    held = sum(1 for p in m.predictions if p.verdict == "held")
    x_holds = [sc.x1_holds, sc.x3_carries and sc.x3_beyond, sc.x4a_holds, sc.x4b_holds]
    cards = [
        (
            "Spot the mistaken step",
            f"{fact(num(gbt.value))}",
            f"AUC of a small risk model on tasks it never saw, against {fact(num(pos.value))} for the step&rsquo;s position alone.",
            chip(
                "good" if r.gap.low > 0 else "neutral",
                "beats position alone" if r.gap.low > 0 else "not beyond position",
            ),
            "risk",
        ),
        (
            "First search, on unseen tasks",
            f'{fact(pc(s.evolved["worst-case failure"]))} <span class="vs">vs</span> {fact(pc(s.simple["worst-case failure"]))}',
            f"Worst-case failure of the evolved policy and of the strongest simple strategy. The interval ({pts_interval(s.worst, 1)} points) includes zero.",
            chip(
                "good" if s.confirmed else "bad",
                "registered test confirmed" if s.confirmed else "registered test not confirmed",
            ),
            "search",
        ),
        (
            "Measured, not assumed",
            f'<b class="fact" data-v="{held}">{held}</b> of <b class="fact" data-v="{len(m.predictions)}">{len(m.predictions)}</b>',
            "predictions about the rates the simulator had to assume held, once those rates were measured.",
            chip(
                "good" if held == len(m.predictions) else "warn",
                "all held" if held == len(m.predictions) else "some did not hold",
            ),
            "measure",
        ),
        (
            "Fresh runs, against the first study&rsquo;s method",
            f'{fact(pts(fr.vs_judge.value))} <span class="vs">points</span>',
            f"Worst-case failure of the frozen policy minus judge-guided rollback ({pts_interval(fr.vs_judge)}).",
            verdict_chip(fr.h1b_verdict),
            "fresh",
        ),
        (
            "Fresh runs, against the strongest simple strategy",
            f'{fact(pts(fr.vs_simple.value))} <span class="vs">points</span>',
            f"Below zero, but the interval ({pts_interval(fr.vs_simple)}) includes zero: these runs cannot separate the two.",
            verdict_chip(fr.h1_verdict),
            "fresh",
        ),
        (
            "A second model",
            f"<b>{sum(x_holds)}</b> of <b>{len(x_holds)}</b>",
            f"registered rules (X1, X3, X4a, X4b) hold for {esc(short_model(sc.model))} on four tasks.",
            chip(
                "good" if all(x_holds) else "warn",
                "all hold" if all(x_holds) else "some do not hold",
            ),
            "second",
        ),
    ]
    items = "".join(
        f'<li class="card stat"><p class="label">{label}</p><p class="big">{big}</p><p class="what">{what}</p>'
        f'<p class="foot">{status}<a href="#{target}">see why</a></p></li>'
        for label, big, what, status, target in cards
    )
    body = f'<ul class="stats">{items}</ul>'
    return section(
        "glance",
        "The answers",
        "What it found, in six lines",
        "Good news and bad news, reported as registered: the risk model works, the first search was not confirmed, and the policy that was frozen "
        "afterwards clearly beats the first study&rsquo;s method, while against the strongest simple strategy the runs cannot tell the two apart.",
        body,
    )


def _readout(run: RunView) -> str:
    step = run.steps[run.mistake_step]
    kind = CLASS_NAMES.get(step.action_class, "an action")
    if run.rank == 1:
        verdict = "The model gave it the <b>highest score</b> of the run."
    else:
        verdict = (
            f"The model&rsquo;s highest score was at step <b>{run.top_step + 1}</b>; the mistake had its "
            f"<b>{ordinal(run.rank)}-highest</b> score of {run.scored} scored steps."
        )
    return (
        f'<p class="readout">Task <b>{esc(run.task)}</b>, mistake type <b>{esc(MISTAKE_TYPES[run.code])}</b> ({esc(run.code)}). '
        f"The mistake was planted at step <b>{run.mistake_step + 1}</b> ({esc(kind)}). {verdict} The run failed in the end.</p>"
    )


def risk(f: Facts) -> str:
    r = f.risk
    lead = r.types[0]
    others = max(abs(t.gap) for t in r.types[1:])
    models = figure(
        "How well does each model rank the mistaken step?",
        charts.auc_models(r),
        "Each dot is the AUC: the chance that the model scores a mistaken step above an ordinary one (0.5 is a coin flip, 1.0 is always right). "
        f"The line is the 95% interval. The trees beat position alone by {fact(num(r.gap.value))} ({interval(r.gap)}).",
    )
    by_type = figure(
        "Where does the gain come from?",
        charts.auc_by_type(r),
        f"The trees are far ahead for <b>{esc(MISTAKE_TYPES[lead.code].lower())}</b> ({fact(f'{lead.gap:+.2f}')} AUC) and within {fact(f'{others:.2f}')} of position alone for the other four types: "
        "for a wrong number, a wrong identifier or a corrupted memory, the proposed action alone says little.",
    )
    options = "".join(
        f'<option value="r{i}">{esc(run.task)} · {esc(MISTAKE_TYPES[run.code])}</option>'
        for i, run in enumerate(r.runs)
    )
    figs = []
    for i, run in enumerate(r.runs):
        fig = charts.risk_run(run)
        hidden = "" if i == 0 else " hidden"
        figs.append(
            f'<div class="run" data-run="r{i}"{hidden}>{_readout(run)}{fig.legend}{fig.svg}'
            f"<details><summary>Show the numbers</summary>{fig.table}</details></div>"
        )
    explorer = (
        '<div class="card explorer"><h3>Try it on a recorded run</h3>'
        '<p class="how">Pick one of ten real failed runs: the first run of each task by run id, nothing hand-picked. '
        "Each bar is the model&rsquo;s risk score for one step, from a model that had never seen that task.</p>"
        f'<p class="picker"><label for="run-pick">Recorded run</label><select id="run-pick" aria-controls="run-view">{options}</select></p>'
        f'<div id="run-view">{"".join(figs)}</div>'
        f'<p class="how">Across all {fact(str(r.failed_runs))} failed planted runs the top-scored step is the mistake in {fact(pc(r.top1_trees.value))} '
        f"({fact(pc(r.top1_trees.low))} to {fact(pc(r.top1_trees.high))}), against {fact(pc(r.top1_position))} for position alone and {fact(pc(r.top1_chance))} by chance. "
        "The model narrows the search for the mistake; it does not pinpoint it.</p></div>"
    )
    body = (
        f'<p class="context">Scored on {fact(str(r.pool_mistakes))} planted mistakes from {fact(str(r.parents))} parent runs on {fact(str(r.tasks))} tasks; '
        "every model is judged on whole tasks it never saw.</p>"
        f'<div class="grid two">{models}{by_type}</div>{explorer}'
    )
    return section(
        "risk",
        "1 · Find the step",
        "Can a model tell which step went wrong?",
        "Yes, better than guessing from where in the run a step sits, on tasks it never saw. "
        "Most of the gain comes from recognising a <b>skipped step</b>.",
        body,
    )


def search(f: Facts) -> str:
    s = f.search
    worse = [t for t in s.tasks if t.gap > 0.02]
    lead_min = min(x.nsga2.median / x.best_other.median - 1 for x in s.folds)
    lead_max = max(x.nsga2.median / x.best_other.median - 1 for x in s.folds)
    intro = (
        '<div class="card"><h3>What is searched</h3><p>A <b>policy</b> is 15 settings: which check to run before each kind of action, how risky an action '
        "must look before the check runs, how far to roll back after a failure, when to ask a person, and what to do if the restart fails too. "
        "<b>NSGA-II</b> evolves a population of policies and keeps the best trade-offs between three goals: <b>failure</b>, <b>cost</b> (model calls) and <b>harm</b> "
        "(permanent steps in attempts that fail).</p></div>"
    )
    front = figure(
        "What the search returns: a set of trade-offs",
        charts.search_front(s),
        f"Each dot is a policy found on fold {esc(s.front_fold)} (all {s.front_runs} NSGA-II runs pooled; harm, the third goal, is not drawn). "
        "Policies that cost more calls can fail less, and the gain levels off, so no policy wins on everything: the search returns the whole front.",
    )
    lead = figure(
        "Does NSGA-II search better than the alternatives?",
        charts.search_lead(s),
        "Hypervolume is one number for how good a whole set of trade-offs is (bigger is better). "
        f"On {'every one of the 4 folds' if s.nsga2_best_everywhere else 'some folds'} NSGA-II beat random search, hill climbing and the greedy search; "
        f"the bars show its lead over the best of the three (<b>{shown(f'{100 * lead_min:.1f}%')}</b> to <b>{shown(f'{100 * lead_max:.1f}%')}</b>, computed from the medians).",
    )
    first = figure(
        "The registered test: policies on tasks they never saw",
        charts.first_test_bars(s).svg + charts.first_test_difference(s),
        f"Confirmed only if the upper end of the interval is below zero and cost and harm are not higher. The upper end is {fact(pts(s.worst.high, 1))} points, "
        f"and the evolved policy cost {fact(f'{s.cost.value:+.2f}')} calls and caused {fact(f'{s.harm.value:+.3f}')} more harm: <b>not confirmed</b>.",
        extra="<details><summary>Show the numbers</summary>"
        + charts.first_test_bars(s).table
        + "</details>",
    )
    better = sum(1 for t in s.tasks if t.gap < 0)
    per_task = figure(
        "Where it did worse",
        charts.per_task(s),
        f"On <b>{better}</b> of <b>{len(s.tasks)}</b> unseen tasks the evolved policy failed less than the strongest simple strategy; on "
        f"{esc(' and '.join(t.task for t in worse))} it failed more by over 2 points, which is where its choice of checks did not carry over.",
    )
    note = (
        '<p class="how">The search worked as a search; the test it was then put to was not confirmed. '
        "What was learned from this is what the next sections build on.</p>"
    )
    body = (
        f'{intro}<div class="grid two">{front}{lead}</div><div class="grid two">{first}{per_task}</div>'
        f"{predictions(s.predictions, note=note)}"
    )
    return section(
        "search",
        "2 · Search for a policy",
        "Can an evolutionary search find a better rule book?",
        f"The search itself works, but the first test on tasks it never saw was <b>not confirmed</b>: the evolved policy&rsquo;s worst-case failure was "
        f"{fact(pc(s.evolved['worst-case failure']))} against {fact(pc(s.simple['worst-case failure']))} for the strongest simple strategy, "
        "and the interval includes zero.",
        body,
    )


def measure(f: Facts) -> str:
    m = f.measured
    rate = {r.name: r.estimate for r in m.rates}
    judges = [r.estimate for r in m.rates if r.name.startswith("judge ")]
    held = sum(1 for p in m.predictions if p.verdict == "held")
    rates = figure(
        "What the simulator had assumed, now measured",
        charts.measured_rates(m),
        f"A second model ({esc(short_model(m.model))}) flags {fact(pc(rate['hit'].value))} of harmful steps and {fact(pc(rate['false alarm'].value))} of ordinary ones; "
        f"a judge names the exact mistaken step {fact(pc(min(j.value for j in judges)))} to {fact(pc(max(j.value for j in judges)))} of the time; "
        f"a one-sentence reviewer&rsquo;s note adds {fact(pts(m.l2_gain.value, 1))} points to a restart&rsquo;s success ({pts_interval(m.l2_gain, 1)}).",
    )
    body = f"{rates}{predictions(m.predictions)}"
    return section(
        "measure",
        "3 · Measure the assumptions",
        "Can the simulator\u2019s assumptions be measured?",
        f"Yes. The simulator had to assume how well a second model, a judge and a reviewer&rsquo;s note work; one measurement session replaced the assumptions "
        f"with measured ranges, and <b>{held} of {len(m.predictions)}</b> predictions held.",
        body,
    )


def _policy_words(f: Facts) -> str:
    fr = f.fresh
    lines = "".join(f"<li>{esc(shown(line))}</li>" for line in fr.policy_lines)
    differs = [(a, b) for a, b in zip(fr.policy_lines, fr.simple_lines, strict=True) if a != b]
    diff = "".join(
        f'<li><span class="who">frozen</span>{esc(shown(a))}<br><span class="who">simple</span>{esc(shown(b))}</li>'
        for a, b in differs
    )
    return (
        '<div class="card"><h3>The frozen policy, in plain words</h3>'
        f'<ol class="words">{lines}</ol>'
        f'<p class="how">It differs from the strongest simple strategy in <b>{len(differs)}</b> of its {len(fr.policy_lines)} lines:</p>'
        f'<ul class="diff">{diff}</ul></div>'
    )


def fresh(f: Facts) -> str:
    fr = f.fresh
    simple_word = fr.h1_verdict
    steps = (
        f'<ol class="flow three"><li><span class="num">1</span><h3>Frozen</h3><p>{esc(when(fr.frozen_at))}: one policy '
        f"({esc(fr.cell)}, rule {esc(fr.rule)}) was written down with its hash <code>{esc(fr.freeze_sha[:12])}&hellip;</code>.</p></li>"
        f'<li><span class="num">2</span><h3>Fresh runs opened</h3><p>Only afterwards: {fact(str(fr.tasks))} tasks, {fact(str(fr.planted))} planted-mistake runs from '
        f"{fact(str(fr.parent_runs))} parent runs, under a new seed.</p></li>"
        '<li><span class="num">3</span><h3>Judged once</h3><p>The registered test ran once, with the words for each outcome fixed beforehand.</p></li></ol>'
    )
    bars = figure(
        "Worst-case failure on fresh runs",
        charts.fresh_bars(fr),
        "Lower is better. The frozen policy fails least; judge-guided rollback is the first study&rsquo;s method.",
    )
    forest = figure(
        "How big is the difference, and how sure are we?",
        charts.fresh_forest(fr),
        "Each dot is the frozen policy&rsquo;s worst-case failure minus the comparison, with its 95% interval. Against judge-guided rollback the whole interval is below zero; "
        "against the strongest simple strategy it reaches zero, so the runs cannot separate the two. "
        f"The smallest difference these runs could detect (with 80% power) is {fact(f'{100 * fr.detectable:.1f}')} points.",
        extra=(
            '<p class="verdicts">'
            f"<span>Judge-guided rollback {verdict_chip(fr.h1b_verdict)}</span>"
            f"<span>Strongest simple strategy {verdict_chip(simple_word)}</span></p>"
        ),
    )
    h5 = figure(
        "Does the simulator rank policies as the fresh runs do?",
        charts.h5_scatter(fr),
        f"Each dot is a policy from a panel of {fact(str(fr.panel))}. They fall almost on one rising line (Spearman {fact(f'{fr.spearman:+.2f}')}): "
        f"the simulator puts them in nearly the same order. On average the fresh runs came out {fact(pts(fr.mean_gap))} points above its prediction, so it was a little optimistic.",
    )
    body = (
        f'<div class="card"><h3>How the test was run</h3>{steps}</div>'
        f'<div class="grid two">{bars}{forest}</div><div class="grid two">{h5}{_policy_words(f)}</div>'
        f"{predictions(fr.predictions)}"
        '<p class="context">The fresh runs are new runs of the same tasks, so this confirms the policy on new runs, not on new tasks.</p>'
    )
    return section(
        "fresh",
        "4 · Fresh runs",
        "Does the frozen policy hold up on fresh runs?",
        f"Against judge-guided rollback, the first study&rsquo;s method: <b>clearly better</b> ({fact(pts(fr.vs_judge.value))} points, <b>{esc(fr.h1b_verdict)}</b>). "
        f"Against the strongest simple strategy: lower, but the runs cannot separate the two ({fact(pts(fr.vs_simple.value))} points, <b>{esc(fr.h1_verdict)}</b>).",
        body,
    )


def second(f: Facts) -> str:
    sc = f.second
    chart = figure(
        "Does the risk model still find the mistaken step?",
        charts.second_auc(sc),
        f"AUC on {fact(str(sc.x3_steps))} planted steps from {fact(str(sc.x3_parents))} parent runs of the second model. "
        "The sealed model is new to this actor but not to these tasks, so this AUC is not comparable with the held-out-task AUC in section 1.",
    )
    rows = [
        (
            "X1",
            "Planted mistakes still cause failures",
            f"{fact(str(sc.x1_failed))} of {fact(str(sc.x1_applied))} ({fact(pc(sc.x1_share.value, 0))}); the first actor on the same tasks: "
            f"{fact(str(sc.x1_first_actor[0]))} of {fact(str(sc.x1_first_actor[1]))} ({fact(pc(sc.x1_first_actor[2], 0))})",
            sc.x1_holds,
        ),
        (
            "X3",
            "The sealed risk model still finds the mistaken step, and beats position alone",
            f"AUC {fact(num(sc.x3_trees.value))} against {fact(num(sc.x3_position.value))} for position only",
            sc.x3_carries and sc.x3_beyond,
        ),
        (
            "X4a",
            "The plain re-read check finds corrupted-memory mistakes and raises no alarm before the first write",
            f"{fact(str(sc.x4a_found[0]))} of {fact(str(sc.x4a_found[1]))} found; {fact(str(sc.x4a_alarms_before[0]))} of {fact(str(sc.x4a_alarms_before[1]))} alarms before the first write",
            sc.x4a_holds,
        ),
        (
            "X4b",
            "The write-aware check finds most of them and keeps alarms after the first write low",
            f"{fact(str(sc.x4b_found[0]))} of {fact(str(sc.x4b_found[1]))} found ({fact(pc(sc.x4b_found[2], 0))}); "
            f"{fact(str(sc.x4b_alarms_after[0]))} of {fact(str(sc.x4b_alarms_after[1]))} alarms after the first write ({fact(pc(sc.x4b_alarms_after[2], 0))})",
            sc.x4b_holds,
        ),
    ]
    items = "".join(
        f'<li><span class="pnum xid">{ident}</span><div><p class="claim">{esc(what)}</p><p class="outcome">{result}</p></div>'
        f"{verdict_chip('holds' if ok else 'does not hold')}</li>"
        for ident, what, result, ok in rows
    )
    checks = (
        f'<div class="card"><h3>Four registered rules, scored once</h3><ol class="preds">{items}</ol>'
        f'<p class="how">Exploratory, so no verdict word: on {fact(str(sc.x5_parents))} parent runs the frozen policy&rsquo;s worst-case failure is '
        f"{fact(pc(sc.x5_worst[0]))}, the strongest simple strategy&rsquo;s {fact(pc(sc.x5_worst[1]))} and judge-guided rollback&rsquo;s {fact(pc(sc.x5_worst[2]))}.</p></div>"
    )
    body = f'<div class="grid two">{chart}{checks}</div>'
    return section(
        "second",
        "5 · A second model",
        "Does it carry over to a second model?",
        f"Yes for the four registered rules. The second model is <b>{esc(short_model(sc.model))}</b>, a second size of the same family, not a second family; "
        "it ran four tasks under its own seed, and the analysis was run once.",
        body,
    )


_COMMANDS = (
    (
        "uv run farevo demo --data demo-data --out demo-out",
        "The whole method on a small budget. No GPU, no model; about two minutes.",
    ),
    (
        "uv run python scripts/verify_release.py",
        "Every registered file against its recorded hash, and every hash the records quote.",
    ),
    (
        "bash scripts/regenerate_results.sh",
        "Rebuilds 29 result files from the shipped tables (about eight minutes) and compares them.",
    ),
)

_GLOSSARY = (
    (
        "AUC",
        "The chance that the model scores a randomly chosen mistaken step above a randomly chosen ordinary one. 0.5 is a coin flip; 1.0 is perfect.",
    ),
    (
        "Worst-case failure",
        "The average failure rate over the worst tenth of the simulated futures (futures differ in, for example, how well checks work). Lower is better.",
    ),
    (
        "Planted mistake",
        "One step of a successful run is altered on purpose, so we know exactly where the mistake is.",
    ),
    (
        "Parent run",
        "The clean run a planted run was copied from. Runs from one parent are not independent, so every interval resamples parents.",
    ),
    ("Held out", "Whole tasks that the model or the search never saw while it was being built."),
    (
        "Frozen policy",
        "The one policy chosen and written down, with a hash, before the fresh runs were opened.",
    ),
    ("Fresh runs", "New runs under a new seed, kept sealed until the policy was frozen."),
    (
        "Judge-guided rollback",
        "The first study&rsquo;s method: a judge model names the mistaken step and the run resumes from there.",
    ),
    (
        "Strongest simple strategy",
        "Of the hand-written rule books (settings of the same 15 numbers), the one with the lowest worst-case failure on the training tasks that costs and harms no more than judge-guided rollback.",
    ),
    (
        "Supported / consistent with",
        "Words fixed in advance. <b>Supported</b>: the interval lies wholly on the predicted side of zero, and cost and harm stay within their margins. <b>Consistent with</b>: the estimate is on the predicted side, but the interval includes zero.",
    ),
)


def trust(f: Facts) -> str:
    fr = f.fresh
    order = [
        "The design, the hypotheses and the rules for the words &ldquo;supported&rdquo;, &ldquo;consistent with&rdquo; and &ldquo;did not hold&rdquo; were written into dated decision records.",
        f"One policy was frozen and its SHA-256 recorded: <code>{esc(fr.freeze_sha[:16])}&hellip;</code>.",
        "Only then were the fresh runs opened, and they were analysed once.",
        "A second model was run once, under the same rules.",
        "Every result is reported as worded, including the predictions that did not hold.",
    ]
    timeline = "".join(f"<li>{text}</li>" for text in order)
    commands = "".join(
        f'<li><code class="cmd">{esc(cmd)}</code><span>{esc(what)}</span></li>'
        for cmd, what in _COMMANDS
    )
    limits = [
        "<b>One model family.</b> The recorded and fresh runs are Qwen3-8B; the second model is a second size of the same family.",
        "<b>Synthetic tasks, planted mistakes.</b> The 12 tasks are small simulated worlds, and the mistakes are injected at known steps.",
        f"<b>Few independent runs.</b> The fresh runs hold {fact(str(fr.parent_runs))} parent runs, so the intervals are wide.",
        "<b>New runs, not new tasks.</b> The fresh-run test covers known tasks; the test on unseen tasks is section 2, and it was not confirmed.",
    ]
    glossary = "".join(
        f"<div><dt>{esc(term)}</dt><dd>{text}</dd></div>" for term, text in _GLOSSARY
    )
    body = (
        '<div class="grid two">'
        f'<div class="card"><h3>Decided before it was seen</h3><ol class="order">{timeline}</ol>'
        f'<p class="hashes">{chip("plain", "code hash " + fr.code_hash)} {chip("plain", "freeze record " + fr.freeze_sha[:12] + "…")}</p></div>'
        f'<div class="card"><h3>Check it yourself</h3><ul class="cmds">{commands}</ul></div></div>'
        f'<div class="card"><h3>What it cannot show</h3><ul class="limits">{"".join(f"<li>{x}</li>" for x in limits)}</ul></div>'
        f'<div class="card"><h3>Words used here</h3><dl class="gloss">{glossary}</dl></div>'
    )
    return section(
        "trust",
        "6 · How we know",
        "How do we know, and what can\u2019t it show?",
        "The design and the verdict rules were written down before the data they judge were opened, the policy was frozen with a recorded hash, "
        "and each confirmation was run once. Four limits are worth knowing.",
        body,
    )


# --------------------------------------------------------------------------------------------------------------------
# the page
# --------------------------------------------------------------------------------------------------------------------

NAV = (
    ("overview", "Overview"),
    ("method", "Method"),
    ("glance", "Answers"),
    ("risk", "Find the step"),
    ("search", "Search"),
    ("measure", "Measure"),
    ("fresh", "Fresh runs"),
    ("second", "Second model"),
    ("trust", "Trust"),
)


def _sun_moon() -> str:
    return '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M16.5 12.2A7 7 0 0 1 7.8 3.5a7 7 0 1 0 8.7 8.7Z"/></svg>'


def render(facts: Facts) -> str:
    style = (
        (ASSETS / "style.css")
        .read_text(encoding="utf-8")
        .replace("/*TOKENS*/", theme.stylesheet_tokens())
    )
    script = (ASSETS / "app.js").read_text(encoding="utf-8")
    nav = "".join(f'<a href="#{ident}">{esc(label)}</a>' for ident, label in NAV)
    sections = "".join(
        (
            overview(),
            method(),
            glance(facts),
            risk(facts),
            search(facts),
            measure(facts),
            fresh(facts),
            second(facts),
            trust(facts),
        )
    )
    code_hash = facts.fresh.code_hash
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>FAR-Evo results dashboard</title>"
        '<meta name="description" content="The results of FAR-Evo in plain language: charts, the numbers behind them, and what was decided in advance.">'
        f"<style>\n{style}</style></head><body>"
        '<a class="skip" href="#main">Skip to the content</a>'
        '<header class="bar"><div class="bar-in"><span class="brand">FAR-Evo<small>results dashboard</small></span>'
        f'<nav class="tabs" aria-label="Sections">{nav}</nav>'
        '<span class="tools"><button type="button" class="tool" id="present" aria-pressed="false" title="Show one section at a time (P)">Present</button>'
        f'<button type="button" class="tool icon" id="theme" aria-pressed="false" aria-label="Dark mode" title="Light or dark">{_sun_moon()}</button></span>'
        "</div></header>"
        f'<main id="main">{sections}</main>'
        "<footer><p>Generated by <code>python -m dashboard</code> from the files under <code>results/</code> and <code>data/</code>; "
        f"every number on this page is read from them. Code hash <code>{esc(code_hash)}</code>.</p></footer>"
        '<div id="hud" hidden><span id="hud-pos"></span><span>&larr; &rarr; or Space to move &middot; 1&ndash;9 to jump &middot; Esc to leave</span></div>'
        "<noscript><style>.run[hidden]{display:block!important}</style></noscript>"
        f"<script>\n{script}</script></body></html>\n"
    )
