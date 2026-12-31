"""Amendment 1i of ADR 0028: which part of the frozen policy carries the gain (exploratory)."""

# The fixtures `frozen` and `fresh` come from test_freeze.py; a test that takes one as a parameter "redefines" the import.
# ruff: noqa: F811

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from farevo.ablate import (
    EVOLVED,
    FULL_LIMIT,
    JUDGE,
    PRIMARY,
    SIMPLE,
    blocks_of,
    factors,
    label,
    mix,
    mixtures,
    report,
    run_ablation,
    value_words,
)
from farevo.checks import CheckKind
from farevo.cli import main
from farevo.confirm import load_fresh
from farevo.freeze import panel_policies, read_record
from farevo.futures import ranges_from_json
from farevo.policy import CLASSES, Policy
from farevo.sensitivity import score_panel
from farevo.sim import SimSettings
from farevo.simdata import Rates
from test_freeze import fresh, frozen  # noqa: F401  (fixtures: a campaign with a final search, its record, fresh runs)

pytest.importorskip("pymoo")
pytest.importorskip("optuna")
pytest.importorskip("sklearn")
pytest.importorskip("scipy")

K = CLASSES.index("K")


def the_frozen_and_the_simple() -> tuple[Policy, Policy]:
    """A pair that differs the way the real pair did: a check, the cost weight, when to ask and the memory refresh."""
    checks = [CheckKind.NONE] * 5
    checks[K] = CheckKind.REREAD
    risks = [1.0] * 5
    risks[K] = 0.25
    frozen = Policy(
        checks=tuple(checks),
        risks=tuple(risks),
        cost_weight=0.52,
        human_threshold=0.16,
        refresh=False,
    )
    simple = Policy(cost_weight=0.40, human_threshold=0.26, refresh=True)
    return frozen, simple


# -- the pieces ----------------------------------------------------------------------------------------------------------------
def test_the_settings_in_which_two_policies_differ_are_found() -> None:
    frozen, simple = the_frozen_and_the_simple()
    groups = factors(frozen, simple)
    assert len(groups) == 4
    assert ("check_K", "risk_K") in groups.values()
    assert ("cost_weight",) in groups.values()
    assert ("human_threshold",) in groups.values()
    assert ("refresh",) in groups.values()


def test_a_risk_threshold_without_a_check_is_not_a_difference() -> None:
    a = Policy(risks=(0.1,) * 5)
    b = Policy(risks=(0.9,) * 5)  # no check anywhere: the thresholds never matter
    assert factors(a, b) == {}
    same_check = Policy(checks=(CheckKind.REREAD,) * 5, risks=(0.1,) * 5)
    other_risk = same_check.with_(risks=(0.2,) * 5)
    assert len(factors(same_check, other_risk)) == 5  # with a check, the threshold is a setting


def test_a_mixture_takes_only_the_named_genes_and_keeps_the_oracle_flags() -> None:
    frozen, simple = the_frozen_and_the_simple()
    mixed = mix(simple, frozen, ["cost_weight"])
    assert mixed.cost_weight == frozen.cost_weight
    assert mixed.human_threshold == simple.human_threshold
    assert mixed.refresh == simple.refresh
    assert mixed.checks == simple.checks
    both = mix(simple, frozen, ["check_K", "risk_K"])
    assert both.checks[K] == CheckKind.REREAD and both.risks[K] == 0.25
    flagged = mix(simple.with_(oracle_estimate=True), frozen, ["refresh"])
    assert flagged.oracle_estimate and not flagged.oracle_alarm


def test_the_settings_split_into_the_checks_and_everything_else() -> None:
    frozen, simple = the_frozen_and_the_simple()
    groups = factors(frozen, simple)
    blocks = blocks_of(list(groups), groups)
    assert set(blocks) == {"checks", "recovery"}
    assert blocks["checks"] == frozenset(["check before writes that a counter-action can undo"])
    assert len(blocks["recovery"]) == 3 and not blocks["checks"] & blocks["recovery"]
    only_recovery = factors(Policy(cost_weight=0.5), Policy(cost_weight=0.1))
    assert set(blocks_of(list(only_recovery), only_recovery)) == {"recovery"}
    assert blocks_of([], {}) == {}


def test_every_mixture_is_scored_while_there_are_few_settings_and_one_change_at_a_time_after() -> (
    None
):
    names = ["a", "b", "c"]
    full = mixtures(names)
    assert len(full) == 8 and frozenset() in full and frozenset(names) in full
    many = [f"s{i}" for i in range(FULL_LIMIT + 1)]
    sparse = mixtures(many)
    assert len(sparse) == 2 + 2 * len(many) and len(set(sparse)) == len(sparse)
    assert frozenset() in sparse and frozenset(many) in sparse
    assert all(len(c) in (0, 1, len(many) - 1, len(many)) for c in sparse)
    assert mixtures(["only"]) == [frozenset(), frozenset(["only"])]


def test_the_two_ends_carry_the_names_of_the_two_policies() -> None:
    names = ["a", "b"]
    assert label(frozenset(), names) == SIMPLE
    assert label(frozenset(names), names) == EVOLVED
    assert "a" in label(frozenset(["a"]), names) and "b" not in label(frozenset(["a"]), names)


def test_what_a_policy_does_in_a_setting_is_put_in_words() -> None:
    frozen, simple = the_frozen_and_the_simple()
    assert value_words(frozen, ("check_K", "risk_K")) == "a re-read check at risk 0.25"
    assert value_words(simple, ("check_K", "risk_K")) == "no check"
    assert value_words(frozen, ("cost_weight",)) == "0.52"
    assert value_words(frozen, ("refresh",)) == "no" and value_words(simple, ("refresh",)) == "yes"
    assert "risk model" in value_words(frozen, ("estimator",))
    assert value_words(frozen, ("fallback",)) == "stop"


# -- on the recorded data ------------------------------------------------------------------------------------------------------
def inputs_of(frozen: dict[str, Path], record: dict[str, Any]) -> Any:
    return load_fresh(
        Path(frozen["steps"]),
        Path(frozen["scores"]),
        Path(frozen["outcomes"]),
        Path(frozen["aware"]),
        record["reread"],
    )


def test_the_two_ends_score_exactly_as_the_freeze_records_panel(frozen: dict[str, Path]) -> None:
    record = read_record(frozen["record"])
    inputs = inputs_of(frozen, record)
    results = run_ablation(record, inputs, draws=60, seed=3, say=lambda _: None)
    settings = SimSettings(**record["settings"])
    panel = score_panel(
        inputs,
        record,
        ranges_from_json(record["world"]["ranges"]),
        settings,
        Rates(**record["rates"]),
    )
    rows = {m["label"]: m["row"] for m in results["mixtures"]}
    for name in (EVOLVED, SIMPLE):
        for metric, value in panel[name].items():
            assert rows[name][metric] == pytest.approx(value, abs=1e-12)
    # the judge is the panel's too
    judge = next(o for o in results["others"] if o["label"] == "judge rollback")
    assert judge["row"]["worst-case failure"] == pytest.approx(
        panel["judge rollback"]["worst-case failure"]
    )
    # every mixture of k settings is there once, and the gap is the difference of the ends
    k = len(results["settings"])
    assert len(results["mixtures"]) == 2**k and results["full_factorial"] is True
    gap = results["frozen_minus_simple"][PRIMARY]["estimate"]
    assert gap == pytest.approx(rows[EVOLVED][PRIMARY] - rows[SIMPLE][PRIMARY])
    assert len(results["effects"]) == k
    assert {o["label"] for o in results["others"]} >= {
        "frozen policy, knowing the mistake step when it recovers",
        "frozen policy, stopping exactly at the mistake",
        "frozen policy, with both oracles",
    }
    # the effects are differences of mixtures
    for e in results["effects"]:
        low, high = e["added_to_simple"][PRIMARY]["low"], e["added_to_simple"][PRIMARY]["high"]
        assert low <= e["added_to_simple"][PRIMARY]["estimate"] <= high
        assert "average_effect" in e
    # the allowed flag is the registered people-asked limit applied to the row
    limit = results["human_limit"]
    for m in results["mixtures"]:
        assert m["allowed"] == (m["row"]["human requests"] <= limit + 1e-9)
    # a block is a set of settings moved together: its effect from the simple strategy is the difference of two mixtures
    by_name = {b["block"]: b for b in results["blocks"]}
    assert set(by_name) <= {"checks", "recovery"} and by_name
    for block in by_name.values():
        corner = next(
            m["row"] for m in results["mixtures"] if set(m["from_frozen"]) == set(block["settings"])
        )
        assert block["added_to_simple"][PRIMARY]["estimate"] == pytest.approx(
            corner[PRIMARY] - rows[SIMPLE][PRIMARY]
        )
    # the two kinds of run are disjoint and cover every replayed run
    kinds = results["by_kind"]
    failing, succeeding = (
        kinds["planted runs that fail on their own"],
        kinds["runs that succeed on their own"],
    )
    assert failing["runs"] + succeeding["runs"] == results["scored_on"]["runs"]
    assert failing["runs"] > 0 and succeeding["runs"] > 0
    for k in kinds.values():
        for value in k["failure"].values():
            assert 0.0 <= value <= 1.0
    # a judge-guided rollback acts only after a run has failed, so it can break no run that succeeded
    assert succeeding["failure"][JUDGE] == 0.0
    assert failing["failure"][JUDGE] > 0.0
    json.dumps(results)  # it can be written


def test_the_report_names_the_settings_and_the_gap(frozen: dict[str, Path]) -> None:
    record = read_record(frozen["record"])
    results = run_ablation(record, inputs_of(frozen, record), draws=40, seed=3, say=lambda _: None)
    text = report(results)
    assert text.startswith("# Which part of the frozen policy carries the gain")
    assert "Development data, nothing here is a test" in text
    for section in (
        "## What differs",
        "## The checks, or the recovery rule?",
        "## Each setting on its own",
        "## Failures rescued and successes broken",
        "## Every mixture",
        "## Other policies",
    ):
        if results["settings"]:
            assert section in text
    panel = panel_policies(record)
    assert panel[EVOLVED] is not None


def test_two_policies_that_do_not_differ_give_a_short_report(frozen: dict[str, Path]) -> None:
    results = {
        "freeze": {"sha256": "0" * 64, "cell": "c", "rule": "B", "world": "assumed"},
        "scored_on": {"tasks": 1, "runs": 2, "planted_runs": 1, "futures": 3},
        "frozen_minus_simple": {
            PRIMARY: {"estimate": 0.0, "low": 0.0, "high": 0.0},
        },
        "settings": [],
    }
    assert "do not differ in any setting" in report(results)


# -- the command ---------------------------------------------------------------------------------------------------------------
def argv(frozen: dict[str, Path], out: Path, *extra: str, sha: str | None = None) -> list[str]:
    sha = sha or read_record(frozen["record"])["sha256"]
    base = ["ablate", "--freeze", str(frozen["record"]), "--freeze-sha256", sha]
    base += ["--steps", str(frozen["steps"]), "--scores", str(frozen["scores"])]
    base += ["--outcomes", str(frozen["outcomes"]), "--aware", str(frozen["aware"])]
    base += ["--out", str(out), "--draws", "40"]
    return [*base, *extra]


def test_the_command_writes_the_files_and_repeats(
    frozen: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(argv(frozen, tmp_path / "a")) == 0
    assert main(argv(frozen, tmp_path / "b")) == 0
    out = capsys.readouterr().out
    assert "ablation-results.json" in out and "ablation-report.md" in out
    first = json.loads((tmp_path / "a" / "ablation-results.json").read_text(encoding="utf-8"))
    second = json.loads((tmp_path / "b" / "ablation-results.json").read_text(encoding="utf-8"))
    assert first == second  # the same record, the same draws, the same numbers
    assert (
        (tmp_path / "a" / "ablation-report.md")
        .read_text(encoding="utf-8")
        .startswith("# Which part")
    )


def test_the_command_refuses_a_wrong_hash_and_other_steps(
    frozen: dict[str, Path],
    fresh: dict[str, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(argv(frozen, tmp_path / "x", sha="0" * 64)) == 2
    assert "REFUSED" in capsys.readouterr().out
    other = dict(frozen, steps=fresh["steps"])
    assert main(argv(other, tmp_path / "y")) == 2
    assert "not the one the policy was frozen from" in capsys.readouterr().out
