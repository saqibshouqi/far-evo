"""The freeze and the confirmation of ADR 0028, section 6, run end to end on the synthetic world: a small campaign with a final
search, a sealed record, and fresh runs (another draw of the same world) judged against it."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from farevo.checks import CheckKind
from farevo.cli import main
from farevo.confirm import (
    COST_MARGIN,
    HARM_MARGIN,
    budget_fidelity,
    counts_of,
    detectable_effect,
    margins_for,
    rank_agreement,
    usable_tasks,
    verdict,
)
from farevo.freeze import canonical, read_record, record_hash
from farevo.futures import ASSUMED_RANGES
from farevo.policy import Policy
from farevo.protocol import (
    FINAL_FOLD,
    FRESH_OFFSET,
    SEEDS,
    TEST_FUTURES,
    Interval,
    build_final_test_world,
    build_fresh_world,
)
from farevo.simdata import ALL_SETS, SimInputs, build_scenario, fit_rates
from simworld import make_inputs, two_fold_inputs, write_files

pytest.importorskip("pymoo")
pytest.importorskip("optuna")
pytest.importorskip("sklearn")
pytest.importorskip("scipy")

CELL = "qua-aware-v2"


def with_final_scores(inputs: SimInputs) -> SimInputs:
    """Add the columns the final search and the fresh runs use: the all-data model's scores (here a copy of fold 1's)."""
    scores = dict(inputs.scores)
    scores["gbt"], scores["position"] = scores["gbt_fold1"], scores["position_fold1"]
    return replace(inputs, scores=scores, score_columns=(*inputs.score_columns, "gbt", "position"))


def write_aware(inputs: SimInputs, path: Path) -> None:
    """The write-aware verdicts: it keeps about half of the plain check's alarms."""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["run_id", "step", "plain_alarm", "aware_alarm", "changed", "unexplained"])
        for run in inputs.runs.values():
            for s in range(run.n):
                keep = bool(run.reread[s]) and s % 2 == 0
                writer.writerow(
                    [run.run_id, s, int(run.reread[s]), int(keep), int(run.reread[s]), int(keep)]
                )


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_digest(folder: Path) -> dict[str, str]:
    return {
        p.relative_to(folder).as_posix(): digest(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


@pytest.fixture(scope="module")
def frozen(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """A campaign with a final search, and the record frozen from it."""
    root = tmp_path_factory.mktemp("freeze")
    inputs, folds = two_fold_inputs()
    inputs = with_final_scores(inputs)
    steps, scores, outcomes = write_files(inputs, folds, root / "data")
    aware = root / "data" / "aware.csv"
    write_aware(inputs, aware)
    out = root / "search2"
    argv = ["search2", "--steps", str(steps), "--scores", str(scores), "--outcomes", str(outcomes)]
    argv += ["--aware", str(aware), "--tuning", str(root / "no-tuning"), "--out", str(out)]
    argv += ["--cells", CELL, "--algorithms", "nsga2", "--evaluations", "300", "--runs", "2"]
    argv += ["--workers", "2", "--final"]
    assert main(argv) == 0
    record = root / "freeze.json"
    assert (
        main(
            [
                "freeze",
                "--campaign",
                str(out),
                "--cell",
                CELL,
                "--rule",
                "A",
                "--out",
                str(record),
                "--workers",
                "1",
            ]
        )
        == 0
    )
    return {
        "root": root,
        "campaign": out,
        "record": record,
        "steps": steps,
        "scores": scores,
        "outcomes": outcomes,
        "aware": aware,
    }


@pytest.fixture(scope="module")
def fresh(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Fresh runs: another draw of the same world, with the same files the analysis of fresh runs produces."""
    root = tmp_path_factory.mktemp("fresh")
    inputs, folds = two_fold_inputs(seed=11)
    inputs = with_final_scores(inputs)
    steps, scores, outcomes = write_files(inputs, folds, root)
    aware = root / "aware.csv"
    write_aware(inputs, aware)
    return {"steps": steps, "scores": scores, "outcomes": outcomes, "aware": aware}


def confirm_argv(
    frozen: dict[str, Path], fresh: dict[str, Path], out: Path, sha: str, draws: int = 60
) -> list[str]:
    argv = ["confirm", "--freeze", str(frozen["record"]), "--freeze-sha256", sha]
    argv += [
        "--steps",
        str(fresh["steps"]),
        "--scores",
        str(fresh["scores"]),
        "--outcomes",
        str(fresh["outcomes"]),
    ]
    argv += ["--aware", str(fresh["aware"]), "--out", str(out), "--draws", str(draws)]
    return argv


# -- the final search ---------------------------------------------------------------------------------------------------------
def test_the_final_search_holds_no_task_out(frozen: dict[str, Path]) -> None:
    runs = sorted((frozen["campaign"] / "runs").glob("*.json"))
    assert len(runs) == 3 * 2  # two folds and the final search, two runs each
    final = json.loads(
        (frozen["campaign"] / "runs" / f"{CELL}__nsga2-f{FINAL_FOLD}-r00.json").read_text(
            encoding="utf-8"
        )
    )
    assert final["fold"] == FINAL_FOLD and final["n_obj"] == 5 and final["genes"]
    assert (
        json.loads((frozen["campaign"] / "campaign.json").read_text(encoding="utf-8"))["plan"][
            "final"
        ]
        is True
    )


# -- the record --------------------------------------------------------------------------------------------------------------
def test_the_record_is_sealed_and_says_what_it_was_built_from(frozen: dict[str, Path]) -> None:
    record = read_record(frozen["record"])
    assert record["sha256"] == record_hash(record) and len(record["sha256"]) == 64
    assert record["cell"] == CELL and record["rule"] == "A" and record["algorithm"] == "nsga2"
    assert (
        record["threshold_mode"] == "quantile"
        and record["settings"]["threshold_mode"] == "quantile"
    )
    assert record["world"]["source"] == "assumed" and set(record["world"]["ranges"]) >= {
        "fault_frequency",
        "human_resolves",
    }
    assert set(record["rates"]) == {"r1", "r0_off", "r0_on"}
    assert record["inputs"]["steps"] == digest(frozen["steps"]) and record["inputs"][
        "aware"
    ] == digest(frozen["aware"])
    assert (
        len(record["policy"]["genes"]) == 15
        and record["policy"]["words"]
        and record["simple"]["name"]
    )
    # the panel: the two policies compared, the reference, one policy per fold and the best of each simple family
    names = [item["name"] for item in record["panel"]]
    assert names[:3] == ["frozen policy", "strongest simple", "judge rollback"]
    assert {"fold 1 policy", "fold 2 policy"} <= set(names) and any(
        n.startswith("best of ") for n in names
    )
    for item in record["panel"]:
        assert item["predicted"]["worst-case failure"] >= item["predicted"]["mean failure"] - 1e-9
    assert set(record["per_fold"]) == {"1", "2"}


def test_the_words_of_a_budgeted_check_name_a_share_of_the_task_s_own_actions(
    frozen: dict[str, Path],
) -> None:
    record = read_record(frozen["record"])
    checked = [
        line for line in record["policy"]["words"] if "check" in line and "no check" not in line
    ]
    quantile = [line for line in checked if "riskiest" in line or "every time" in line]
    assert len(quantile) == len(checked)
    assert all("risk is at least" not in line for line in record["policy"]["words"][:5])


def test_an_edited_record_is_refused(frozen: dict[str, Path], tmp_path: Path) -> None:
    record = json.loads(frozen["record"].read_text(encoding="utf-8"))
    record["policy"]["genes"][11] = 0.0 if record["policy"]["genes"][11] else 0.5
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="has been changed"):
        read_record(edited)


def test_a_record_must_match_the_hash_that_was_written_down(frozen: dict[str, Path]) -> None:
    real = read_record(frozen["record"])["sha256"]
    assert (
        read_record(frozen["record"], real.upper())["sha256"] == real
    )  # case and spaces do not matter
    with pytest.raises(ValueError, match="written down at the freeze"):
        read_record(frozen["record"], "0" * 64)


def test_the_hash_does_not_depend_on_how_the_file_is_laid_out(
    frozen: dict[str, Path], tmp_path: Path
) -> None:
    record = json.loads(frozen["record"].read_text(encoding="utf-8"))
    squeezed = tmp_path / "squeezed.json"
    squeezed.write_bytes(canonical(record))
    assert read_record(squeezed)["sha256"] == record["sha256"]


def test_a_freeze_is_made_once(frozen: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    before = frozen["record"].read_bytes()
    argv = [
        "freeze",
        "--campaign",
        str(frozen["campaign"]),
        "--cell",
        CELL,
        "--rule",
        "A",
        "--out",
        str(frozen["record"]),
    ]
    assert main(argv) == 2 and "REFUSED" in capsys.readouterr().out
    assert frozen["record"].read_bytes() == before


def test_a_freeze_needs_a_finished_search_with_a_final_fold_and_a_known_cell(
    frozen: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def freeze(campaign: Path, cell: str = CELL, rule: str = "A") -> int:
        return main(
            [
                "freeze",
                "--campaign",
                str(campaign),
                "--cell",
                cell,
                "--rule",
                rule,
                "--out",
                str(tmp_path / f"{campaign.name}-{cell}-{rule}.json"),
            ]
        )

    assert freeze(frozen["campaign"], "abs-plain-v1") == 2 and "no cell" in capsys.readouterr().out
    unfinished = tmp_path / "unfinished"
    shutil.copytree(frozen["campaign"], unfinished)
    next(iter(sorted((unfinished / "runs").glob(f"{CELL}__nsga2-f{FINAL_FOLD}-*.json")))).unlink()
    assert freeze(unfinished) == 2 and "1 of 2 runs" in capsys.readouterr().out
    folds_only = tmp_path / "folds-only"
    shutil.copytree(frozen["campaign"], folds_only)
    meta = json.loads((folds_only / "campaign.json").read_text(encoding="utf-8"))
    meta["plan"]["final"] = False
    (folds_only / "campaign.json").write_text(json.dumps(meta), encoding="utf-8")
    assert freeze(folds_only) == 2 and "no final search" in capsys.readouterr().out
    assert freeze(tmp_path / "missing") == 2 and "holds no campaign" in capsys.readouterr().out


# -- the fresh world ---------------------------------------------------------------------------------------------------------
def test_both_repeat_sets_can_be_pooled() -> None:
    inputs, names = make_inputs(5, tasks=3, parents=5, children=3)
    rates = fit_rates(inputs, names, 0)
    sets = [
        build_scenario(inputs, names, repeat_set=s, score_column="gbt_fold1", rates=rates)
        for s in (0, 1)
    ]
    both = build_scenario(inputs, names, repeat_set=ALL_SETS, score_column="gbt_fold1", rates=rates)
    assert both.repeat_set == ALL_SETS and both.run_ids == sets[0].run_ids
    low, high = sorted(fit_rates(inputs, names, s).r1 for s in (0, 1))
    assert low - 1e-12 <= fit_rates(inputs, names, ALL_SETS).r1 <= high + 1e-12
    # a lookup that has a recorded sample in either set has one in the pooled scenario
    known = ~np.isnan(sets[0].p_success) | ~np.isnan(sets[1].p_success)
    assert np.array_equal(~np.isnan(both.p_success), known)
    with pytest.raises(ValueError, match="repeat_set"):
        build_scenario(inputs, names, repeat_set=2, score_column="gbt_fold1", rates=rates)


def test_the_fresh_world_keeps_the_frozen_rates_and_the_folds_futures() -> None:
    inputs, names = make_inputs(5, tasks=3, parents=5, children=3)
    frozen_rates = fit_rates(inputs, names, 0)
    world = build_fresh_world(inputs, names, frozen_rates, column="gbt_fold1")
    assert world.scenario.rates == frozen_rates and world.scenario.repeat_set == ALL_SETS
    assert (
        world.params.size == TEST_FUTURES
        and SEEDS["test_world"] + FRESH_OFFSET != SEEDS["test_world"] + FINAL_FOLD
    )
    predicted = build_final_test_world(inputs, frozen_rates, "gbt_fold1", ASSUMED_RANGES)
    assert np.array_equal(
        world.params.fault_frequency, predicted.params.fault_frequency
    )  # same 200 futures
    assert predicted.scenario.repeat_set == 1


def test_a_task_needs_both_clean_successes_and_planted_runs_to_be_used() -> None:
    inputs, names = make_inputs(7, tasks=3, parents=4, children=2)
    keep = {rid: r for rid, r in inputs.runs.items() if not (r.task_id == names[1] and r.planted)}
    keep |= {}
    thinner = replace(
        inputs,
        runs={rid: r for rid, r in keep.items() if not (r.task_id == names[2] and not r.planted)},
    )
    tasks, left_out = usable_tasks(thinner)
    assert tasks == [names[0]]
    assert left_out == {
        names[1]: "no planted runs",
        names[2]: "no clean successes to plant them in",
    }


def test_the_counts_say_how_much_fresh_evidence_there_is() -> None:
    inputs, names = make_inputs(7, tasks=2, parents=4, children=3)
    counts = counts_of(inputs, names)
    total = counts["total"]
    assert total["clean"] == 8 and total["planted"] == 24
    assert total["planted_failures"] == sum(
        r.planted and not r.success for r in inputs.runs.values()
    )
    assert (
        total["with_restarts"] == total["planted_failures"]
    )  # the synthetic world restarts every failure
    assert 1 <= counts["parent_runs"] <= 8
    assert sum(v["planted"] for v in counts["per_task"].values()) == total["planted"]


# -- what the fresh runs are judged by -----------------------------------------------------------------------------------------
def test_the_verdict_follows_the_registered_rule() -> None:
    def difference(
        est: float, low: float, high: float, cost: float = -0.1, harm: float = 0.0
    ) -> dict[str, Interval]:
        return {
            "worst-case failure": Interval(est, low, high),
            "mean failure": Interval(est, low, high),
            "cost": Interval(cost, cost - 0.1, cost + 0.1),
            "harm": Interval(harm, harm - 0.1, harm + 0.1),
        }

    assert verdict(difference(-0.04, -0.07, -0.01))[0] == "supported"
    assert (
        verdict(difference(-0.04, -0.07, -0.01, harm=0.0))[0] == "supported"
    )  # equal harm is "no higher"
    assert verdict(difference(-0.04, -0.09, 0.02))[0] == "consistent with"
    assert verdict(difference(0.01, -0.03, 0.05))[0] == "not supported"
    assert (
        verdict(difference(0.0, -0.03, 0.03))[0] == "not supported"
    )  # an estimate of exactly zero is not below it
    label, why = verdict(difference(-0.04, -0.07, -0.01, cost=0.3))  # fewer failures, but dearer
    assert label == "not supported" and "cost" in why
    assert verdict(difference(-0.04, -0.07, -0.01, harm=0.2))[0] == "not supported"
    # amendment 1j: a margin lets a negligible rise in cost or harm pass, and only that
    small = difference(-0.04, -0.07, -0.01, cost=0.005, harm=0.004)
    assert verdict(small)[0] == "not supported"  # no margin: the registered words, literally
    assert verdict(small, cost_margin=0.12, harm_margin=0.006)[0] == "supported"
    label, why = verdict(small, cost_margin=0.001, harm_margin=0.006)
    assert label == "not supported" and "margin 0.001" in why
    assert verdict(small, cost_margin=0.12, harm_margin=0.003)[0] == "not supported"
    # the margins do not touch the other two verdicts
    assert (
        verdict(difference(-0.04, -0.09, 0.02), cost_margin=1.0, harm_margin=1.0)[0]
        == "consistent with"
    )
    assert (
        verdict(difference(0.01, -0.03, 0.05), cost_margin=1.0, harm_margin=1.0)[0]
        == "not supported"
    )


def test_the_margins_are_a_share_of_the_comparators_cost_and_harm() -> None:
    margins = margins_for({"cost": 12.0, "harm": 0.06})
    assert margins["cost_margin"] == pytest.approx(COST_MARGIN * 12.0)
    assert margins["harm_margin"] == pytest.approx(HARM_MARGIN * 0.06)
    assert (COST_MARGIN, HARM_MARGIN) == (0.01, 0.10)  # the registered values (amendment 1j)


def test_the_detectable_effect_grows_with_the_width_of_the_interval() -> None:
    narrow, wide = Interval(0.0, -0.01, 0.01), Interval(0.0, -0.05, 0.05)
    assert detectable_effect(wide) == pytest.approx(5 * detectable_effect(narrow))
    assert detectable_effect(narrow) == pytest.approx(2.8 * 0.02 / (2 * 1.959964))


def test_rank_agreement_is_spearman_across_the_panel() -> None:
    predicted = {
        n: {"worst-case failure": v, "mean failure": v / 2, "cost": 5.0 - v}
        for n, v in zip("abcde", (0.1, 0.2, 0.3, 0.4, 0.5), strict=True)
    }
    same = {
        n: {"worst-case failure": v + 0.01, "mean failure": v / 2, "cost": 5.0 - v}
        for n, v in zip("abcde", (0.1, 0.2, 0.3, 0.4, 0.5), strict=True)
    }
    flipped = {
        n: {"worst-case failure": 0.6 - v, "mean failure": 0.3 - v / 2, "cost": 5.0 - v}
        for n, v in zip("abcde", (0.1, 0.2, 0.3, 0.4, 0.5), strict=True)
    }
    assert rank_agreement(predicted, same)["metrics"]["worst-case failure"][
        "spearman"
    ] == pytest.approx(1.0)
    assert rank_agreement(predicted, same)["metrics"]["worst-case failure"][
        "mean_difference"
    ] == pytest.approx(0.01)
    assert rank_agreement(predicted, flipped)["metrics"]["worst-case failure"][
        "spearman"
    ] == pytest.approx(-1.0)
    constant = {n: {"worst-case failure": 0.2, "mean failure": 0.1, "cost": 4.0} for n in "abcde"}
    assert rank_agreement(predicted, constant)["metrics"]["worst-case failure"]["spearman"] is None
    assert (
        rank_agreement({"a": predicted["a"]}, {"a": same["a"]})["metrics"]["cost"]["spearman"]
        is None
    )  # too few policies


def test_a_budget_holds_on_new_runs_of_a_task() -> None:
    inputs, names = make_inputs(3, tasks=3, parents=14, children=1)
    policy = Policy(checks=(CheckKind.REREAD,) * 5, risks=(0.9, 0.9, 0.9, 0.8, 0.5))
    rows = budget_fidelity(inputs, names, "gbt_fold1", policy)
    assert [r["class"] for r in rows] == ["R", "C", "K", "P", "I"]
    for row in rows:
        assert row["promised"] == pytest.approx(1.0 - row["level"])
        assert (
            abs(row["realised"] - row["promised"]) < 0.12
        )  # a threshold from half the runs holds on the other half
        assert row["task_min"] <= row["realised"] <= row["task_max"]
    none = budget_fidelity(inputs, names, "gbt_fold1", Policy(checks=(CheckKind.NONE,) * 5))
    every = budget_fidelity(
        inputs, names, "gbt_fold1", Policy(checks=(CheckKind.RULE,) * 5, risks=(0.0,) * 5)
    )
    assert none == [] and every == []  # no check, or a check on every action: no budget to hold


# -- the confirmation, end to end ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def confirmed(frozen: dict[str, Path], fresh: dict[str, Path]) -> Path:
    out = frozen["root"] / "confirm"
    sha = read_record(frozen["record"])["sha256"]
    assert main(confirm_argv(frozen, fresh, out, sha)) == 0
    return out


def test_the_confirmation_writes_a_report_with_the_registered_verdict(confirmed: Path) -> None:
    results = json.loads((confirmed / "confirm-results.json").read_text(encoding="utf-8"))
    report = (confirmed / "confirm-report.md").read_text(encoding="utf-8")
    h1 = results["h1"]
    assert h1["verdict"] in ("supported", "consistent with", "not supported") and h1["reason"]
    assert f"**H1: {h1['verdict']}.**" in report and "ADR 0027" in report
    diff = h1["difference"]["worst-case failure"]
    assert diff["low"] <= diff["estimate"] <= diff["high"] and h1["detectable_effect"] > 0
    # amendment 1e: the interval used covers the registered one and the one that draws whole parent families
    registered = h1["difference_registered"]["worst-case failure"]
    by_parent = h1["difference_by_parent"]["worst-case failure"]
    assert diff["estimate"] == registered["estimate"] == by_parent["estimate"]
    assert diff["low"] == min(registered["low"], by_parent["low"])
    assert diff["high"] == max(registered["high"], by_parent["high"])
    assert 0 < h1["families"]["families"] <= h1["families"]["planted_runs"]
    assert "parent families" in report
    # amendment 1f: the secondary comparison against judge-guided rollback, with the same rule as H1
    secondary = h1["secondary"]
    assert secondary["comparator"] == "judge rollback" and secondary["reason"]
    assert secondary["verdict"] in ("supported", "consistent with", "not supported")
    assert f"**Secondary hypothesis H1b: {secondary['verdict']}**" in report
    assert set(results["fresh"]) >= {"frozen policy", "strongest simple", "judge rollback"}
    assert results["freeze"]["cell"] == CELL and len(results["freeze"]["sha256"]) == 64
    assert (
        results["counts"]["total"]["planted"] > 0
        and len(results["tasks"]) == 4
        and results["left_out"] == {}
    )
    assert set(results["h5"]["metrics"]) == {"worst-case failure", "mean failure", "cost"}
    assert results["budget_fidelity"] is not None and results["rates"]["fresh"]["r1"] > 0
    assert set(results["setup"]["fresh_files"]) == {"steps", "scores", "outcomes", "aware"}
    assert results["setup"]["fresh_world_seed_offset"] == FRESH_OFFSET


def test_the_confirmation_scores_the_frozen_policy_not_a_new_choice(
    frozen: dict[str, Path], confirmed: Path
) -> None:
    record = read_record(frozen["record"])
    results = json.loads((confirmed / "confirm-results.json").read_text(encoding="utf-8"))
    assert results["freeze"]["sha256"] == record["sha256"]
    assert results["h5"]["policies"] == [item["name"] for item in record["panel"]]
    for item in record["panel"]:  # the predictions in the record are the ones H5 compares with
        predicted = results["h5"]["metrics"]["worst-case failure"]["predicted"]
        assert predicted[item["name"]] == pytest.approx(item["predicted"]["worst-case failure"])


def test_the_confirmation_changes_nothing_it_reads(
    frozen: dict[str, Path], fresh: dict[str, Path], tmp_path: Path
) -> None:
    before = {
        "campaign": tree_digest(frozen["campaign"]),
        "record": digest(frozen["record"]),
        "fresh": {k: digest(p) for k, p in fresh.items()},
        "data": tree_digest(frozen["steps"].parent),
    }
    sha = read_record(frozen["record"])["sha256"]
    assert main(confirm_argv(frozen, fresh, tmp_path / "again", sha, draws=20)) == 0
    after = {
        "campaign": tree_digest(frozen["campaign"]),
        "record": digest(frozen["record"]),
        "fresh": {k: digest(p) for k, p in fresh.items()},
        "data": tree_digest(frozen["steps"].parent),
    }
    assert after == before


def test_the_confirmation_is_reproducible(
    frozen: dict[str, Path], fresh: dict[str, Path], confirmed: Path, tmp_path: Path
) -> None:
    sha = read_record(frozen["record"])["sha256"]
    assert main(confirm_argv(frozen, fresh, tmp_path / "second", sha)) == 0
    a = json.loads((confirmed / "confirm-results.json").read_text(encoding="utf-8"))
    b = json.loads((tmp_path / "second" / "confirm-results.json").read_text(encoding="utf-8"))
    assert a["h1"] == b["h1"] and a["fresh"] == b["fresh"] and a["h5"] == b["h5"]


def test_a_confirmation_needs_the_hash_written_at_the_freeze(
    frozen: dict[str, Path],
    fresh: dict[str, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(confirm_argv(frozen, fresh, tmp_path / "wrong", "f" * 64)) == 2
    assert "REFUSED" in capsys.readouterr().out and not (tmp_path / "wrong").exists()
    record = json.loads(frozen["record"].read_text(encoding="utf-8"))
    record["simple"]["name"] = "something else"
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(record), encoding="utf-8")
    argv = confirm_argv(
        {**frozen, "record": edited}, fresh, tmp_path / "edited-out", record["sha256"]
    )
    assert main(argv) == 2 and "has been changed" in capsys.readouterr().out


def test_a_confirmation_refuses_files_it_cannot_use(
    frozen: dict[str, Path],
    fresh: dict[str, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sha = read_record(frozen["record"])["sha256"]
    no_aware = confirm_argv(frozen, fresh, tmp_path / "a", sha)
    del no_aware[no_aware.index("--aware") : no_aware.index("--aware") + 2]
    assert main(no_aware) == 2 and "write-aware" in capsys.readouterr().out
    missing = confirm_argv(
        frozen, {**fresh, "steps": tmp_path / "nowhere.csv"}, tmp_path / "b", sha
    )
    assert main(missing) == 2 and "does not exist" in capsys.readouterr().out
    # a score file that has only the folds' columns has no 'gbt' to judge the fresh runs with
    only_folds = tmp_path / "scores.csv"
    with (
        fresh["scores"].open(newline="", encoding="utf-8") as src,
        only_folds.open("w", newline="", encoding="utf-8") as dst,
    ):
        reader = csv.DictReader(src)
        keep = [c for c in reader.fieldnames or () if c not in ("gbt", "position")]
        writer = csv.DictWriter(dst, fieldnames=keep, lineterminator="\n")
        writer.writeheader()
        for row in reader:
            writer.writerow({c: row[c] for c in keep})
    assert main(confirm_argv(frozen, {**fresh, "scores": only_folds}, tmp_path / "c", sha)) == 2
    assert "gbt" in capsys.readouterr().out


def test_a_sealed_risk_model_must_be_the_one_that_scored_the_fresh_runs(
    frozen: dict[str, Path],
    fresh: dict[str, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seal = {"kind": "farevo-risk-model", "version": 1, "models_sha256": "ab" * 32}
    seal_path = tmp_path / "risk-model.json"
    seal_path.write_text(json.dumps(seal), encoding="utf-8")
    sealed = tmp_path / "sealed-freeze.json"
    freeze = ["freeze", "--campaign", str(frozen["campaign"]), "--cell", CELL, "--rule", "A"]
    freeze += ["--out", str(sealed), "--risk-model", str(seal_path), "--workers", "1"]
    assert main(freeze) == 0
    record = read_record(sealed)
    assert record["risk_model"]["models_sha256"] == "ab" * 32
    argv = confirm_argv(
        {**frozen, "record": sealed}, fresh, tmp_path / "sealed-out", record["sha256"], draws=20
    )
    assert main(argv) == 2 and "sealed a risk model" in capsys.readouterr().out
    results = tmp_path / "risk-results.json"

    def write(models: str, steps: str) -> None:
        setup = {"models_sha256": models, "new_steps_sha256": steps}
        results.write_text(json.dumps({"setup": setup}), encoding="utf-8")

    write("00" * 32, digest(fresh["steps"]))
    assert main([*argv, "--risk-results", str(results)]) == 2
    assert "not made by the sealed risk model" in capsys.readouterr().out
    write("ab" * 32, "11" * 32)
    assert main([*argv, "--risk-results", str(results)]) == 2
    assert "different step table" in capsys.readouterr().out
    write("ab" * 32, digest(fresh["steps"]))
    assert main([*argv, "--risk-results", str(results)]) == 0
    assert "sealed risk model abababababababab applied" in capsys.readouterr().out
    # a seal that is not a risk-model seal is refused at the freeze
    seal_path.write_text(json.dumps({"kind": "something else"}), encoding="utf-8")
    again = [*freeze[:-4], "--out", str(tmp_path / "bad.json"), "--risk-model", str(seal_path)]
    assert main(again) == 2 and "not a risk-model seal" in capsys.readouterr().out
