"""The parent-clustered bootstrap (ADR 0028, amendment 1e): planted runs copied from one parent run are drawn together."""

from __future__ import annotations

import numpy as np
import pytest

from farevo.protocol import (
    Interval,
    Pooled,
    bootstrap_differences,
    parent_clusters,
    resample_weights,
    widen,
)
from farevo.sim import Replay


def toy(
    tasks: int = 2, clean: int = 4, parents: int = 3, per_parent: int = 2
) -> tuple[Pooled, dict[str, str]]:
    """Per task: ``clean`` clean runs, and ``per_parent`` planted runs copied from each of the first ``parents`` of them."""
    run_ids: list[str] = []
    task_of: list[int] = []
    planted: list[bool] = []
    parent_of: dict[str, str] = {}
    for t in range(tasks):
        for i in range(clean):
            run_ids.append(f"t{t}-c{i}")
            task_of.append(t)
            planted.append(False)
        for p in range(parents):
            for j in range(per_parent):
                run_id = f"t{t}-c{p}-p{j}"
                run_ids.append(run_id)
                task_of.append(t)
                planted.append(True)
                parent_of[run_id] = f"t{t}-c{p}"
    n = len(run_ids)
    pooled = Pooled(
        tasks=tuple(f"task{t}" for t in range(tasks)),
        run_ids=tuple(run_ids),
        codes=("x",) * n,
        task_of=np.asarray(task_of),
        planted=np.asarray(planted),
        fold_of=np.zeros(n, dtype=np.int64),
        fault_frequency=np.array([0.1, 0.3]),
        weights=np.full((2, n), 1.0 / n),
    )
    return pooled, parent_of


def test_planted_runs_of_one_parent_share_a_label_and_nothing_else_does() -> None:
    pooled, parent_of = toy()
    labels = parent_clusters(pooled, parent_of)
    by_id = dict(zip(pooled.run_ids, labels.tolist(), strict=True))
    assert by_id["t0-c0-p0"] == by_id["t0-c0-p1"] != by_id["t0-c1-p0"]
    assert (
        by_id["t0-c0-p0"] != by_id["t1-c0-p0"]
    )  # the same index in another task is another parent
    clean_labels = [by_id[r] for r, p in zip(pooled.run_ids, pooled.planted, strict=True) if not p]
    assert len(set(clean_labels)) == len(clean_labels), "every clean run has a label of its own"
    # the parent's own run carries its planted children's label (it is their family), which the planted draw never reads
    assert by_id["t0-c0"] == by_id["t0-c0-p0"]


def test_a_run_without_a_recorded_parent_is_its_own_cluster() -> None:
    pooled, _ = toy()
    labels = parent_clusters(pooled, {})
    assert len(set(labels.tolist())) == len(pooled.run_ids)


def test_clusters_of_one_run_reproduce_the_plain_draw() -> None:
    pooled, _ = toy()
    single = np.arange(len(pooled.run_ids))
    plain = resample_weights(pooled, 200, seed=5)
    each = resample_weights(pooled, 200, seed=5, planted_cluster=single)
    assert np.allclose(plain[0], each[0], atol=1e-12) and np.allclose(plain[1], each[1], atol=1e-12)


def test_clustered_weights_still_form_a_distribution_and_siblings_move_together() -> None:
    pooled, parent_of = toy(tasks=3, clean=5, parents=4, per_parent=3)
    labels = parent_clusters(pooled, parent_of)
    clean, planted = resample_weights(pooled, 300, seed=2, planted_cluster=labels)
    assert np.allclose(clean.sum(axis=0), 1.0) and np.allclose(planted.sum(axis=0), 1.0)
    assert np.all(clean[pooled.planted] == 0.0) and np.all(planted[~pooled.planted] == 0.0)
    index = {run_id: i for i, run_id in enumerate(pooled.run_ids)}
    siblings = [index[f"t1-c2-p{j}"] for j in range(3)]
    assert np.array_equal(planted[siblings[0]], planted[siblings[1]])
    assert np.array_equal(planted[siblings[0]], planted[siblings[2]])
    other = index["t1-c3-p0"]
    assert not np.array_equal(planted[siblings[0]], planted[other]), (
        "different parents are drawn separately"
    )
    again = resample_weights(pooled, 300, seed=2, planted_cluster=labels)
    assert np.array_equal(again[1], planted)


def test_drawing_families_makes_a_family_level_statistic_vary_more() -> None:
    pooled, parent_of = toy(
        tasks=1, clean=12, parents=8, per_parent=4
    )  # one task: no task-level noise to hide it
    labels = parent_clusters(pooled, parent_of)
    rng = np.random.default_rng(0)
    family_value = {label: rng.normal() for label in set(labels.tolist())}
    value = np.array([family_value[label] for label in labels.tolist()])  # equal inside a family
    plain = resample_weights(pooled, 2000, seed=1)[1].T @ value
    families = resample_weights(pooled, 2000, seed=1, planted_cluster=labels)[1].T @ value
    # four runs share each value, so drawing families should double the spread (the square root of four)
    assert families.std() > 1.6 * plain.std(), (families.std(), plain.std())


def all_runs(pooled: Pooled, fail: np.ndarray) -> Replay:
    shape = pooled.weights.shape
    return Replay(
        fail=np.broadcast_to(fail, shape).copy(),
        cost=np.full(shape, 10.0),
        harm=np.zeros(shape),
        ask=np.zeros(shape, dtype=bool),
        stop=np.zeros(shape, dtype=np.int64),
        back=np.full(shape, -1, dtype=np.int64),
    )


def test_the_bootstrap_takes_the_clusters_and_a_policy_that_fails_by_family_gets_a_wider_interval() -> (
    None
):
    pooled, parent_of = toy(tasks=1, clean=12, parents=8, per_parent=4)
    labels = parent_clusters(pooled, parent_of)
    rng = np.random.default_rng(3)
    family_fails = {label: rng.random() < 0.5 for label in set(labels.tolist())}
    fails = np.array(
        [
            family_fails[label] and planted
            for label, planted in zip(labels.tolist(), pooled.planted, strict=True)
        ]
    )
    replays = {
        "fails by family": all_runs(pooled, fails),
        "never fails": all_runs(pooled, np.zeros(len(labels), dtype=bool)),
    }
    pair = [("fails by family", "never fails")]
    plain = bootstrap_differences(pooled, replays, pair, draws=600, seed=4)[pair[0]]
    families = bootstrap_differences(
        pooled, replays, pair, draws=600, seed=4, planted_cluster=labels
    )[pair[0]]
    one_each = bootstrap_differences(
        pooled, replays, pair, draws=600, seed=4, planted_cluster=np.arange(len(labels))
    )[pair[0]]
    metric = "mean failure"
    assert (
        plain[metric].estimate == families[metric].estimate
    )  # same point estimate, only the interval differs
    assert families[metric].high - families[metric].low > plain[metric].high - plain[metric].low
    assert one_each[metric].low == pytest.approx(plain[metric].low)
    assert one_each[metric].high == pytest.approx(plain[metric].high)


def test_widen_covers_both_intervals_and_keeps_the_estimate() -> None:
    registered = {
        "worst-case failure": Interval(-0.02, -0.05, 0.01),
        "cost": Interval(0.0, -1.0, 1.0),
    }
    clustered = {
        "worst-case failure": Interval(-0.02, -0.04, 0.03),
        "cost": Interval(0.0, -0.5, 0.5),
    }
    out = widen(registered, clustered)
    assert out["worst-case failure"] == Interval(-0.02, -0.05, 0.03)
    assert out["cost"] == Interval(0.0, -1.0, 1.0)
    assert widen(registered, registered) == registered
