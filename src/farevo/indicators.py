"""Comparing sets of policies: hypervolume, IGD+, and the two statistics the proposal names (rank-sum test, A12).

All objectives are minimised. A front is an array with one row per policy and one column per objective.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import stats

from farevo.simdata import Bools, Floats


def non_dominated(points: Floats) -> Bools:
    """Which rows no other row dominates (equal rows are all kept)."""
    n = len(points)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        worse = np.all(points <= points[i], axis=1) & np.any(points < points[i], axis=1)
        if worse.any():
            keep[i] = False
    return keep


def front_union(fronts: Sequence[Floats]) -> Floats:
    """The non-dominated set of all the fronts together, merged one front at a time so it stays small."""
    width = next((front.shape[1] for front in fronts if len(front)), 3)
    union = np.empty((0, width))
    for front in fronts:
        if len(front):
            merged = np.vstack([union, front])
            union = merged[non_dominated(merged)]
    return union


def normalise(front: Floats, ideal: Floats, nadir: Floats) -> Floats:
    """Objectives rescaled so that the reference front spans 0 to 1 in each (an objective that does not vary stays at 0)."""
    span = np.where(nadir > ideal, nadir - ideal, 1.0)
    return (front - ideal) / span


def reference_point(fronts: Sequence[Floats], factor: float = 1.1) -> Floats:
    """1.1 times the worst value of each objective over all the fronts that are compared."""
    stacked = np.vstack([f for f in fronts if len(f)])
    return factor * stacked.max(axis=0)


def hypervolume(front: Floats, reference: Floats) -> float:
    """The volume between the front and the reference point (larger is better)."""
    from pymoo.indicators.hv import HV  # noqa: PLC0415  (kept out of the import path of the command line)

    inside = front[np.all(front < reference, axis=1)] if len(front) else front
    if len(inside) == 0:
        return 0.0
    return float(HV(ref_point=reference)(inside))


def igd_plus(front: Floats, reference_front: Floats) -> float:
    """Inverted generational distance plus (smaller is better), on objectives scaled to 0..1 by the reference front.

    For each reference point, the distance to the nearest point of the front counting only the objectives in which the front
    point is worse; the mean over reference points. An empty front is infinitely far.
    """
    if len(front) == 0:
        return float("inf")
    ideal, nadir = reference_front.min(axis=0), reference_front.max(axis=0)
    span = np.where(nadir > ideal, nadir - ideal, 1.0)
    a, z = (front - ideal) / span, (reference_front - ideal) / span
    gap = np.maximum(
        a[None, :, :] - z[:, None, :], 0.0
    )  # [reference point, front point, objective]
    return float(np.sqrt((gap**2).sum(axis=2)).min(axis=1).mean())


def vargha_delaney_a12(x: Sequence[float], y: Sequence[float]) -> float:
    """The chance a value drawn from ``x`` is larger than one from ``y`` (ties count half): 0.5 is no difference."""
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    greater = (a[:, None] > b[None, :]).sum()
    ties = (a[:, None] == b[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(a) * len(b)))


def rank_sum_p(x: Sequence[float], y: Sequence[float]) -> float:
    """Two-sided Wilcoxon rank-sum (Mann-Whitney) p-value; 1.0 when every value is the same."""
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(a) == 0 or len(b) == 0 or np.ptp(np.concatenate([a, b])) == 0.0:
        return 1.0
    return float(stats.mannwhitneyu(a, b, alternative="two-sided", method="auto").pvalue)


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm's step-down adjustment: the smallest p is multiplied by the number of tests, the next by one fewer, and so on."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted
