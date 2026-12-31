"""Which boundaries of a failed run a recovery may use, and which one a step maps to (protocol section 4).

A boundary ``b`` of a failed run means: restore the world as it was before step ``b``, give the agent the history it had
before that step, and run again. It *crosses* the steps ``b .. end-1`` of the failed run: the effects that going back would
silently erase. A step is *blocking* when its tool is irreversible or partially reversible (an effect outside the
simulation, such as a sent email, that restoring a checkpoint cannot really undo). A *compensatable* step would be undone by
its inverse tool first; it is counted, not blocked.

The class of each step is read from the failed run (``StepRecord.reversibility``), so nothing here calls a model or the
database. Three readings say what a boundary may be (the owner picked the first as primary, 15 Nov 2026):

* ``strict``: only boundaries that cross no blocking step of the whole failed run.
* ``permissive``: any boundary; what it erased is reported as a cost (integrity), not forbidden.
* ``pre_commit``: the failed attempt is stopped just before its first blocking step at or after the fault (an assumed
  perfect observer), so the steps from there on never ran and are not crossed. The observer itself is out of scope.

Consistency is monotone: if ``b`` crosses no blocking step then neither does any later boundary, so the usable boundaries
of a run are always a suffix of its boundaries and "the latest usable boundary at or before a step" is that step itself or
nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from far.domain.enums import ReversibilityClass

Classes = Sequence[ReversibilityClass | None]  # the class of each executed step of the failed run

BLOCKING = frozenset({ReversibilityClass.IRREVERSIBLE, ReversibilityClass.PARTIALLY_REVERSIBLE})
IRREVERSIBLE_ONLY = frozenset(
    {ReversibilityClass.IRREVERSIBLE}
)  # the narrower reading, for a sensitivity
FIXED_DEPTH = 3  # fixed_depth_rollback goes back this many steps from the end of the failed attempt

FULL_RESTART = "full_restart"
NAIVE_RETRY = "naive_retry"
FIXED_DEPTH_ROLLBACK = "fixed_depth_rollback"
ATTRIBUTION_GUIDED = "attribution_guided"
STRATEGIES = (FULL_RESTART, NAIVE_RETRY, FIXED_DEPTH_ROLLBACK, ATTRIBUTION_GUIDED)


class Reading(StrEnum):
    STRICT = "strict"  # the primary reading (owner, G5)
    PERMISSIVE = "permissive"
    PRE_COMMIT = "pre_commit"


READINGS = (Reading.STRICT, Reading.PERMISSIVE, Reading.PRE_COMMIT)


@dataclass(frozen=True)
class Crossing:
    """What going back to a boundary would erase: the effects of the failed attempt's steps from the boundary on."""

    irreversible: int = 0
    partially_reversible: int = 0
    compensatable: int = 0

    def blocked(self, blocking: frozenset[ReversibilityClass] = BLOCKING) -> bool:
        counts = {
            ReversibilityClass.IRREVERSIBLE: self.irreversible,
            ReversibilityClass.PARTIALLY_REVERSIBLE: self.partially_reversible,
        }
        return any(counts.get(c, 0) for c in blocking)


def stop_point(
    classes: Classes, fault_step: int, blocking: frozenset[ReversibilityClass] = BLOCKING
) -> int:
    """The first blocking step at or after the fault, or the run's length when there is none (pre-commit reading)."""
    for index in range(max(fault_step, 0), len(classes)):
        if classes[index] in blocking:
            return index
    return len(classes)


def attempt_length(
    classes: Classes,
    reading: Reading,
    fault_step: int,
    blocking: frozenset[ReversibilityClass] = BLOCKING,
) -> int:
    """How many steps the failed attempt ran, as the reading sees it (the pre-commit reading stops it early)."""
    if reading is Reading.PRE_COMMIT:
        return stop_point(classes, fault_step, blocking)
    return len(classes)


def last_boundary(
    classes: Classes,
    reading: Reading,
    fault_step: int,
    blocking: frozenset[ReversibilityClass] = BLOCKING,
) -> int:
    """The latest boundary the reading offers, or -1 when the run has no step. Under pre-commit it may be the stop point."""
    if not classes:
        return -1
    return min(attempt_length(classes, reading, fault_step, blocking), len(classes) - 1)


def crossing(classes: Classes, boundary: int, end: int | None = None) -> Crossing:
    """The steps ``boundary .. end-1`` of the failed run (``end`` defaults to its whole length), counted by class."""
    crossed = classes[boundary : len(classes) if end is None else end]
    return Crossing(
        irreversible=sum(1 for c in crossed if c is ReversibilityClass.IRREVERSIBLE),
        partially_reversible=sum(
            1 for c in crossed if c is ReversibilityClass.PARTIALLY_REVERSIBLE
        ),
        compensatable=sum(1 for c in crossed if c is ReversibilityClass.COMPENSATABLE),
    )


def consistent(
    classes: Classes, boundary: int, blocking: frozenset[ReversibilityClass] = BLOCKING
) -> bool:
    """True when going back to ``boundary`` erases no blocking step of the whole failed run (the integrity flag)."""
    return not crossing(classes, boundary).blocked(blocking)


def usable(
    classes: Classes,
    boundary: int,
    reading: Reading,
    fault_step: int,
    blocking: frozenset[ReversibilityClass] = BLOCKING,
) -> bool:
    """Whether the reading lets a recovery start at ``boundary``."""
    if not 0 <= boundary <= last_boundary(classes, reading, fault_step, blocking):
        return False
    if reading is Reading.PERMISSIVE:
        return True
    end = attempt_length(classes, reading, fault_step, blocking)
    return not crossing(classes, boundary, end).blocked(blocking)


def usable_boundaries(
    classes: Classes,
    reading: Reading,
    fault_step: int,
    blocking: frozenset[ReversibilityClass] = BLOCKING,
) -> list[int]:
    top = last_boundary(classes, reading, fault_step, blocking)
    return [b for b in range(top + 1) if usable(classes, b, reading, fault_step, blocking)]


def select(
    classes: Classes,
    reading: Reading,
    fault_step: int,
    step: int | None,
    blocking: frozenset[ReversibilityClass] = BLOCKING,
) -> int | None:
    """The boundary the guided strategy uses for a localiser's step: the latest usable one at or before it, else ``None``.

    ``None`` also when the localiser named no step (an unreadable reply). A step beyond the attempt maps to its last boundary.
    """
    top = last_boundary(classes, reading, fault_step, blocking)
    if step is None or top < 0:
        return None
    for boundary in range(min(max(step, 0), top), -1, -1):
        if usable(classes, boundary, reading, fault_step, blocking):
            return boundary
    return None


def strategy_boundaries(
    classes: Classes,
    reading: Reading,
    fault_step: int,
    *,
    depth: int = FIXED_DEPTH,
    blocking: frozenset[ReversibilityClass] = BLOCKING,
) -> dict[str, int | None]:
    """The boundary each strategy that needs no localiser uses, or ``None`` where the reading does not allow it.

    The attempt is the failed run as the reading sees it: under pre-commit it ends at the stop point.
    """
    length = attempt_length(classes, reading, fault_step, blocking)
    proposals = {
        FULL_RESTART: 0,
        NAIVE_RETRY: max(length - 1, 0),  # redo only the last step the attempt took
        FIXED_DEPTH_ROLLBACK: max(length - depth, 0),
    }
    return {
        name: boundary if usable(classes, boundary, reading, fault_step, blocking) else None
        for name, boundary in proposals.items()
    }
