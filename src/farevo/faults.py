"""Where faults are planted: study 1's five codes, at random eligible sites, without the identifier clue.

Study 1's finders (``far.faults.sites``) list every eligible site of every code. Here one site per code is drawn with a
seeded generator instead of taking the first, and the clue study 1 left behind in wrong-identifier faults (the thought
still named the original identifier while the call used another) is removed.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

from far.domain.enums import FaultCode, ReversibilityClass
from far.domain.fault import DecisionEdit, FaultSpec, failure_type_of, fault_id
from far.faults.perturb import replace_token
from far.faults.sites import Candidate, ParentRun, find_candidates

PLANNER_VERSION = "farevo-1"


def choose_sites(
    parent: ParentRun, codes: Sequence[FaultCode], per_code: int, seed: int
) -> list[Candidate]:
    """Up to ``per_code`` sites of each code, drawn at random but the same way every time for this parent."""
    found = find_candidates(parent)
    chosen: list[Candidate] = []
    seen: set[tuple[FaultCode, int]] = set()
    for code in codes:
        pool = found.get(code, [])
        rng = random.Random(f"{seed}:{parent.trajectory_id}:{code.value}")
        for candidate in rng.sample(pool, len(pool)):
            site = (code, candidate.injected_step)
            if sum(1 for c, _ in seen if c is code) >= per_code or site in seen:
                continue
            seen.add(site)
            chosen.append(candidate)
    return chosen


def remove_identifier_clue(edit: DecisionEdit, thought: str) -> tuple[DecisionEdit, dict[str, Any]]:
    """Make the thought name the wrong identifier that the planted call uses (study 1 left the right one there).

    Returns the edit (with ``thought_replacement`` set when the thought named the original) and notes for analysis.
    """
    original = edit.original_action.args
    changed = [k for k, v in edit.replacement_action.args.items() if original.get(k) != v]
    notes: dict[str, Any] = {"clue_removed": False, "thought_named_both": False}
    if len(changed) != 1:
        return edit, notes
    old, new = original.get(changed[0]), edit.replacement_action.args[changed[0]]
    if not isinstance(old, str) or not isinstance(new, str):
        return edit, notes
    rewritten = replace_token(thought, old, new)
    if rewritten == thought:
        return edit, notes  # the thought never named the original, so there is no clue to remove
    notes = {
        "clue_removed": True,
        "thought_named_both": replace_token(thought, new, old) != thought,
    }
    return edit.model_copy(update={"thought_replacement": rewritten}), notes


def fault_spec(parent: ParentRun, candidate: Candidate) -> tuple[FaultSpec, dict[str, Any]]:
    """The stored ground truth for one planted fault, plus planner notes."""
    step = parent.steps[candidate.injected_step]
    edit = candidate.edit
    notes: dict[str, Any] = {}
    if candidate.code is FaultCode.T1 and isinstance(edit, DecisionEdit):
        edit, notes = remove_identifier_clue(edit, step.thought)
    spec = FaultSpec(
        id=fault_id(parent.trajectory_id, candidate.injected_step, candidate.code),
        code=candidate.code,
        failure_type=failure_type_of(candidate.code),
        parent_trajectory_id=parent.trajectory_id,
        task_id=parent.task.id,
        task_version=parent.task_version,
        injected_step=candidate.injected_step,
        edit=edit,
        reversibility_at_step=candidate.class_at_step,
        irreversible_after_step=any(
            s.reversibility is ReversibilityClass.IRREVERSIBLE
            for s in parent.steps[candidate.injected_step :]
        ),
        subtlety=candidate.subtlety,
        prescreen=candidate.prescreen,
        first_use_step=candidate.first_use_step,
        class_at_first_use=candidate.class_at_first_use,
        planner_version=PLANNER_VERSION,
        description=candidate.description,
    )
    return spec, notes
