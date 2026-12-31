"""Synthetic step tables with a known signal, so the risk model can be tested without running an agent.

Each task has ``parents`` clean successful runs of ``length`` steps. Every parent has one planted run: it copies the
parent's steps up to a random step ``k``, which is the mistake, and carries on with fresh values. The one informative
feature ``x`` is noise everywhere except at the mistake, where its mean is ``signal`` higher.
"""

from __future__ import annotations

import random

from farevo.steptable import StepRow, StepTable

NAMES = ("step", "budget_used", "steps_left", "x")
CODES = ("R1", "T1", "P1", "M1")


def synthetic_row(
    run_id: str,
    task: str,
    kind: str,
    *,
    parent: str = "",
    code: str = "",
    step: int,
    length: int,
    x: float,
    own: bool = True,
    mistake: bool = False,
    post: bool = False,
    success: bool = True,
    rule: bool = False,
    reread: bool = False,
    cls: str = "C",
    has_action: bool = True,
    features: tuple[float, ...] | None = None,
) -> StepRow:
    return StepRow(
        run_id=run_id,
        task_id=task,
        kind=kind,
        parent_run_id=parent,
        fault_code=code,
        step=step,
        own=own,
        has_action=has_action,
        action_class=cls,
        mistake=mistake,
        post_mistake=post,
        run_success=success,
        run_steps=length,
        rule_alarm=rule,
        rule_reasons="unsupported_id" if rule else "",
        reread_alarm=reread,
        reread_calls=3,
        reread_changed=int(reread),
        features=features or (float(step), step / length, float(length - step), x),
    )


def synthetic_table(
    *, tasks: int = 8, parents: int = 12, length: int = 14, signal: float = 2.5, seed: int = 1
) -> StepTable:
    rng = random.Random(seed)
    rows: list[StepRow] = []
    for t in range(tasks):
        task = f"task{t}"
        for p in range(parents):
            parent = f"{task}-clean{p}"
            xs = [rng.gauss(0, 1) for _ in range(length)]
            rows += [
                synthetic_row(parent, task, "clean", step=s, length=length, x=xs[s])
                for s in range(length)
            ]
            k = rng.randrange(2, length - 2)
            code = rng.choice(CODES)
            planted = f"{task}-fault{p}"
            for s in range(length):
                if s < k:  # a copy of the parent's step
                    rows.append(
                        synthetic_row(
                            planted,
                            task,
                            "fault",
                            parent=parent,
                            code=code,
                            step=s,
                            length=length,
                            x=xs[s],
                            own=False,
                            success=False,
                        )
                    )
                else:
                    x = rng.gauss(signal, 1) if s == k else rng.gauss(0, 1)
                    rows.append(
                        synthetic_row(
                            planted,
                            task,
                            "fault",
                            parent=parent,
                            code=code,
                            step=s,
                            length=length,
                            x=x,
                            mistake=s == k,
                            post=s > k,
                            success=False,
                        )
                    )
    return StepTable(tuple(rows), NAMES)
