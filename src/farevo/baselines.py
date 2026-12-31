"""The baselines of ADR 0028: simple strategies that may ask a person.

ADR 0026's simple strategies could not ask a person, while the evolved policy could, and a person is assumed to resolve most
cases they are asked about. A strategy allowed to ask closed about 60% of the gap, so the strongest simple strategy of v2 is
chosen from the same families with the asking threshold added: ``ASK_GRID`` from 0 (never ask) to 0.40 in steps of 0.02. A
strategy that asks more than the human limit allows is infeasible and is not chosen, as for any policy.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Final

from farevo.policy import Policy
from farevo.protocol import simple_candidates

ASK_GRID: Final = tuple(round(0.02 * i, 2) for i in range(21))


def with_asking(policies: Iterable[Policy], grid: Sequence[float] = ASK_GRID) -> list[Policy]:
    """Every policy once for each asking threshold in ``grid`` (the policy's own recovery and checks stay as they are)."""
    return [policy.with_(human_threshold=threshold) for policy in policies for threshold in grid]


def simple_candidates_ask(grid: Sequence[float] = ASK_GRID) -> Mapping[str, list[Policy]]:
    """The simple strategies of ADR 0026, each in every asking version."""
    return {name: with_asking(policies, grid) for name, policies in simple_candidates().items()}
