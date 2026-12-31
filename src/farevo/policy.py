"""A policy: the 15 genes of the proposal's chromosome, and the simple strategies written as settings of the same genes.

Genes 1 to 5 choose the check run before an action of class R, C, K, P or I. Genes 6 to 10 are the risk each class needs
before its check runs. Gene 11 weights cost against the chance of rescue when choosing how far back to resume; gene 12
is the chance of rescue below which a person is asked; gene 13 refreshes the agent's memory before resuming; gene 14
says where the estimate of the mistake step comes from; gene 15 says what to do if the resumed run fails too.

Nothing here knows about data or simulation, so the dashboard and the report can use it as it is.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from itertools import product
from typing import Any, Final

from farevo.checks import CheckKind

CLASSES: Final = ("R", "C", "K", "P", "I")
CLASS_WORDS: Final[Mapping[str, str]] = {
    "R": "reads",
    "C": "writes that a snapshot can undo",
    "K": "writes that a counter-action can undo",
    "P": "actions that leave a trace",
    "I": "actions that cannot be undone",
}
CHECK_ORDER: Final = (CheckKind.NONE, CheckKind.RULE, CheckKind.REREAD, CheckKind.MODEL)
CHECK_WORDS: Final[Mapping[CheckKind, str]] = {
    CheckKind.NONE: "no check",
    CheckKind.RULE: "a rule check",
    CheckKind.REREAD: "a re-read check",
    CheckKind.MODEL: "a second-model check",
}


class Estimator(IntEnum):
    """Where the recovery rule gets its estimate of the mistake step."""

    RISK = 0  # the risk model's scores, normalised over the steps taken
    JUDGE = 1  # an LLM judge that names one step
    BOTH = 2  # an equal mix of the two


class Fallback(IntEnum):
    """What to do when the resumed run fails as well."""

    STOP = 0
    RESTART = 1  # start the task again from the beginning, if no permanent action forbids it
    BACK = 2  # resume again, half way further back


ESTIMATOR_WORDS: Final[Mapping[Estimator, str]] = {
    Estimator.RISK: "the risk model",
    Estimator.JUDGE: "an LLM judge",
    Estimator.BOTH: "the risk model and an LLM judge together",
}
FALLBACK_WORDS: Final[Mapping[Fallback, str]] = {
    Fallback.STOP: "stop",
    Fallback.RESTART: "start again from the beginning if that is allowed",
    Fallback.BACK: "go half way further back",
}
GENE_NAMES: Final = (
    *(f"check_{c}" for c in CLASSES),
    *(f"risk_{c}" for c in CLASSES),
    "cost_weight",
    "human_threshold",
    "refresh",
    "estimator",
    "fallback",
)
N_GENES: Final = len(GENE_NAMES)


@dataclass(frozen=True)
class Policy:
    """One chromosome. The two ``oracle`` flags are upper bounds for comparison, never part of a chromosome."""

    checks: tuple[CheckKind, ...] = (CheckKind.NONE,) * 5
    risks: tuple[float, ...] = (1.0,) * 5  # the risk an action needs before its check runs
    cost_weight: float = 0.0  # lambda
    human_threshold: float = 0.0  # theta
    refresh: bool = False
    estimator: Estimator = Estimator.RISK
    fallback: Fallback = Fallback.STOP
    oracle_alarm: bool = False  # stop exactly at the mistake and never otherwise
    oracle_estimate: bool = False  # know the mistake step when recovering

    def __post_init__(self) -> None:
        if len(self.checks) != 5 or len(self.risks) != 5:
            raise ValueError(
                "a policy has one check and one risk threshold for each of the 5 action classes"
            )
        for name, value in (
            *zip(GENE_NAMES[5:10], self.risks, strict=True),
            ("cost_weight", self.cost_weight),
            ("human_threshold", self.human_threshold),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, not {value}")

    # -- the vector form, in the proposal's gene order ----------------------------------------------------------
    def genes(self) -> list[float]:
        return [
            *(float(CHECK_ORDER.index(c)) for c in self.checks),
            *self.risks,
            self.cost_weight,
            self.human_threshold,
            float(self.refresh),
            float(self.estimator),
            float(self.fallback),
        ]

    @classmethod
    def from_genes(cls, genes: Sequence[float]) -> Policy:
        if len(genes) != N_GENES:
            raise ValueError(f"expected {N_GENES} genes, got {len(genes)}")
        return cls(
            checks=tuple(CHECK_ORDER[int(g)] for g in genes[:5]),
            risks=tuple(float(g) for g in genes[5:10]),
            cost_weight=float(genes[10]),
            human_threshold=float(genes[11]),
            refresh=bool(int(genes[12])),
            estimator=Estimator(int(genes[13])),
            fallback=Fallback(int(genes[14])),
        )

    # -- the dictionary form pymoo uses for mixed variables -------------------------------------------------------
    def to_variables(self) -> dict[str, Any]:
        return dict(zip(GENE_NAMES, self.genes(), strict=True))

    @classmethod
    def from_variables(cls, variables: Mapping[str, Any]) -> Policy:
        return cls.from_genes([float(variables[name]) for name in GENE_NAMES])

    def label(self) -> str:
        """A short code for tables: the five checks, then the recovery settings."""
        short = {
            CheckKind.NONE: "-",
            CheckKind.RULE: "u",
            CheckKind.REREAD: "r",
            CheckKind.MODEL: "m",
        }
        checks = "".join(short[c] for c in self.checks)
        return (
            f"{checks} | lambda {self.cost_weight:.2f} theta {self.human_threshold:.2f} "
            f"{'refresh' if self.refresh else 'no refresh'} {ESTIMATOR_WORDS[self.estimator]} "
            f"{FALLBACK_WORDS[self.fallback]}"
        )

    def describe(self) -> list[str]:
        """The policy in plain words, one line each, as the dashboard shows it."""
        lines: list[str] = []
        for cls_name, check, risk in zip(CLASSES, self.checks, self.risks, strict=True):
            words = CLASS_WORDS[cls_name]
            if check is CheckKind.NONE:
                lines.append(f"Before {words}: no check.")
            elif risk <= 0.0:
                lines.append(f"Before {words}: {CHECK_WORDS[check]}, every time.")
            else:
                lines.append(
                    f"Before {words}: {CHECK_WORDS[check]} when the risk is at least {risk:.2f}."
                )
        lines.append(
            f"After a stop or a failure: go back to the best allowed step, using {ESTIMATOR_WORDS[self.estimator]} "
            f"to say where the mistake was (cost weight {self.cost_weight:.2f}), "
            f"{'refresh' if self.refresh else 'do not refresh'} the agent's memory first."
        )
        if self.human_threshold > 0:
            lines.append(
                f"Ask a person when the chance of rescue is below {self.human_threshold:.2f}."
            )
        else:
            lines.append("Never ask a person.")
        lines.append(f"If the resumed run fails too: {FALLBACK_WORDS[self.fallback]}.")
        return lines

    def with_(self, **changes: Any) -> Policy:
        return replace(self, **changes)


# -- bounds, for the search ------------------------------------------------------------------------------------------
N_CHECK_CHOICES: Final = len(CHECK_ORDER)  # 4
N_ESTIMATORS: Final = len(Estimator)  # 3
N_FALLBACKS: Final = len(Fallback)  # 3
REAL_GENES: Final = (*GENE_NAMES[5:10], "cost_weight", "human_threshold")  # the 7 real genes
CATEGORICAL_GENES: Final = (
    *GENE_NAMES[:5],
    "refresh",
    "estimator",
    "fallback",
)  # the 8 categorical genes


# -- the simple strategies, as settings of the same chromosome --------------------------------------------------
ALL_NONE: Final = (CheckKind.NONE,) * 5


def _on_permanent(kind: CheckKind) -> tuple[CheckKind, ...]:
    return (CheckKind.NONE, CheckKind.NONE, CheckKind.NONE, kind, kind)


RESTART: Final = Policy(cost_weight=0.0)  # always the earliest step a permanent action allows
JUDGE_ROLLBACK: Final = Policy(
    cost_weight=0.05, estimator=Estimator.JUDGE
)  # study 1's guided rollback
SECOND_ON_PERMANENT: Final = Policy(
    checks=_on_permanent(CheckKind.MODEL),
    risks=(1.0, 1.0, 1.0, 0.0, 0.0),
    cost_weight=0.05,
    estimator=Estimator.JUDGE,
)
ORACLE_ROLLBACK: Final = Policy(cost_weight=0.05, estimator=Estimator.JUDGE, oracle_estimate=True)
ORACLE_ALL: Final = Policy(
    cost_weight=0.05, estimator=Estimator.JUDGE, oracle_alarm=True, oracle_estimate=True
)

NAMED_STRATEGIES: Final[Mapping[str, Policy]] = {
    "restart": RESTART,
    "judge rollback": JUDGE_ROLLBACK,
    "second model before permanent actions": SECOND_ON_PERMANENT,
}
UPPER_BOUNDS: Final[Mapping[str, Policy]] = {
    "oracle rollback (knows the mistake step)": ORACLE_ROLLBACK,
    "oracle checks and rollback (stops at the mistake)": ORACLE_ALL,
}


def recovery_only_grid() -> list[Policy]:
    """The recovery rule with no checks: every setting of genes 11 to 15 on a coarse grid (90 policies)."""
    grid: list[Policy] = []
    for weight, estimator, refresh, fallback in product(
        (0.0, 0.1, 0.2, 0.4, 0.7), Estimator, (False, True), Fallback
    ):
        grid.append(
            Policy(cost_weight=weight, estimator=estimator, refresh=refresh, fallback=fallback)
        )
    return grid


def fixed_policy_grid() -> list[Policy]:
    """The family 'best fixed policy' is chosen from: one check kind on permanent actions (and optionally on every
    class), one risk level for it, and one of four recovery settings. 128 policies."""
    recoveries: tuple[dict[str, Any], ...] = (
        {"cost_weight": 0.0, "estimator": Estimator.RISK},  # restart
        {"cost_weight": 0.05, "estimator": Estimator.JUDGE},  # judge rollback
        {"cost_weight": 0.1, "estimator": Estimator.RISK, "refresh": True},
        {"cost_weight": 0.1, "estimator": Estimator.BOTH, "refresh": True},
    )
    grid: list[Policy] = []
    for kind, everywhere, level, recovery in product(
        CHECK_ORDER, (False, True), (0.0, 0.1, 0.2, 0.4), recoveries
    ):
        checks = (kind,) * 5 if everywhere else _on_permanent(kind)
        grid.append(Policy(checks=checks, risks=(level,) * 5, **recovery))
    return grid


def check_assignments(risk: float = 0.0) -> list[Policy]:
    """All 4**5 = 1,024 ways to assign a check to each class, thresholds fixed, recovery as judge rollback."""
    return [
        Policy(checks=assignment, risks=(risk,) * 5, cost_weight=0.05, estimator=Estimator.JUDGE)
        for assignment in product(CHECK_ORDER, repeat=5)
    ]


def seed_policies() -> list[Policy]:
    """The simple strategies that start the first population, so a search begins no worse than current practice."""
    return [*NAMED_STRATEGIES.values()]
