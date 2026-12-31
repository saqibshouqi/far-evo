"""Searching the space of policies: NSGA-II, and the searches it is compared with.

Every search is given the same things: an :class:`Evaluator` (one world of futures, and a count of the evaluations spent),
a :class:`GeneSpace` (which genes may change and the values they may take) and a budget of evaluations. Every search
returns the **non-dominated feasible set of everything it evaluated**, so what is compared is what a search found, not
how it keeps its population. A policy is feasible when its mean human requests stay within the limit.

NSGA-II is pymoo's, with the operators the proposal names: binary tournament on constraint violation, then rank, then
crowding distance; simulated binary crossover and polynomial mutation for the real genes; uniform crossover and random reset
for the categorical ones; about one gene mutated per child; generational, with elitism.

ADR 0028 adds a second suite of five objectives (the three above, the failure rate of the worst task and the number of
checks) and four newer algorithms from pymoo (NSGA-III, SMS-EMOA, MOEA/D and AGE-MOEA-II). They share one **random-key
encoding**: a policy is a vector in [0, 1]^n whose categorical genes pick a choice by the interval their key falls in, so
every algorithm can use its own operators unchanged. NSGA-II on the same encoding is the control that separates the effect
of the encoding from the effect of the algorithm.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.nsga2 import NSGA2, binary_tournament
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.core.mixed import (
    MixedVariableDuplicateElimination,
    MixedVariableMating,
    MixedVariableSampling,
)
from pymoo.core.problem import Problem
from pymoo.core.variable import Choice, Real
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.crossover.ux import UniformCrossover
from pymoo.operators.mutation.pm import PM
from pymoo.operators.mutation.rm import ChoiceRandomMutation
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions

from farevo.futures import World
from farevo.policy import (
    CATEGORICAL_GENES,
    GENE_NAMES,
    N_CHECK_CHOICES,
    N_ESTIMATORS,
    N_FALLBACKS,
    Policy,
    seed_policies,
)
from farevo.sim import Score, SimSettings, score
from farevo.simdata import Floats

OBJECTIVES = ("worst-case failure rate", "cost", "harm")
OBJECTIVES_V2 = (*OBJECTIVES, "failure rate of the worst task", "number of checks")
FEASIBLE = 1e-12  # a policy whose human requests exceed the limit by more than this is infeasible
Objectives = tuple[float, ...]
SCALE_FLOOR = {"v1": 1e-3, "v2": 1e-3}
Trace = list[
    tuple[int, list[list[float]]]
]  # (evaluations spent, the non-dominated set at that point)


# -- evaluating ---------------------------------------------------------------------------------------------------------
@dataclass
class Evaluator:
    """Scores policies on one world and counts how many it has scored.

    ``objective="mean"`` swaps the worst-case failure rate for the mean failure rate: the ablation that asks whether
    worst-case control matters.
    """

    world: World
    settings: SimSettings = field(default_factory=SimSettings)
    objective: str = "cvar"
    evaluations: int = 0
    suite: str = "v1"  # "v1": ADR 0026's three objectives; "v2": ADR 0028's five

    def __post_init__(self) -> None:
        if self.objective not in ("cvar", "mean"):
            raise ValueError("objective is 'cvar' or 'mean'")
        if self.suite not in ("v1", "v2"):
            raise ValueError("suite is 'v1' or 'v2'")

    @property
    def n_obj(self) -> int:
        return 5 if self.suite == "v2" else 3

    @property
    def scale_floor(self) -> Floats:
        """The smallest value a scalarised search divides an objective by (the number of checks may be 0)."""
        floor = np.full(self.n_obj, SCALE_FLOOR[self.suite])
        if self.suite == "v2":
            floor[4] = 1.0
        return floor

    def full(self, policy: Policy) -> Score:
        return score(policy, self.world, self.settings)

    def __call__(self, policy: Policy) -> tuple[Objectives, float]:
        """The objectives, and by how much the human limit is exceeded (0 when it is kept)."""
        self.evaluations += 1
        s = self.full(policy)
        first = s.mean_fail if self.objective == "mean" else s.cvar_fail
        violation = max(0.0, s.mean_ask - self.settings.human_limit)
        if self.suite == "v2":
            return (
                first,
                s.mean_cost,
                s.mean_harm,
                s.worst_task_fail,
                float(s.n_checks),
            ), violation
        return (first, s.mean_cost, s.mean_harm), violation


# -- the space ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GeneSpace:
    """The genes a search may change and the values they may take; the others keep the value ``base`` has."""

    base: Policy = field(default_factory=Policy)
    free: tuple[str, ...] = GENE_NAMES
    checks: tuple[int, ...] = tuple(range(N_CHECK_CHOICES))
    estimators: tuple[int, ...] = tuple(range(N_ESTIMATORS))
    fallbacks: tuple[int, ...] = tuple(range(N_FALLBACKS))

    def options(self, gene: str) -> tuple[int, ...]:
        if gene.startswith("check_"):
            return self.checks
        return {"refresh": (0, 1), "estimator": self.estimators, "fallback": self.fallbacks}[gene]

    def _genes(self, policy: Policy) -> dict[str, float]:
        return dict(zip(GENE_NAMES, policy.genes(), strict=True))

    def make(self, values: Mapping[str, float]) -> Policy:
        """The policy with ``values`` for the free genes and the base policy's for the others."""
        genes = self._genes(self.base)
        for name in self.free:
            genes[name] = float(values[name])
        return Policy.from_genes([genes[name] for name in GENE_NAMES])

    def sample(self, rng: Any) -> Policy:
        """A random policy. Real genes are drawn as the square of a uniform number: denser near 0, where the risk scores,
        the cost weight and the human threshold that matter are. Every search starts from the same kind of draw."""
        values: dict[str, float] = {}
        for name in self.free:
            if name in CATEGORICAL_GENES:
                values[name] = float(rng.choice(self.options(name)))
            else:
                values[name] = float(rng.random()) ** 2
        return self.make(values)

    def mutate(self, policy: Policy, rng: Any, scale: float = 0.15) -> Policy:
        """Change one free gene: a categorical one to another allowed value, a real one by a clipped normal step."""
        genes = self._genes(policy)
        name = str(rng.choice(self.free))
        if name in CATEGORICAL_GENES:
            others = [v for v in self.options(name) if v != int(genes[name])]
            if others:
                genes[name] = float(rng.choice(others))
        else:
            genes[name] = float(np.clip(genes[name] + rng.normal(0.0, scale), 0.0, 1.0))
        return Policy.from_genes([genes[n] for n in GENE_NAMES])

    def allows(self, policy: Policy) -> bool:
        """Whether the policy lies in this space (so it may start a search here)."""
        genes, pinned = self._genes(policy), self._genes(self.base)
        if any(int(genes[name]) not in self.options(name) for name in CATEGORICAL_GENES):
            return False
        return all(genes[n] == pinned[n] for n in GENE_NAMES if n not in self.free)


# -- Pareto bookkeeping -------------------------------------------------------------------------------------------------
class Archive:
    """The non-dominated feasible policies seen so far, with the evaluation count at which each was found."""

    def __init__(self, n_obj: int = 3) -> None:
        self.policies: list[Policy] = []
        self.found_at: list[int] = []
        self._points = np.empty((0, n_obj))

    def add(self, policy: Policy, objectives: Objectives, violation: float, at: int) -> bool:
        if violation > FEASIBLE:
            return False
        point = np.asarray(objectives, dtype=float)
        if len(self.policies):
            if np.any(
                np.all(self._points <= point, axis=1)
            ):  # something as good in every objective
                return False
            keep = ~np.all(point <= self._points, axis=1)
            self.policies = [p for p, k in zip(self.policies, keep, strict=True) if k]
            self.found_at = [a for a, k in zip(self.found_at, keep, strict=True) if k]
            self._points = self._points[keep]
        self.policies.append(policy)
        self.found_at.append(at)
        self._points = np.vstack([self._points, point])
        return True

    def matrix(self) -> Floats:
        return self._points.copy()

    def snapshot(self) -> list[list[float]]:
        return self._points.tolist()


@dataclass
class SearchResult:
    """What a search found: its non-dominated set, and how that set grew with the evaluations spent."""

    name: str
    policies: list[Policy]
    objectives: Floats
    evaluations: int
    trace: Trace

    def genes(self) -> list[list[float]]:
        return [p.genes() for p in self.policies]


class _Budget:
    """Evaluates, keeps the archive, and takes a snapshot of the archive every ``every`` evaluations."""

    def __init__(self, evaluator: Evaluator, every: int = 500, limit: int | None = None) -> None:
        self.evaluator, self.every, self.limit = evaluator, every, limit
        self.archive = Archive(evaluator.n_obj)
        self.trace: Trace = []
        self.start = evaluator.evaluations

    @property
    def spent(self) -> int:
        return self.evaluator.evaluations - self.start

    def __call__(self, policy: Policy) -> tuple[Objectives, float]:
        objectives, violation = self.evaluator(policy)
        if (
            self.limit is None or self.spent <= self.limit
        ):  # NSGA-II finishes its last generation; the extra is not counted
            self.archive.add(policy, objectives, violation, self.spent)
        if self.spent % self.every == 0 and (self.limit is None or self.spent <= self.limit):
            self.trace.append((self.spent, self.archive.snapshot()))
        return objectives, violation

    def result(self, name: str) -> SearchResult:
        counted = self.spent if self.limit is None else min(self.spent, self.limit)
        if not self.trace or self.trace[-1][0] != counted:
            self.trace.append((counted, self.archive.snapshot()))
        return SearchResult(
            name, list(self.archive.policies), self.archive.matrix(), counted, self.trace
        )


def _seeds(space: GeneSpace) -> list[Policy]:
    """The simple strategies that fit the space (and the space's own base policy), so a search starts no worse than
    current practice or than the policy it was told to improve."""
    unique: dict[tuple[float, ...], Policy] = {}
    for policy in (*seed_policies(), space.base):
        if space.allows(policy):
            unique.setdefault(tuple(policy.genes()), policy)
    return list(unique.values())


# -- random search ---------------------------------------------------------------------------------------------------
def random_search(
    evaluator: Evaluator, space: GeneSpace, evaluations: int, seed: int, *, every: int = 500
) -> SearchResult:
    rng = np.random.default_rng(seed)
    budget = _Budget(evaluator, every)
    for policy in _seeds(space):
        if budget.spent < evaluations:
            budget(policy)
    while budget.spent < evaluations:
        budget(space.sample(rng))
    return budget.result("random search")


# -- scalarised searches ----------------------------------------------------------------------------------------------
@dataclass
class _Scalarisation:
    """A weighted sum of the objectives, each divided by the first seed's value so they are comparable."""

    weights: Floats
    scale: Floats

    def __call__(self, objectives: Objectives, violation: float) -> float:
        value = float((self.weights * np.asarray(objectives) / self.scale).sum())
        return value + 1000.0 * violation  # a policy over the human limit never beats one within it


def _start_of_restart(seeds: Sequence[Policy], restart: int, space: GeneSpace, rng: Any) -> Policy:
    return seeds[restart] if restart < len(seeds) else space.sample(rng)


def hill_climbing(
    evaluator: Evaluator,
    space: GeneSpace,
    evaluations: int,
    seed: int,
    *,
    patience: int = 120,
    every: int = 500,
) -> SearchResult:
    """Multi-start first-improvement hill climbing on a weighted sum of the objectives with random weights."""
    rng = np.random.default_rng(seed)
    budget = _Budget(evaluator, every)
    seeds = _seeds(space)
    scale: Floats | None = None
    restart = 0
    while budget.spent < evaluations:
        current = _start_of_restart(seeds, restart, space, rng)
        restart += 1
        objectives, violation = budget(current)
        if scale is None:
            scale = np.maximum(np.asarray(objectives, dtype=float), evaluator.scale_floor)
        scalar = _Scalarisation(rng.dirichlet(np.ones(evaluator.n_obj)), scale)
        value, stale = scalar(objectives, violation), 0
        while stale < patience and budget.spent < evaluations:
            candidate = space.mutate(current, rng)
            cand_obj, cand_viol = budget(candidate)
            cand_value = scalar(cand_obj, cand_viol)
            if cand_value < value - 1e-12:
                current, value, stale = candidate, cand_value, 0
            else:
                stale += 1
    return budget.result("hill climbing")


REAL_GRID = tuple(float(x) for x in np.linspace(0.0, 1.0, 9))


def greedy_search(
    evaluator: Evaluator, space: GeneSpace, evaluations: int, seed: int, *, every: int = 500
) -> SearchResult:
    """One gene at a time. From each start, with random weights on the objectives, each gene in turn is set to its best
    value given the others, and the sweeps go on until nothing improves. It never changes two genes together, which is
    what the proposal wants to test."""
    rng = np.random.default_rng(seed)
    budget = _Budget(evaluator, every)
    seeds = _seeds(space)
    scale: Floats | None = None
    restart = 0
    while budget.spent < evaluations:
        current = _start_of_restart(seeds, restart, space, rng)
        restart += 1
        objectives, violation = budget(current)
        if scale is None:
            scale = np.maximum(np.asarray(objectives, dtype=float), evaluator.scale_floor)
        scalar = _Scalarisation(rng.dirichlet(np.ones(evaluator.n_obj)), scale)
        value = scalar(objectives, violation)
        improved = True
        while improved and budget.spent < evaluations:
            improved = False
            for name in (str(n) for n in rng.permutation(list(space.free))):
                genes = dict(zip(GENE_NAMES, current.genes(), strict=True))
                values = (
                    [float(v) for v in space.options(name)]
                    if name in CATEGORICAL_GENES
                    else list(REAL_GRID)
                )
                best_value, best_policy = value, current
                for v in values:
                    if budget.spent >= evaluations:
                        break
                    if v == genes[name]:
                        continue
                    trial = {**genes, name: v}
                    candidate = Policy.from_genes([trial[n] for n in GENE_NAMES])
                    cand_obj, cand_viol = budget(candidate)
                    cand_value = scalar(cand_obj, cand_viol)
                    if cand_value < best_value - 1e-12:
                        best_value, best_policy = cand_value, candidate
                if best_policy is not current:
                    current, value, improved = best_policy, best_value, True
    return budget.result("greedy one gene at a time")


def evaluate_all(
    evaluator: Evaluator, policies: Sequence[Policy], name: str = "all check assignments"
) -> SearchResult:
    """Every policy of a fixed list, once (the 4^5 check assignments of the proposal)."""
    budget = _Budget(evaluator, every=256)
    for policy in policies:
        budget(policy)
    return budget.result(name)


# -- NSGA-II ------------------------------------------------------------------------------------------------------------
class _PolicyProblem(Problem):  # type: ignore[misc]
    def __init__(self, space: GeneSpace, budget: _Budget) -> None:
        variables: dict[str, Any] = {}
        for name in space.free:
            if name in CATEGORICAL_GENES:
                variables[name] = Choice(options=list(space.options(name)))
            else:
                variables[name] = Real(bounds=(0.0, 1.0))
        super().__init__(vars=variables, n_obj=budget.evaluator.n_obj, n_ieq_constr=1)
        self.space, self.budget = space, budget

    def _evaluate(self, X: Any, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        F = np.empty((len(X), self.n_obj))
        G = np.empty((len(X), 1))
        for i, x in enumerate(X):
            policy = self.space.make({k: float(v) for k, v in x.items()})
            objectives, violation = self.budget(policy)
            F[i], G[i, 0] = objectives, violation
        out["F"], out["G"] = F, G


class _SeededSampling(MixedVariableSampling):  # type: ignore[misc]
    """The first population: the simple strategies that fit the space, then random policies from ``GeneSpace.sample``."""

    def __init__(self, space: GeneSpace) -> None:
        super().__init__()
        self.space = space

    def _do(
        self, problem: Problem, n_samples: int, random_state: Any = None, **kwargs: Any
    ) -> list[dict[str, Any]]:
        policies = _seeds(self.space)[:n_samples]
        while len(policies) < n_samples:
            policies.append(self.space.sample(random_state))
        out: list[dict[str, Any]] = []
        for policy in policies:
            genes = dict(zip(GENE_NAMES, policy.genes(), strict=True))
            out.append(
                {
                    name: int(genes[name]) if name in CATEGORICAL_GENES else float(genes[name])
                    for name in self.space.free
                }
            )
        return out


@dataclass(frozen=True)
class NsgaSettings:
    """The settings Optuna tunes (population size, crossover and mutation probability) and the operators' fixed ones."""

    pop_size: int = 100
    crossover_prob: float = 0.9
    gene_mutation_prob: float = 1.0 / 15.0  # about one gene of the fifteen per child
    sbx_eta: float = 15.0
    pm_eta: float = 20.0


def nsga2(
    evaluator: Evaluator,
    space: GeneSpace,
    evaluations: int,
    seed: int,
    settings: NsgaSettings | None = None,
    *,
    every: int = 500,
) -> SearchResult:
    settings = settings or NsgaSettings()
    budget = _Budget(evaluator, every, limit=evaluations)
    problem = _PolicyProblem(space, budget)
    algorithm = NSGA2(
        pop_size=settings.pop_size,
        sampling=_SeededSampling(space),
        mating=MixedVariableMating(
            selection=TournamentSelection(func_comp=binary_tournament),
            crossover={
                Real: SBX(prob=settings.crossover_prob, eta=settings.sbx_eta),
                Choice: UniformCrossover(prob=settings.crossover_prob),
            },
            mutation={
                Real: PM(prob=1.0, prob_var=settings.gene_mutation_prob, eta=settings.pm_eta),
                Choice: ChoiceRandomMutation(prob=1.0, prob_var=settings.gene_mutation_prob),
            },
            eliminate_duplicates=MixedVariableDuplicateElimination(),
        ),
        eliminate_duplicates=MixedVariableDuplicateElimination(),
    )
    minimize(problem, algorithm, ("n_eval", evaluations), seed=seed, verbose=False)
    return budget.result("NSGA-II")


# -- the newer algorithms, on the random-key encoding ---------------------------------------------------------------------
PENALTY = 100.0  # MOEA/D has no constraint handling: a policy over the human limit is made worse by this times the excess


def _encode(space: GeneSpace, policy: Policy) -> np.ndarray[Any, np.dtype[np.float64]]:
    """A policy as a key in [0, 1] for each free gene: a choice sits in the middle of its interval."""
    genes = space._genes(policy)
    keys = []
    for name in space.free:
        if name in CATEGORICAL_GENES:
            options = space.options(name)
            keys.append((options.index(int(genes[name])) + 0.5) / len(options))
        else:
            keys.append(genes[name])
    return np.asarray(keys, dtype=np.float64)


def _decode(space: GeneSpace, keys: Any) -> Policy:
    values: dict[str, float] = {}
    for name, key in zip(space.free, keys, strict=True):
        if name in CATEGORICAL_GENES:
            options = space.options(name)
            values[name] = float(options[min(len(options) - 1, int(float(key) * len(options)))])
        else:
            values[name] = float(key)
    return space.make(values)


class _KeyProblem(Problem):  # type: ignore[misc]
    def __init__(self, space: GeneSpace, budget: _Budget, *, penalise: bool) -> None:
        super().__init__(
            n_var=len(space.free),
            n_obj=budget.evaluator.n_obj,
            n_ieq_constr=0 if penalise else 1,
            xl=0.0,
            xu=1.0,
        )
        self.space, self.budget, self.penalise = space, budget, penalise

    def _evaluate(self, X: Any, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        F = np.empty((len(X), self.n_obj))
        G = np.empty((len(X), 1))
        for i, keys in enumerate(X):
            objectives, violation = self.budget(_decode(self.space, keys))
            F[i] = np.asarray(objectives) + (PENALTY * violation if self.penalise else 0.0)
            G[i, 0] = violation
        out["F"] = F
        if not self.penalise:
            out["G"] = G


def _first_population(
    space: GeneSpace, size: int, seed: int
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """The simple strategies that fit the space, then random policies: the first population of every algorithm."""
    rng = np.random.default_rng(seed)
    policies = _seeds(space)[:size]
    while len(policies) < size:
        policies.append(space.sample(rng))
    return np.vstack([_encode(space, p) for p in policies])


@dataclass(frozen=True)
class KeySettings:
    """The operators every random-key algorithm uses, the same for all of them (none is tuned)."""

    pop_size: int = 100
    crossover_prob: float = 0.9
    sbx_eta: float = 15.0
    pm_eta: float = 20.0
    gene_mutation_prob: float = 1.0 / 15.0
    partitions: int = 5  # reference directions: 126 for five objectives, 91 for three with 12


def reference_directions(n_obj: int, partitions: int | None = None) -> Any:
    return get_reference_directions(
        "das-dennis", n_obj, n_partitions=partitions or (12 if n_obj == 3 else 5)
    )


def _key_search(
    name: str,
    make: Callable[[KeySettings, Any, np.ndarray[Any, np.dtype[np.float64]]], Any],
    evaluator: Evaluator,
    space: GeneSpace,
    evaluations: int,
    seed: int,
    settings: KeySettings | None,
    every: int,
    *,
    penalise: bool = False,
) -> SearchResult:
    settings = settings or KeySettings()
    budget = _Budget(evaluator, every, limit=evaluations)
    problem = _KeyProblem(space, budget, penalise=penalise)
    directions = reference_directions(
        evaluator.n_obj, settings.partitions if evaluator.n_obj != 3 else 12
    )
    size = len(directions) if name in ("NSGA-III", "MOEA/D") else settings.pop_size
    first = _first_population(space, size, seed)
    algorithm = make(settings, directions, first)
    minimize(problem, algorithm, ("n_eval", evaluations), seed=seed, verbose=False)
    return budget.result(name)


def _operators(settings: KeySettings) -> dict[str, Any]:
    return {
        "crossover": SBX(prob=settings.crossover_prob, eta=settings.sbx_eta),
        "mutation": PM(prob=1.0, prob_var=settings.gene_mutation_prob, eta=settings.pm_eta),
    }


def nsga2_keys(
    evaluator: Evaluator,
    space: GeneSpace,
    evaluations: int,
    seed: int,
    settings: KeySettings | None = None,
    *,
    every: int = 500,
) -> SearchResult:
    """The control: NSGA-II on the random-key encoding (same operators as the other newer algorithms)."""
    return _key_search(
        "NSGA-II (random keys)",
        lambda st, d, first: NSGA2(pop_size=st.pop_size, sampling=first, **_operators(st)),
        evaluator,
        space,
        evaluations,
        seed,
        settings,
        every,
    )


def nsga3(
    evaluator: Evaluator,
    space: GeneSpace,
    evaluations: int,
    seed: int,
    settings: KeySettings | None = None,
    *,
    every: int = 500,
) -> SearchResult:
    return _key_search(
        "NSGA-III",
        lambda st, d, first: NSGA3(ref_dirs=d, pop_size=len(d), sampling=first, **_operators(st)),
        evaluator,
        space,
        evaluations,
        seed,
        settings,
        every,
    )


def sms_emoa(
    evaluator: Evaluator,
    space: GeneSpace,
    evaluations: int,
    seed: int,
    settings: KeySettings | None = None,
    *,
    every: int = 500,
) -> SearchResult:
    return _key_search(
        "SMS-EMOA",
        lambda st, d, first: SMSEMOA(pop_size=st.pop_size, sampling=first, **_operators(st)),
        evaluator,
        space,
        evaluations,
        seed,
        settings,
        every,
    )


def moead(
    evaluator: Evaluator,
    space: GeneSpace,
    evaluations: int,
    seed: int,
    settings: KeySettings | None = None,
    *,
    every: int = 500,
) -> SearchResult:
    return _key_search(
        "MOEA/D",
        lambda st, d, first: MOEAD(
            ref_dirs=d, n_neighbors=15, prob_neighbor_mating=0.7, sampling=first, **_operators(st)
        ),
        evaluator,
        space,
        evaluations,
        seed,
        settings,
        every,
        penalise=True,
    )


def tpe_search(
    evaluator: Evaluator,
    space: GeneSpace,
    evaluations: int,
    seed: int,
    *,
    every: int = 500,
    startup: int | None = None,
) -> SearchResult:
    """Bayesian optimisation: Optuna's multi-objective tree-structured Parzen estimator (TPE), the model-based comparator.

    It models the policies that did well and badly so far and proposes the next one where "good" is more likely than "bad".
    Such methods pay when an evaluation is expensive; here one takes about 7 ms, which is why this search exists only as the
    answer to "why not Bayesian optimisation?" at a small budget. The simple strategies are evaluated first, as in every
    search; a policy over the human limit is made worse by ``PENALTY`` times the excess, as for MOEA/D."""
    import optuna  # noqa: PLC0415  (an optional install: the analysis extra)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    budget = _Budget(evaluator, every)
    sampler = optuna.samplers.TPESampler(
        seed=seed,
        multivariate=True,
        n_startup_trials=max(10, evaluations // 20) if startup is None else startup,
    )
    study = optuna.create_study(directions=["minimize"] * evaluator.n_obj, sampler=sampler)
    for policy in _seeds(space):
        genes = space._genes(policy)
        study.enqueue_trial(
            {
                name: int(genes[name]) if name in CATEGORICAL_GENES else float(genes[name])
                for name in space.free
            }
        )
    while budget.spent < evaluations:
        trial = study.ask()
        values: dict[str, float] = {}
        for name in space.free:
            if name in CATEGORICAL_GENES:
                values[name] = float(trial.suggest_categorical(name, list(space.options(name))))
            else:
                values[name] = trial.suggest_float(name, 0.0, 1.0)
        objectives, violation = budget(space.make(values))
        study.tell(trial, [float(o) + PENALTY * violation for o in objectives])
    return budget.result("Bayesian optimisation (TPE)")


def has_age_moea2() -> bool:
    """AGE-MOEA-II needs numba, which is an optional install."""
    return importlib.util.find_spec("numba") is not None


def age_moea2(
    evaluator: Evaluator,
    space: GeneSpace,
    evaluations: int,
    seed: int,
    settings: KeySettings | None = None,
    *,
    every: int = 500,
) -> SearchResult:
    from pymoo.algorithms.moo.age2 import AGEMOEA2  # noqa: PLC0415  (needs numba: see has_age_moea2)

    return _key_search(
        "AGE-MOEA-II",
        lambda st, d, first: AGEMOEA2(pop_size=st.pop_size, sampling=first, **_operators(st)),
        evaluator,
        space,
        evaluations,
        seed,
        settings,
        every,
    )


# -- one call for all of them, and the two-stage ablation ----------------------------------------------------------------
Search = Callable[..., SearchResult]
SEARCHES: dict[str, Search] = {
    "nsga2": nsga2,
    "random": random_search,
    "hill": hill_climbing,
    "greedy": greedy_search,
}
SEARCHES_V2: dict[str, Search] = {
    **SEARCHES,
    "nsga2rk": nsga2_keys,
    "nsga3": nsga3,
    "sms": sms_emoa,
    "moead": moead,
    **({"age2": age_moea2} if has_age_moea2() else {}),
    "tpe": tpe_search,  # last, so that no other algorithm's index (and so its seeds) changes
}

CHECK_GENES = GENE_NAMES[:10]
RECOVERY_GENES = GENE_NAMES[10:]


def stage_one_space(base: Policy, like: GeneSpace | None = None) -> GeneSpace:
    """Checks and risk thresholds free; the recovery genes stay as ``base`` has them."""
    kept = like or GeneSpace()
    return GeneSpace(
        base=base,
        free=CHECK_GENES,
        checks=kept.checks,
        estimators=kept.estimators,
        fallbacks=kept.fallbacks,
    )


def stage_two_space(checks_from: Policy, like: GeneSpace | None = None) -> GeneSpace:
    """The recovery genes free; the checks and thresholds stay as ``checks_from`` has them."""
    kept = like or GeneSpace()
    return GeneSpace(
        base=checks_from,
        free=RECOVERY_GENES,
        checks=kept.checks,
        estimators=kept.estimators,
        fallbacks=kept.fallbacks,
    )
