"""The risk simulator: replay a policy over recorded runs in many possible futures, and score it.

How one run is replayed (the proposal's Algorithm 1, on recorded steps):

1. Before each action the policy may run the check its gene names for that action's class, if the action's risk is at
   least that class's threshold. A rule or re-read check raises an alarm where the recorded verdict did. A second-model
   check raises one with the chance the future gives it (higher on a step of a run that goes on to fail).
2. An alarm stops the run before the action. If nothing stops it, the run finishes; the task check passes it, or fails it
   (or misses the failure, in which case it stands).
3. Recovery. The steps up to the stop are fixed; the policy may go back to any boundary no permanent action lies behind
   (study 1's strict reading). It picks the boundary that maximises
   ``r1 Pr(k >= b) + r0 Pr(k < b) - lambda (t - b) / t`` (the recovery rule), where ``Pr(k)`` comes from the risk model,
   an LLM judge or both. If the best chance of rescue is below the human threshold, a person is asked instead.
4. A resume is replayed from the stored samples (the repeat set the scenario carries); where none was recorded the
   scenario's pooled rate for that kind of state is drawn from. A failed resume is followed by the fallback gene.

Cost counts model calls: the steps taken, a second-model check or a judge call is one each, a re-read check costs a small
fixed share of a call per read-only call it repeats, and a resume costs the calls it made. Harm counts permanent steps
that were taken in a failing attempt (after the mistake, for the first attempt). Human requests are counted, not priced,
and limited.

Thresholds. In ADR 0026's ``absolute`` mode a risk gene is the risk an action needs before its check runs. In ADR 0028's
``quantile`` mode the same gene is a level in [0, 1]: the check runs on an action whose risk is at least that quantile of
the risk of the task's ordinary actions of the same class, so a level of 0.9 checks about the riskiest tenth of them in
every task, however the risk model's scores are spread there.

Everything is array arithmetic over futures, runs and steps, so a policy is scored in a few milliseconds and the same
random numbers serve every policy. ``tests/test_sim.py`` checks it against a plain loop that follows the steps above.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from farevo.checks import CheckKind
from farevo.futures import World
from farevo.policy import CHECK_ORDER, Estimator, Fallback, Policy
from farevo.simdata import Bools, Floats, Ints, Scenario

CHECK_CODE = {kind: i for i, kind in enumerate(CHECK_ORDER)}
NONE_CODE, RULE_CODE, REREAD_CODE, SECOND_CODE = (
    CHECK_CODE[CheckKind.NONE],
    CHECK_CODE[CheckKind.RULE],
    CHECK_CODE[CheckKind.REREAD],
    CHECK_CODE[CheckKind.MODEL],
)
NEVER = 1 << 30  # "no alarm" as a step number
THRESHOLD_MODES = ("absolute", "quantile")


@dataclass(frozen=True)
class SimSettings:
    """Prices and limits, fixed in ADR 0026."""

    reread_weight: float = 0.1  # a repeated read-only call costs this share of a model call
    second_cost: float = 1.0  # a second-model check is one more model call
    judge_cost: float = 1.0  # so is a judge's reading of the run
    cvar_level: float = 0.9
    human_limit: float = 0.02  # persons asked per task, on average
    threshold_mode: str = "absolute"  # "absolute" (ADR 0026) or "quantile" (ADR 0028)

    def __post_init__(self) -> None:
        if self.threshold_mode not in THRESHOLD_MODES:
            raise ValueError(f"threshold_mode is one of {THRESHOLD_MODES}")


DEFAULT_SETTINGS = SimSettings()


@dataclass(frozen=True)
class Replay:
    """What happened to every run in every future. ``stop`` and ``back`` are for tests and the dashboard."""

    fail: Bools  # [W, R] the run ended in failure
    cost: Floats  # [W, R] model calls (re-reads weighted)
    harm: Floats  # [W, R] permanent steps taken in an attempt that failed
    ask: Bools  # [W, R] a person was asked
    stop: Ints  # [W, R] the step the run was stopped before (n if it ran to the end)
    back: Ints  # [W, R] the boundary resumed at (-1 if the run was not resumed)


# -- 1. checks ------------------------------------------------------------------------------------------------------
def quantile_thresholds(sc: Scenario, levels: Sequence[float]) -> Floats:
    """The risk an action of each class needs in each task when the genes are quantile levels: ``[task, class]``.

    A level ``u`` is the risk of the ``floor(u * m)``-th smallest of the ``m`` ordinary actions of that task and class
    (the largest when ``u`` is 1), so a level of 0 checks every action and a level of 0.9 about the riskiest tenth. A
    class with no ordinary action anywhere gets infinity: nothing is checked."""
    level = np.asarray(levels, dtype=np.float64)[None, :]
    count = sc.ref_count
    index = np.minimum(np.floor(level * count).astype(np.int64), np.maximum(count - 1, 0))
    picked = np.take_along_axis(sc.ref_sorted, index[:, :, None], axis=2)[:, :, 0]
    return np.where(count > 0, picked, np.inf)


def _need(policy: Policy, sc: Scenario, settings: SimSettings) -> Floats:
    """The risk each step's action needs before its check runs, ``[run, step]`` (2 where there is no action class)."""
    cls = np.where(sc.cls >= 0, sc.cls, 0)
    if settings.threshold_mode == "quantile":
        table = quantile_thresholds(sc, policy.risks)  # [task, class]
        need = table[sc.task_of[:, None], cls]
    else:
        need = np.array(policy.risks)[cls]
    return np.where(sc.cls >= 0, need, 2.0)


def _first_alarm(
    policy: Policy, world: World, settings: SimSettings = SimSettings()
) -> tuple[Ints, Bools]:
    """The step each run is stopped before in each future (``NEVER`` if no check fires), and where a check is run."""
    sc = world.scenario
    W, R = world.size, sc.n_runs
    cls = np.where(sc.cls >= 0, sc.cls, 0)
    kind = np.where(sc.cls >= 0, np.array([CHECK_CODE[c] for c in policy.checks])[cls], NONE_CODE)
    need = _need(policy, sc, settings)
    fire = sc.has_action & (kind != NONE_CODE) & (sc.risk >= need)
    if (
        policy.oracle_alarm
    ):  # stops at the mistake of every run that goes on to fail, and its look is free
        steps = np.arange(sc.max_steps)[None, :]
        found = (steps == sc.k[:, None]) & sc.planted[:, None] & ~sc.success[:, None]
        fire = np.zeros_like(fire)
        second = np.zeros_like(fire)
    else:
        found = fire & (((kind == RULE_CODE) & sc.rule) | ((kind == REREAD_CODE) & sc.reread))
        second = fire & (kind == SECOND_CODE)
    first_found = np.where(found.any(axis=1), found.argmax(axis=1), NEVER)  # [R]
    first = np.broadcast_to(first_found[None, :], (W, R))
    if second.any() and len(world.hit_r):
        used = second[world.hit_r, world.hit_s]
        hw, hr, hs = world.hit_w[used], world.hit_r[used], world.hit_s[used]
        if len(hw):
            key = hw * R + hr
            lead = np.flatnonzero(
                np.concatenate(([True], key[1:] != key[:-1]))
            )  # the earliest hit of each run
            second_first = np.full((W, R), NEVER, dtype=np.int64)
            second_first[hw[lead], hr[lead]] = hs[lead]
            first = np.minimum(first, second_first)
    return first, fire


# -- 3. recovery ----------------------------------------------------------------------------------------------------
def _estimator_weights(policy: Policy) -> tuple[float, float]:
    """How much of the estimate of the mistake step comes from the risk model and from the judge."""
    estimator = Estimator.JUDGE if policy.oracle_estimate else policy.estimator
    weight_risk = {Estimator.RISK: 1.0, Estimator.JUDGE: 0.0, Estimator.BOTH: 0.5}[estimator]
    return weight_risk, 1.0 - weight_risk


def _named_steps(policy: Policy, world: World, wi: Ints, ri: Ints, t: Ints) -> Ints:
    """The step the judge names in each (future, run) pair: the mistake if it has happened and the judge finds it,
    otherwise a guess among the steps taken. The oracle always knows, and says ``t`` when no mistake has happened yet."""
    sc = world.scenario
    k = sc.k[ri]
    happened = (k >= 0) & (k < t)
    if policy.oracle_estimate:
        return np.where(happened, k, t)
    guess = np.floor(world.judge_pick[wi, ri] * np.maximum(t, 1)).astype(np.int64)
    return np.where(world.judge_hit[wi, ri] & happened, k, guess)


def _choose_boundaries(
    policy: Policy, world: World, wi: Ints, ri: Ints, t: Ints
) -> tuple[Ints, Floats, Bools]:
    """The recovery rule for every (future, run) pair that needs it: the boundary, the chance of rescue there, and
    whether any boundary was allowed at all.

    The value of resuming at ``b`` is ``r0 + (r1 - r0) Pr(k >= b) - lambda (t - b) / t``. The risk model's ``Pr(k >= b)``
    depends only on the run and the stop step, so it is tabulated once per scenario and shared by every future that stops
    there. The judge's guess differs by future; a guess splits the boundaries into those at or before it (which gain
    ``r1 - r0``) and those after, so the best of each side comes from a prefix and a suffix maximum.
    """
    sc = world.scenario
    T = sc.max_steps
    weight_risk, weight_judge = _estimator_weights(policy)
    r1 = sc.rates.r1
    r0 = sc.rates.r0_on if policy.refresh else sc.rates.r0_off
    bonus = (r1 - r0) * weight_judge
    lam = policy.cost_weight
    low = sc.lo[ri, t]
    high = np.minimum(t, sc.n[ri] - 1)
    legal = high >= low

    if (
        not weight_risk
    ):  # the judge alone: the best boundary on each side of its guess has a closed form
        named = _named_steps(policy, world, wi, ri, t)
        if lam == 0.0:  # nothing is lost by going back, so go back as far as is allowed
            chosen = low
        else:
            span = np.maximum(t, 1)
            best_in = np.minimum(named, high)
            has_in = named >= low
            has_out = high > named
            value_in = r0 + bonus - lam * (t - best_in) / span
            value_out = r0 - lam * (t - high) / span
            chosen = np.where(has_in & (~has_out | (value_in >= value_out)), best_in, high)
        rescue = np.where(legal, r0 + bonus * (chosen <= named), 0.0)
        return chosen, rescue, legal

    # the risk model, alone or with the judge: one decision for each distinct (run, stop)
    seen = np.zeros(sc.n_runs * (T + 1), dtype=np.bool_)
    key = ri * (T + 1) + t
    seen[key] = True
    index = np.cumsum(seen) - 1
    inverse = index[key]
    unique = np.flatnonzero(seen)
    ur, ut = unique // (T + 1), unique % (T + 1)
    width = max(1, int(sc.win_len[ur, ut].max()))
    share = sc.win_share[ur, ut, :width]
    value = r0 + (r1 - r0) * weight_risk * share - lam * sc.win_cost[ur, ut, :width]
    value = np.where(sc.win_valid[ur, ut, :width], value, -np.inf)
    if not weight_judge:
        pick = value.argmax(axis=1)[inverse]  # the earliest boundary among equals
        chosen = low + pick
        rescue = np.where(legal, r0 + (r1 - r0) * share[inverse, pick], 0.0)
        return chosen, rescue, legal

    named = _named_steps(policy, world, wi, ri, t)
    offsets = np.arange(width)[None, :]
    prefix = np.maximum.accumulate(value, axis=1)
    grew = np.ones(value.shape, dtype=np.bool_)
    grew[:, 1:] = value[:, 1:] > prefix[:, :-1]
    prefix_at = np.maximum.accumulate(np.where(grew, offsets, 0), axis=1)
    suffix = np.maximum.accumulate(value[:, ::-1], axis=1)[:, ::-1]
    tied = np.ones(value.shape, dtype=np.bool_)
    tied[:, :-1] = value[:, :-1] >= suffix[:, 1:]
    suffix_at = np.minimum.accumulate(np.where(tied, offsets, width)[:, ::-1], axis=1)[:, ::-1]
    last_in = np.clip(
        named - low, -1, width - 1
    )  # the last boundary at or before the guess, as an offset
    first_out = np.minimum(last_in + 1, width)
    in_at = np.maximum(last_in, 0)
    out_at = np.minimum(first_out, width - 1)
    in_value = np.where(last_in >= 0, prefix[inverse, in_at] + bonus, -np.inf)
    out_value = np.where(first_out <= width - 1, suffix[inverse, out_at], -np.inf)
    pick = np.where(in_value >= out_value, prefix_at[inverse, in_at], suffix_at[inverse, out_at])
    chosen = low + pick
    rescue = np.where(
        legal, r0 + (r1 - r0) * weight_risk * share[inverse, pick] + bonus * (chosen <= named), 0.0
    )
    return chosen, rescue, legal


# -- the whole replay -------------------------------------------------------------------------------------------------
def replay(policy: Policy, world: World, settings: SimSettings = SimSettings()) -> Replay:
    sc = world.scenario
    W, R = world.size, sc.n_runs
    n = sc.n
    first, fire = _first_alarm(policy, world, settings)
    stopped = first < NEVER
    stop = np.where(stopped, first, n[None, :])

    # what the checks cost: a second-model check one call, a re-read check a share of a call per repeated read
    cls = np.where(sc.cls >= 0, sc.cls, 0)
    kind = np.where(sc.cls >= 0, np.array([CHECK_CODE[c] for c in policy.checks])[cls], NONE_CODE)
    price = fire * (
        (kind == SECOND_CODE) * settings.second_cost
        + (kind == REREAD_CODE) * settings.reread_weight * sc.rereads
    )
    paid = np.cumsum(price, axis=1)
    runs = np.arange(R)[None, :]
    cost = (
        np.where(stopped, stop + 1, n[None, :]).astype(np.float64)
        + paid[runs, np.minimum(stop, n[None, :] - 1)]
    )

    # harm of the first attempt: permanent steps taken after the mistake, in a run that goes on to fail
    after_mistake = (
        sc.prefix_blocking[runs, stop]
        - sc.prefix_blocking[np.arange(R), np.maximum(sc.k, 0)][None, :]
    )
    harm = np.where(
        (sc.planted & ~sc.success)[None, :] & (stop > sc.k[None, :]),
        np.maximum(after_mistake, 0),
        0,
    ).astype(np.float64)

    finished_failed = ~stopped & ~sc.success[None, :]
    fail = finished_failed & world.miss_first  # a missed failure stands, with no recovery
    ask = np.zeros((W, R), dtype=np.bool_)
    back = np.full((W, R), -1, dtype=np.int64)
    wi, ri = np.nonzero(stopped | (finished_failed & ~world.miss_first))
    if len(wi):
        t = stop[wi, ri]
        chosen, rescue, legal = _choose_boundaries(policy, world, wi, ri, t)
        low = sc.lo[ri, t]  # the earliest boundary no permanent action stands in the way of
        asked = rescue < policy.human_threshold
        resume = ~asked & legal

        _, weight_judge = _estimator_weights(policy)
        extra_cost = np.full(
            len(wi), settings.judge_cost if weight_judge and not policy.oracle_estimate else 0.0
        )
        extra_harm = np.zeros(len(wi))
        outcome_fail = np.ones(len(wi), dtype=np.bool_)  # nowhere to go back to: the failure stands
        outcome_fail[asked] = ~world.human_ok[wi, ri][asked]
        rf = int(policy.refresh)

        def attempt(boundary: Ints, draw: Floats) -> tuple[Bools, Floats, Floats]:
            """A resume at ``boundary``: does it pass, what does it cost, how many permanent steps if it fails."""
            passed = draw < sc.p_eff[ri, boundary, rf]
            spent = sc.calls_eff[ri, boundary, rf]
            if rf:
                spent = spent + settings.reread_weight * sc.rereads_cost[ri, boundary, rf]
            return passed, spent, sc.harm_eff[ri, boundary, rf]

        passed, spent, permanent = attempt(np.where(resume, chosen, 0), world.draws[wi, ri, 0])
        extra_cost += np.where(resume, spent, 0.0)
        failed_once = resume & ~passed
        extra_harm += np.where(failed_once, permanent, 0.0)
        outcome_fail = np.where(resume, ~passed, outcome_fail)

        again = failed_once & ~world.miss_second[wi, ri]  # a missed second failure stands
        if policy.fallback is Fallback.RESTART:
            allowed = again & (low == 0)
            ok = world.draws[wi, ri, 1] < sc.p_root[ri]
            extra_cost += np.where(allowed, sc.calls_root[ri], 0.0)
            extra_harm += np.where(allowed & ~ok, sc.harm_root[ri], 0.0)
            outcome_fail = np.where(allowed, ~ok, outcome_fail)
        elif policy.fallback is Fallback.BACK:
            step_back = np.maximum(1, np.ceil((chosen - low) / 2)).astype(np.int64)
            allowed = again & (chosen > low)
            passed2, spent2, permanent2 = attempt(
                np.where(allowed, np.maximum(low, chosen - step_back), 0), world.draws[wi, ri, 1]
            )
            extra_cost += np.where(allowed, spent2, 0.0)
            extra_harm += np.where(allowed & ~passed2, permanent2, 0.0)
            outcome_fail = np.where(allowed, ~passed2, outcome_fail)

        cost[wi, ri] += extra_cost
        harm[wi, ri] += extra_harm
        fail[wi, ri] = outcome_fail
        ask[wi, ri] = asked
        back[wi, ri] = np.where(resume, chosen, -1)
    return Replay(fail=fail, cost=cost, harm=harm, ask=ask, stop=stop.astype(np.int64), back=back)


# -- scoring ------------------------------------------------------------------------------------------------------------
def cvar(values: Floats, level: float = 0.9) -> float:
    """The mean of the worst ``1 - level`` share of futures (at least one)."""
    count = max(1, math.ceil((1.0 - level) * len(values) - 1e-9))
    return float(np.sort(values)[::-1][:count].mean())


@dataclass(frozen=True)
class Score:
    """A policy's results over the futures of one world."""

    cvar_fail: float  # the worst-case failure rate: mean failure rate in the worst tenth of futures
    mean_fail: float
    mean_cost: float
    mean_harm: float
    mean_ask: float
    fail_by_future: Floats
    cost_by_future: Floats
    harm_by_future: Floats
    ask_by_future: Floats
    worst_task_fail: float = float(
        "nan"
    )  # the failure rate of the worst task (mean over futures); needs the tasks
    n_checks: int = 0  # how many of the five action classes have a check

    def objectives(self) -> tuple[float, float, float]:
        """What ADR 0026's search minimises: worst-case failure, cost, harm."""
        return (self.cvar_fail, self.mean_cost, self.mean_harm)

    def objectives_v2(self) -> tuple[float, float, float, float, float]:
        """What ADR 0028's search minimises: the three above, the failure rate of the worst task, and the number of checks."""
        return (
            self.cvar_fail,
            self.mean_cost,
            self.mean_harm,
            self.worst_task_fail,
            float(self.n_checks),
        )


def active_checks(policy: Policy) -> int:
    """How many action classes the policy checks at all."""
    return sum(kind is not CheckKind.NONE for kind in policy.checks)


def score(policy: Policy, world: World, settings: SimSettings = SimSettings()) -> Score:
    return replace(
        summarise(replay(policy, world, settings), world, settings), n_checks=active_checks(policy)
    )


def summarise(result: Replay, world: World, settings: SimSettings = SimSettings()) -> Score:
    return summarise_weighted(result, world.weights, settings, world.scenario.task_of)


def worst_task_failure(fail: Bools, weights: Floats, task_of: Ints) -> float:
    """The failure rate of the task that fails most, averaged over futures: each task's failures weighted by its runs' shares
    of the future, divided by the task's total share."""
    onehot = (task_of[None, :] == np.arange(int(task_of.max()) + 1)[:, None]).astype(np.float64)
    failed = (weights * fail) @ onehot.T
    share = weights @ onehot.T
    return float((failed / np.maximum(share, 1e-12)).mean(axis=0).max())


def summarise_weighted(
    result: Replay,
    weights: Floats,
    settings: SimSettings = SimSettings(),
    task_of: Ints | None = None,
) -> Score:
    """The score of a replay when each run's share of every future is ``weights`` [future, run]. With ``task_of`` (the task
    of each run) the score also holds the failure rate of the worst task."""
    fail = (weights * result.fail).sum(axis=1)
    cost = (weights * result.cost).sum(axis=1)
    harm = (weights * result.harm).sum(axis=1)
    ask = (weights * result.ask).sum(axis=1)
    return Score(
        cvar_fail=cvar(fail, settings.cvar_level),
        mean_fail=float(fail.mean()),
        mean_cost=float(cost.mean()),
        mean_harm=float(harm.mean()),
        mean_ask=float(ask.mean()),
        fail_by_future=fail,
        cost_by_future=cost,
        harm_by_future=harm,
        ask_by_future=ask,
        worst_task_fail=(
            float("nan") if task_of is None else worst_task_failure(result.fail, weights, task_of)
        ),
    )
