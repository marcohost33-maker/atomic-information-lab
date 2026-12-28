"""Does an estimated hybrid model fit the readings it was estimated from? (R45)

What ``hybrid_fit.py`` says about its estimates holds inside the model. Whether a laboratory follows the model is a
question to the readings, and the answer has to allow for the estimation: parameters that were fitted to the readings
make them look more regular than they are, so the usual critical values are too large and a wrong model passes
(Durbin 1973, doi:10.1214/aos/1176342365).

The check
---------
Every reading is replaced by its normal score: the predictive distribution function of the reading given the earlier
ones of the session, mapped to a standard normal variable (Rosenblatt 1952, doi:10.1214/aoms/1177729394). If the model
is right and the parameters are the true ones, all scores are independent standard normal. Seven departures from that
are measured, each of them larger the worse the fit:

* ``mean`` and ``spread``: of all scores (too much or too little scatter; Wilson-Hilferty transform);
* ``serial``: products of neighbouring scores (the model forgets too fast or too slowly);
* ``extreme``: the largest score (a glitch the averages dilute);
* ``instrument``: the largest departure in mean or spread of the readings of one action;
* ``session``: the same of one session (a day on which something was different);
* ``assumption``: Rao's score test of the parameters that are *not* estimated (the noise and the back-action of every
  instrument, ``bias_ar``), the largest of them; for switching models see Hamilton 1996, J. Econometrics 70:127, and
  the comparison of Smith 2008, doi:10.1111/j.1467-9892.2008.00575.x. The first six measures do not see everything:
  estimated parameters absorb the greater part of a wrong assumption, and what is left is spread thinly over many
  readings. The reverse holds as well: the size of the scores is taken from the readings, so a gross error raises it
  too, and the other measures show it better.

For the right model and many readings every measure is the size of a standard normal variable, or the largest of
several. That gives it a *nominal* p-value, and the measures are combined by the smallest of these. There are two ways
to turn it into a p-value of the whole check.

* **Quick** (``replicates=0``, the default): seven times the smallest nominal p-value (Bonferroni). It takes one
  estimate instead of ``replicates`` + 1. Two errors remain that work against each other: the nominal p-values of the
  first measures are too large, because the parameters were fitted, and those of score tests built from products of
  first derivatives tend to be too small when readings are few (Davidson & MacKinnon 1984, J. Econometrics 25:241).
* **Simulated** (``replicates`` > 0): a parametric bootstrap that repeats *everything*. Sessions with the same plans are
  simulated from the estimated model, the parameters are estimated from them in the same way, and the measures are taken
  under these new estimates (Genest & Remillard 2008, doi:10.1214/07-AIHP148; Remillard 2011, GERAD G-2011-69, for time
  series, regime switching included). Leaving out the new estimation would bring the first problem back. With all
  parameters known (``free=()``) nothing is estimated and the test is exact for any number of replicates (Dwass 1957,
  doi:10.1214/aoms/1177707045). With estimated ones it holds its level approximately: the theory asks for estimators
  that behave regularly, which those at an edge of their range do not.

Predictive distributions and estimates use the one-Gaussian filter of ``hybrid_fit.py`` for the readings and for the
simulated sessions alike, so that its approximation enters both sides. Two differences remain: the readings come from
the true parameters, the simulated sessions from estimates that carry the small bias of the approximate likelihood;
and the readings are searched from several starts, the simulated sessions from one, the parameters they were drawn
with.

Which assumption is wrong
-------------------------
``where`` of the last measure is the parameter with the largest score test, and that can be the wrong one of several
that explain the readings equally well. The back-action of an instrument multiplies both rates, so a common factor on
the back-action of all instruments of a plan is the same as a factor on the rates: no reading of any plan can tell the
two apart. With estimated rates only the *ratio* of two back-actions shows, and with two instruments in the plan both
score tests have the same size and opposite signs; which one is larger is decided by the error of the difference
quotients. ``HybridCheck.suspects`` therefore lists all assumptions that explain the readings about equally well (added
after the registered run of R45, which had shown this).

What it does not say
--------------------
A rejection says that model, instruments and session plans together do not explain the readings; the departure that
stands out is a hint where to look, not a diagnosis. An error that is not a wrong value of a parameter (a glitch, a
gain, an odd day) can raise a score test as well and make an innocent parameter a suspect. No rejection is no proof: a
wrong assumption that the free parameters can absorb stays hidden, and so does every departure that leaves the seven
measures unchanged.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import erfc, exp, expm1, fsum, isfinite, log1p, sqrt
from operator import mul
from statistics import NormalDist

from .hybrid import HybridModel, simulate_session
from .hybrid_fit import (
    FREE,
    Sessions,
    _increments,
    _maximise,
    _sessions,
    _Target,
    _to_coordinate,
    fit_hybrid,
    hybrid_parameters,
    with_parameters,
)
from .model import _finite, _step_probabilities
from .paired import stream_seed

__all__ = ["DEPARTURES", "HYBRID_CHECK_SCOPE", "Departure", "HybridCheck", "check_hybrid", "predictive_scores"]

HYBRID_CHECK_SCOPE = "GOODNESS_OF_FIT_NO_PROOF_OF_THE_MODEL"
DEPARTURES = ("mean", "spread", "serial", "extreme", "instrument", "session", "assumption")
MIN_GROUP = 8  # readings of one instrument or session below which its spread is not looked at
MIN_REPLICATES, MAX_REPLICATES = 19, 9999
Measure = tuple[float, int, str | None]  # value, of how many normal variables it is the largest, which one it is
_STD = NormalDist()
_TINY = 1e-300
_SMALL, _WIDE = 1e-6, 0.2  # below the first value a step of a thousandth can be lost in rounding; the step used there
_CLOSE = 3.841458820694124  # 95 % quantile of chi-squared with one degree of freedom
_STEP = 1e-3  # of the difference quotients: in the logarithm, or in the value itself where that has an end


@dataclass(frozen=True)
class Departure:
    """One measure of misfit: value, nominal p-value, simulated p-value, and for the largest of several which it is."""

    name: str
    value: float
    nominal: float
    p_value: float | None
    where: str | None = None


@dataclass(frozen=True)
class HybridCheck:
    """Result of ``check_hybrid``.

    ``score_tests`` holds, for every parameter that was not estimated, how many standard deviations the slope of the
    likelihood is away from zero; the sign says in which direction the assumed value is wrong. ``simulated`` holds the
    smallest nominal p-value of every simulated data set, ``unfinished`` counts those whose search did not converge.
    """

    departures: tuple[Departure, ...]
    score_tests: dict[str, float]
    p_value: float
    level: float
    reject: bool
    replicates: int
    unfinished: int
    free: tuple[str, ...]
    values: dict[str, float]
    at_edge: tuple[str, ...]
    converged: bool
    sessions: int
    readings: int
    simulated: tuple[float, ...] = ()
    scope: str = HYBRID_CHECK_SCOPE

    @property
    def largest(self) -> Departure:
        """The departure with the smallest nominal p-value, the one that decides."""
        return min(self.departures, key=lambda d: d.nominal)

    @property
    def suspects(self) -> tuple[str, ...]:
        """The parameters not estimated whose assumed value may be the wrong one, in the order of ``score_tests``.

        Estimating such a parameter too would raise the log-likelihood by about ``z ** 2 / 2``. Listed is every one
        whose gain is less than 1.92 nats below the largest (half the 95 % quantile of chi-squared). Empty unless the
        score tests reject by themselves, corrected for the number of measures; if they do not, no parameter stands out.
        """
        if len(self.departures) * self.departures[-1].nominal > self.level:
            return ()
        most = max(z * z for z in self.score_tests.values())
        return tuple(name for name, z in self.score_tests.items() if most - z * z <= _CLOSE)


def _normal_scores(model: HybridModel, names: Sequence[str], ys: Sequence[float]) -> list[float]:
    """Normal scores of the readings under the one-Gaussian filter."""
    actions = {a.name: a for a in model.actions}
    rho, drift = model.bias_ar, model.bias_drift_var
    state = [(1.0 - model.prior_one, 0.0, model.bias_prior_var), (model.prior_one, 0.0, model.bias_prior_var)]
    out = []
    for name, y in zip(names, ys, strict=True):
        action = actions[name]
        p01, p10 = _step_probabilities(model.k01 * action.backaction, model.k10 * action.backaction)
        stay = ((1.0 - p01, p01), (p10, 1.0 - p10))
        below = above = 0.0
        parts: list[list[tuple[float, float, float, float]]] = [[], []]
        for x, (w, m, p) in enumerate(state):
            pred = rho * rho * p + drift
            s = pred + action.noise_var
            for new in (0, 1):
                chance = w * stay[x][new]
                if chance > 0.0:
                    r = y - rho * m - (0.0 if action.reads_reference else new)
                    t = r / sqrt(2.0 * s)
                    below += chance * 0.5 * erfc(-t)
                    above += chance * 0.5 * erfc(t)
                    parts[new].append((chance / sqrt(s), -t * t, rho * m + pred / s * r, pred * action.noise_var / s))
        out.append(_STD.inv_cdf(max(below, _TINY)) if below < above else -_STD.inv_cdf(max(above, _TINY)))
        top = max(e for part in parts for _w, e, _m, _v in part)
        if not isfinite(top):
            raise ValueError("a reading is too far away from anything the model can produce")
        state = []
        for part in parts:
            weights = [w * exp(e - top) for w, e, _m, _v in part]
            mass = fsum(weights)
            if mass > 0.0:
                mean = fsum(w * m for w, (_a, _b, m, _v) in zip(weights, part, strict=True)) / mass
                var = fsum(w * (v + (m - mean) ** 2) for w, (_a, _b, m, v) in zip(weights, part, strict=True)) / mass
                state.append((mass, mean, var))
            else:
                state.append((0.0, 0.0, 0.0))
        total = state[0][0] + state[1][0]
        state = [(w / total, m, v) for w, m, v in state]
    return out


def predictive_scores(model: HybridModel, sessions: Iterable) -> tuple[tuple[float, ...], ...]:
    """Normal scores of the readings of every session; independent standard normal under the model, up to the filter."""
    return tuple(tuple(_normal_scores(model, names, ys)) for names, ys in _sessions(model, sessions))


def _mean_and_spread(zs: Sequence[float]) -> tuple[float, float]:
    """Both standard normal for independent standard normal ``zs`` (the second one approximately)."""
    n, c = len(zs), 2.0 / (9.0 * len(zs))
    return fsum(zs) / sqrt(n), ((fsum(z * z for z in zs) / n) ** (1.0 / 3.0) - (1.0 - c)) / sqrt(c)


def _nominal(value: float, count: int) -> float:
    """Probability that the largest of ``count`` independent standard normal variables is at least ``value`` in size."""
    p = erfc(value / sqrt(2.0))
    return 1.0 if p >= 1.0 or not count else -expm1(count * log1p(-p))


def _departures(plans: Sequence[Sequence[str]], scores: Sequence[Sequence[float]]) -> list[Measure]:
    """The measures made of the normal scores."""
    every = [z for zs in scores for z in zs]
    mean, spread = _mean_and_spread(every)
    pairs = [a * b for zs in scores for a, b in zip(zs, zs[1:], strict=False)]
    serial = abs(fsum(pairs)) / sqrt(len(pairs)) if pairs else 0.0
    by_action: dict[str, list[float]] = {}
    for names, zs in zip(plans, scores, strict=True):
        for name, z in zip(names, zs, strict=True):
            by_action.setdefault(name, []).append(z)

    def largest(groups: Iterable[tuple[str, Sequence[float]]]) -> Measure:
        found = [(max(map(abs, _mean_and_spread(zs))), name) for name, zs in groups if len(zs) >= MIN_GROUP]
        value, name = max(found, key=lambda f: f[0]) if found else (0.0, None)
        return value, 2 * len(found), name

    return [
        (abs(mean), 1, None),
        (abs(spread), 1, None),
        (serial, min(1, len(pairs)), None),
        (max(map(abs, every)), len(every), None),
        largest(sorted(by_action.items())),
        largest((str(i), zs) for i, zs in enumerate(scores)),
    ]


def _around(name: str, value: float) -> tuple[float, float]:
    """Two values a little below and above ``value``, inside the range of the parameter."""
    if name in ("bias_ar", "prior_one"):
        return max(0.0, value - _STEP), min(1.0, value + _STEP)
    return (value * (1.0 - _STEP), value * (1.0 + _STEP)) if value > 0.0 else (0.0, _STEP)


def _slopes(model: HybridModel, sessions: Sessions, name: str) -> tuple[list[float], float, float]:
    """Slope of ``log p(y_t | past)`` in one parameter for every reading, and the two values it was taken between.

    A search that ends at the lower end of a range leaves an estimate of 1e-11, and a thousandth of that can move the
    scores by less than they are rounded. A step on any other scale than that of the value is no way out: a rate next to
    zero can bend the likelihood on the scale of the rate itself, whatever the size of the change. So the step is a
    fifth of the value there, and a second one of half the length removes the error of second order (Richardson).
    """

    def quotient(low: float, high: float) -> list[float]:
        a, b = (_increments(with_parameters(model, {name: v}), sessions, "one-gaussian", 1.0) for v in (low, high))
        return [(q - p) / (high - low) for p, q in zip(a, b, strict=True)]

    value = hybrid_parameters(model)[name]
    if name in ("bias_ar", "prior_one") or not 0.0 < value < _SMALL:
        low, high = _around(name, value)
        return quotient(low, high), low, high
    low, high = value * (1.0 - _WIDE), value * (1.0 + _WIDE)
    wide, half = quotient(low, high), quotient(value * (1.0 - 0.5 * _WIDE), value * (1.0 + 0.5 * _WIDE))
    return [(4.0 * h - w) / 3.0 for h, w in zip(half, wide, strict=True)], low, high


def _score_tests(model: HybridModel, sessions: Sessions, free: Sequence[str]) -> list[tuple[str, float]]:
    """Rao's score test of every parameter that is not estimated, as a standard normal variable.

    The scores of the single readings for the parameter in question are freed of what the scores of the estimated
    ones explain; their sum over the root of their sum of squares says how much the likelihood would gain if this
    parameter were estimated too, without estimating it. At an end of its range a parameter can be wrong in one
    direction only, and the other one counts as zero.
    """
    own = hybrid_parameters(model)
    basis: list[list[float]] = []

    def rest(column: list[float]) -> tuple[list[float], float]:
        size = fsum(v * v for v in column)
        for _ in range(2):  # the second pass removes the rounding of the first
            for b in basis:
                c = fsum(map(mul, column, b))
                column = [v - c * w for v, w in zip(column, b, strict=True)]
        left = fsum(v * v for v in column)
        return column, left if left > 1e-9 * size else 0.0

    for name in free:
        column, size = rest(_slopes(model, sessions, name)[0])
        if size > 0.0:
            basis.append([v / sqrt(size) for v in column])
    out = []
    for name in own:
        if name not in free:
            column, low, high = _slopes(model, sessions, name)
            column, size = rest(column)
            z = fsum(column) / sqrt(size) if size > 0.0 else 0.0
            out.append((name, max(0.0, z) if own[name] == low else min(0.0, z) if own[name] == high else z))
    return out


def _measures(
    model: HybridModel, sessions: Sessions, free: Sequence[str]
) -> tuple[list[Measure], list[tuple[str, float]]]:
    """The measures in the order of ``DEPARTURES``, and the score tests behind the last one."""
    tests = _score_tests(model, sessions, free)
    name, z = max(tests, key=lambda t: abs(t[1]), default=(None, 0.0))
    first = _departures([p for p, _ys in sessions], [_normal_scores(model, p, ys) for p, ys in sessions])
    return [*first, (abs(z), len(tests), name)], tests


def check_hybrid(
    start: HybridModel,
    sessions: Iterable,
    free: Iterable[str] = FREE,
    *,
    prior_sd: float | None = None,
    replicates: int = 0,
    seed: int = 0,
    level: float = 0.05,
) -> HybridCheck:
    """Goodness of fit of the hybrid model whose parameters ``free`` are estimated from the same sessions.

    ``start``, ``free`` and ``prior_sd`` mean the same as in ``fit_hybrid``. With ``free=()`` the model is taken as
    given. ``replicates=0`` asks for the quick check without simulation; otherwise ``replicates`` + 1 should be a
    multiple of ``1 / level``, or the test is a little stricter than ``level``.
    """
    if type(replicates) is not int or replicates and not MIN_REPLICATES <= replicates <= MAX_REPLICATES:
        raise ValueError(f"replicates must be 0 or an integer in {MIN_REPLICATES}..{MAX_REPLICATES}")
    if not _finite(level) or not (1.0 / (replicates + 1) if replicates else 0.0) <= level < 1.0 or level == 0.0:
        raise ValueError("level must be a number in [1 / (replicates + 1), 1), without replicates in (0, 1)")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    pairs = _sessions(start, sessions)
    plans = [names for names, _ys in pairs]
    names = tuple(free) if not isinstance(free, str) else free
    model, at_edge, converged = start, (), True
    if names:
        fit = fit_hybrid(start, pairs, names, likelihood="one-gaussian", prior_sd=prior_sd)
        model, at_edge, converged, names = fit.model, fit.at_edge, fit.converged, fit.free
    elif prior_sd is not None:
        raise ValueError("prior_sd needs free parameters")
    guess, own = hybrid_parameters(start), hybrid_parameters(model)
    centre = [_to_coordinate(n, guess[n]) for n in names]
    # an estimate at an edge is no place to begin a search; its guess is
    begin = [_to_coordinate(n, guess[n] if n in at_edge else own[n]) for n in names]
    observed, tests = _measures(model, pairs, names)
    nominal = [_nominal(v, count) for v, count, _where in observed]
    rows, smallest, unfinished = [[v for v, _count, _where in observed]], [min(nominal)], 0
    for r in range(replicates):
        drawn = tuple((p, simulate_session(model, p, stream_seed(seed, r, i)).readings) for i, p in enumerate(plans))
        again = model
        if names:
            target = _Target(start, drawn, names, "one-gaussian", 1.0, centre, prior_sd)
            found = _maximise(target, begin, guess=centre)
            again = target.model(found.u)
            unfinished += not found.converged
        measured = _measures(again, drawn, names)[0]
        rows.append([v for v, _count, _where in measured])
        smallest.append(min(_nominal(v, count) for v, count, _where in measured))
    single: list[float | None]
    if replicates:
        single = [sum(v >= column[0] for v in column) / (replicates + 1) for column in zip(*rows, strict=True)]
        p_value = sum(p <= smallest[0] for p in smallest) / (replicates + 1)
    else:
        single, p_value = [None] * len(observed), min(1.0, len(observed) * smallest[0])
    return HybridCheck(
        tuple(
            Departure(name, value, nom, p, where)
            for name, (value, _count, where), nom, p in zip(DEPARTURES, observed, nominal, single, strict=True)
        ),
        dict(tests),
        p_value,
        float(level),
        p_value <= level,
        replicates,
        unfinished,
        names,
        {n: own[n] for n in names},
        at_edge,
        converged,
        len(pairs),
        sum(map(len, plans)),
        tuple(smallest[1:]),
    )
