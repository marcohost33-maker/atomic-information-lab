"""Estimating the parameters of the hybrid model from readings (R44).

``hybrid.py``, ``hybrid_merge.py`` and ``hybrid_plan.py`` take the parameters as known. This module estimates them by
maximum likelihood from independent sessions, that is from pairs ``(plan, readings)`` of which nothing but the
readings is known.

Likelihood
----------
``log p(y_1..y_T)`` is a by-product of filtering, and a filter that is only asked for it can be small. The written
bit ``x0`` plays no part after the start, so two lines of components (one per value of the current bit) are enough
instead of four, and none of the summaries of a trace is needed. Three versions:

* ``"merged"``: the merging of ``hybrid_merge.py`` on two lines. Its error falls with the fourth power of ``width``.
* ``"one-gaussian"``: one Gaussian per value of the current bit, moment-matched after every reading (the filter of
  Kim 1994, doi:10.1016/0304-4076(94)90036-1). A quasi-likelihood: its maximum is not the maximum-likelihood
  estimate, and nothing guarantees that the difference vanishes with more data.
* ``"linear"``: a plain Kalman filter for the bit and the offset, with the bit replaced by a linear process of the same
  mean and covariance. A Gaussian pseudo-likelihood (Gourieroux, Monfort & Trognon 1984): it uses the first
  two moments only, which are exact, so its estimate has no lasting bias but wastes what the two values of the bit tell.

The merged likelihood is not a continuous function of the parameters: where a component changes its cell it jumps by
the size of a merge error. A derivative taken as a difference quotient over a tiny step would amplify that jump, so
the step here is wide (``STEP`` in log coordinates; the truncation error is of second order in it).

Search
------
All parameters are searched in coordinates without a scale: the logarithm of rates, variances and factors, the logit
of ``prior_one``, the logarithm of ``1 - bias_ar``. Given the past, the score of one reading has mean zero, so the sum
of the outer products of these scores estimates the Fisher information (Berndt, Hall, Hall & Hausman 1974), also for a
single long session. With few sessions the likelihood is more curved than the estimate says and plain scoring
swings around the maximum, so the matrix is corrected with the last steps and the changes of the gradient over them
(BFGS updates; Nocedal & Wright 2006, ch. 6). Steps are cut to a length and halved until the likelihood rises.

The likelihood of a switching model can have several maxima; a common false one lets the bit jump back at once, so
that it only explains single outliers. The search therefore climbs ``"one-gaussian"`` from three starting points, and
``"merged"``, which costs several times as much, from the best of the three ends. The starting points are the best
point of a coarse grid around the given values, the best grid point far away from that one, and the optimum of
``"linear"``, itself climbed from the best grid point of its own and without a prior, so that one of the three does
not follow a wrong guess. (For mixture models, starting values picked by cheap trials are recommended over random
ones: Biernacki, Celeux & Govaert 2003, doi:10.1016/S0167-9473(02)00163-9.) No start is safe: in 240 pilot cases with
every starting value off by a factor of 7, 20 or 55 the search ended below the best known maximum twice, both times at
a factor of 20 and without a prior.

A variance or a rate can have its maximum at zero, with positive probability even if the truth is positive (the
"pile-up" of a small random-walk variance; Shephard & Harvey 1990, Stock & Watson 1998). In log coordinates the search
then runs towards minus infinity on a likelihood that turns flat. A coordinate is held where a unit step would change
the log-likelihood by less than ``TOLERANCE``. Before the search ends, every coordinate is tried at the edges of its
range, and a held one at its starting value. What stays held is named in ``at_edge``; no standard error is given for it.

The two rates have an edge in common, which no single coordinate shows. If both are large the bit is drawn anew at
every reading, only their ratio matters, and the likelihood is a level ridge along which both grow without bound.
Where moving them there together costs less than ``TOLERANCE`` both are named in ``at_edge``: the numbers in
``values`` then say nothing but their ratio. In the registered run of R44 this happened in 3 of 192 cells, with rates
up to 1900 times the truth; the version registered there did not name them. A guess with ``prior_sd`` prevents it.

What a session can say at most
------------------------------
``prior_one`` and ``bias_prior_var`` describe the start of a session only. Even someone who saw ``x0`` and the first
offset would learn at most ``prior_one (1 - prior_one)`` (logit) and ``1/2`` (logarithm of the variance) per session,
and readings cannot tell more than what they are readings of. So these two need *many* sessions, however long each
one is: a relative standard error ``r`` of the variance takes at least ``2 / r**2`` of them (``start_information``).

How many sessions a plan needs is answered before any measurement by ``session_information``: the information of one
session at an assumed parameter point, from simulated sessions, and from it the standard errors of ``N`` sessions.

Intervals: ``wald_interval`` (from the estimated information, on the coordinates of the search) and
``likelihood_interval`` (all values that a likelihood-ratio test does not reject, the other parameters fitted anew).

Figures carry ``scope = HYBRID_FIT_SCOPE``: estimates inside the assumed model from data of that model. The instruments
(noise, back-action) count as known unless they are named as free. Model error is not quantified.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from itertools import product
from math import ceil, exp, expm1, fsum, inf, isfinite, log, log1p, pi, sqrt
from statistics import NormalDist

from .estimation import MAX_SESSIONS, _solve
from .hybrid import MAX_HYBRID_STEPS, HybridModel, _readings, simulate_session
from .hybrid_merge import _width
from .likelihood_profile import chi2_1_quantile
from .model import _finite, _step_probabilities
from .paired import stream_seed

__all__ = [
    "HYBRID_FIT_SCOPE",
    "LIKELIHOODS",
    "HybridFit",
    "HybridInterval",
    "SessionInformation",
    "hybrid_parameters",
    "with_parameters",
    "hybrid_log_likelihood",
    "fit_hybrid",
    "wald_interval",
    "likelihood_ratio",
    "likelihood_interval",
    "session_information",
    "start_information",
]

HYBRID_FIT_SCOPE = "MAXIMUM_LIKELIHOOD_SWITCHING_LINEAR_GAUSSIAN_MODEL_INTERNAL"
LIKELIHOODS = ("merged", "one-gaussian", "linear")
FREE = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var")  # what an instrument maker cannot know
DEFAULT_FIT_WIDTH = 1.0
STEP = 0.02  # half-width of the difference quotients, in the coordinates of the search
TOLERANCE = 1e-4  # nats; what the rest of the search may still be worth
MAX_FIT_SESSIONS = 100_000
_MAX_ITER = 100
_MAX_MOVE = 4.0  # longest step of one iteration in any coordinate
_EDGE = 25.0  # |coordinate| of the search domain: factors of e**-25 (1e-11) to e**25
_NEAR = 0.5  # longest step whose change of the gradient still says something about the curvature at the maximum
_GRID = {"k01": (-4.0, -2.0, 0.0, 2.0, 4.0), "k10": (-4.0, -2.0, 0.0, 2.0, 4.0), "bias_drift_var": (-2.0, 0.0, 2.0)}
_FAR = 4.0  # distance in one coordinate from which a second starting point counts as another one
_FAINT = 1e-250  # mass below which a cell keeps one point; products of smaller numbers underflow
_NOTHING = 1e-12  # sum of squared scores that is rounding
_LOG_2PI = log(2.0 * pi)
_PLAIN = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")


# ---------------------------------------------------------------------------------------------
# parameters and their coordinates
# ---------------------------------------------------------------------------------------------


def hybrid_parameters(model: HybridModel) -> dict[str, float]:
    """Every parameter that can be estimated, by name: the six of the model, ``noise:A`` and ``backaction:A``."""
    if type(model) is not HybridModel:
        raise ValueError("model must be a HybridModel")
    out = {name: getattr(model, name) for name in _PLAIN}
    out.update({f"noise:{a.name}": a.noise_var for a in model.actions})
    out.update({f"backaction:{a.name}": a.backaction for a in model.actions})
    return out


def with_parameters(model: HybridModel, values: dict[str, float]) -> HybridModel:
    """``model`` with the named parameters replaced."""
    unknown = set(values) - set(hybrid_parameters(model))
    if unknown:
        raise ValueError(f"unknown parameter(s): {', '.join(sorted(map(str, unknown)))}")
    fields = {"noise": "noise_var", "backaction": "backaction"}
    actions = []
    for a in model.actions:
        new = {field: values[f"{kind}:{a.name}"] for kind, field in fields.items() if f"{kind}:{a.name}" in values}
        actions.append(replace(a, **new) if new else a)
    return replace(model, actions=tuple(actions), **{k: v for k, v in values.items() if ":" not in k})


def _to_coordinate(name: str, value: float) -> float:
    if name == "prior_one":
        u = -inf if value <= 0.0 else inf if value >= 1.0 else log(value) - log1p(-value)
    elif name == "bias_ar":
        u = -inf if value >= 1.0 else log1p(-value)
    else:
        u = -inf if value <= 0.0 else log(value)
    return min(_EDGE if name != "bias_ar" else 0.0, max(-_EDGE, u))


def _from_coordinate(name: str, u: float) -> float:
    if name == "prior_one":
        return 1.0 / (1.0 + exp(-u))
    if name == "bias_ar":
        return max(0.0, -expm1(u))
    return exp(u)


# ---------------------------------------------------------------------------------------------
# likelihood
# ---------------------------------------------------------------------------------------------


def _cells(points: list[tuple[float, float]], reach: float, scale: float) -> list[tuple[float, float]]:
    """``points`` (ascending) cut into cells no longer than ``reach``, at most two points left in each.

    The two-point rule of ``hybrid_merge._two_points`` in plain sums; weights are multiplied by ``scale``.
    """
    out = []
    n, start = len(points), 0
    while start < n:
        origin = points[start][0]
        stop, limit = start + 1, origin + reach
        while stop < n and points[stop][0] <= limit:
            stop += 1
        if stop - start <= 2:
            for m, w in points[start:stop]:
                if w > 0.0:
                    out.append((m, w * scale))
        else:
            mass = first = 0.0
            for m, w in points[start:stop]:
                mass += w
                first += w * (m - origin)
            if mass > 0.0:
                mean = first / mass
                second = third = 0.0
                for m, w in points[start:stop]:
                    d = m - origin - mean
                    q = w * d * d
                    second += q
                    third += q * d
                var = second / mass
                if var <= 1e-24 * reach * reach or mass < _FAINT:
                    out.append((min(points[stop - 1][0], max(origin, origin + mean)), mass * scale))
                else:
                    sd = sqrt(var)
                    half = 0.5 * third / (second * sd)
                    root = sqrt(1.0 + half * half)
                    high = half + root if half >= 0.0 else 1.0 / (root - half)
                    low = -1.0 / high
                    top = points[stop - 1][0] - origin
                    out.append((origin + max(0.0, mean + sd * low), mass * scale / (1.0 + low * low)))
                    out.append((origin + min(top, mean + sd * high), mass * scale / (1.0 + high * high)))
        start = stop
    return out


def _merged_increments(model: HybridModel, steps: Sequence[tuple], ys: Sequence[float], width: float) -> list[float]:
    """``log p(y_t | y_1..y_{t-1})`` for every reading, components merged on two lines."""
    rho, drift, p_var = model.bias_ar, model.bias_drift_var, model.bias_prior_var
    zero, one = [(0.0, 1.0 - model.prior_one)], [(0.0, model.prior_one)]
    out = []
    for (p01, p10, noise, is_ref), y in zip(steps, ys, strict=True):
        pred = rho * rho * p_var + drift
        s = pred + noise
        gain = pred / s
        p_var = gain * noise
        keep, half, shift = (1.0 - gain) * rho, -0.5 / s, 0.0 if is_ref else 1.0
        rows = []
        top = -inf
        for line, stay0, stay1 in ((zero, 1.0 - p01, p01), (one, p10, 1.0 - p10)):
            for m, w in line:
                r = y - rho * m
                e0 = half * r * r
                r -= shift
                e1 = half * r * r
                w0, w1 = w * stay0, w * stay1
                if w0 > 0.0 and e0 > top:
                    top = e0
                if w1 > 0.0 and e1 > top:
                    top = e1
                rows.append((keep * m, w0, e0, w1, e1))
        add0, add1 = gain * y, gain * (y - shift)
        new0, new1, total = [], [], 0.0
        for m, w0, e0, w1, e1 in rows:
            if w0 > 0.0:
                w0 *= exp(e0 - top)
                total += w0
                new0.append((m + add0, w0))
            if w1 > 0.0:
                w1 *= exp(e1 - top)
                total += w1
                new1.append((m + add1, w1))
        if not total > 0.0:
            return [-inf] * len(ys)
        out.append(log(total) + top - 0.5 * (_LOG_2PI + log(s)))
        new0.sort()
        new1.sort()
        reach = width * sqrt(p_var)
        zero, one = _cells(new0, reach, 1.0 / total), _cells(new1, reach, 1.0 / total)
    return out


def _one_gaussian_increments(model: HybridModel, steps: Sequence[tuple], ys: Sequence[float]) -> list[float]:
    """The same from one Gaussian per value of the current bit (Kim 1994)."""
    rho, drift = model.bias_ar, model.bias_drift_var
    state = [(1.0 - model.prior_one, 0.0, model.bias_prior_var), (model.prior_one, 0.0, model.bias_prior_var)]
    out = []
    for (p01, p10, noise, is_ref), y in zip(steps, ys, strict=True):
        parts: tuple[list, list] = ([], [])
        top = -inf
        for x, (w, m, p) in enumerate(state):
            pred = rho * rho * p + drift
            s = pred + noise
            gain, ahead, size = pred / s, rho * m, w / sqrt(s)
            for new, chance in ((0, 1.0 - p01), (1, p01)) if x == 0 else ((0, p10), (1, 1.0 - p10)):
                weight = size * chance
                if weight > 0.0:
                    r = y - ahead - (0.0 if is_ref else new)
                    e = -0.5 * r * r / s
                    top = max(top, e)
                    parts[new].append((weight, e, ahead + gain * r, gain * noise))
        masses, total = [], 0.0
        for part in parts:
            weighted = [(w * exp(e - top), m, p) for w, e, m, p in part]
            mass = sum(w for w, _m, _p in weighted)
            total += mass
            masses.append((mass, weighted))
        if not total > 0.0:
            return [-inf] * len(ys)
        out.append(log(total) + top - 0.5 * _LOG_2PI)
        state = []
        for mass, weighted in masses:
            if mass > 0.0:
                mean = sum(w * m for w, m, _p in weighted) / mass
                var = sum(w * (p + (m - mean) ** 2) for w, m, p in weighted) / mass
                state.append((mass / total, mean, var))
            else:
                state.append((0.0, 0.0, 0.0))
    return out


def _linear_increments(model: HybridModel, steps: Sequence[tuple], ys: Sequence[float]) -> list[float]:
    """The same from a Kalman filter for ``(x, b)`` that knows the bit by its mean and covariance only."""
    rho, drift, share = model.bias_ar, model.bias_drift_var, model.prior_one
    mx, mb = share, 0.0
    vxx, vxb, vbb = share * (1.0 - share), 0.0, model.bias_prior_var
    out = []
    for (p01, p10, noise, is_ref), y in zip(steps, ys, strict=True):
        stay = 1.0 - p01 - p10
        # E Var(x_t | x_{t-1}), without the readings
        added = share * p10 * (1.0 - p10) + (1.0 - share) * p01 * (1.0 - p01)
        share = p01 + stay * share
        mx, mb = p01 + stay * mx, rho * mb
        vxx, vxb, vbb = stay * stay * vxx + added, stay * rho * vxb, rho * rho * vbb + drift
        cx, cb, r = (vxb, vbb, y - mb) if is_ref else (vxx + vxb, vxb + vbb, y - mx - mb)
        s = (cb if is_ref else cx + cb) + noise
        out.append(-0.5 * (_LOG_2PI + log(s) + r * r / s))
        mx += cx / s * r
        mb += cb / s * r
        vxx, vxb, vbb = vxx - cx * cx / s, vxb - cx * cb / s, vbb - cb * cb / s
    return out


Sessions = tuple[tuple[tuple[str, ...], tuple[float, ...]], ...]


def _sessions(model: HybridModel, sessions: Iterable) -> Sessions:
    """Validated ``(plan, readings)`` pairs."""
    if type(model) is not HybridModel:
        raise ValueError("model must be a HybridModel")
    try:
        pairs = [(plan, readings) for plan, readings in sessions]
    except (TypeError, ValueError) as exc:
        raise ValueError("sessions must be (plan, readings) pairs") from exc
    if not 1 <= len(pairs) <= MAX_FIT_SESSIONS:
        raise ValueError(f"need 1..{MAX_FIT_SESSIONS} sessions")
    known, out = {a.name for a in model.actions}, []
    for plan, readings in pairs:
        if isinstance(plan, str):
            raise ValueError("a plan must be a sequence of action names, not a string")
        names = tuple(plan)
        if not 1 <= len(names) <= MAX_HYBRID_STEPS:
            raise ValueError(f"a session needs 1..{MAX_HYBRID_STEPS} readings")
        for name in names:
            if not isinstance(name, str) or name not in known:
                raise ValueError(f"unknown action {name!r}")
        out.append((names, _readings(readings, len(names))))
    return tuple(out)


def _kind(likelihood: str) -> str:
    if likelihood not in LIKELIHOODS:
        raise ValueError(f"likelihood must be one of {', '.join(LIKELIHOODS)}")
    return likelihood


def _increments(model: HybridModel, sessions: Sessions, likelihood: str, width: float) -> list[float]:
    """``log p(y_t | past)`` of every reading of every session, one after the other."""
    table = {}
    for a in model.actions:
        p01, p10 = _step_probabilities(model.k01 * a.backaction, model.k10 * a.backaction)
        table[a.name] = (p01, p10, a.noise_var, a.reads_reference)
    out: list[float] = []
    for names, ys in sessions:
        steps = [table[name] for name in names]
        if likelihood == "merged":
            out += _merged_increments(model, steps, ys, width)
        elif likelihood == "one-gaussian":
            out += _one_gaussian_increments(model, steps, ys)
        else:
            out += _linear_increments(model, steps, ys)
    return out


def hybrid_log_likelihood(
    model: HybridModel, sessions: Iterable, *, likelihood: str = "merged", width: float = DEFAULT_FIT_WIDTH
) -> float:
    """``log p(readings)`` of independent sessions ``(plan, readings)``."""
    pairs, width = _sessions(model, sessions), _width(width)
    return fsum(_increments(model, pairs, _kind(likelihood), width))


# ---------------------------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HybridFit:
    """Maximum of the likelihood over the parameters ``free``, the others as in the starting model.

    ``model`` carries the estimates; ``std_errors`` are standard errors of the *coordinates* (for a rate or a variance:
    relative standard errors), None for a parameter at the edge of its range, if the information is singular, and always
    for ``"linear"``, whose scores are not differences of a martingale, so that their outer products estimate nothing.
    ``at_edge`` names the parameters whose estimate is an edge of their range up to ``TOLERANCE`` (a rate or a
    variance of zero, ``bias_ar`` of one, ``prior_one`` of zero or one); ``values`` then holds a number close to it.
    Both ``k01`` and ``k10`` are named if they could grow together without bound; only their ratio is then an estimate.
    ``information`` is the sum of the outer products of the scores, in the order of ``free``.
    """

    model: HybridModel
    free: tuple[str, ...]
    log_likelihood: float
    std_errors: tuple[float | None, ...]
    at_edge: tuple[str, ...]
    converged: bool
    reason: str  # "converged" or why not
    iterations: int
    information: tuple[tuple[float, ...], ...]
    likelihood: str
    width: float
    sessions: int
    readings: int
    prior_sd: float | None = None  # None: maximum likelihood; else the penalty of ``fit_hybrid``
    scope: str = HYBRID_FIT_SCOPE

    @property
    def values(self) -> dict[str, float]:
        own = hybrid_parameters(self.model)
        return {name: own[name] for name in self.free}


@dataclass(frozen=True)
class HybridInterval:
    """``low`` / ``high`` in the units of the parameter; an open end is the edge of the range of the parameter."""

    name: str
    level: float
    low: float
    high: float
    low_open: bool
    high_open: bool
    method: str  # "wald" or "likelihood-ratio"
    scope: str = HYBRID_FIT_SCOPE


def _check_names(model: HybridModel, free: Iterable[str]) -> tuple[str, ...]:
    if isinstance(free, str):
        raise ValueError("free must be a collection of parameter names, not a string")
    names, known = tuple(free), hybrid_parameters(model)
    if not names or len(set(names)) != len(names) or any(n not in known for n in names):
        raise ValueError(f"free must hold distinct names out of {', '.join(known)}")
    return names


class _Target:
    """The log-likelihood as a function of the coordinates of the free parameters."""

    def __init__(
        self,
        base: HybridModel,
        sessions: Sessions,
        free: tuple[str, ...],
        likelihood: str,
        width: float,
        centre: Sequence[float] = (),
        prior_sd: float | None = None,
    ):
        self.base, self.sessions, self.free = base, sessions, free
        self.likelihood, self.width = likelihood, width
        self.centre, self.weight = centre, 0.0 if prior_sd is None else 1.0 / prior_sd**2
        self.lower = [-_EDGE] * len(free)
        self.upper = [0.0 if n == "bias_ar" else _EDGE for n in free]

    def model(self, u: Sequence[float]) -> HybridModel:
        return with_parameters(self.base, {n: _from_coordinate(n, v) for n, v in zip(self.free, u, strict=True)})

    def increments(self, u: Sequence[float]) -> list[float]:
        try:
            return _increments(self.model(u), self.sessions, self.likelihood, self.width)
        except (ValueError, OverflowError):  # a trial point outside what a model may be
            return [-inf]

    def penalty(self, u: Sequence[float]) -> float:
        if not self.weight:
            return 0.0
        return 0.5 * self.weight * fsum((v - c) ** 2 for v, c in zip(u, self.centre, strict=True))

    def value(self, u: Sequence[float]) -> float:
        inc = self.increments(u)
        return fsum(inc) - self.penalty(u) if all(map(isfinite, inc)) else -inf

    def scores(self, u: list[float], active: Sequence[int]) -> tuple[list[float], list[list[float]]]:
        """Gradient and sum of the outer products of the scores of the single readings, coordinates ``active``."""
        columns = []
        for j in active:
            up = min(u[j] + STEP, self.upper[j])
            down = up - 2.0 * STEP
            a, b = (self.increments([*u[:j], v, *u[j + 1 :]]) for v in (up, down))
            columns.append([(p - q) / (2.0 * STEP) for p, q in zip(a, b, strict=True)])
        gradient = [fsum(c) for c in columns]
        n = len(columns)
        info = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                info[i][j] = info[j][i] = sum(p * q for p, q in zip(columns[i], columns[j], strict=True))
        if self.weight:
            for i, j in enumerate(active):
                gradient[i] -= self.weight * (u[j] - self.centre[j])
                info[i][i] += self.weight
        return gradient, info


def _corrected(info: list[list[float]], pairs: Sequence[tuple[list[float], list[float]]]) -> list[list[float]]:
    """``info`` after a BFGS update for every pair (step, fall of the gradient over it), the oldest first.

    Where the likelihood is curved less than a fifth of what the matrix says, or the wrong way, the update is damped to
    that fifth (Powell 1978), so the result stays positive definite.
    """
    out = [list(row) for row in info]
    for step, fall in pairs:
        image = [sum(v * s for v, s in zip(row, step, strict=True)) for row in out]
        predicted = sum(s * v for s, v in zip(step, image, strict=True))
        if not predicted > 0.0:
            continue
        seen = sum(s * v for s, v in zip(step, fall, strict=True))
        keep = 1.0 if seen >= 0.2 * predicted else 0.8 * predicted / (predicted - seen)
        mixed = [keep * f + (1.0 - keep) * m for f, m in zip(fall, image, strict=True)]
        seen = sum(s * v for s, v in zip(step, mixed, strict=True))
        for i, row in enumerate(out):
            for j in range(len(row)):
                row[j] += mixed[i] * mixed[j] / seen - image[i] * image[j] / predicted
    return out


def _step(gradient: Sequence[float], info: list[list[float]]) -> tuple[list[float], float] | None:
    """Scoring step and the damping it took to make it a finite direction of ascent."""
    for damping in (0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1.0):
        a = [[v * (1.0 + damping) if i == j else v for j, v in enumerate(row)] for i, row in enumerate(info)]
        step = _solve(a, list(gradient))
        if step is not None and all(map(isfinite, step)):
            if sum(s * g for s, g in zip(step, gradient, strict=True)) > 0.0:
                return step, damping
    return None


@dataclass
class _Search:
    """State of a search: ``held`` are the coordinates at an edge, ``info`` covers the coordinates ``active``."""

    u: list[float]
    value: float
    active: list[int]
    held: frozenset[int] = frozenset()
    info: list[list[float]] = field(default_factory=list)
    converged: bool = False
    reason: str = "iteration limit"
    iterations: int = 0


def _climb(target: _Target, search: _Search) -> None:
    """Scoring with corrected curvature from ``search.u`` until nothing worth ``TOLERANCE`` is left.

    The scores of a badly wrong model are huge, and so is the information made of them: a tiny step then promises
    next to nothing although much is to be had. So a step that gains more than its curvature allows is doubled, and
    the search ends only where no single coordinate gains by a move uphill (``_neighbour``).
    """
    active = search.active
    pairs: list[tuple[list[float], list[float]]] = []
    before: tuple[list[float], list[float]] | None = None

    def moved(u: list[float], moving: list[int], step: list[float], size: float) -> tuple[list[float], float]:
        trial = list(u)
        for s, a in zip(step, moving, strict=True):
            j = active[a]
            trial[j] = min(target.upper[j], max(target.lower[j], u[j] + size * s))
        return trial, target.value(trial)

    while search.iterations < _MAX_ITER:
        search.iterations += 1
        u, value = search.u, search.value
        gradient, info = target.scores(u, active)
        if not all(map(isfinite, gradient)):
            search.reason = "no derivative at the current point"
            return
        search.info = info
        still = set()
        for a, j in enumerate(active):
            bound = (u[j] <= target.lower[j] and gradient[a] <= 0.0) or (u[j] >= target.upper[j] and gradient[a] >= 0.0)
            if bound or (abs(gradient[a]) < TOLERANCE and info[a][a] < TOLERANCE):
                still.add(j)
        search.held = frozenset(still)
        moving = [a for a, j in enumerate(active) if j not in still]
        slope = [gradient[a] for a in moving]
        if before is not None:
            old_u, old_gradient = before
            move = [u[j] - old_u[j] for j in active]
            if max(map(abs, move)) > _NEAR:
                pairs.clear()
            else:
                pairs.append((move, [g - h for g, h in zip(old_gradient, gradient, strict=True)]))
                del pairs[: -len(active)]
        before = (u, gradient)
        curve = _corrected(info, pairs)
        solved = _step(slope, [[curve[a][b] for b in moving] for a in moving]) if any(slope) else None
        if solved is not None:
            step, _damping = solved
            promise = sum(s * g for s, g in zip(step, slope, strict=True))
            longest = _MAX_MOVE / max(map(abs, step))
            size = min(1.0, longest)
            while size * promise >= 0.1 * TOLERANCE:  # below that lie the jumps of the likelihood
                trial, new = moved(u, moving, step, size)
                if new > value:
                    break
                size *= 0.5
            else:
                new = value
            if new > value:
                while new - value > 0.75 * size * promise and size < longest:
                    size = min(2.0 * size, longest)
                    further, best = moved(u, moving, step, size)
                    if best <= new:
                        break
                    trial, new = further, best
                search.u, search.value = trial, new
            if promise >= TOLERANCE and new > value:
                continue
        found = _neighbour(target, search, [(active[a], gradient[a]) for a in moving])
        if found is None:
            search.converged, search.reason = True, "converged"
            return
        search.u, search.value = found


def _neighbour(
    target: _Target, search: _Search, slopes: Sequence[tuple[int, float]]
) -> tuple[list[float], float] | None:
    """A point uphill in one coordinate that is better by more than ``TOLERANCE``, if there is one."""
    for size in (0.3, 0.03, 0.003):
        for j, slope in slopes:
            if abs(slope) * size > 10.0 * TOLERANCE:  # a concave likelihood gains less than the slope says
                v = min(target.upper[j], max(target.lower[j], search.u[j] + (size if slope > 0.0 else -size)))
                trial = [*search.u[:j], v, *search.u[j + 1 :]]
                value = target.value(trial)
                if value > search.value + TOLERANCE:
                    return trial, value
    return None


def _maximise(
    target: _Target, start: list[float], fixed: frozenset[int] = frozenset(), guess: Sequence[float] | None = None
) -> _Search:
    """Local maximum from the coordinates ``start``; those in ``fixed`` are never moved.

    ``guess`` are the values at which held coordinates are tried again, by default those of ``start``.
    """
    guess = start if guess is None else guess
    search = _Search(list(start), target.value(start), [j for j in range(len(start)) if j not in fixed])
    if not isfinite(search.value):
        search.reason = "the readings are impossible at the starting point"
        return search
    tried: set[tuple[int, float]] = set()
    while True:
        _climb(target, search)
        again = False
        for j in search.active:
            flat = j in search.held
            # flat is not yet lost: a long step may have jumped over the maximum; and not flat is not yet inside
            points = [(guess[j], TOLERANCE)] if flat else []
            points += [] if target.weight else [(v, 0.0 if flat else -TOLERANCE) for v in _edges(target, j)]
            for v, gain in points:
                if (j, v) in tried:
                    continue
                tried.add((j, v))
                trial = [*search.u[:j], v, *search.u[j + 1 :]]
                value = target.value(trial)
                if value > search.value + gain:
                    search.u, search.value, again = trial, value, True
                    break
        if not again or search.iterations >= _MAX_ITER:
            return search
        search.converged, search.reason = False, "iteration limit"


def _grid_starts(target: _Target, guess: list[float]) -> list[list[float]]:
    """The best point of a coarse grid around ``guess``, by value alone, and the best of those far away from it."""
    axes = [[v + d for d in _GRID.get(n, (0.0,))] for n, v in zip(target.free, guess, strict=True)]
    ends = list(zip(target.lower, target.upper, strict=True))
    points = [[min(b, max(a, v)) for v, (a, b) in zip(p, ends, strict=True)] for p in product(*axes)]
    ranked = sorted(points, key=target.value, reverse=True)
    far = [p for p in ranked if max(abs(a - b) for a, b in zip(p, ranked[0], strict=True)) >= _FAR]
    return [ranked[0], *far[:1]]


def _edges(target: _Target, j: int) -> list[float]:
    """Coordinates where the parameter stops mattering: at zero, for a share also at one, for a rate also beyond."""
    if target.free[j].startswith(("noise:", "bias_")):
        return [target.lower[j]]
    return [target.lower[j], target.upper[j]]


def _rates_without_bound(target: _Target, best: Sequence[float]) -> tuple[int, ...]:
    """The two rates, if carrying them together to the end of the range costs less than ``TOLERANCE``."""
    if not {"k01", "k10"} <= set(target.free):
        return ()
    pair = target.free.index("k01"), target.free.index("k10")
    shift = min(target.upper[j] - best[j] for j in pair)
    far = [v + shift if j in pair else v for j, v in enumerate(best)]
    return pair if shift > 0.0 and target.value(far) > target.value(best) - TOLERANCE else ()


def fit_hybrid(
    start: HybridModel,
    sessions: Iterable,
    free: Iterable[str] = FREE,
    *,
    likelihood: str = "merged",
    width: float = DEFAULT_FIT_WIDTH,
    prior_sd: float | None = None,
) -> HybridFit:
    """Maximum-likelihood estimates of the parameters ``free`` from independent ``(plan, readings)`` sessions.

    ``start`` gives the starting values of the free parameters and the values of all others. The search is
    local; where much depends on it, start it from several models and compare ``log_likelihood``.

    With ``prior_sd`` the values of ``start`` are taken as a guess and not only as a starting point: every free
    coordinate gets a normal prior around its starting value with this standard deviation (2: a rate or a variance is
    expected within a factor of 7 with probability two thirds), and the result is the posterior mode. What the
    readings do not determine then stays near the guess instead of running to an edge.
    """
    if prior_sd is not None and not (_finite(prior_sd) and 0.0 < prior_sd <= _EDGE):
        raise ValueError(f"prior_sd must be None or a number in (0, {_EDGE:g}]")
    pairs, width = _sessions(start, sessions), _width(width)
    names, kind = _check_names(start, free), _kind(likelihood)
    own = hybrid_parameters(start)
    u = [_to_coordinate(n, own[n]) for n in names]
    for n, v in zip(names, u, strict=True):
        if not -_EDGE < v < (0.0 if n == "bias_ar" else _EDGE):
            raise ValueError(f"the starting value of {n!r} must lie inside its range, not at an edge")

    def aim(stage: str, sd: float | None) -> _Target:
        return _Target(start, pairs, names, stage, width, u, sd)

    def climb(stage: str, here: list[float], sd: float | None = prior_sd) -> tuple[_Target, _Search]:
        target = aim(stage, sd)
        return target, _maximise(target, here, guess=u)

    first = "linear" if kind == "linear" else "one-gaussian"
    starts = _grid_starts(aim(first, prior_sd), u)
    iterations = 0
    if kind != "linear":
        _aim, rough = climb("linear", _grid_starts(aim("linear", None), u)[0], None)
        iterations = rough.iterations
        # an edge of the pseudo-likelihood is no reason to begin the next search at one
        starts.append([g if j in rough.held else v for j, (g, v) in enumerate(zip(u, rough.u, strict=True))])
    silent = list(range(len(u))) if prior_sd is None else []
    for here in (u, *starts):  # a poor start can be blind to what the readings tell
        if silent:
            _gradient, info = aim("one-gaussian", None).scores(here, range(len(u)))
            silent = [j for j in silent if info[j][j] < _NOTHING]
    if silent:
        raise ValueError(f"the readings say nothing about {names[silent[0]]!r} near the starting values")
    ends = [climb(first, s) for s in starts]
    iterations += sum(end.iterations for _target, end in ends)
    target, found = max(ends, key=lambda end: end[1].value)
    if kind == "merged":
        target, found = climb("merged", found.u)
        iterations += found.iterations
    rates = _rates_without_bound(target, found.u)  # one of them stands for their ratio in the information below
    inside = [j for j in range(len(names)) if j not in found.held and j not in rates[1:]]
    errors: list[float | None] = [None] * len(names)
    if found.info and kind != "linear":
        part = [[found.info[a][b] for b in inside] for a in inside]
        for a, j in enumerate(inside):
            column = _solve(part, [1.0 if b == a else 0.0 for b in range(len(inside))])
            errors[j] = sqrt(column[a]) if column is not None and column[a] > 0.0 and j not in rates else None
    return HybridFit(
        target.model(found.u),
        names,
        found.value + target.penalty(found.u),
        tuple(errors),
        tuple(names[j] for j in sorted(found.held.union(rates))),
        found.converged,
        found.reason,
        iterations,
        tuple(tuple(row) for row in found.info),
        kind,
        width,
        len(pairs),
        sum(len(ys) for _names, ys in pairs),
        prior_sd,
    )


# ---------------------------------------------------------------------------------------------
# intervals
# ---------------------------------------------------------------------------------------------


def _own(fit: HybridFit, name: str, level: float) -> int:
    if type(fit) is not HybridFit:
        raise ValueError("fit must be a HybridFit")
    if name not in fit.free:
        raise ValueError(f"{name!r} is not a free parameter of the fit")
    if not _finite(level) or not 0.0 < level < 1.0:
        raise ValueError("level must be a number in (0, 1)")
    return fit.free.index(name)


def _ends(name: str) -> tuple[float, float]:
    """The range of the parameter in the order of the coordinates."""
    return (0.0, 1.0) if name == "prior_one" else (1.0, 0.0) if name == "bias_ar" else (0.0, inf)


def _interval(name: str, level: float, low: float | None, high: float | None, method: str) -> HybridInterval:
    """From two coordinates, None for an open end."""
    first, last = _ends(name)
    a = (first if low is None else _from_coordinate(name, low), low is None)
    b = (last if high is None else _from_coordinate(name, high), high is None)
    if a[0] > b[0]:  # the coordinate of bias_ar falls when the parameter rises
        a, b = b, a
    return HybridInterval(name, float(level), a[0], b[0], a[1], b[1], method)


def wald_interval(fit: HybridFit, name: str, level: float = 0.95) -> HybridInterval:
    """Estimate plus and minus standard errors in the coordinate of the search, carried back to the parameter.

    Open on both sides for a parameter without a standard error.
    """
    j = _own(fit, name, level)
    if fit.likelihood == "linear":
        raise ValueError("a fit of the pseudo-likelihood comes without standard errors")
    error = fit.std_errors[j]
    if error is None:
        return _interval(name, level, None, None, "wald")
    u = _to_coordinate(name, fit.values[name])
    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    return _interval(name, level, u - z * error, u + z * error, "wald")


def _refit(fit: HybridFit, sessions: Iterable) -> tuple[_Target, list[float]]:
    """The likelihood behind ``fit`` and the coordinates of its maximum."""
    if fit.likelihood == "linear":
        raise ValueError("the likelihood ratio of a pseudo-likelihood has no chi-square distribution")
    if fit.prior_sd is not None:
        raise ValueError("a likelihood ratio needs a maximum-likelihood fit, without prior_sd")
    pairs = _sessions(fit.model, sessions)
    if len(pairs) != fit.sessions or sum(len(ys) for _names, ys in pairs) != fit.readings:
        raise ValueError("these are not the sessions of the fit")
    target = _Target(fit.model, pairs, fit.free, fit.likelihood, fit.width)
    best = [_to_coordinate(n, v) for n, v in fit.values.items()]
    if abs(target.value(best) - fit.log_likelihood) > 1e-6 * max(1.0, abs(fit.log_likelihood)):
        raise ValueError("these are not the sessions of the fit")
    return target, best


def likelihood_ratio(fit: HybridFit, sessions: Iterable, name: str, value: float) -> float:
    """``2 (log L(fit) - max log L given name = value)``, the other free parameters fitted again.

    For a value inside the range and many sessions a chi-square variable with one degree of freedom if ``value`` is
    the truth. A negative result means that ``fit`` is not the highest maximum.
    """
    j = _own(fit, name, 0.95)
    first, last = _ends(name)
    if not _finite(value) or not min(first, last) < value < max(first, last):
        raise ValueError(f"the value of {name!r} must lie inside its range")
    target, best = _refit(fit, sessions)
    start = [*best[:j], _to_coordinate(name, value), *best[j + 1 :]]
    return 2.0 * (fit.log_likelihood - _maximise(target, start, frozenset((j,))).value)


def likelihood_interval(fit: HybridFit, sessions: Iterable, name: str, level: float = 0.95) -> HybridInterval:
    """All values of ``name`` whose likelihood-ratio statistic stays below the chi-square quantile (one degree).

    The signed root of the statistic is nearly linear in the coordinate, so a secant finds each end in a few steps. An
    end is open if the statistic stays below the quantile up to the edge of the range (a variance that the
    readings cannot tell from zero). The upper end of a rate is also open if both rates could grow together without
    bound; the end of the range is then met by one of them, and says nothing about the other.
    """
    j = _own(fit, name, level)
    target, best = _refit(fit, sessions)
    endless = j in _rates_without_bound(target, best)
    root = sqrt(chi2_1_quantile(level))
    reach = root * (fit.std_errors[j] or 1.0)

    def excess(v: float, warm: list[float]) -> tuple[float, list[float]]:
        found = _maximise(target, [*warm[:j], v, *warm[j + 1 :]], frozenset((j,)))
        return sqrt(max(0.0, 2.0 * (fit.log_likelihood - found.value))) - root, found.u

    def end(sign: float, bound: float) -> float | None:
        near, below, warm = best[j], -root, best
        far = near + sign * reach
        while True:  # outwards until the statistic exceeds the quantile
            far = max(bound, far) if sign < 0.0 else min(bound, far)
            above, u = excess(far, warm)
            if above > 0.0:
                break
            if far == bound:
                return None
            near, below, warm = far, above, u
            far += sign * max(reach, abs(far - best[j]))
        for _ in range(60):  # secant inside the bracket, never closer to its ends than a twentieth
            share = min(0.95, max(0.05, -below / (above - below)))
            v = near + share * (far - near)
            f, u = excess(v, warm)
            if f > 0.0:
                far, above = v, f
            else:
                near, below, warm = v, f, u
            if abs(f) < 1e-3 or abs(far - near) < 1e-4 * reach:
                return v
        return near

    high = None if endless else end(1.0, target.upper[j])
    return _interval(name, level, end(-1.0, target.lower[j]), high, "likelihood-ratio")


# ---------------------------------------------------------------------------------------------
# planning the number of sessions
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SessionInformation:
    """Fisher information of one session of ``plan`` about the coordinates ``free`` at ``model``, from simulation."""

    model: HybridModel
    plan: tuple[str, ...]
    free: tuple[str, ...]
    information: tuple[tuple[float, ...], ...]
    simulated: int
    scope: str = HYBRID_FIT_SCOPE

    def _variance(self, name: str) -> float:
        if name not in self.free:
            raise ValueError(f"{name!r} is not among the parameters {', '.join(self.free)}")
        j = self.free.index(name)
        column = _solve(
            [list(row) for row in self.information], [1.0 if i == j else 0.0 for i in range(len(self.free))]
        )
        return column[j] if column is not None and column[j] > 0.0 else inf

    def std_error(self, name: str, sessions: int) -> float:
        """Asymptotic standard error of the coordinate of ``name`` after ``sessions`` sessions."""
        if isinstance(sessions, bool) or not isinstance(sessions, int) or sessions < 1:
            raise ValueError("sessions must be a positive integer")
        return sqrt(self._variance(name) / sessions)

    def sessions_for(self, name: str, std_error: float) -> int:
        """Fewest sessions whose asymptotic standard error of the coordinate is at most ``std_error``."""
        if not _finite(std_error) or std_error <= 0.0:
            raise ValueError("std_error must be a positive number")
        need = self._variance(name) / std_error**2
        if not need <= MAX_SESSIONS:
            raise ValueError(f"more than {MAX_SESSIONS} sessions, or no information about {name!r}")
        return max(1, ceil(need))


def session_information(
    model: HybridModel,
    plan: Sequence[str],
    free: Iterable[str] = FREE,
    *,
    sessions: int = 100,
    seed: int = 0,
    width: float = DEFAULT_FIT_WIDTH,
) -> SessionInformation:
    """Information of one session of ``plan``, averaged over ``sessions`` simulated ones.

    Uses that the scores of successive readings are uncorrelated: the mean over sessions of the sum over readings of
    their outer products. The standard errors that follow are those of an efficient estimator with many
    sessions; with few, and near an edge of the range, a real estimator does something else.
    """
    names = _check_names(model, free)
    if isinstance(sessions, bool) or not isinstance(sessions, int) or not 1 <= sessions <= MAX_FIT_SESSIONS:
        raise ValueError(f"sessions must be an int in 1..{MAX_FIT_SESSIONS}")
    data = [(plan, simulate_session(model, plan, stream_seed(seed, i)).readings) for i in range(sessions)]
    target = _Target(model, _sessions(model, data), names, "merged", _width(width))
    own = hybrid_parameters(model)
    u = [_to_coordinate(n, own[n]) for n in names]
    _gradient, info = target.scores(u, range(len(names)))
    matrix = tuple(tuple(v / sessions for v in row) for row in info)
    return SessionInformation(model, tuple(plan), names, matrix, sessions)


def start_information(model: HybridModel) -> dict[str, float]:
    """Most information one session can hold about the two parameters of the start, however long it is.

    In the coordinates of the search: ``prior_one`` (logit) and ``bias_prior_var`` (logarithm). The reciprocal,
    divided by the number of sessions, bounds the variance of every unbiased estimator of the coordinate.
    """
    own = hybrid_parameters(model)
    return {
        "prior_one": own["prior_one"] * (1.0 - own["prior_one"]),
        "bias_prior_var": 0.5 if own["bias_prior_var"] > 0.0 else 0.0,
    }
