"""Switching linear-Gaussian hybrid: exact mixture filter and particle filters (roadmap R14/P1).

The discrete line (``model.py``) and the linear-Gaussian line (``gaussian.py``) are two separate
model families. This module joins them in the smallest form that needs a sequential Monte Carlo
method at all, and keeps an exact answer wherever one exists.

Model (all quantities dimensionless; synthetic, no instrument)
--------------------------------------------------------------
Hidden state ``(x0, x, b)``:

* ``x0`` in {0, 1} -- the bit that was written (never changes), ``P(x0 = 1) = prior_one``;
* ``x``  in {0, 1} -- the current bit, the two-state chain of ``model.py``; ``x = x0`` at the start;
* ``b``  real      -- a sensor offset, ``b ~ N(0, bias_prior_var)``, independent of ``x0``.

One reading with action ``a`` (a ``GaussianAction``; its ``energy`` is not used here):

1. the bit evolves for one time unit under rates ``k01 * backaction(a)`` and ``k10 * backaction(a)``,
2. ``b <- bias_ar * b + u``,  ``u ~ N(0, bias_drift_var)``  (``bias_ar = 1``: the random walk of
   ``gaussian.py``; ``bias_ar < 1``: the AR(1) drift of the early rounds R8/R9),
3. ``y = x + b + v`` for a target read, ``y = b + v`` for a read of a known reference,
   ``v ~ N(0, noise_var(a))``.

A *plan* is the sequence of action names; nothing here chooses actions (planning in this model
is not implemented).

What is exact, and where that stops
-----------------------------------
Given the whole bit path the model is linear-Gaussian in ``b``, so ``b`` is integrated out by a
scalar Kalman filter (Rao-Blackwellisation: Chen & Liu 2000, doi:10.1111/1467-9868.00246;
Doucet, Gordon & Krishnamurthy 2001, doi:10.1109/78.905890). In this model the conditional
variance of ``b`` is the same for every path -- the reading is ``b`` plus a path-dependent known
shift -- and only the conditional mean differs. The posterior after ``t`` readings is a mixture
with one component per bit path, up to ``2**(t+1)`` of them (each target reading doubles the
number of distinct means; a reference reading leaves the mean the same for both bit values):

* ``exact_filter`` carries every component, merging components that agree in ``(x0, x, mean)``.
  It refuses (``ValueError``) once more than ``MAX_EXACT_COMPONENTS`` are needed. Two limits stay
  small for any length and are exact long-sequence anchors: a known offset
  (``bias_prior_var = bias_drift_var = 0``, four components) and a frozen bit
  (``k01 = k10 = 0``, two components).
* ``particle_filter`` approximates the mixture with ``particles`` components:

  - ``"bootstrap"``: the next bit is drawn from the transition, weight = density of the reading;
  - ``"optimal"``: the next bit is drawn given the reading, weight = the particle's predictive
    density of the reading (the proposal that minimises the conditional weight variance:
    Doucet, Godsill & Andrieu 2000, doi:10.1023/A:1008935410038);
  - ``"discrete"``: both successors of every particle are kept and the set is cut back to
    ``particles`` by the resampling of Fearnhead & Clifford 2003, doi:10.1111/1467-9868.00421
    (weights above a threshold ``c`` are kept unchanged, the rest are thinned by one systematic
    draw and get weight ``c``). Nothing is drawn while all components fit into ``particles``,
    so the filter is exact up to that point.

  ``"bootstrap"`` and ``"optimal"`` resample when the effective sample size ``1 / sum(w_i**2)``
  (Kong, Liu & Wong 1994, doi:10.1080/01621459.1994.10476469) falls below
  ``ess_threshold * particles``. Systematic resampling is the default; it has no general
  dominance guarantee over multinomial resampling, stratified resampling has (Douc, Cappe &
  Moulines 2005, arXiv:cs/0507025).

Every filter returns the same per-reading trace: ``P(x = 1 | y_1..y_t)``, ``P(x0 = 1 | y_1..y_t)``,
mean and variance of the offset, the cumulative log-likelihood, the effective sample size, and
the one-step predictive distribution function at the reading (``pit``; uniform on (0, 1) and
independent over ``t`` when the model generated the data and the filter is exact --
Rosenblatt 1952, doi:10.1214/aoms/1177729394; used by ``paired.predictive_check``).

Known limits of the approximation, stated instead of hidden
-----------------------------------------------------------
* The likelihood estimate ``exp(log_likelihood)`` is unbiased for every number of particles
  (Del Moral 2004, doi:10.1007/978-1-4684-9393-1; with resampling decided from the current
  weights the same induction applies); its logarithm is biased downward and its relative
  variance grows with the length of the sequence.
* ``x0`` is a static quantity. A particle filter estimates it through the ancestors that
  survive resampling, and that estimate degrades with the number of resampling steps (path
  degeneracy: Jacob, Murray & Rubenthaler 2015, doi:10.1007/s11222-013-9445-x).
  ``fixed_lag_initial`` freezes the estimate after ``lag`` readings (the fixed-lag idea of
  Kitagawa 1996, doi:10.1080/10618600.1996.10474692): it ignores what later readings say about
  ``x0`` and in exchange does not degrade.
* Stability of the filter in the length of the sequence is a theorem only under mixing
  conditions that this model does not meet (a static bit, a random-walk offset); here it is an
  empirical statement, see ``docs/HYBRID_PROTOCOL.md``.

The independent reference ``tests/_hybrid_oracle.py`` recomputes short sequences without a
Kalman recursion (one multivariate normal density per bit path), sharing no code with this file.

Figures of ``exact_filter`` carry ``scope = HYBRID_SCOPE`` (exact inside the assumed model, up
to floating-point rounding); figures of ``particle_filter`` carry ``scope = PARTICLE_SCOPE``
(a seeded Monte Carlo estimate inside the assumed model). Model error is not quantified.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from math import erfc, exp, fsum, inf, isfinite, log, pi, sqrt
from statistics import NormalDist

from .gaussian import DEFAULT_GAUSSIAN_ACTIONS, GaussianAction
from .model import _finite, _step_probabilities

__all__ = [
    "HYBRID_SCOPE",
    "PARTICLE_SCOPE",
    "MAX_EXACT_COMPONENTS",
    "MAX_HYBRID_STEPS",
    "MAX_PARTICLES",
    "FILTER_KINDS",
    "RESAMPLING_SCHEMES",
    "HybridModel",
    "HybridSession",
    "HybridTrace",
    "DEFAULT_HYBRID_MODEL",
    "simulate_session",
    "exact_filter",
    "particle_filter",
    "fixed_lag_initial",
]

HYBRID_SCOPE = "MODEL_INTERNAL_EXACT_SWITCHING_LINEAR_GAUSSIAN"
PARTICLE_SCOPE = "MONTE_CARLO_ESTIMATE_SWITCHING_LINEAR_GAUSSIAN"
MAX_EXACT_COMPONENTS = 1 << 15
MAX_HYBRID_STEPS = 100_000
MAX_PARTICLES = 1 << 16
FILTER_KINDS = ("bootstrap", "optimal", "discrete")
RESAMPLING_SCHEMES = ("systematic", "stratified", "multinomial")

_STD = NormalDist()
_SQRT2 = sqrt(2.0)
_LOG_2PI = log(2.0 * pi)


@dataclass(frozen=True)
class HybridModel:
    """Bit rates, prior of the written bit, offset process and action catalogue.

    Defaults: the rates of the discrete default hypothesis and the offset variances and action
    catalogue of the Gaussian default model.
    """

    k01: float = 0.07
    k10: float = 0.045
    prior_one: float = 0.5
    bias_prior_var: float = 0.25
    bias_drift_var: float = 0.01
    bias_ar: float = 1.0
    actions: tuple[GaussianAction, ...] = DEFAULT_GAUSSIAN_ACTIONS

    def __post_init__(self) -> None:
        if not _finite(self.k01, self.k10, self.prior_one, self.bias_prior_var, self.bias_drift_var, self.bias_ar):
            raise ValueError("model parameters must be finite real numbers")
        if self.k01 < 0 or self.k10 < 0:
            raise ValueError("rates must be non-negative")
        if not 0 <= self.prior_one <= 1:
            raise ValueError("need 0 <= prior_one <= 1")
        if self.bias_prior_var < 0 or self.bias_drift_var < 0:
            raise ValueError("variances must be non-negative")
        if not 0 <= self.bias_ar <= 1:
            raise ValueError("need 0 <= bias_ar <= 1")
        actions = tuple(self.actions)
        object.__setattr__(self, "actions", actions)
        if not 1 <= len(actions) <= 4 or any(type(a) is not GaussianAction for a in actions):
            raise ValueError("need 1..4 GaussianAction objects")
        if len({a.name for a in actions}) != len(actions):
            raise ValueError("action names must be unique")
        for a in actions:
            if not isfinite(self.k01 * a.backaction) or not isfinite(self.k10 * a.backaction):
                raise ValueError(f"rate * backaction overflows for action {a.name!r}")

    def action(self, name: str) -> GaussianAction:
        for a in self.actions:
            if a.name == name:
                return a
        raise ValueError(f"unknown action {name!r}")


DEFAULT_HYBRID_MODEL = HybridModel()


@dataclass(frozen=True)
class HybridSession:
    """One simulated session: the hidden truth and the readings of a plan."""

    plan: tuple[str, ...]
    seed: int
    initial: int
    states: tuple[int, ...]
    offsets: tuple[float, ...]
    readings: tuple[float, ...]


@dataclass(frozen=True)
class HybridTrace:
    """Filter output, one entry per reading ``t = 1..T`` (all conditional on ``y_1..y_t``).

    ``current`` = ``P(x = 1 | .)``, ``initial`` = ``P(x0 = 1 | .)``, ``bias_mean`` / ``bias_var`` =
    posterior mean and variance of the offset, ``log_likelihood`` = cumulative ``log p(y_1..y_t)``
    (for a particle filter the logarithm of an unbiased estimate), ``pit`` = one-step predictive
    distribution function at ``y_t`` (from the components before the reading), ``ess`` =
    ``1 / sum(w_i**2)`` after the reading and before any resampling, ``resampled`` = whether the
    component set was resampled (or cut back) after the reading, ``components`` = components
    carried into the next reading.
    """

    kind: str
    particles: int
    current: tuple[float, ...]
    initial: tuple[float, ...]
    bias_mean: tuple[float, ...]
    bias_var: tuple[float, ...]
    log_likelihood: tuple[float, ...]
    pit: tuple[float, ...]
    ess: tuple[float, ...]
    resampled: tuple[bool, ...]
    components: tuple[int, ...]
    scope: str

    @property
    def steps(self) -> int:
        return len(self.current)


# ---------------------------------------------------------------------------------------------
# input handling (fail-closed)
# ---------------------------------------------------------------------------------------------


def _steps(model: HybridModel, plan: Sequence[str]) -> tuple[tuple[str, ...], list[tuple[float, float, float, bool]]]:
    """Validated plan and, per reading, ``(p01, p10, noise_var, reads_reference)``."""
    if type(model) is not HybridModel:
        raise ValueError("model must be a HybridModel")
    if isinstance(plan, str):
        raise ValueError("plan must be a sequence of action names, not a string")
    try:
        names = tuple(plan)
    except TypeError as exc:
        raise ValueError("plan must be a sequence of action names") from exc
    if len(names) > MAX_HYBRID_STEPS:
        raise ValueError(f"plan longer than {MAX_HYBRID_STEPS} readings")
    cache: dict[str, tuple[float, float, float, bool]] = {}
    out = []
    for name in names:
        if not isinstance(name, str):
            raise ValueError("plan must be a sequence of action names")
        if name not in cache:
            a = model.action(name)
            p01, p10 = _step_probabilities(model.k01 * a.backaction, model.k10 * a.backaction)
            cache[name] = (p01, p10, a.noise_var, a.reads_reference)
        out.append(cache[name])
    return names, out


def _readings(readings: Sequence[float], n: int) -> tuple[float, ...]:
    try:
        ys = tuple(readings)
    except TypeError as exc:
        raise ValueError("readings must be a sequence of finite real numbers") from exc
    if len(ys) != n:
        raise ValueError(f"need one reading per plan step ({n}), got {len(ys)}")
    if not _finite(*ys):
        raise ValueError("readings must be finite real numbers")
    return tuple(float(y) for y in ys)


def _seed(seed: int) -> random.Random:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    return random.Random(seed)


def _normal(rng: random.Random) -> float:
    """Standard normal draw by inversion of ``rng.random()``.

    ``random()`` is the one stream whose sequence Python guarantees across versions;
    ``gauss()`` is not covered by that guarantee.
    """
    u = rng.random()
    while u == 0.0:
        u = rng.random()
    return _STD.inv_cdf(u)


def _cdf(z: float) -> float:
    return 0.5 * erfc(-z / _SQRT2)


def _log(v: float) -> float:
    return log(v) if v > 0.0 else -inf


# ---------------------------------------------------------------------------------------------
# generator
# ---------------------------------------------------------------------------------------------


def simulate_session(model: HybridModel, plan: Sequence[str], seed: int) -> HybridSession:
    """Draw the hidden truth and the readings of ``plan`` from the model (seeded, reproducible)."""
    names, steps = _steps(model, plan)
    rng = _seed(seed)
    x0 = 1 if rng.random() < model.prior_one else 0
    b = sqrt(model.bias_prior_var) * _normal(rng)
    drift_sd = sqrt(model.bias_drift_var)
    x = x0
    states, offsets, readings = [], [], []
    for p01, p10, noise_var, is_ref in steps:
        if rng.random() < (p01 if x == 0 else p10):
            x = 1 - x
        b = model.bias_ar * b + drift_sd * _normal(rng)
        y = (0 if is_ref else x) + b + sqrt(noise_var) * _normal(rng)
        states.append(x)
        offsets.append(b)
        readings.append(y)
    return HybridSession(names, seed, x0, tuple(states), tuple(offsets), tuple(readings))


# ---------------------------------------------------------------------------------------------
# mixture bookkeeping shared by the exact filter and the discrete particle filter
# ---------------------------------------------------------------------------------------------

_Key = tuple[int, int, float]  # (x0, x, conditional mean of the offset)


def _kalman(p_var: float, rho: float, drift_var: float, noise_var: float) -> tuple[float, float, float]:
    """Innovation variance, gain and posterior variance of the offset (the same for every path)."""
    p_pred = rho * rho * p_var + drift_var
    s = p_pred + noise_var
    return s, p_pred / s, p_pred * noise_var / s


def _expand(
    comps: dict[_Key, float], step: tuple[float, float, float, bool], y: float, rho: float, s: float, gain: float
) -> tuple[dict[_Key, float], float, float]:
    """Condition normalised components on one reading.

    Every component gets both successors of its bit (a transition of probability zero is
    dropped); successors that agree in ``(x0, x, mean)`` are merged. Returns the normalised
    successors, ``log p(y | past)`` and the predictive distribution function at ``y``.
    """
    p01, p10, _noise, is_ref = step
    sd = sqrt(s)
    half = 0.5 / s
    cands: list[tuple[_Key, float, float]] = []
    pit_terms = []
    for (x0, x, m), w in comps.items():
        mp = rho * m
        r0 = y - mp
        probs = (1.0 - p01, p01) if x == 0 else (p10, 1.0 - p10)
        for xn in (0, 1):
            pw = w * probs[xn]
            if pw == 0.0:
                continue
            resid = r0 if (is_ref or xn == 0) else r0 - 1.0
            cands.append(((x0, xn, mp + gain * resid), pw, -half * resid * resid))
            pit_terms.append(pw * _cdf(resid / sd))
    top = max((c[2] for c in cands), default=-inf)
    if not isfinite(top):
        raise ArithmeticError("every component has zero density at the reading")
    merged: dict[_Key, float] = {}
    for key, pw, e in cands:
        merged[key] = merged.get(key, 0.0) + pw * exp(e - top)
    total = fsum(merged.values())
    if not total > 0.0 or not isfinite(total):
        raise ArithmeticError("component weights vanished at the reading")
    out = {key: v / total for key, v in merged.items() if v > 0.0}
    return out, top + log(total) - 0.5 * (_LOG_2PI + log(s)), min(1.0, fsum(pit_terms))


def _summary(comps: dict[_Key, float], p_var: float) -> tuple[float, float, float, float, float]:
    """``P(x = 1)``, ``P(x0 = 1)``, offset mean, offset variance, effective sample size."""
    current = fsum(w for (_x0, x, _m), w in comps.items() if x == 1)
    initial = fsum(w for (x0, _x, _m), w in comps.items() if x0 == 1)
    mean = fsum(w * m for (_x0, _x, m), w in comps.items())
    spread = fsum(w * (m - mean) ** 2 for (_x0, _x, m), w in comps.items())
    ess = 1.0 / fsum(w * w for w in comps.values())
    return min(1.0, current), min(1.0, initial), mean, p_var + spread, ess


def _prior_components(model: HybridModel) -> dict[_Key, float]:
    comps = {(0, 0, 0.0): 1.0 - model.prior_one, (1, 1, 0.0): model.prior_one}
    return {k: w for k, w in comps.items() if w > 0.0}


class _Recorder:
    """Collects the per-reading columns of a ``HybridTrace``."""

    def __init__(self) -> None:
        self.cols: tuple[list, ...] = tuple([] for _ in range(9))
        self.loglik = 0.0

    def add(self, summary, log_inc: float, pit: float, resampled: bool, components: int) -> None:
        self.loglik += log_inc
        row = (*summary[:4], self.loglik, pit, summary[4], resampled, components)
        for col, v in zip(self.cols, row, strict=True):
            col.append(v)

    def trace(self, kind: str, particles: int, scope: str) -> HybridTrace:
        return HybridTrace(kind, particles, *(tuple(c) for c in self.cols), scope)


def exact_filter(model: HybridModel, plan: Sequence[str], readings: Sequence[float]) -> HybridTrace:
    """Exact posterior after every reading (all bit paths, merged where they coincide).

    Raises ``ValueError`` when more than ``MAX_EXACT_COMPONENTS`` components are needed.
    """
    _names, steps = _steps(model, plan)
    ys = _readings(readings, len(steps))
    comps = _prior_components(model)
    p_var = model.bias_prior_var
    rec = _Recorder()
    for t, (step, y) in enumerate(zip(steps, ys, strict=True), start=1):
        s, gain, p_var = _kalman(p_var, model.bias_ar, model.bias_drift_var, step[2])
        comps, log_inc, pit = _expand(comps, step, y, model.bias_ar, s, gain)
        if len(comps) > MAX_EXACT_COMPONENTS:
            raise ValueError(
                f"exact filter needs {len(comps)} components after reading {t} "
                f"(limit {MAX_EXACT_COMPONENTS}); use particle_filter for this sequence"
            )
        rec.add(_summary(comps, p_var), log_inc, pit, False, len(comps))
    return rec.trace("exact", 0, HYBRID_SCOPE)


# ---------------------------------------------------------------------------------------------
# resampling
# ---------------------------------------------------------------------------------------------


def _resample_indices(weights: Sequence[float], scheme: str, rng: random.Random) -> list[int]:
    """``len(weights)`` ancestor indices; every scheme has ``E[count_i] = n * w_i``."""
    n = len(weights)
    if scheme == "systematic":
        u = rng.random()
        points = [(u + k) / n for k in range(n)]
    elif scheme == "stratified":
        points = [(rng.random() + k) / n for k in range(n)]
    else:
        points = sorted(rng.random() for _ in range(n))
    last = max(i for i, w in enumerate(weights) if w > 0.0)  # rounding must not select a dead tail
    out = []
    i = 0
    cum = weights[0]
    for p in points:
        while p >= cum and i < last:
            i += 1
            cum += weights[i]
        out.append(i)
    return out


def _optimal_resample(weights: Sequence[float], n: int, u: float) -> list[tuple[int, float]]:
    """Fearnhead-Clifford resampling of positive normalised weights to exactly ``n`` survivors.

    With ``c`` the solution of ``sum_i min(1, w_i / c) = n``: weights ``>= c`` are kept
    unchanged; the others are thinned by one systematic draw of step ``c`` (in their given
    order, so each is chosen at most once) and get weight ``c``. Unbiased (``E[new_i] = w_i``)
    and mass-preserving. Returns ``(index, new_weight)`` in the given order; ``u`` is the one
    uniform draw.
    """
    m = len(weights)
    order = sorted(range(m), key=weights.__getitem__, reverse=True)
    rest = fsum(weights)
    kept = 0
    while kept < n - 1 and weights[order[kept]] * (n - kept) >= rest:
        rest -= weights[order[kept]]
        kept += 1
    keep = set(order[:kept])
    low = [i for i in range(m) if i not in keep]
    need = n - kept
    c = fsum(weights[i] for i in low) / need
    picked = set()
    pos = u * c
    cum = 0.0
    for i in low:
        cum += weights[i]
        if pos < cum and len(picked) < need:
            picked.add(i)
            pos += c
    for i in reversed(low):  # rounding at the upper end can leave the last point unassigned
        if len(picked) == need:
            break
        picked.add(i)
    return [(i, weights[i] if i in keep else c) for i in range(m) if i in keep or i in picked]


# ---------------------------------------------------------------------------------------------
# particle filters
# ---------------------------------------------------------------------------------------------


def _discrete(model: HybridModel, steps, ys, n: int, rng: random.Random) -> HybridTrace:
    comps = _prior_components(model)
    p_var = model.bias_prior_var
    rec = _Recorder()
    for step, y in zip(steps, ys, strict=True):
        s, gain, p_var = _kalman(p_var, model.bias_ar, model.bias_drift_var, step[2])
        comps, log_inc, pit = _expand(comps, step, y, model.bias_ar, s, gain)
        summary = _summary(comps, p_var)
        cut = len(comps) > n
        if cut:
            keys = list(comps)
            survivors = _optimal_resample([comps[k] for k in keys], n, rng.random())
            total = fsum(w for _i, w in survivors)
            comps = {keys[i]: w / total for i, w in survivors}
        rec.add(summary, log_inc, pit, cut, len(comps))
    return rec.trace("discrete", n, PARTICLE_SCOPE)


def _sampled(
    model: HybridModel, steps, ys, n: int, kind: str, rng: random.Random, scheme: str, threshold: float
) -> HybridTrace:
    """Rao-Blackwellised particle filter with the transition (``bootstrap``) or the optimal proposal."""
    rho, drift_var = model.bias_ar, model.bias_drift_var
    if model.prior_one <= 0.0 or model.prior_one >= 1.0:
        x0s = [int(model.prior_one)] * n
        ws = [1.0 / n] * n
    else:  # both values of the written bit start with half of the particles and their prior weight
        n1 = n // 2
        n0 = n - n1
        x0s = [0] * n0 + [1] * n1
        ws = [(1.0 - model.prior_one) / n0] * n0 + [model.prior_one / n1] * n1
    xs = list(x0s)
    ms = [0.0] * n
    p_var = model.bias_prior_var
    bootstrap = kind == "bootstrap"
    rec = _Recorder()
    for (p01, p10, noise_var, is_ref), y in zip(steps, ys, strict=True):
        s, gain, p_var = _kalman(p_var, rho, drift_var, noise_var)
        sd = sqrt(s)
        half = 0.5 / s
        stay1 = 1.0 - p10
        log_stay0, log_p01, log_p10, log_stay1 = (_log(v) for v in (1.0 - p01, p01, p10, stay1))
        es = [0.0] * n
        pit_terms = [0.0] * n
        for i in range(n):
            mp = rho * ms[i]
            p1 = p01 if xs[i] == 0 else stay1  # P(next bit = 1 | bit)
            r0 = y - mp
            if is_ref:
                xn = 1 if rng.random() < p1 else 0
                resid = r0
                e = -half * r0 * r0
                pit_terms[i] = ws[i] * _cdf(r0 / sd)
            else:
                r1 = r0 - 1.0
                pit_terms[i] = ws[i] * ((1.0 - p1) * _cdf(r0 / sd) + p1 * _cdf(r1 / sd))
                if bootstrap:
                    xn = 1 if rng.random() < p1 else 0
                    resid = r1 if xn else r0
                    e = -half * resid * resid
                else:
                    a0 = (log_stay0 if xs[i] == 0 else log_p10) - half * r0 * r0
                    a1 = (log_p01 if xs[i] == 0 else log_stay1) - half * r1 * r1
                    top = a0 if a0 >= a1 else a1
                    if top == -inf:  # both successors have zero density (overflowing residual)
                        xn = 1 if rng.random() < p1 else 0
                        e = -inf
                    else:
                        l1 = exp(a1 - top)
                        both = exp(a0 - top) + l1
                        xn = 1 if rng.random() * both < l1 else 0
                        e = top + log(both)
                    resid = r1 if xn else r0
            ms[i] = mp + gain * resid
            xs[i] = xn
            es[i] = e
        top = max(es)
        if not isfinite(top):
            raise ArithmeticError("every particle has zero density at the reading")
        ws = [w * exp(e - top) for w, e in zip(ws, es, strict=True)]
        total = fsum(ws)
        if not total > 0.0 or not isfinite(total):
            raise ArithmeticError("particle weights vanished at the reading")
        ws = [w / total for w in ws]
        current = fsum(w for w, x in zip(ws, xs, strict=True) if x == 1)
        initial = fsum(w for w, x0 in zip(ws, x0s, strict=True) if x0 == 1)
        mean = fsum(w * m for w, m in zip(ws, ms, strict=True))
        spread = fsum(w * (m - mean) ** 2 for w, m in zip(ws, ms, strict=True))
        ess = 1.0 / fsum(w * w for w in ws)
        resample = ess < threshold * n
        if resample:
            idx = _resample_indices(ws, scheme, rng)
            x0s = [x0s[i] for i in idx]
            xs = [xs[i] for i in idx]
            ms = [ms[i] for i in idx]
            ws = [1.0 / n] * n
        summary = (min(1.0, current), min(1.0, initial), mean, p_var + spread, ess)
        rec.add(summary, top + log(total) - 0.5 * (_LOG_2PI + log(s)), min(1.0, fsum(pit_terms)), resample, n)
    return rec.trace(kind, n, PARTICLE_SCOPE)


def particle_filter(
    model: HybridModel,
    plan: Sequence[str],
    readings: Sequence[float],
    *,
    particles: int,
    kind: str = "discrete",
    seed: int = 0,
    resampling: str | None = None,
    ess_threshold: float | None = None,
) -> HybridTrace:
    """Approximate posterior after every reading with ``particles`` weighted components.

    ``kind`` is one of ``FILTER_KINDS`` (default ``"discrete"``). ``resampling`` (default
    ``"systematic"``) and ``ess_threshold`` (default 0.5; 0 never resamples, 1 resamples whenever
    the weights are unequal) apply to ``"bootstrap"`` and ``"optimal"``; ``"discrete"`` has its
    own resampling and refuses both arguments. The same ``seed`` gives the same trace on the
    same platform.
    """
    _names, steps = _steps(model, plan)
    ys = _readings(readings, len(steps))
    if isinstance(particles, bool) or not isinstance(particles, int) or not 2 <= particles <= MAX_PARTICLES:
        raise ValueError(f"particles must be an integer in 2..{MAX_PARTICLES}")
    if kind not in FILTER_KINDS:
        raise ValueError(f"kind must be one of {FILTER_KINDS}")
    rng = _seed(seed)
    if kind == "discrete":
        if resampling is not None or ess_threshold is not None:
            raise ValueError("the discrete filter has its own resampling; resampling/ess_threshold do not apply")
        return _discrete(model, steps, ys, particles, rng)
    scheme = "systematic" if resampling is None else resampling
    if scheme not in RESAMPLING_SCHEMES:
        raise ValueError(f"resampling must be one of {RESAMPLING_SCHEMES}")
    threshold = 0.5 if ess_threshold is None else ess_threshold
    if not _finite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("need 0 <= ess_threshold <= 1")
    return _sampled(model, steps, ys, particles, kind, rng, scheme, threshold)


def fixed_lag_initial(trace: HybridTrace, lag: int) -> float:
    """``P(x0 = 1 | y_1..y_min(lag, T))``: the estimate of the written bit frozen after ``lag`` readings.

    For a particle filter this trades a bias (readings after ``lag`` are ignored) for an
    estimate that no longer degrades with further resampling steps.
    """
    if type(trace) is not HybridTrace:
        raise ValueError("trace must be a HybridTrace")
    if isinstance(lag, bool) or not isinstance(lag, int) or lag < 1:
        raise ValueError("lag must be a positive integer")
    if trace.steps == 0:
        raise ValueError("the trace has no readings")
    return trace.initial[min(lag, trace.steps) - 1]
