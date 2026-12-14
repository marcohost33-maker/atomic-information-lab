"""Session-paired evaluation: paired intervals, multiplicity and a predictive check (roadmap R14/P1).

Why pairing by session needs no exact reference
-----------------------------------------------
Let ``X`` in {0, 1} be a hidden quantity of a simulated session, ``p = P(X = 1 | data)`` its exact
posterior probability and ``q`` any forecast that is a function of the data and of random numbers
that are independent of ``X`` given the data (the seed of a particle filter). Then

    E[(X - q)^2 | data, seed] = p * (1 - p) + (p - q)^2 .

The first term does not depend on the forecast. Scored on the *same* sessions, the difference of
the realised Brier scores of two forecasts ``A`` and ``B`` therefore has expectation
``E[(p - q_A)^2] - E[(p - q_B)^2]``: the difference of their mean squared errors against the
exact posterior, which is never computed. This is the entropy/divergence decomposition of a
proper score (Brier 1950; Gneiting & Raftery 2007, doi:10.1198/016214506000001437; in this
form: Kull & Flach 2015, doi:10.1007/978-3-319-23528-8_5) and holds for sequences of any
length. ``tests/test_r37_hybrid.py`` checks it against the exact filter on short sequences.

Sessions drawn with different seeds are independent, so the per-session differences are
independent and identically distributed and ``paired_difference`` is a one-sample interval on
their mean (normal approximation; at least ``MIN_SESSIONS`` sessions). Pairing is not a
guarantee of a smaller variance than two independent samples (Glasserman & Yao 1992,
doi:10.1287/mnsc.38.6.884); it is used here because it removes the common term
``p * (1 - p)``, not because of a variance argument. Readings inside one session are serially
dependent and are never treated as independent units.

Several comparisons at once are corrected with ``holm`` (Holm 1979, Scand. J. Statist. 6(2),
65-70): it controls the family-wise error rate without assumptions on the dependence between
the tests.

A *factor* between two mean squared errors (how much smaller is the error with four times the
particles, how much larger is it late in a sequence than early) is a ratio of two means over the
same sessions. ``ratio_of_means`` gives it with an interval on the logarithmic scale by the delta
method (Oehlert 1992, doi:10.1080/00031305.1992.10475842): with ``u_i = a_i / mean(a) -
b_i / mean(b)``, the variance of ``log(mean(a) / mean(b))`` is approximately ``var(u) / n``. The
covariance between numerator and denominator is inside ``u_i``, so the pairing is used, not
assumed away. The interval is asymptotic; squared errors of a particle filter have heavy right
tails, for which it is too narrow when few sessions carry most of a mean.

A test on a mean has little power when few sessions carry most of that mean: in R38 a single
session of 2000 carried up to 76 % of a mean squared error, and a difference by nine orders of
magnitude was not significant (H17, ``docs/FINDINGS.md`` N-63). ``sign_test`` asks a question
that needs no moments: in how many sessions is ``a_i`` larger than ``b_i``? If neither is more
often the larger one, the number of positive differences among the ``m`` non-tied sessions is
binomial ``(m, 1/2)``, so the p-value is exact for every ``m`` (Dixon & Mood 1946,
doi:10.1080/01621459.1946.10501898); tied sessions carry no sign and are dropped. It is a
statement about the *median* of the differences, not about their mean -- a forecast can be closer
in most sessions and worse on average -- so it is reported next to the mean, not instead of it.
``spearman`` is the rank correlation (Spearman 1904, doi:10.2307/1412159), used to describe how
two figures order a set of cells; cells of a designed grid are not a random sample, so no
p-value comes with it.

Predictive check (falsification from the readings alone)
--------------------------------------------------------
``predictive_check`` uses only what an instrument would deliver, the readings: if the model
generated them and the filter is exact, the one-step predictive distribution function at each
reading (``HybridTrace.pit``) is uniform on (0, 1) and independent over time (Rosenblatt 1952,
doi:10.1214/aoms/1177729394; Diebold, Gunther & Tay 1998, doi:10.2307/2527342). The values are
mapped to standard normal scores ``z_t`` and three moments are tested, following the idea of
Berkowitz 2001 (doi:10.1198/07350010152596718) with score-type statistics instead of a
likelihood ratio: the mean (a constant shift), the variance (too much or too little spread,
Wilson-Hilferty cube-root transform of the chi-square statistic) and the lag-one product
(serial dependence left in the readings). Each statistic is standard normal under the model.
A fourth component looks at the single most extreme value: with ``m`` the smallest distance of
a value from 0 or 1, ``P(m <= a) = 1 - (1 - 2a)**n`` exactly under the model, which catches one
reading the model calls practically impossible (a glitch) that the three averages dilute. The
smallest of the four p-values is multiplied by four (Bonferroni). A rejection falsifies "model
and filter together"; with a particle filter the approximation error is part of what is tested.
Not rejecting is no confirmation: departures that leave these four statistics unchanged are
invisible to the check.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from math import comb, erfc, exp, expm1, fsum, inf, log1p, sqrt
from statistics import NormalDist

from .model import _finite

__all__ = [
    "MIN_SESSIONS",
    "MeanInterval",
    "MeanRatio",
    "PairedDifference",
    "PredictiveCheck",
    "SignTest",
    "brier",
    "mean_interval",
    "paired_difference",
    "paired_brier",
    "ratio_of_means",
    "sign_test",
    "spearman",
    "holm",
    "predictive_check",
    "stream_seed",
]

MIN_SESSIONS = 30
_PIT_CLIP = 1e-12
_STD = NormalDist()
_SQRT2 = sqrt(2.0)


@dataclass(frozen=True)
class MeanInterval:
    """Mean of independent values with a normal-approximation interval."""

    n: int
    mean: float
    std_error: float
    low: float
    high: float
    confidence: float


@dataclass(frozen=True)
class PairedDifference:
    """Mean per-session difference ``a - b`` with interval, z-score and two-sided p-value."""

    n: int
    mean_a: float
    mean_b: float
    difference: float
    std_error: float
    low: float
    high: float
    z: float
    p_value: float
    confidence: float


@dataclass(frozen=True)
class MeanRatio:
    """Ratio ``mean(a) / mean(b)`` over the same sessions with a delta-method interval."""

    n: int
    mean_a: float
    mean_b: float
    ratio: float
    log_std_error: float
    low: float
    high: float
    confidence: float


@dataclass(frozen=True)
class SignTest:
    """Signs of the per-session differences ``a - b`` with the exact two-sided p-value.

    ``share`` is ``positive / (positive + negative)`` (0.5 when every session ties).
    """

    n: int
    positive: int
    negative: int
    ties: int
    share: float
    p_value: float


@dataclass(frozen=True)
class PredictiveCheck:
    """Three standard-normal scores, the extreme-value p-value and the combined decision."""

    n: int
    z_mean: float
    z_variance: float
    z_autocorrelation: float
    p_extreme: float
    p_value: float
    level: float
    reject: bool


def _values(values: Sequence[float], what: str) -> tuple[float, ...]:
    try:
        out = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{what} must be a sequence of finite real numbers") from exc
    if not _finite(*out):
        raise ValueError(f"{what} must be a sequence of finite real numbers")
    return out


def _probability(value: float, what: str) -> None:
    if not _finite(value) or not 0 < value < 1:
        raise ValueError(f"need 0 < {what} < 1")


def _two_sided(z: float) -> float:
    return erfc(abs(z) / _SQRT2)


def brier(outcome: int, forecast: float) -> float:
    """Squared error ``(outcome - forecast)**2`` of a probability forecast for a binary outcome."""
    if isinstance(outcome, bool) or outcome not in (0, 1):
        raise ValueError("outcome must be 0 or 1")
    if not _finite(forecast) or not 0 <= forecast <= 1:
        raise ValueError("forecast must be a probability")
    return (outcome - forecast) ** 2


def mean_interval(values: Sequence[float], confidence: float = 0.95) -> MeanInterval:
    """Mean, standard error and normal-approximation interval of at least ``MIN_SESSIONS`` values."""
    xs = _values(values, "values")
    _probability(confidence, "confidence")
    n = len(xs)
    if n < MIN_SESSIONS:
        raise ValueError(f"need at least {MIN_SESSIONS} independent sessions, got {n}")
    mean = fsum(xs) / n
    se = sqrt(fsum((x - mean) ** 2 for x in xs) / (n - 1) / n)
    half = _STD.inv_cdf(0.5 + confidence / 2.0) * se
    return MeanInterval(n, mean, se, mean - half, mean + half, confidence)


def paired_difference(a: Sequence[float], b: Sequence[float], confidence: float = 0.95) -> PairedDifference:
    """Interval and test for the mean of ``a_i - b_i`` over sessions ``i`` (same sessions in both)."""
    xa, xb = _values(a, "a"), _values(b, "b")
    if len(xa) != len(xb):
        raise ValueError("paired samples must have the same length")
    iv = mean_interval([u - v for u, v in zip(xa, xb, strict=True)], confidence)
    if iv.std_error > 0.0:
        z = iv.mean / iv.std_error
    else:
        z = 0.0 if iv.mean == 0.0 else (inf if iv.mean > 0.0 else -inf)
    n = iv.n
    return PairedDifference(
        n, fsum(xa) / n, fsum(xb) / n, iv.mean, iv.std_error, iv.low, iv.high, z, _two_sided(z), confidence
    )


def paired_brier(
    outcomes: Sequence[int], forecasts_a: Sequence[float], forecasts_b: Sequence[float], confidence: float = 0.95
) -> PairedDifference:
    """``paired_difference`` of the Brier scores of two forecasts on the same sessions.

    The mean difference estimates ``E[(p - q_A)^2] - E[(p - q_B)^2]`` (see the module docstring):
    negative means ``A`` is closer to the exact posterior probability.
    """
    try:
        xs, qa, qb = tuple(outcomes), tuple(forecasts_a), tuple(forecasts_b)
    except TypeError as exc:
        raise ValueError("outcomes and forecasts must be sequences") from exc
    if not len(xs) == len(qa) == len(qb):
        raise ValueError("outcomes and forecasts must have the same length")
    return paired_difference(
        [brier(x, q) for x, q in zip(xs, qa, strict=True)],
        [brier(x, q) for x, q in zip(xs, qb, strict=True)],
        confidence,
    )


def ratio_of_means(a: Sequence[float], b: Sequence[float], confidence: float = 0.95) -> MeanRatio:
    """``mean(a) / mean(b)`` with an interval, for values of the same sessions in both samples.

    Both means must be positive (the values themselves may be zero or negative). The interval is
    ``ratio * exp(-/+ z * log_std_error)`` with the delta-method standard error of the logarithm;
    see the module docstring for what it assumes.
    """
    xa, xb = _values(a, "a"), _values(b, "b")
    if len(xa) != len(xb):
        raise ValueError("paired samples must have the same length")
    _probability(confidence, "confidence")
    n = len(xa)
    if n < MIN_SESSIONS:
        raise ValueError(f"need at least {MIN_SESSIONS} independent sessions, got {n}")
    mean_a, mean_b = fsum(xa) / n, fsum(xb) / n
    if not mean_a > 0.0 or not mean_b > 0.0:
        raise ValueError("both means must be positive")
    us = [u / mean_a - v / mean_b for u, v in zip(xa, xb, strict=True)]
    centre = fsum(us) / n
    log_se = sqrt(fsum((u - centre) ** 2 for u in us) / (n - 1) / n)
    ratio = mean_a / mean_b
    spread = exp(_STD.inv_cdf(0.5 + confidence / 2.0) * log_se)
    return MeanRatio(n, mean_a, mean_b, ratio, log_se, ratio / spread, ratio * spread, confidence)


def sign_test(a: Sequence[float], b: Sequence[float]) -> SignTest:
    """Exact sign test for ``a_i > b_i`` as often as ``a_i < b_i`` over sessions ``i``.

    Two-sided: twice the probability that a binomial ``(m, 1/2)`` count is at most the smaller of
    the two counts, capped at 1, with ``m`` the number of sessions that do not tie. Every session
    tied gives ``p_value = 1``. A p-value below the smallest positive float is returned as 0.
    """
    xa, xb = _values(a, "a"), _values(b, "b")
    if len(xa) != len(xb):
        raise ValueError("paired samples must have the same length")
    n = len(xa)
    if n < 1:
        raise ValueError("need at least one session")
    positive = sum(u > v for u, v in zip(xa, xb, strict=True))
    negative = sum(u < v for u, v in zip(xa, xb, strict=True))
    m = positive + negative
    if m == 0:
        return SignTest(n, 0, 0, n, 0.5, 1.0)
    tail = sum(comb(m, j) for j in range(min(positive, negative) + 1))
    return SignTest(n, positive, negative, n - m, positive / m, min(1.0, 2 * tail / 2**m))


def _average_ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman's rank correlation of two samples of the same cells (average ranks for ties).

    Needs at least three pairs and more than one distinct value in each sample.
    """
    xa, xb = _values(a, "a"), _values(b, "b")
    if len(xa) != len(xb):
        raise ValueError("paired samples must have the same length")
    n = len(xa)
    if n < 3:
        raise ValueError("need at least three pairs")
    ra, rb = _average_ranks(xa), _average_ranks(xb)
    centre = (n + 1) / 2.0
    da, db = [r - centre for r in ra], [r - centre for r in rb]
    va, vb = fsum(d * d for d in da), fsum(d * d for d in db)
    if va == 0.0 or vb == 0.0:
        raise ValueError("rank correlation is undefined for a constant sample")
    return fsum(u * v for u, v in zip(da, db, strict=True)) / sqrt(va * vb)


def holm(p_values: Sequence[float], alpha: float = 0.05) -> tuple[bool, ...]:
    """Holm's step-down procedure: which hypotheses are rejected at family-wise level ``alpha``."""
    ps = _values(p_values, "p_values")
    _probability(alpha, "alpha")
    if any(not 0 <= p <= 1 for p in ps):
        raise ValueError("p-values must lie in [0, 1]")
    m = len(ps)
    reject = [False] * m
    for rank, i in enumerate(sorted(range(m), key=ps.__getitem__)):
        if ps[i] > alpha / (m - rank):
            break
        reject[i] = True
    return tuple(reject)


def predictive_check(pit: Sequence[float], level: float = 0.05) -> PredictiveCheck:
    """Test the predictive distribution values of one session (at least ``MIN_SESSIONS`` readings).

    Returns the three standard-normal scores, the p-value of the most extreme value, the
    Bonferroni-adjusted p-value of all four and the decision at ``level``. See the module
    docstring for what a rejection does and does not mean.
    """
    us = _values(pit, "pit")
    _probability(level, "level")
    if any(not 0 <= u <= 1 for u in us):
        raise ValueError("pit values must lie in [0, 1]")
    n = len(us)
    if n < MIN_SESSIONS:
        raise ValueError(f"need at least {MIN_SESSIONS} readings, got {n}")
    us = [min(1.0 - _PIT_CLIP, max(_PIT_CLIP, u)) for u in us]
    zs = [_STD.inv_cdf(u) for u in us]
    z_mean = fsum(zs) / sqrt(n)
    spread = 2.0 / (9.0 * n)
    z_var = ((fsum(z * z for z in zs) / n) ** (1.0 / 3.0) - (1.0 - spread)) / sqrt(spread)
    z_acf = fsum(zs[t] * zs[t - 1] for t in range(1, n)) / sqrt(n - 1)
    closest = min(min(u, 1.0 - u) for u in us)
    p_extreme = 1.0 if closest >= 0.5 else -expm1(n * log1p(-2.0 * closest))
    p = min(1.0, 4.0 * min(p_extreme, *(_two_sided(z) for z in (z_mean, z_var, z_acf))))
    return PredictiveCheck(n, z_mean, z_var, z_acf, p_extreme, p, level, p < level)


def stream_seed(base: int, *index: int) -> int:
    """A reproducible 63-bit seed for the random stream ``(base, *index)``.

    Derived with SHA-256, so it is the same on every platform and Python version (``hash()`` of a
    string is salted per process) and nearby indices give unrelated streams.
    """
    parts = (base, *index)
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in parts):
        raise ValueError("seed components must be non-negative integers")
    digest = hashlib.sha256(("ail-stream:" + ",".join(str(v) for v in parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1
