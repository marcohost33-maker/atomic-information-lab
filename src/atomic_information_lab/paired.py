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

Few clusters instead of many sessions (R40)
-------------------------------------------
Cells of one designed grid share a base setting, so their figures are not independent; when the
unit of inference is the base setting, there are a handful of values, one per cluster, and a
normal approximation has nothing to rest on. ``sign_flip_test`` is the exact randomisation test
of Fisher (1935, *The Design of Experiments*, section 21) for such values: if each cluster value
is symmetric about zero under the null hypothesis, every one of the ``2**k`` sign patterns is
equally likely, and the p-value is the share of patterns whose absolute sum is at least the
observed one. It is exact for every ``k``; its smallest attainable two-sided value is
``2 / 2**k`` (0.0078 for eight clusters, 0.00049 for twelve), which bounds how many such tests a
family can hold. ``cluster_t_test`` is the t-statistic on the cluster values with ``k - 1``
degrees of freedom (Ibragimov & Mueller 2010, doi:10.1198/jbes.2009.08046): valid for
independent normal cluster values with unequal variances at levels up to 0.083 (Bakirov &
Szekely 2006, doi:10.1007/s10958-006-0366-5). The Student tail is the regularised incomplete beta
function evaluated by its continued fraction (Abramowitz & Stegun 26.5.8).

Symmetry is an assumption, not a detail (R41)
---------------------------------------------
"The mean is zero" does not imply "symmetric about zero". Twenty independent values that are +1
with probability 0.9 and -9 with probability 0.1 have mean zero, and ``sign_flip_test`` rejects
them at the nominal 5 % level with probability 0.124 (an exact figure; tests/test_r41_tools.py).
No test repairs that in general: a test that keeps its level for every distribution with a finite
mean has power at most that level against every alternative (Bahadur & Savage 1956,
doi:10.1214/aoms/1177728077). What needs no symmetry is a statement about signs:
``sign_test(values, [0.0] * k)`` is exact for "positive and negative are equally likely". If the
clusters are independent but not identically distributed, with chances of a positive sign that
only *average* 1/2, the binomial tail stays an upper bound for counts at least one away from
``k / 2`` (Hoeffding 1956, doi:10.1214/aoms/1177728178). The price is the question that is
answered: in how many base settings, not by how much. The size is reported next to it:
``median_interval`` is the interval between two order statistics (exact coverage for the median
of any continuous distribution), ``share_interval`` the interval of Clopper & Pearson (1934,
doi:10.1093/biomet/26.4.404) for the share of positive signs.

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
from math import comb, erfc, exp, expm1, fsum, inf, isfinite, lgamma, log, log1p, sqrt
from statistics import NormalDist

from .model import _finite

__all__ = [
    "MIN_SESSIONS",
    "MeanInterval",
    "MeanRatio",
    "PairedDifference",
    "PredictiveCheck",
    "SignTest",
    "SignFlipTest",
    "ClusterT",
    "MedianInterval",
    "ShareInterval",
    "MAX_SIGN_FLIP_CLUSTERS",
    "brier",
    "mean_interval",
    "paired_difference",
    "paired_brier",
    "ratio_of_means",
    "sign_test",
    "spearman",
    "sign_flip_test",
    "cluster_t_test",
    "median_interval",
    "share_interval",
    "student_t_two_sided",
    "holm",
    "predictive_check",
    "stream_seed",
]

MIN_SESSIONS = 30
MAX_SIGN_FLIP_CLUSTERS = 20  # 2**20 sign patterns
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
class SignFlipTest:
    """Exact two-sided sign-flip test of cluster values symmetric about zero.

    ``total`` is the sum of the values, ``nonzero`` the number of values different from zero
    (a zero value does not change the sum under any sign pattern).
    """

    n: int
    total: float
    nonzero: int
    p_value: float


@dataclass(frozen=True)
class ClusterT:
    """t-statistic of cluster values against zero with ``n - 1`` degrees of freedom."""

    n: int
    mean: float
    std_error: float
    t: float
    df: int
    p_value: float


@dataclass(frozen=True)
class MedianInterval:
    """Sample median with an order-statistic interval for the median of the distribution.

    ``coverage`` is what the interval attains for a continuous distribution; it is at least
    ``confidence``, because only the ``n + 1`` binomial probabilities are available.
    """

    n: int
    median: float
    low: float
    high: float
    coverage: float
    confidence: float


@dataclass(frozen=True)
class ShareInterval:
    """Observed share ``successes / n`` with its Clopper-Pearson interval."""

    successes: int
    n: int
    share: float
    low: float
    high: float
    confidence: float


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


def sign_flip_test(values: Sequence[float]) -> SignFlipTest:
    """Exact two-sided randomisation test that cluster values are symmetric about zero.

    The p-value is the share of the ``2**k`` sign patterns whose absolute sum reaches the
    observed absolute sum (the observed pattern and its mirror image always do, so it is at
    least ``2 / 2**k`` unless every value is zero, which gives 1). Sums that differ only by
    rounding count as reached. Needs 1 to ``MAX_SIGN_FLIP_CLUSTERS`` values.
    """
    xs = _values(values, "values")
    k = len(xs)
    if not 1 <= k <= MAX_SIGN_FLIP_CLUSTERS:
        raise ValueError(f"need 1..{MAX_SIGN_FLIP_CLUSTERS} cluster values, got {k}")
    total = fsum(xs)
    nonzero = [abs(x) for x in xs if x != 0.0]
    if not nonzero:
        return SignFlipTest(k, total, 0, 1.0)
    target = abs(total)
    tolerance = 1e-12 * fsum(nonzero)
    # sums of all sign patterns of the non-zero values, built value by value
    sums = [0.0]
    for x in nonzero:
        sums = [v + x for v in sums] + [v - x for v in sums]
    hits = sum(abs(v) >= target - tolerance for v in sums)
    return SignFlipTest(k, total, len(nonzero), hits / len(sums))


def _beta_fraction(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function (modified Lentz, A&S 26.5.8)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        for num in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            return h
    raise ArithmeticError("incomplete beta continued fraction did not converge")


def _regularized_beta(a: float, b: float, x: float) -> float:
    """``I_x(a, b)`` for ``a, b > 0`` and ``0 <= x <= 1``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_fraction(a, b, x) / a
    return 1.0 - front * _beta_fraction(b, a, 1.0 - x) / b


def student_t_two_sided(t: float, df: int) -> float:
    """``P(|T| >= |t|)`` for Student's t with ``df`` degrees of freedom."""
    if isinstance(df, bool) or not isinstance(df, int) or df < 1:
        raise ValueError("df must be a positive integer")
    if not _finite(t):
        if t != t:
            raise ValueError("t must be a real number")
        return 0.0
    return min(1.0, _regularized_beta(df / 2.0, 0.5, df / (df + t * t)))


def cluster_t_test(values: Sequence[float]) -> ClusterT:
    """t-test that the mean of independent cluster values is zero (two-sided, ``k - 1`` df).

    Needs at least two values. A zero spread gives ``t = 0`` for a zero mean and an infinite
    ``t`` (p-value 0) otherwise.
    """
    xs = _values(values, "values")
    k = len(xs)
    if k < 2:
        raise ValueError("need at least two cluster values")
    mean = fsum(xs) / k
    se = sqrt(fsum((x - mean) ** 2 for x in xs) / (k - 1) / k)
    if se > 0.0:
        t = mean / se
    else:
        t = 0.0 if mean == 0.0 else (inf if mean > 0.0 else -inf)
    return ClusterT(k, mean, se, t, k - 1, student_t_two_sided(t, k - 1))


def median_interval(values: Sequence[float], confidence: float = 0.95) -> MedianInterval:
    """Distribution-free interval for the median from independent, identically distributed values.

    The interval ``[x_(r), x_(n + 1 - r)]`` misses the median with probability
    ``2 P(Bin(n, 1/2) <= r - 1)`` if the distribution is continuous (less with atoms); ``r`` is
    the largest rank for which that is at most ``1 - confidence``. No symmetry is assumed. Refuses
    samples so small that even their range does not reach ``confidence`` (five values at 95 %).
    """
    _probability(confidence, "confidence")
    xs = sorted(_values(values, "values"))
    n = len(xs)
    miss, tail, r = 0.0, 0, 0
    while r < n // 2:
        tail += comb(n, r)
        if 2 * tail / 2**n > 1.0 - confidence:
            break
        miss = 2 * tail / 2**n
        r += 1
    if r == 0:
        raise ValueError(f"{n} values are too few for a median interval at confidence {confidence}")
    middle = xs[n // 2]
    if n % 2 == 0:
        below = xs[n // 2 - 1]
        middle = (below + middle) / 2.0
        if not isfinite(middle):  # the sum of two finite values overflowed
            middle = below / 2.0 + xs[n // 2] / 2.0
    return MedianInterval(n, middle, xs[r - 1], xs[n - r], 1.0 - miss, confidence)


def _beta_quantile(a: float, b: float, q: float) -> float:
    """``x`` with ``I_x(a, b) = q`` by bisection."""
    low, high = 0.0, 1.0
    for _ in range(100):
        x = (low + high) / 2.0
        if _regularized_beta(a, b, x) < q:
            low = x
        else:
            high = x
    return (low + high) / 2.0


def share_interval(successes: int, n: int, confidence: float = 0.95) -> ShareInterval:
    """Clopper-Pearson interval for a binomial share (coverage at least ``confidence``)."""
    _probability(confidence, "confidence")
    for value in (successes, n):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("successes and n must be integers")
    if n < 1 or not 0 <= successes <= n:
        raise ValueError("need n >= 1 and 0 <= successes <= n")
    half = (1.0 - confidence) / 2.0
    low = 0.0 if successes == 0 else _beta_quantile(successes, n - successes + 1, half)
    high = 1.0 if successes == n else _beta_quantile(successes + 1, n - successes, 1.0 - half)
    return ShareInterval(successes, n, successes / n, low, high, confidence)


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
