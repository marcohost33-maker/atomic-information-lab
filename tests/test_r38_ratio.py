"""R38: a factor between two mean squared errors -- ``paired.ratio_of_means``.

The delta-method interval is recomputed here from variances and the covariance (the package
uses the linearised per-session values instead), its coverage is measured on skewed paired
samples, and the role of the pairing is checked by breaking it.
"""

from __future__ import annotations

import random
from math import exp, sqrt
from statistics import NormalDist, mean, variance

import pytest

from atomic_information_lab import MeanRatio, ratio_of_means
from atomic_information_lab.paired import MIN_SESSIONS

STD = NormalDist()


def _delta_log_se(a, b):
    """Standard error of ``log(mean(a) / mean(b))`` from the two variances and the covariance."""
    n = len(a)
    ma, mb = mean(a), mean(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True)) / (n - 1)
    return sqrt((variance(a) / ma**2 + variance(b) / mb**2 - 2.0 * cov / (ma * mb)) / n)


def test_ratio_matches_a_hand_computation():
    rng = random.Random(5)
    a = [0.2 + rng.random() for _ in range(50)]
    b = [0.5 * x + 0.3 * rng.random() for x in a]
    out = ratio_of_means(a, b, confidence=0.9)
    assert type(out) is MeanRatio and out.n == 50 and out.confidence == 0.9
    ratio, se = mean(a) / mean(b), _delta_log_se(a, b)
    assert (out.mean_a, out.mean_b) == pytest.approx((mean(a), mean(b)), rel=1e-14)
    assert out.ratio == pytest.approx(ratio, rel=1e-14)
    assert out.log_std_error == pytest.approx(se, rel=1e-10)
    z = STD.inv_cdf(0.95)
    assert (out.low, out.high) == pytest.approx((ratio * exp(-z * se), ratio * exp(z * se)), rel=1e-10)
    assert out.low < out.ratio < out.high
    # exchanging numerator and denominator inverts the ratio and mirrors the interval
    inverse = ratio_of_means(b, a, confidence=0.9)
    assert inverse.ratio == pytest.approx(1.0 / out.ratio, rel=1e-13)
    assert inverse.log_std_error == pytest.approx(out.log_std_error, rel=1e-10)
    assert (inverse.low, inverse.high) == pytest.approx((1.0 / out.high, 1.0 / out.low), rel=1e-10)
    # a common factor on the numerator scales ratio and interval and leaves the relative error alone
    scaled = ratio_of_means([3.0 * x for x in a], b, confidence=0.9)
    assert scaled.log_std_error == pytest.approx(out.log_std_error, rel=1e-10)
    assert (scaled.ratio, scaled.low, scaled.high) == pytest.approx(
        (3.0 * out.ratio, 3.0 * out.low, 3.0 * out.high), rel=1e-10
    )
    # a wider confidence level gives a wider interval around the same ratio
    wide = ratio_of_means(a, b, confidence=0.99)
    assert wide.ratio == out.ratio and wide.low < out.low and wide.high > out.high


def test_the_pairing_is_used_not_assumed_away():
    rng = random.Random(6)
    common = [exp(0.8 * rng.gauss(0.0, 1.0)) for _ in range(200)]
    a = [2.0 * c * (1.0 + 0.05 * rng.gauss(0.0, 1.0)) for c in common]
    b = [c * (1.0 + 0.05 * rng.gauss(0.0, 1.0)) for c in common]
    together = ratio_of_means(a, b)
    assert together.low < 2.0 < together.high
    assert together.log_std_error < 0.01  # the common factor cancels session by session
    shuffled = list(b)
    random.Random(7).shuffle(shuffled)
    apart = ratio_of_means(a, shuffled)
    assert apart.ratio == pytest.approx(together.ratio, rel=1e-12)  # the means do not care about the order
    assert apart.log_std_error > 10.0 * together.log_std_error
    # and with the pairing broken the delta method agrees with the two-sample formula
    assert apart.log_std_error == pytest.approx(_delta_log_se(a, shuffled), rel=1e-10)


def test_ratio_interval_coverage_is_close_to_nominal():
    # numerator 3 * s * e, denominator s * f with independent log-normal s, e, f: skewed, positively
    # dependent, true ratio of means 3 * exp((0.4**2 - 0.3**2) / 2)
    truth = 3.0 * exp(0.5 * (0.4**2 - 0.3**2))
    rng = random.Random(8)
    runs, hits, below, above = 1500, 0, 0, 0
    for _ in range(runs):
        a, b = [], []
        for _ in range(100):
            s = exp(0.5 * rng.gauss(0.0, 1.0))
            a.append(3.0 * s * exp(0.4 * rng.gauss(0.0, 1.0)))
            b.append(s * exp(0.3 * rng.gauss(0.0, 1.0)))
        out = ratio_of_means(a, b)
        hits += out.low <= truth <= out.high
        below += out.high < truth
        above += out.low > truth
    assert 0.92 <= hits / runs <= 0.975
    assert below + above == runs - hits and min(below, above) > 0  # misses on both sides


def test_ratio_guards_and_degenerate_cases():
    b = [0.5 + 0.01 * i for i in range(MIN_SESSIONS)]
    exact = ratio_of_means([2.0 * x for x in b], b)
    assert exact.ratio == 2.0 and exact.log_std_error == 0.0 and exact.low == exact.high == 2.0
    # single values may be zero or negative as long as both means are positive
    mixed = ratio_of_means([-1.0, 0.0, *[1.0] * (MIN_SESSIONS - 2)], b)
    assert 0.0 < mixed.low < mixed.ratio < mixed.high
    for bad in ([0.0] * MIN_SESSIONS, [-x for x in b]):
        with pytest.raises(ValueError, match="positive"):
            ratio_of_means(bad, b)
        with pytest.raises(ValueError, match="positive"):
            ratio_of_means(b, bad)
    with pytest.raises(ValueError, match="same length"):
        ratio_of_means(b, [*b, 1.0])
    with pytest.raises(ValueError, match="at least"):
        ratio_of_means(b[:-1], b[:-1])
    for confidence in (0.0, 1.0, float("nan"), "0.9"):
        with pytest.raises(ValueError):
            ratio_of_means(b, b, confidence)
    for values in ([*b[:-1], float("inf")], [*b[:-1], "x"], 3.0, [*b[:-1], True]):
        with pytest.raises(ValueError):
            ratio_of_means(values, b)
        with pytest.raises(ValueError):
            ratio_of_means(b, values)
