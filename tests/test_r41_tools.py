"""R41: statistics for clusters without a symmetry assumption, and why they are needed.

The level of ``paired.sign_flip_test`` and ``paired.sign_test`` under a distribution with mean
zero that is not symmetric is computed exactly (rational arithmetic, no simulation): the first
exceeds its nominal level, the second keeps it. ``paired.median_interval`` and
``paired.share_interval`` are checked against exact binomial sums.
"""

from __future__ import annotations

import random
from fractions import Fraction
from itertools import product
from math import comb, nan

import pytest

from atomic_information_lab import (
    MedianInterval,
    ShareInterval,
    median_interval,
    share_interval,
    sign_flip_test,
    sign_test,
)


def _binomial(n: int, k: int, p: Fraction) -> Fraction:
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def _level(test, n: int, low: float, high: float, p_low: Fraction) -> Fraction:
    """Exact probability of ``p <= 0.05`` for ``n`` values: ``low`` with probability ``p_low``, else ``high``."""
    return sum(
        (_binomial(n, k, p_low) for k in range(n + 1) if test([low] * k + [high] * (n - k)) <= 0.05), Fraction(0)
    )


def _flip(values):
    return sign_flip_test(values).p_value


def _sign(values):
    return sign_test(values, [0.0] * len(values)).p_value


def test_mean_zero_is_not_symmetry_the_sign_flip_test_exceeds_its_level():
    """+1 with probability 9/10, -9 with probability 1/10: mean zero, twenty clusters, nominal 5 %."""
    p_low = Fraction(1, 10)
    assert p_low * -9 + (1 - p_low) * 1 == 0
    level = _level(_flip, 20, -9.0, 1.0, p_low)
    assert float(level) == pytest.approx(0.12396274399953540, rel=1e-12)
    # the same test keeps its level for a symmetric distribution
    assert _level(_flip, 20, -1.0, 1.0, Fraction(1, 2)) <= Fraction(1, 20)


@pytest.mark.parametrize("n", [6, 9, 20])
@pytest.mark.parametrize(("low", "high"), [(-1.0, 1.0), (-9.0, 1.0), (-1.0, 50.0)])
def test_sign_test_keeps_its_level_when_signs_are_equally_likely(n, low, high):
    """No symmetry of the sizes is needed: only the signs enter."""
    level = _level(_sign, n, low, high, Fraction(1, 2))
    assert 0 < level <= Fraction(1, 20)


@pytest.mark.parametrize("shares", [(1, 0, 1, 0, 1, 0), (9, 1, 9, 1, 9, 1, 9, 1), (5, 5, 9, 9, 1, 1, 8, 2)])
def test_sign_test_with_unequal_chances_that_average_one_half(shares):
    """Hoeffding 1956: independent signs, not identically distributed; the binomial tail stays an upper bound."""
    top = max(shares) if max(shares) > 1 else 1
    chances = [Fraction(s, 10) if top > 1 else Fraction(s) for s in shares]
    assert sum(chances) / len(chances) == Fraction(1, 2)
    n = len(chances)
    counts = [Fraction(0)] * (n + 1)
    for signs in product((0, 1), repeat=n):
        weight = Fraction(1)
        for s, p in zip(signs, chances, strict=True):
            weight *= p if s else 1 - p
        counts[sum(signs)] += weight
    for c in range(n + 1):
        if 2 * c <= n - 2:
            assert sum(counts[: c + 1]) <= sum(_binomial(n, j, Fraction(1, 2)) for j in range(c + 1))
    level = sum(w for k, w in enumerate(counts) if _sign([1.0] * k + [-1.0] * (n - k)) <= 0.05)
    assert level <= Fraction(1, 20)


def test_median_interval_ranks_and_coverage_are_the_exact_binomial_ones():
    for n in range(6, 70):
        iv = median_interval([float(v) for v in range(1, n + 1)])
        r = int(iv.low)
        assert (iv.n, iv.high) == (n, float(n + 1 - r))
        miss = 2 * sum(_binomial(n, j, Fraction(1, 2)) for j in range(r))
        assert miss <= Fraction(1, 20) < miss + 2 * _binomial(n, r, Fraction(1, 2))
        assert iv.coverage == pytest.approx(float(1 - miss), abs=1e-14)
        assert iv.median == pytest.approx((n + 1) / 2)


def test_median_interval_known_table_values_and_order_of_the_input():
    # Conover, Practical Nonparametric Statistics: n = 6 -> range, n = 10 -> ranks 2 and 9, n = 20 -> 6 and 15
    for n, ranks in ((6, (1, 6)), (10, (2, 9)), (20, (6, 15))):
        values = [float(v) for v in range(1, n + 1)]
        random.Random(41).shuffle(values)
        iv = median_interval(values)
        assert isinstance(iv, MedianInterval)
        assert (iv.low, iv.high) == ranks
    assert median_interval([3.0, -1.0, 2.0, 8.0, 5.0, 4.0, 100.0]).median == 4.0


def test_median_interval_covers_the_median_of_a_skewed_distribution():
    """Exact, not simulated: a value lies below the median with probability 1/2 whatever the shape."""
    iv = median_interval([2.0**k for k in range(12)], confidence=0.9)
    r = [2.0**k for k in range(12)].index(iv.low) + 1
    assert iv.coverage == pytest.approx(1 - 2 * sum(comb(12, j) for j in range(r)) / 2**12)
    assert 0.9 <= iv.coverage < 1


def test_median_interval_refuses_what_it_cannot_give():
    for bad in ([], [1.0], [1.0] * 5):
        with pytest.raises(ValueError, match="too few"):
            median_interval(bad)
    with pytest.raises(ValueError):
        median_interval([1.0, nan, 2.0, 3.0, 4.0, 5.0])
    for confidence in (0.0, 1.0, nan):
        with pytest.raises(ValueError):
            median_interval([1.0] * 10, confidence)


@pytest.mark.parametrize(("k", "n"), [(1, 6), (3, 8), (10, 14), (30, 48), (47, 48)])
@pytest.mark.parametrize("confidence", [0.9, 0.95])
def test_share_interval_ends_solve_the_binomial_equations(k, n, confidence):
    iv = share_interval(k, n, confidence)
    assert isinstance(iv, ShareInterval)
    half = (1 - confidence) / 2
    low, high = Fraction(iv.low), Fraction(iv.high)
    assert float(sum(_binomial(n, j, low) for j in range(k, n + 1))) == pytest.approx(half, rel=1e-9)
    assert float(sum(_binomial(n, j, high) for j in range(k + 1))) == pytest.approx(half, rel=1e-9)
    assert iv.low < iv.share == k / n < iv.high


def test_share_interval_edges_symmetry_and_agreement_with_the_sign_test():
    assert share_interval(0, 10).low == 0.0 and share_interval(10, 10).high == 1.0
    assert share_interval(0, 10).high == pytest.approx(1 - 0.025 ** (1 / 10), rel=1e-12)
    a, b = share_interval(3, 17), share_interval(14, 17)
    assert (a.low, a.high) == pytest.approx((1 - b.high, 1 - b.low), rel=1e-12)
    # the interval excludes one half exactly when the two-sided sign test rejects
    for n in (9, 20, 33):
        for k in range(n + 1):
            iv = share_interval(k, n)
            assert (iv.low > 0.5 or iv.high < 0.5) == (_sign([1.0] * k + [-1.0] * (n - k)) <= 0.05)


def test_share_interval_refuses_wrong_input():
    for bad in ((-1, 5), (6, 5), (0, 0), (1.0, 5), (True, 5), (1, 5.0)):
        with pytest.raises(ValueError):
            share_interval(*bad)
    with pytest.raises(ValueError):
        share_interval(1, 5, 1.0)


def test_the_median_of_an_even_sample_does_not_overflow():
    huge = 1.6e308
    assert median_interval([huge] * 6).median == huge
    assert median_interval([-huge] * 3 + [huge] * 3).median == 0.0
    assert median_interval([5e-324] * 6).median == 5e-324  # halving first would lose it
