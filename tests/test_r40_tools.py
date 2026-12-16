"""R40: tools for a handful of clusters -- ``paired.sign_flip_test`` and ``paired.cluster_t_test``.

The sign-flip p-value is recomputed by enumerating every sign pattern of *all* values (zeros
included) with exact rational arithmetic; its level is checked exactly. The Student tail is
checked against closed forms for one, two and three degrees of freedom and against a numerical
integral of the t density that shares no code with the continued fraction.
"""

from __future__ import annotations

import random
from fractions import Fraction
from itertools import product
from math import atan, gamma, inf, nan, pi, sqrt
from statistics import NormalDist, mean, stdev

import pytest

from atomic_information_lab import (
    MAX_SIGN_FLIP_CLUSTERS,
    ClusterT,
    SignFlipTest,
    cluster_t_test,
    sign_flip_test,
    student_t_two_sided,
)


def _enumerated(values: list[int]) -> Fraction:
    """Share of all sign patterns (over every value, zeros included) whose |sum| reaches |observed sum|."""
    target = abs(sum(values))
    hits = sum(
        abs(sum(s * v for s, v in zip(signs, values, strict=True))) >= target
        for signs in product((1, -1), repeat=len(values))
    )
    return Fraction(hits, 2 ** len(values))


@pytest.mark.parametrize(
    "values",
    [
        [3],
        [1, 2],
        [5, -1, 2],
        [1, 1, 1, 1],
        [4, -3, 2, 0, 1],
        [0, 0, 7],
        [2, -2, 2, -2, 1, 3],
        [9, 1, 1, 1, -1, 2, 3, 0],
    ],
)
def test_p_value_equals_the_enumeration_of_all_sign_patterns(values):
    out = sign_flip_test([float(v) for v in values])
    assert type(out) is SignFlipTest
    assert (out.n, out.total, out.nonzero) == (len(values), float(sum(values)), sum(v != 0 for v in values))
    assert out.p_value == float(_enumerated(values))


def test_random_integer_samples_agree_with_the_enumeration():
    rng = random.Random(40)
    for _ in range(60):
        values = [rng.randint(-6, 9) for _ in range(rng.randint(1, 11))]
        assert sign_flip_test([float(v) for v in values]).p_value == float(_enumerated(values)), values


def test_smallest_p_value_is_two_over_the_number_of_patterns():
    for k in range(1, 15):
        assert sign_flip_test([1.0 + i for i in range(k)]).p_value == 2.0 / 2**k if k > 1 else 1.0
    assert sign_flip_test([0.5] * 8).p_value == 2 / 256  # eight clusters: 0.0078
    assert sign_flip_test([0.5] * 12).p_value == 2 / 4096  # twelve clusters: 0.00049


def test_the_test_keeps_its_level_exactly():
    """Under symmetric values every pattern is equally likely: P(p <= alpha) <= alpha, for distinct magnitudes."""
    for k in (3, 5, 8):
        magnitudes = [float(2**i) for i in range(k)]  # every pattern has a distinct sum
        for alpha in (0.05, 0.1, 0.25):
            mass = Fraction(0)
            for signs in product((1, -1), repeat=k):
                if sign_flip_test([s * m for s, m in zip(signs, magnitudes, strict=True)]).p_value <= alpha:
                    mass += Fraction(1, 2**k)
            assert mass <= Fraction(alpha).limit_denominator(1000), (k, alpha)


def test_invariances_zeros_and_ties():
    rng = random.Random(7)
    values = [rng.uniform(-1.0, 2.0) for _ in range(9)]
    base = sign_flip_test(values).p_value
    shuffled = values[:]
    rng.shuffle(shuffled)
    assert sign_flip_test(shuffled).p_value == base  # order
    assert sign_flip_test([-v for v in values]).p_value == base  # mirror
    assert sign_flip_test([3.7 * v for v in values]).p_value == base  # scale
    assert sign_flip_test([*values, 0.0, 0.0]).p_value == base  # zeros change nothing
    assert sign_flip_test([0.0, 0.0, 0.0]) == SignFlipTest(3, 0.0, 0, 1.0)
    # a pattern whose sum equals the observed one only up to rounding still counts as reached:
    # 0.1 + 0.2 - 0.3 is 5.6e-17 in floating point, so +-(0.1, 0.2, -0.3) with +0.4 differ in the last bit
    assert (0.1 + 0.2 - 0.3) + 0.4 != -(0.1 + 0.2 - 0.3) + 0.4
    assert sign_flip_test([0.1, 0.2, -0.3, 0.4]).p_value == float(_enumerated([1, 2, -3, 4]))


def test_sign_flip_refuses_what_it_cannot_take():
    for bad in ([], [1.0] * (MAX_SIGN_FLIP_CLUSTERS + 1), [1.0, nan], [inf], "12", None):
        with pytest.raises(ValueError):
            sign_flip_test(bad)
    assert sign_flip_test([1.0] * MAX_SIGN_FLIP_CLUSTERS).p_value == 2.0 / 2**MAX_SIGN_FLIP_CLUSTERS


def _t_tail_by_integration(t: float, df: int, steps: int = 200_000) -> float:
    """``P(|T| >= |t|)`` as 1 minus twice the integral of the t density from 0 to |t| (Simpson's rule)."""
    c = gamma((df + 1) / 2) / (sqrt(df * pi) * gamma(df / 2))

    def density(x: float) -> float:
        return c * (1.0 + x * x / df) ** (-(df + 1) / 2)

    a, b = 0.0, abs(t)
    if b == 0.0:
        return 1.0
    h = (b - a) / steps
    total = density(a) + density(b)
    total += 4.0 * sum(density(a + (2 * i - 1) * h) for i in range(1, steps // 2 + 1))
    total += 2.0 * sum(density(a + 2 * i * h) for i in range(1, steps // 2))
    return 1.0 - 2.0 * total * h / 3.0


@pytest.mark.parametrize("t", [0.0, 0.3, 1.0, 1.7, 2.5, 4.0, 12.0, -2.2])
def test_student_tail_closed_forms(t):
    assert student_t_two_sided(t, 1) == pytest.approx(1.0 - 2.0 / pi * atan(abs(t)), abs=1e-13)
    assert student_t_two_sided(t, 2) == pytest.approx(1.0 - abs(t) / sqrt(2.0 + t * t), abs=1e-13)
    theta = atan(abs(t) / sqrt(3.0))
    df3 = 1.0 - 2.0 / pi * (theta + 0.5 * __import__("math").sin(2.0 * theta))
    assert student_t_two_sided(t, 3) == pytest.approx(df3, abs=1e-13)


@pytest.mark.parametrize("df", [4, 5, 7, 11, 19, 30])
@pytest.mark.parametrize("t", [0.5, 1.3, 2.2, 3.1, 5.0])
def test_student_tail_matches_the_integrated_density(df, t):
    assert student_t_two_sided(t, df) == pytest.approx(_t_tail_by_integration(t, df), abs=1e-9)


def test_student_tail_known_critical_values_and_limits():
    assert student_t_two_sided(2.200985160082949, 11) == pytest.approx(0.05, abs=1e-12)
    assert student_t_two_sided(2.364624251592785, 7) == pytest.approx(0.05, abs=1e-12)
    assert student_t_two_sided(3.106, 11) == pytest.approx(0.01, abs=1e-4)
    z = 1.96
    assert student_t_two_sided(z, 100_000) == pytest.approx(2.0 * (1.0 - NormalDist().cdf(z)), abs=1e-5)
    assert student_t_two_sided(inf, 5) == 0.0 and student_t_two_sided(-inf, 5) == 0.0
    assert student_t_two_sided(0.0, 9) == 1.0
    for bad_df in (0, -1, 2.5, True):
        with pytest.raises(ValueError):
            student_t_two_sided(1.0, bad_df)
    with pytest.raises(ValueError):
        student_t_two_sided(nan, 3)


def test_cluster_t_against_a_direct_computation():
    rng = random.Random(12)
    for k in (2, 3, 6, 12):
        values = [rng.gauss(0.4, 1.0) for _ in range(k)]
        out = cluster_t_test(values)
        assert type(out) is ClusterT
        se = stdev(values) / sqrt(k)
        assert (out.n, out.df) == (k, k - 1)
        assert out.mean == pytest.approx(mean(values), abs=1e-15)
        assert out.std_error == pytest.approx(se, rel=1e-12)
        assert out.t == pytest.approx(mean(values) / se, rel=1e-12)
        assert out.p_value == pytest.approx(_t_tail_by_integration(out.t, k - 1), abs=1e-8)


def test_cluster_t_degenerate_and_refused_inputs():
    assert cluster_t_test([0.0, 0.0, 0.0]).t == 0.0 and cluster_t_test([0.0, 0.0]).p_value == 1.0
    flat = cluster_t_test([2.0, 2.0, 2.0])
    assert flat.t == inf and flat.p_value == 0.0
    assert cluster_t_test([-1.0, -1.0]).t == -inf
    for bad in ([], [1.0], [1.0, nan], "ab"):
        with pytest.raises(ValueError):
            cluster_t_test(bad)
