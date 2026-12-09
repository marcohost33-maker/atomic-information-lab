"""R39: two tools that need no moments -- ``paired.sign_test`` and ``paired.spearman``.

The sign test is recomputed here by enumerating every sign pattern, its level is checked exactly,
and it is run on the kind of sample that defeated the z-test of R38 (H17). The rank correlation
is recomputed from the textbook formula and from a Pearson correlation of ranks built here.
"""

from __future__ import annotations

import random
from fractions import Fraction
from itertools import product
from math import comb, exp, inf, nan
from statistics import correlation

import pytest

from atomic_information_lab import SignTest, paired_difference, sign_test, spearman


def _enumerated_p(positive: int, negative: int) -> Fraction:
    """Two-sided p-value by brute force over all sign patterns of the non-tied sessions."""
    m = positive + negative
    observed = min(positive, negative)
    hits = sum(min(sum(signs), m - sum(signs)) <= observed for signs in product((0, 1), repeat=m))
    return Fraction(hits, 2**m)


def _sample(positive: int, negative: int, ties: int, seed: int = 0):
    rng = random.Random(seed)
    pairs = [(1.0 + rng.random(), rng.random()) for _ in range(positive)]
    pairs += [(rng.random(), 1.0 + rng.random()) for _ in range(negative)]
    pairs += [(0.25, 0.25)] * ties
    rng.shuffle(pairs)
    return [u for u, _ in pairs], [v for _, v in pairs]


@pytest.mark.parametrize("positive,negative,ties", [(3, 1, 1), (0, 5, 0), (6, 6, 2), (9, 2, 0), (1, 0, 3), (7, 4, 1)])
def test_p_value_equals_the_enumeration_of_all_sign_patterns(positive, negative, ties):
    a, b = _sample(positive, negative, ties)
    out = sign_test(a, b)
    assert type(out) is SignTest
    assert (out.n, out.positive, out.negative, out.ties) == (positive + negative + ties, positive, negative, ties)
    assert out.share == positive / (positive + negative)
    assert out.p_value == float(min(Fraction(1), _enumerated_p(positive, negative)))


def test_the_test_keeps_its_level_exactly_for_every_number_of_sessions():
    """Under 'both signs equally likely' the probability of p <= alpha never exceeds alpha."""
    for m in range(1, 41):
        for alpha in (0.05, 0.01, 0.2):
            mass = Fraction(0)
            for k in range(m + 1):
                a = [1.0] * k + [0.0] * (m - k)
                b = [0.0] * k + [1.0] * (m - k)
                if sign_test(a, b).p_value <= alpha:
                    mass += Fraction(comb(m, k), 2**m)
            assert mass <= Fraction(alpha).limit_denominator(1000), (m, alpha)
    # and it is not empty: with forty sessions an outcome that rejects at 0.05 exists
    assert sign_test([1.0] * 40, [0.0] * 40).p_value < 1e-11


def test_it_certifies_what_a_test_on_the_mean_cannot_when_few_sessions_carry_the_mean():
    """The situation of R38, H17: ``a`` is larger than ``b`` in almost every session by orders of
    magnitude, but one session in a few hundred carries most of the mean of ``a``."""
    rng = random.Random(38)
    b = [1e-20 * exp(rng.gauss(0.0, 2.0)) for _ in range(2000)]
    a = [1e-12 * exp(rng.gauss(0.0, 2.0)) for _ in range(2000)]
    a[7] = 5e-3  # a single session with a large error
    assert max(a) / sum(a) > 0.99
    mean_based = paired_difference(a, b)
    assert mean_based.difference > 0.0 and mean_based.p_value > 0.3  # the difference of 1e9 is "not significant"
    signs = sign_test(a, b)
    assert signs.positive > 1990 and signs.p_value < 1e-100


def test_it_is_about_the_median_of_the_differences_not_about_their_mean():
    a = [1.0] * 90 + [0.0] * 10
    b = [0.9] * 90 + [50.0] * 10
    signs, mean_based = sign_test(a, b), paired_difference(a, b)
    assert signs.share == 0.9 and signs.p_value < 1e-15
    assert mean_based.difference < 0.0 and mean_based.p_value < 0.01  # larger in most sessions, smaller on average


def test_ties_are_dropped_and_all_ties_decide_nothing():
    a, b = _sample(8, 3, 0, seed=4)
    with_ties = sign_test([*a, 2.0, 2.0, 2.0], [*b, 2.0, 2.0, 2.0])
    plain = sign_test(a, b)
    assert (with_ties.positive, with_ties.negative, with_ties.p_value) == (8, 3, plain.p_value)
    assert (with_ties.ties, with_ties.n, plain.n) == (3, 14, 11)
    nothing = sign_test([0.5] * 7, [0.5] * 7)
    assert (nothing.positive, nothing.negative, nothing.ties, nothing.share, nothing.p_value) == (0, 0, 7, 0.5, 1.0)


def test_symmetry_and_invariance_under_a_common_monotone_map():
    a, b = _sample(11, 5, 2, seed=9)
    fwd, back = sign_test(a, b), sign_test(b, a)
    assert (fwd.positive, fwd.negative) == (back.negative, back.positive)
    assert fwd.p_value == back.p_value and fwd.share == pytest.approx(1.0 - back.share)
    cubed = sign_test([x**3 for x in a], [x**3 for x in b])  # only the order within a session counts
    assert (cubed.positive, cubed.negative, cubed.ties, cubed.p_value) == (fwd.positive, fwd.negative, 2, fwd.p_value)


def test_p_value_is_exact_for_many_sessions_and_becomes_zero_only_by_underflow():
    m, k = 1000, 430
    a = [1.0] * k + [0.0] * (m - k)
    b = [0.0] * k + [1.0] * (m - k)
    tail = sum(comb(m, j) for j in range(k + 1))
    assert sign_test(a, b).p_value == float(Fraction(2 * tail, 2**m))
    assert sign_test(a, b).p_value == pytest.approx(1.071e-5, rel=1e-3)  # normal approximation with continuity: 1.1e-5
    assert sign_test([1.0] * 2000, [0.0] * 2000).p_value == 0.0  # 2 / 2**2000 is below the smallest float
    assert sign_test([1.0] * 500 + [0.0] * 500, [0.0] * 500 + [1.0] * 500).p_value == 1.0


@pytest.mark.parametrize(
    "a,b",
    [
        ([], []),
        ([1.0, 2.0], [1.0]),
        ([1.0, nan], [1.0, 2.0]),
        ([1.0, 2.0], [inf, 2.0]),
        (5, [1.0]),
        (["x"], [1.0]),
    ],
)
def test_sign_test_fails_closed(a, b):
    with pytest.raises(ValueError):
        sign_test(a, b)


# ------------------------------------------------------------------------------------ spearman
def _ranks(values):
    """Average ranks, written without sorting indices: rank = (number smaller) + (number equal + 1) / 2."""
    return [sum(v < x for v in values) + (sum(v == x for v in values) + 1) / 2 for x in values]


def test_rank_correlation_matches_the_textbook_formula_without_ties():
    rng = random.Random(1904)
    for n in (3, 5, 12, 40):
        a = [rng.random() for _ in range(n)]
        b = [rng.random() for _ in range(n)]
        d2 = sum((x - y) ** 2 for x, y in zip(_ranks(a), _ranks(b), strict=True))
        assert spearman(a, b) == pytest.approx(1.0 - 6.0 * d2 / (n * (n * n - 1)), abs=1e-12)


def test_rank_correlation_is_the_pearson_correlation_of_average_ranks_with_ties():
    rng = random.Random(15)
    for _ in range(20):
        a = [float(rng.randrange(6)) for _ in range(25)]
        b = [float(rng.randrange(4)) for _ in range(25)]
        assert spearman(a, b) == pytest.approx(correlation(_ranks(a), _ranks(b)), abs=1e-12)
    assert spearman([1, 2, 2, 4], [1, 3, 3, 9]) == 1.0


def test_known_values_and_invariance_under_monotone_maps():
    up = [0.5, 1.0, 2.0, 4.0, 8.0]
    assert spearman(up, [9.0, 7.0, 3.0, 2.0, 0.1]) == -1.0
    assert spearman(up, [1.0, 3.0, 2.0, 4.0, 5.0]) == pytest.approx(0.9)  # one neighbouring pair exchanged
    assert spearman(up, [5.0, 4.0, 2.0, 3.0, 1.0]) == pytest.approx(-0.9)
    rng = random.Random(3)
    a = [rng.random() for _ in range(30)]
    b = [x + 0.5 * rng.random() for x in a]
    assert spearman(a, b) == pytest.approx(spearman([exp(5 * x) for x in a], [y**3 for y in b]), abs=1e-12)
    assert spearman(a, b) == pytest.approx(spearman(b, a), abs=1e-15)
    assert spearman(a, [-y for y in b]) == pytest.approx(-spearman(a, b), abs=1e-12)


@pytest.mark.parametrize(
    "a,b",
    [
        ([1.0, 2.0], [2.0, 1.0]),
        ([1.0, 2.0, 3.0], [1.0, 2.0]),
        ([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]),
        ([1.0, 2.0, 3.0], [4.0, 4.0, 4.0]),
        ([1.0, nan, 3.0], [1.0, 2.0, 3.0]),
        (3, [1.0, 2.0, 3.0]),
    ],
)
def test_spearman_fails_closed(a, b):
    with pytest.raises(ValueError):
        spearman(a, b)
