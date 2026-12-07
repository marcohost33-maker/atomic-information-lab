"""R37 / roadmap R14-P1: session-paired evaluation -- paired intervals, Holm, predictive check.

The identity behind the pairing, ``E[(X - q)^2] = E[p (1 - p)] + E[(p - q)^2]``, is checked
against the exact filter on short sequences; the predictive check is tested for its size under
the model (exact filter, known-offset limit) and for its power against three departures.
"""

from __future__ import annotations

import random
from dataclasses import replace
from math import erfc, fsum, sqrt
from statistics import NormalDist, mean, stdev

import _hybrid_sim as sim
import pytest

from atomic_information_lab.hybrid import DEFAULT_HYBRID_MODEL, exact_filter, particle_filter, simulate_session
from atomic_information_lab.paired import (
    MIN_SESSIONS,
    brier,
    holm,
    mean_interval,
    paired_brier,
    paired_difference,
    predictive_check,
    stream_seed,
)

M = DEFAULT_HYBRID_MODEL
KNOWN_OFFSET = replace(M, bias_prior_var=0.0, bias_drift_var=0.0)
SHORT = ("fast", "fast", "precise", "reference", "fast", "fast", "precise", "reference")
CYCLE = ("fast", "fast", "precise", "reference")
STD = NormalDist()


# ---------------------------------------------------------------------------------------------
# the identity that makes pairing by session work
# ---------------------------------------------------------------------------------------------


def test_brier_difference_estimates_the_squared_error_against_the_exact_posterior():
    runs = 1500
    excess, squared, outcomes, rough, exact_q = [], [], [], [], []
    for i in range(runs):
        s = simulate_session(M, SHORT, stream_seed(31, i))
        p = exact_filter(M, SHORT, s.readings).current[-1]
        q = particle_filter(M, SHORT, s.readings, particles=8, kind="bootstrap", seed=stream_seed(32, i)).current[-1]
        x = s.states[-1]
        excess.append(brier(x, q) - brier(x, p))
        squared.append((p - q) ** 2)
        outcomes.append(x)
        rough.append(q)
        exact_q.append(p)
    # per session the two sides differ by 2 (p - q) (x - p), which has mean zero given the data
    gap = paired_difference(excess, squared)
    assert abs(gap.z) < 4.0
    assert mean(squared) > 0.01  # the filter is rough enough for the identity to be tested, not vacuous
    # the paired interval finds the rough filter worse than the exact posterior, and by the right amount
    diff = paired_brier(outcomes, rough, exact_q)
    assert diff.low > 0.0 and diff.low <= mean(squared) <= diff.high + 4.0 * diff.std_error
    assert diff.mean_a - diff.mean_b == pytest.approx(diff.difference, abs=1e-12)


def test_brier_score_of_the_exact_posterior_equals_its_expected_value():
    runs = 3000
    realised, expected = [], []
    for i in range(runs):
        x0, xs, _bs, ys = sim.simulate(
            {k: getattr(M, k) for k in ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")},
            SHORT[:6],
            stream_seed(33, i),
        )
        p = exact_filter(M, SHORT[:6], ys).current[-1]
        realised.append(brier(xs[-1], p))
        expected.append(p * (1.0 - p))
    assert abs(paired_difference(realised, expected).z) < 4.0


# ---------------------------------------------------------------------------------------------
# intervals
# ---------------------------------------------------------------------------------------------


def test_paired_difference_matches_a_hand_computation():
    rng = random.Random(1)
    a = [rng.random() for _ in range(40)]
    b = [x + 0.1 * rng.random() - 0.02 for x in a]
    d = [u - v for u, v in zip(a, b, strict=True)]
    se = stdev(d) / sqrt(40)
    out = paired_difference(a, b, confidence=0.9)
    assert out.n == 40 and out.confidence == 0.9
    assert out.difference == pytest.approx(mean(d), abs=1e-15)
    assert out.std_error == pytest.approx(se, abs=1e-15)
    assert out.z == pytest.approx(mean(d) / se, abs=1e-12)
    assert out.p_value == pytest.approx(erfc(abs(out.z) / sqrt(2.0)), abs=1e-15)
    half = STD.inv_cdf(0.95) * se
    assert (out.low, out.high) == pytest.approx((mean(d) - half, mean(d) + half), abs=1e-15)
    assert (out.mean_a, out.mean_b) == pytest.approx((mean(a), mean(b)), abs=1e-15)
    flipped = paired_difference(b, a, confidence=0.9)
    assert flipped.difference == pytest.approx(-out.difference, abs=1e-15)
    assert (flipped.low, flipped.high) == pytest.approx((-out.high, -out.low), abs=1e-15)
    assert flipped.p_value == pytest.approx(out.p_value, abs=1e-15)


def test_interval_coverage_is_close_to_nominal():
    rng = random.Random(2)
    hits = 0
    for _ in range(2000):
        iv = mean_interval([rng.gauss(0.3, 2.0) for _ in range(60)], confidence=0.95)
        hits += iv.low <= 0.3 <= iv.high
    assert 0.925 <= hits / 2000 <= 0.97  # normal quantile on 60 values: about 94.6 % expected


def test_constant_differences_have_zero_standard_error():
    same = paired_difference([1.0] * 30, [1.0] * 30)
    assert same.difference == 0.0 and same.z == 0.0 and same.p_value == 1.0
    up = paired_difference([1.5] * 30, [1.0] * 30)
    assert up.std_error == 0.0 and up.z == float("inf") and up.p_value == 0.0 and up.low == up.high == 0.5
    assert paired_difference([1.0] * 30, [1.5] * 30).z == float("-inf")


def test_interval_guards():
    ok = [0.1] * MIN_SESSIONS
    with pytest.raises(ValueError, match="at least"):
        mean_interval(ok[:-1])
    for bad in ([*ok[:-1], float("nan")], [*ok[:-1], "x"], 3.0, [*ok[:-1], True]):
        with pytest.raises(ValueError):
            mean_interval(bad)
    for confidence in (0.0, 1.0, -0.5, float("nan"), "0.9"):
        with pytest.raises(ValueError):
            mean_interval(ok, confidence)
    with pytest.raises(ValueError, match="same length"):
        paired_difference(ok, [*ok, 0.1])
    with pytest.raises(ValueError):
        paired_brier([0] * 30, [0.5] * 30, [0.5] * 29)
    with pytest.raises(ValueError):
        paired_brier([0] * 29 + [2], [0.5] * 30, [0.5] * 30)
    with pytest.raises(ValueError):
        paired_brier(3, [0.5] * 30, [0.5] * 30)


def test_brier_guards_and_values():
    assert brier(1, 0.25) == 0.5625 and brier(0, 0.25) == 0.0625 and brier(1, 1.0) == 0.0
    for outcome, forecast in ((2, 0.5), (True, 0.5), (0.5, 0.5), (1, 1.1), (1, -0.1), (1, float("nan")), (1, "x")):
        with pytest.raises(ValueError):
            brier(outcome, forecast)


# ---------------------------------------------------------------------------------------------
# Holm
# ---------------------------------------------------------------------------------------------


def test_holm_step_down():
    # sorted: 0.005 <= 0.05/4, 0.01 <= 0.05/3, 0.03 > 0.05/2 -> stop; 0.04 is not rejected although < 0.05
    assert holm([0.01, 0.04, 0.03, 0.005]) == (True, False, False, True)
    assert holm([0.04]) == (True,) and holm([0.06]) == (False,) and holm([]) == ()
    assert holm([0.01, 0.02, 0.03]) == (True, True, True)  # 0.01 <= 0.0167, 0.02 <= 0.025, 0.03 <= 0.05
    assert holm([0.02, 0.02, 0.02]) == (False, False, False)  # smallest fails 0.05/3: nothing is rejected
    assert holm([0.01, 0.04, 0.03, 0.005], alpha=0.2) == (True, True, True, True)
    ps = [0.2, 0.001, 0.04, 0.012, 0.03]
    out = holm(ps)
    order = [3, 0, 4, 2, 1]
    assert holm([ps[i] for i in order]) == tuple(out[i] for i in order)  # order of the input does not matter
    assert sum(out) <= sum(p <= 0.05 for p in ps)  # never more rejections than unadjusted tests
    for bad in ([0.5, 1.5], [-0.1], [float("nan")], 0.5):
        with pytest.raises(ValueError):
            holm(bad)
    with pytest.raises(ValueError):
        holm([0.5], alpha=0.0)


# ---------------------------------------------------------------------------------------------
# predictive check
# ---------------------------------------------------------------------------------------------


def _rejections(model, generator, count, base, variant=None):
    plan = CYCLE * 15
    rejected = 0
    for i in range(count):
        if variant is None:
            ys = simulate_session(generator, plan, stream_seed(base, i)).readings
        else:
            keys = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")
            ys = sim.simulate({k: getattr(generator, k) for k in keys}, plan, stream_seed(base, i), variant=variant)[3]
        rejected += predictive_check(exact_filter(model, plan, ys).pit).reject
    return rejected / count


def test_predictive_check_keeps_its_level_under_the_model():
    rate = _rejections(KNOWN_OFFSET, KNOWN_OFFSET, 600, 41)
    assert rate <= 0.05 + 4.0 * sqrt(0.05 * 0.95 / 600)  # Bonferroni: at most 5 % in expectation
    assert rate >= 0.01  # and not so conservative that it never fires


def test_predictive_check_rejects_three_times_the_noise():
    assert _rejections(KNOWN_OFFSET, KNOWN_OFFSET, 100, 42, variant="noise_x3") > 0.95


def test_predictive_check_rejects_an_unmodelled_offset():
    # the filter believes the offset is zero; the sessions have a drifting one
    assert _rejections(KNOWN_OFFSET, M, 100, 43) > 0.95


def test_predictive_check_statistics_respond_to_their_own_departure():
    rng = random.Random(3)
    zs = [rng.gauss(0.0, 1.0) for _ in range(400)]
    base = predictive_check([STD.cdf(z) for z in zs])
    assert not base.reject and base.n == 400 and base.level == 0.05
    assert base.z_mean == pytest.approx(fsum(zs) / 20.0, abs=1e-9)
    assert base.z_autocorrelation == pytest.approx(
        fsum(a * b for a, b in zip(zs, zs[1:], strict=False)) / sqrt(399), abs=1e-9
    )
    shifted = predictive_check([STD.cdf(z + 0.3) for z in zs])
    assert shifted.reject and shifted.z_mean == pytest.approx(base.z_mean + 0.3 * 20.0, abs=1e-6)
    wide = predictive_check([STD.cdf(1.3 * z) for z in zs])
    assert wide.reject and wide.z_variance > 4.0 > abs(wide.z_mean)
    narrow = predictive_check([STD.cdf(0.7 * z) for z in zs])
    assert narrow.reject and narrow.z_variance < -4.0
    smooth = [zs[0]]
    for z in zs[1:]:
        smooth.append(0.5 * smooth[-1] + sqrt(0.75) * z)  # unit variance, lag-one correlation 0.5
    serial = predictive_check([STD.cdf(z) for z in smooth])
    assert serial.reject and serial.z_autocorrelation > 4.0
    assert predictive_check([STD.cdf(z) for z in zs], level=0.999).reject  # level is honoured
    two_sided = [erfc(abs(z) / sqrt(2.0)) for z in (base.z_mean, base.z_variance, base.z_autocorrelation)]
    assert base.p_value == pytest.approx(min(1.0, 4.0 * min(base.p_extreme, *two_sided)))
    closest = min(min(u, 1.0 - u) for u in (STD.cdf(z) for z in zs))
    assert base.p_extreme == pytest.approx(1.0 - (1.0 - 2.0 * closest) ** 400, abs=1e-12)
    spiked = [STD.cdf(z) for z in zs]
    spiked[200] = 1e-9  # one reading the model calls practically impossible
    glitch = predictive_check(spiked)
    assert glitch.reject and glitch.p_extreme < 1e-6 and max(abs(glitch.z_mean), abs(glitch.z_variance)) < 4.0


def test_extreme_value_component_keeps_its_level():
    rng = random.Random(5)
    hits = sum(predictive_check([rng.random() for _ in range(50)]).p_extreme < 0.05 for _ in range(4000))
    assert abs(hits / 4000 - 0.05) < 4.0 * sqrt(0.05 * 0.95 / 4000)  # exact under uniform values
    assert predictive_check([0.5] * 30).p_extreme == 1.0


def test_variance_score_is_standard_normal_under_the_model():
    rng = random.Random(4)
    scores = [predictive_check([rng.random() for _ in range(60)]).z_variance for _ in range(3000)]
    assert abs(mean(scores)) < 4.0 / sqrt(3000) and 0.93 < stdev(scores) < 1.07


def test_predictive_check_survives_values_at_the_boundary():
    out = predictive_check([0.5] * 29 + [0.0])  # clipped to 1e-12: seven standard deviations out
    assert out.reject and out.z_mean < -1.0 and out.p_extreme < 1e-9
    assert predictive_check([0.5] * 29 + [1.0]).z_mean == pytest.approx(-out.z_mean, abs=1e-5)  # 1 - 1e-12 rounds
    for bad in ([0.5] * 29, [0.5] * 29 + [1.5], [0.5] * 29 + [-0.1], [0.5] * 29 + [float("nan")], 0.5):
        with pytest.raises(ValueError):
            predictive_check(bad)
    for level in (0.0, 1.0, float("nan")):
        with pytest.raises(ValueError):
            predictive_check([0.5] * 30, level)


# ---------------------------------------------------------------------------------------------
# seeds
# ---------------------------------------------------------------------------------------------


def test_stream_seed_is_pinned_and_separates_streams():
    assert stream_seed(0) == 7348602060078959649  # platform-independent: SHA-256 of "ail-stream:0"
    seeds = {stream_seed(7, i, j) for i in range(40) for j in range(40)}
    assert len(seeds) == 1600 and all(0 <= s < 2**63 for s in seeds)
    assert stream_seed(1, 23) != stream_seed(12, 3) != stream_seed(123)
    for bad in ((-1,), (1, -2), (True,), (1.0,), ("1",)):
        with pytest.raises(ValueError):
            stream_seed(*bad)
