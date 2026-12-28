"""R44: estimating the parameters of the hybrid model (src/atomic_information_lab/hybrid_fit.py).

The likelihoods are checked against three computations that share no code with the package: the sum over
all bit paths, the point-mass filter, and one multivariate normal density built from the first two moments. The
search and the intervals are checked where the maximum has a closed form (one reading per session), where a
stub likelihood has a known shape, and by properties a maximum must have.
"""

import random
from dataclasses import replace
from math import exp, fsum, inf, isfinite, log, pi, sqrt
from statistics import NormalDist

import pytest
from _hybrid_grid import grid_filter
from _hybrid_oracle import _cholesky, _covariances, _forward, _paths, _shift, posterior, transition

from atomic_information_lab.gaussian import GaussianAction
from atomic_information_lab.hybrid import HybridModel, simulate_session
from atomic_information_lab.hybrid_fit import (
    FREE,
    HYBRID_FIT_SCOPE,
    LIKELIHOODS,
    TOLERANCE,
    _cells,
    _corrected,
    _from_coordinate,
    _grid_starts,
    _maximise,
    _sessions,
    _Target,
    _to_coordinate,
    fit_hybrid,
    hybrid_log_likelihood,
    hybrid_parameters,
    likelihood_interval,
    likelihood_ratio,
    session_information,
    start_information,
    wald_interval,
    with_parameters,
)
from atomic_information_lab.hybrid_merge import merged_filter
from atomic_information_lab.paired import stream_seed

MODELS = {
    "default": HybridModel(),
    "ar": HybridModel(k01=0.12, k10=0.03, prior_one=0.3, bias_ar=0.9, bias_drift_var=0.03),
    "slow": HybridModel(k01=0.01, k10=0.02, prior_one=0.7, bias_prior_var=1.0, bias_drift_var=0.002),
}
CYCLE = ("fast", "precise", "reference", "fast", "fast")
Z95 = NormalDist().inv_cdf(0.975)


def oracle_parameters(m):
    names = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")
    actions = {a.name: (a.backaction, a.noise_var, a.reads_reference) for a in m.actions}
    return {**{k: getattr(m, k) for k in names}, "actions": actions}


def draw_sessions(m, plan, count, seed):
    return [(plan, simulate_session(m, plan, stream_seed(seed, i)).readings) for i in range(count)]


def still(noise=0.5, **values):
    """A bit that never flips, and one target action."""
    setting = {"k01": 0.0, "k10": 0.0, "prior_one": 0.0, "bias_prior_var": 1.0, "bias_drift_var": 0.0, **values}
    return HybridModel(actions=(GaussianAction("read", 1.0, noise, 1.0),), **setting)


# ------------------------------------------------------------------ likelihoods
@pytest.mark.parametrize("name", MODELS)
def test_merged_likelihood_equals_the_sum_over_all_bit_paths(name):
    m, rng = MODELS[name], random.Random(1)
    for i in range(6):
        plan = tuple(rng.choice([a.name for a in m.actions]) for _ in range(8))
        ys = simulate_session(m, plan, 100 + i).readings
        exact = posterior(oracle_parameters(m), plan, ys)["log_likelihood"]
        exact = exact[-1] if isinstance(exact, list | tuple) else exact
        assert hybrid_log_likelihood(m, [(plan, ys)], width=0.01) == pytest.approx(exact, abs=1e-9)
        assert hybrid_log_likelihood(m, [(plan, ys)]) == pytest.approx(exact, abs=1e-2)


@pytest.mark.parametrize("name", MODELS)
def test_merged_likelihood_equals_the_point_mass_filter_over_a_long_session(name):
    m, plan = MODELS[name], CYCLE * 12
    ys = simulate_session(m, plan, 5).readings
    exact = grid_filter(oracle_parameters(m), plan, ys)["log_likelihood"][-1]
    assert hybrid_log_likelihood(m, [(plan, ys)], width=0.0625) == pytest.approx(exact, abs=1e-6)


def test_two_lines_say_the_same_as_the_public_filter_with_four():
    for i, m in enumerate(MODELS.values()):
        plan = CYCLE * 10
        ys = simulate_session(m, plan, 50 + i).readings
        full = merged_filter(m, plan, ys, width=0.125).log_likelihood[-1]
        assert hybrid_log_likelihood(m, [(plan, ys)], width=0.125) == pytest.approx(full, abs=1e-5)


def moments(params, plan):
    """Mean and covariance of the readings, the bit summed over all its paths."""
    k, c = _covariances(params, plan)
    n, paths = len(plan), [(p, _shift(params, plan, path)) for path, p in _paths(params, plan)]
    mean = [fsum(p * h[t] for p, h in paths) for t in range(n)]
    cov = [
        [c[s][t] + fsum(p * (h[s] - mean[s]) * (h[t] - mean[t]) for p, h in paths) for t in range(n)] for s in range(n)
    ]
    return mean, cov


@pytest.mark.parametrize("name", MODELS)
def test_linear_likelihood_is_the_normal_density_with_the_moments_of_the_model(name):
    m, rng = MODELS[name], random.Random(2)
    for i in range(6):
        plan = tuple(rng.choice([a.name for a in m.actions]) for _ in range(7))
        ys = simulate_session(m, plan, 200 + i).readings
        mean, cov = moments(oracle_parameters(m), plan)
        low = _cholesky(cov)
        z = _forward(low, [y - a for y, a in zip(ys, mean, strict=True)])
        density = -0.5 * fsum(v * v for v in z) - fsum(log(low[t][t]) for t in range(7)) - 3.5 * log(2 * pi)
        assert hybrid_log_likelihood(m, [(plan, ys)], likelihood="linear") == pytest.approx(density, abs=1e-9)


@pytest.mark.parametrize("name", MODELS)
def test_one_gaussian_likelihood_is_exact_for_one_reading_and_close_after_many(name):
    m = MODELS[name]
    for action in ("fast", "reference"):
        ys = simulate_session(m, (action,), 9).readings
        exact = hybrid_log_likelihood(m, [((action,), ys)], width=0.01)
        assert hybrid_log_likelihood(m, [((action,), ys)], likelihood="one-gaussian") == pytest.approx(exact, abs=1e-12)
    plan = CYCLE * 20
    data = [(plan, simulate_session(m, plan, 9).readings)]
    gap = hybrid_log_likelihood(m, data, likelihood="one-gaussian") - hybrid_log_likelihood(m, data, width=0.125)
    assert 1e-9 < abs(gap) < 0.5  # an approximation, not the same thing


def kim(params, plan, ys):
    """One Gaussian per value of the bit, written with raw moments: mass, sum of w E[b], sum of w E[b**2]."""
    rho, q = params["bias_ar"], params["bias_drift_var"]
    share, var = params["prior_one"], params["bias_prior_var"]
    state, total = [(1.0 - share, 0.0, var), (share, 0.0, var)], 0.0
    for name, y in zip(plan, ys, strict=True):
        beta, noise, is_ref = params["actions"][name]
        move, new = transition(params["k01"], params["k10"], beta), [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        for x, (w, m, v) in enumerate(state):
            for z in (0, 1):
                ahead, spread, seen = rho * m, rho * rho * v + q, y - (0.0 if is_ref else z)
                p = w * move[x][z] * NormalDist(ahead, sqrt(spread + noise)).pdf(seen)
                precision = 1.0 / spread + 1.0 / noise
                mean = (ahead / spread + seen / noise) / precision
                for k, moment in enumerate((1.0, mean, mean * mean + 1.0 / precision)):
                    new[z][k] += p * moment
        mass = new[0][0] + new[1][0]
        total += log(mass)
        state = [(s0 / mass, s1 / s0, s2 / s0 - (s1 / s0) ** 2) for s0, s1, s2 in new]
    return total


@pytest.mark.parametrize("name", MODELS)
def test_one_gaussian_likelihood_keeps_mass_mean_and_variance_of_each_bit(name):
    m, plan = MODELS[name], CYCLE * 6
    ys = simulate_session(m, plan, 31).readings
    want = kim(oracle_parameters(m), plan, ys)
    assert hybrid_log_likelihood(m, [(plan, ys)], likelihood="one-gaussian") == pytest.approx(want, abs=1e-9)


@pytest.mark.parametrize("likelihood", LIKELIHOODS)
def test_exchanging_the_two_values_of_the_bit_changes_nothing(likelihood):
    for i, m in enumerate(MODELS.values()):
        plan = CYCLE * 6
        ys = simulate_session(m, plan, 300 + i).readings
        mirrored = replace(m, k01=m.k10, k10=m.k01, prior_one=1.0 - m.prior_one)
        back = tuple(-y if name == "reference" else 1.0 - y for name, y in zip(plan, ys, strict=True))
        a = hybrid_log_likelihood(m, [(plan, ys)], likelihood=likelihood, width=0.0625)
        b = hybrid_log_likelihood(mirrored, [(plan, back)], likelihood=likelihood, width=0.0625)
        assert a == pytest.approx(b, abs=1e-6 if likelihood == "merged" else 1e-10)


def test_sessions_are_independent_and_their_order_does_not_matter():
    m = MODELS["ar"]
    data = draw_sessions(m, CYCLE, 5, 1) + draw_sessions(m, CYCLE * 3, 2, 2)
    for likelihood in LIKELIHOODS:
        parts = [hybrid_log_likelihood(m, [s], likelihood=likelihood) for s in data]
        assert hybrid_log_likelihood(m, data, likelihood=likelihood) == pytest.approx(fsum(parts), abs=1e-10)
        assert hybrid_log_likelihood(m, data[::-1], likelihood=likelihood) == pytest.approx(fsum(parts), abs=1e-10)


@pytest.mark.parametrize("likelihood", LIKELIHOODS)
def test_a_far_reading_leaves_a_finite_likelihood(likelihood):
    m = MODELS["default"]
    value = hybrid_log_likelihood(m, [(("fast", "precise"), (60.0, -60.0))], likelihood=likelihood)
    assert isfinite(value) and value < -1000.0


# ------------------------------------------------------------------ parameters
def test_every_parameter_can_be_named_and_replaced():
    m = HybridModel()
    own = hybrid_parameters(m)
    assert set(FREE) < set(own) and own["noise:precise"] == 0.03 and own["backaction:precise"] == 3.5
    changed = with_parameters(m, {"k01": 0.5, "noise:fast": 0.7, "backaction:reference": 0.1})
    new = hybrid_parameters(changed)
    assert {k for k in own if own[k] != new[k]} == {"k01", "noise:fast", "backaction:reference"}
    assert (new["k01"], new["noise:fast"], new["backaction:reference"]) == (0.5, 0.7, 0.1)
    assert with_parameters(m, {}) == m
    with pytest.raises(ValueError, match="unknown parameter"):
        with_parameters(m, {"noise:none": 1.0})


@pytest.mark.parametrize("name", ["k01", "prior_one", "bias_ar", "noise:fast"])
def test_coordinates_go_back_and_forth(name):
    for value in (1e-6, 0.1, 0.5, 0.97, 1.0 - 1e-9):
        assert _from_coordinate(name, _to_coordinate(name, value)) == pytest.approx(value, rel=1e-9)
    assert _to_coordinate(name, 0.5) == pytest.approx(0.0 if name == "prior_one" else log(0.5), abs=1e-15)
    assert abs(_to_coordinate(name, 1.0 if name == "bias_ar" else 0.0)) == 25.0


# ------------------------------------------------------------------ closed forms
@pytest.mark.parametrize("likelihood", LIKELIHOODS)
def test_the_variance_of_single_readings_has_the_textbook_estimate(likelihood):
    truth, noise = still(), 0.5
    data = draw_sessions(truth, ("read",), 60, 3)
    square = fsum(y * y for _plan, (y,) in data) / 60
    f = fit_hybrid(still(bias_prior_var=0.2), data, ("bias_prior_var",), likelihood=likelihood)
    v = square - noise
    assert v > 0.1 and f.converged and not f.at_edge
    assert f.values["bias_prior_var"] == pytest.approx(v, rel=0.02)
    best = -30.0 * (log(2 * pi * square) + 1.0)
    assert best - TOLERANCE <= f.log_likelihood <= best + 1e-9
    assert (f.sessions, f.readings, f.scope) == (60, 60, HYBRID_FIT_SCOPE)
    if likelihood == "linear":
        assert f.std_errors == (None,)
        return
    scores = [0.5 * v / square * (y * y / square - 1.0) for _plan, (y,) in data]
    assert f.std_errors[0] == pytest.approx(1.0 / sqrt(fsum(s * s for s in scores)), rel=0.05)
    for other in (0.4, 1.0, 2.5):
        s = other + noise
        statistic = 60.0 * (log(s / square) + square / s - 1.0)
        assert likelihood_ratio(f, data, "bias_prior_var", other) == pytest.approx(statistic, abs=3e-4)
    interval = likelihood_interval(f, data, "bias_prior_var")
    for end in (interval.low, interval.high):
        s = end + noise
        assert 60.0 * (log(s / square) + square / s - 1.0) == pytest.approx(Z95**2, abs=0.02)
    assert interval.low < v < interval.high and not interval.low_open and not interval.high_open
    wald = wald_interval(f, "bias_prior_var")
    assert log(wald.high / wald.low) == pytest.approx(2 * Z95 * f.std_errors[0], rel=1e-9)
    assert wald.low * wald.high == pytest.approx(f.values["bias_prior_var"] ** 2, rel=1e-9)


def test_a_variance_smaller_than_the_noise_explains_is_estimated_at_the_edge():
    data = [(("read",), (y,)) for y in (0.1, -0.2, 0.3, 0.05, -0.4, 0.2, 0.0, 0.1)]
    f = fit_hybrid(still(), data, ("bias_prior_var",))
    assert f.converged and f.at_edge == ("bias_prior_var",) and f.std_errors == (None,)
    assert f.values["bias_prior_var"] < 1e-3
    square = fsum(y * y for _plan, (y,) in data)
    assert f.log_likelihood == pytest.approx(-4.0 * log(2 * pi * 0.5) - square, abs=TOLERANCE)
    wald = wald_interval(f, "bias_prior_var")
    assert (wald.low, wald.high, wald.low_open, wald.high_open) == (0.0, inf, True, True)
    interval = likelihood_interval(f, data, "bias_prior_var")
    assert interval.low == 0.0 and interval.low_open and not interval.high_open
    s = interval.high + 0.5
    assert 8.0 * log(s / 0.5) + square / s - 2.0 * square == pytest.approx(Z95**2, abs=0.02)


def test_visible_bits_give_their_share_and_reach_the_bound_of_a_session():
    truth = still(noise=1e-4, prior_one=0.3, bias_prior_var=1e-4)
    data = draw_sessions(truth, ("read",), 80, 4)
    ones = sum(y > 0.5 for _plan, (y,) in data)
    f = fit_hybrid(replace(truth, prior_one=0.6), data, ("prior_one",))
    assert f.values["prior_one"] == pytest.approx(ones / 80, abs=2e-3)
    assert f.std_errors[0] == pytest.approx(sqrt(80 / (ones * (80 - ones))), rel=0.02)
    known = session_information(truth, ("read",), ("prior_one",), sessions=2000)
    assert known.information[0][0] == pytest.approx(start_information(truth)["prior_one"], rel=0.08)


def test_a_visible_offset_tells_its_variance_as_well_as_anything_can():
    truth = still(noise=1e-4)  # the first offset itself is read
    known = session_information(truth, ("read",), ("bias_prior_var",), sessions=2000)
    assert known.information[0][0] == pytest.approx(start_information(truth)["bias_prior_var"], rel=0.2)
    assert start_information(still(bias_prior_var=0.0))["bias_prior_var"] == 0.0


def test_only_ones_put_the_share_at_its_upper_edge():
    truth = still(noise=1e-4, prior_one=1.0, bias_prior_var=1e-4)
    data = draw_sessions(truth, ("read",), 10, 5)
    f = fit_hybrid(replace(truth, prior_one=0.5), data, ("prior_one",))
    assert f.at_edge == ("prior_one",) and f.values["prior_one"] > 0.9999
    interval = likelihood_interval(f, data, "prior_one")
    assert interval.high == 1.0 and interval.high_open and not interval.low_open
    assert interval.low == pytest.approx(exp(-(Z95**2) / 20.0), abs=1e-3)  # p**10 = exp(-z**2 / 2)


# ------------------------------------------------------------------ the search on known shapes
class Shape:
    """A stand-in for the likelihood: any function of the coordinates; the information is the size of its curvature."""

    weight = 0.0

    def __init__(self, fn, size):
        self.fn, self.free = fn, ("k01",) * size
        self.lower, self.upper = [-25.0] * size, [25.0] * size

    def value(self, u):
        return self.fn(u)

    def scores(self, u, active):
        h, here, gradient, info = 1e-3, self.fn(u), [], []
        for i, j in enumerate(active):
            up, down = (self.fn([*u[:j], u[j] + d, *u[j + 1 :]]) for d in (h, -h))
            gradient.append((up - down) / (2 * h))
            info.append([abs(up - 2 * here + down) / h**2 if i == k else 0.0 for k in range(len(active))])
        return gradient, info


def test_the_search_finds_the_top_of_a_hill():
    found = _maximise(Shape(lambda u: -((u[0] - 3.0) ** 2) - 2.0 * (u[1] + 1.0) ** 2, 2), [0.0, 0.0])
    assert found.converged and not found.held and found.iterations < 5
    assert -TOLERANCE < found.value <= 0.0


def test_long_steps_are_cut_and_the_domain_is_never_left():
    seen = []

    def slope(u):
        seen.append(u[0])
        return u[0]

    shape = Shape(slope, 1)
    shape.scores = lambda u, active: ([1.0], [[1e-3]])  # promises a step of a thousand
    found = _maximise(shape, [0.0])
    assert found.u == [25.0] and found.held == {0} and found.converged
    way = seen[: seen.index(25.0) + 1]
    assert max(seen) == 25.0 and max(b - a for a, b in zip(way, way[1:], strict=False)) == 4.0


def test_a_flat_place_is_tried_again_from_the_starting_value():
    """The first step leaps over the hill in one coordinate because the other one gains more."""

    class Leap(Shape):
        first = True

        def scores(self, u, active):
            if self.first:
                self.first = False
                return [4.0, 2.0], [[1.0, 0.0], [0.0, 1.0]]
            return super().scores(u, active)

    found = _maximise(Leap(lambda u: 10.0 * exp(-((u[0] - 1.0) ** 2)) - (u[1] - 5.0) ** 2, 2), [0.5, 0.0])
    assert found.converged and not found.held
    assert found.value == pytest.approx(10.0, abs=1e-3) and found.u == pytest.approx([1.0, 5.0], abs=0.05)


def test_a_slope_that_flattens_out_ends_at_the_edge_whatever_its_direction():
    falling = _maximise(Shape(lambda u: -0.01 * exp(u[0]) - (u[1] - 1.0) ** 2, 2), [0.0, 0.0])
    assert falling.u[0] == -25.0 and falling.held == {0} and falling.converged
    assert falling.u[1] == pytest.approx(1.0, abs=0.02)
    rising = _maximise(Shape(lambda u: -0.01 * exp(-u[0]), 1), [0.0])
    assert rising.u == [25.0] and rising.held == {0}


def test_corrections_from_the_last_steps_end_the_swinging():
    """Information a third of the true curvature: plain scoring overshoots by a factor of two for ever."""

    class Swinging(Shape):
        calls = 0

        def scores(self, u, active):
            self.calls += 1
            gradient, info = super().scores(u, active)
            return gradient, [[v / 1.95 for v in row] for row in info]

    shape = Swinging(
        lambda u: -5.0 * (u[0] - 0.4) ** 2 - 3.0 * (u[0] - 0.4) * (u[1] - 0.2) - 4.0 * (u[1] - 0.2) ** 2, 2
    )
    found = _maximise(shape, [0.0, 0.0])
    assert found.converged and found.value > -TOLERANCE and shape.calls <= 6


def test_a_corrected_matrix_reproduces_the_last_change_and_stays_positive():
    rng = random.Random(6)
    for _ in range(20):
        true = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]]
        pairs = []
        for _k in range(3):
            step = [rng.gauss(0.0, 1.0) for _ in range(3)]
            pairs.append((step, [fsum(a * b for a, b in zip(row, step, strict=True)) for row in true]))
        start = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
        b = _corrected(start, pairs)
        step, fall = pairs[-1]
        assert [fsum(p * q for p, q in zip(row, step, strict=True)) for row in b] == pytest.approx(fall, rel=1e-9)
        assert all(b[i][j] == pytest.approx(b[j][i], abs=1e-12) for i in range(3) for j in range(3))
        _cholesky(b)  # raises if not positive definite
        assert start[0] == [1.0, 0.0, 0.0]
        damped = _corrected(start, [(step, [-v for v in fall])])  # curved the wrong way: a fifth of the prediction
        along = fsum(a * p * b for a, row in zip(step, damped, strict=True) for p, b in zip(row, step, strict=True))
        assert along == pytest.approx(0.2 * fsum(a * a for a in step), rel=1e-9)
        _cholesky(damped)


def test_a_fixed_coordinate_stays():
    found = _maximise(Shape(lambda u: -((u[0] - u[1]) ** 2), 2), [0.0, 2.0], frozenset((1,)))
    assert found.u[1] == 2.0 and found.u[0] == pytest.approx(2.0, abs=0.05) and found.active == [0]


def test_an_impossible_start_is_reported():
    m = HybridModel(prior_one=0.5)
    far = [(("fast",), (1e200,))]
    f = fit_hybrid(m, far, ("k01",))
    assert not f.converged and "impossible" in f.reason and f.std_errors == (None,)


# ------------------------------------------------------------------ whole fits
@pytest.fixture(scope="module")
def fitted():
    truth = HybridModel(k01=0.12, k10=0.06, prior_one=0.35, bias_prior_var=0.4, bias_drift_var=0.004)
    data = draw_sessions(truth, CYCLE * 6, 20, 7)
    return truth, data, fit_hybrid(HybridModel(), data)


def test_a_fit_beats_the_truth_and_every_neighbour(fitted):
    truth, data, f = fitted
    assert f.converged and f.reason == "converged" and f.free == FREE and f.likelihood == "merged"
    assert f.log_likelihood == pytest.approx(hybrid_log_likelihood(f.model, data), abs=1e-9)
    assert 0.0 < 2.0 * (f.log_likelihood - hybrid_log_likelihood(truth, data)) < 20.5  # chi-square(5): 0.999
    rng = random.Random(3)
    for _ in range(40):
        moved = {n: _from_coordinate(n, _to_coordinate(n, v) + rng.gauss(0.0, 0.05)) for n, v in f.values.items()}
        assert hybrid_log_likelihood(with_parameters(f.model, moved), data) < f.log_likelihood + 5 * TOLERANCE


def test_the_starting_point_does_not_matter(fitted):
    truth, data, f = fitted
    other = fit_hybrid(replace(truth, k01=0.02, k10=0.3, bias_drift_var=0.05), data)
    assert other.log_likelihood == pytest.approx(f.log_likelihood, abs=20 * TOLERANCE)


def test_huge_scores_of_a_wrong_model_do_not_stop_the_search():
    """Found while exploring: a drift 100 times too small and no reference reading, so the offset looks impossible.

    The information made of such scores is far too large. The first version of the search took steps of a thousandth
    and called itself converged with a gradient of 2000, five thousand nats below the maximum.
    """
    cycle = ("precise", "fast", "precise", "precise", "fast")
    quiet = tuple(replace(a, noise_var=0.35 * a.noise_var) for a in HybridModel().actions)
    truth = HybridModel(0.0326, 0.0121, 0.8958, 0.1437, 0.2715, actions=quiet)
    data = draw_sessions(truth, cycle * 20, 5, 13)
    poor = replace(truth, k01=0.314, k10=0.01, prior_one=0.82, bias_prior_var=1.12, bias_drift_var=0.0022)
    pairs = _sessions(poor, data)
    ends = []
    for m in (poor, truth):
        target = _Target(poor, pairs, FREE, "one-gaussian", 1.0)
        own = hybrid_parameters(m)
        found = _maximise(target, [_to_coordinate(n, own[n]) for n in FREE])
        assert found.converged
        ends.append(found.value)
    assert ends[0] == pytest.approx(ends[1], abs=20 * TOLERANCE)
    assert hybrid_log_likelihood(poor, data, likelihood="one-gaussian") < ends[0] - 1000.0


FALSE_TOPS = {
    # truth, bias_ar, factor of the noise, cycle, signs and size of the error of the starting values, prior_sd,
    # seed; each case needs the start it is named after, the other two end at least 1.5 nats lower
    "near": (
        (0.03831, 0.1616, 0.3873, 2.271, 0.02882),
        (1.0, 0.35, ("fast", "precise", "fast", "precise", "fast")),
        ((1, 1, -1, 1, 1), 4.0, 2.0),
        (900044, 1, 9, 0),
    ),
    "far": (
        (0.07255, 0.006912, 0.6848, 0.9218, 0.2169),
        (0.8104, 5.6, ("fast", "fast", "fast", "fast", "fast")),
        ((1, 1, 1, -1, 1), 3.0, None),
        (900044, 1, 5, 4),
    ),
    "linear": (
        (0.09493, 0.008666, 0.4103, 0.5711, 0.2197),
        (0.8355, 5.6, ("fast", "precise", "fast", "fast", "precise")),
        ((1, -1, 1, 1, 1), 3.0, None),
        (900044, 1, 11, 4),
    ),
    "linear, wrong prior": (
        (0.01818, 0.2251, 0.6506, 0.1782, 0.1808),
        (0.992, 0.35, ("precise", "precise", "precise", "fast", "fast")),
        ((1, -1, -1, 1, 1), 4.0, 2.0),
        (900044, 1, 15, 0),
    ),
}


@pytest.mark.parametrize("name", FALSE_TOPS)
def test_a_false_top_does_not_stop_the_search(name):
    """Found while exploring: from a wrong guess the search converged on a false maximum, 20 nats and more too low."""
    values, (ar, noise, cycle), (signs, shift, prior_sd), seed = FALSE_TOPS[name]
    actions = tuple(replace(a, noise_var=noise * a.noise_var) for a in HybridModel().actions)
    truth = replace(with_parameters(HybridModel(), dict(zip(FREE, values, strict=True))), bias_ar=ar, actions=actions)
    data = [(cycle * 20, simulate_session(truth, cycle * 20, stream_seed(*seed, i)).readings) for i in range(24)]
    top = [_to_coordinate(n, v) for n, v in zip(FREE, values, strict=True)]
    begin = {n: _from_coordinate(n, u + s * shift) for n, u, s in zip(FREE, top, signs, strict=True)}
    start = with_parameters(truth, begin)
    centre = [_to_coordinate(n, begin[n]) for n in FREE]
    target = _Target(start, _sessions(start, data), FREE, "one-gaussian", 1.0, centre, prior_sd)
    f = fit_hybrid(start, data, likelihood="one-gaussian", prior_sd=prior_sd)
    found = f.log_likelihood - target.penalty([_to_coordinate(n, f.values[n]) for n in FREE])
    assert f.converged and found > _maximise(target, top, guess=centre).value - 0.05


def test_the_grid_of_starting_points():
    """The best point of the grid by value, the best one far from it, inside the range, and no grid for the rest."""
    data = draw_sessions(HybridModel(), CYCLE, 1, 3)
    target = _Target(HybridModel(), _sessions(HybridModel(), data), FREE, "one-gaussian", 1.0)
    target.value = lambda u: -2.0 * abs(u[0] - 3.5) - abs(u[1] + 24.5) - abs(u[2] - 9.0) - 3.0 * abs(u[4] - 1.5)
    starts = _grid_starts(target, [0.0, -23.0, 0.0, 0.0, 0.0])  # the range ends at -25
    assert starts == [[4.0, -25.0, 0.0, 0.0, 2.0], [4.0, -21.0, 0.0, 0.0, 2.0]]
    target = _Target(HybridModel(), _sessions(HybridModel(), data), FREE[2:4], "one-gaussian", 1.0)
    assert _grid_starts(target, [0.5, 0.2]) == [[0.5, 0.2]]


def test_starting_values_from_which_nothing_can_be_seen_are_no_reason_to_give_up():
    """At rates of thousands the first bit is forgotten before the first reading; the readings still tell its share."""
    truth = HybridModel(k01=0.05, k10=0.05, prior_one=0.8)
    data = draw_sessions(truth, ("precise", "fast"), 200, 21)
    f = fit_hybrid(replace(truth, k01=30.0, k10=30.0), data, ("k01", "k10", "prior_one"), likelihood="one-gaussian")
    assert f.converged and 0.6 < f.values["prior_one"] < 0.95


def test_the_search_does_not_call_itself_converged_on_a_slope():
    """Information a million times too large promises nothing; the slope is still there."""
    shape = Shape(lambda u: -((u[0] - 2.0) ** 2), 1)
    shape.scores = lambda u, active: ([-2.0 * (u[0] - 2.0)], [[1e6]])
    found = _maximise(shape, [0.0])
    assert found.converged and found.value > -10 * TOLERANCE


def test_a_component_with_next_to_no_mass_does_no_harm():
    """Weights near the smallest float: their products underflow to zero, which once ended in a division by zero."""
    faint = [(0.0, 1e-300), (0.2, 3e-300), (0.5, 1e-300)]
    assert _cells(faint, 1.0, 1.0) == [(pytest.approx(0.22), pytest.approx(5e-300))]
    assert _cells([(0.0, 1e-323), (0.2, 1e-323), (0.5, 1e-323)], 1.0, 1.0)[0][0] <= 0.5
    m = HybridModel(k01=0.314, k10=0.01, prior_one=0.82, bias_prior_var=1.12, bias_drift_var=1e-11)
    walk = [0.15 * k for k in range(60)]
    assert hybrid_log_likelihood(m, [(("precise",) * 60, walk)]) < -1000.0


def test_fixed_parameters_stay_and_free_ones_may_belong_to_an_action(fitted):
    truth, data, _f = fitted
    f = fit_hybrid(truth, data, ("noise:reference", "bias_drift_var"))
    own, new = hybrid_parameters(truth), hybrid_parameters(f.model)
    assert {k for k in own if own[k] != new[k]} == {"noise:reference", "bias_drift_var"}
    assert abs(log(new["noise:reference"] / own["noise:reference"])) < 4.0 * f.std_errors[0] < 1.0


def test_the_planned_error_is_the_reported_one(fitted):
    truth, data, f = fitted
    plan = session_information(truth, CYCLE * 6, sessions=150, seed=1)
    for name in ("k01", "k10", "bias_drift_var"):
        assert f.std_errors[f.free.index(name)] == pytest.approx(plan.std_error(name, 20), rel=0.5)
        need = plan.sessions_for(name, 0.1)
        assert plan.std_error(name, need) <= 0.1 < plan.std_error(name, need - 1)
    bound = start_information(truth)
    for name, most in bound.items():
        assert plan.information[FREE.index(name)][FREE.index(name)] < 1.2 * most
        assert plan.std_error(name, 1) > 0.9 / sqrt(most)


def test_the_likelihood_ratio_of_the_estimate_itself_is_zero(fitted):
    _truth, data, f = fitted
    assert likelihood_ratio(f, data, "k01", f.values["k01"]) == pytest.approx(0.0, abs=10 * TOLERANCE)


def test_the_ends_of_the_interval_lie_where_the_ratio_test_turns(fitted):
    _truth, data, f = fitted
    interval = likelihood_interval(f, data, "bias_drift_var", level=0.9)
    limit = NormalDist().inv_cdf(0.95) ** 2
    for end in (interval.low, interval.high):
        assert likelihood_ratio(f, data, "bias_drift_var", end) == pytest.approx(limit, abs=0.03)
    assert interval.method == "likelihood-ratio" and interval.level == 0.9
    assert interval.low < f.values["bias_drift_var"] < interval.high


def test_the_autoregression_is_searched_from_one_downwards():
    truth = HybridModel(bias_ar=0.7, bias_drift_var=0.05)
    data = draw_sessions(truth, CYCLE * 8, 12, 8)
    f = fit_hybrid(replace(truth, bias_ar=0.95), data, ("bias_ar", "bias_drift_var"))
    interval = wald_interval(f, "bias_ar")
    assert interval.low < 0.7 < interval.high < 1.0 and interval.low < f.values["bias_ar"] < interval.high
    assert 0.5 < f.values["bias_ar"] < 0.85


# ------------------------------------------------------------------ a guess instead of nothing
def test_rates_that_grow_together_without_bound_are_named():
    """If the bit is drawn anew at every reading only the ratio of the rates matters: no coordinate alone shows it."""
    m = HybridModel(k01=60.0, k10=20.0, bias_prior_var=0.5, bias_drift_var=0.02)
    data = draw_sessions(m, ("fast", "precise", "reference", "fast", "fast") * 4, 10, 3)
    f = fit_hybrid(HybridModel(), data)  # in 6 of 16 such data sets the maximum lies on the ridge
    assert f.converged and {"k01", "k10"} <= set(f.at_edge)
    free = dict(zip(f.free, f.std_errors, strict=True))
    assert free["k01"] is None and free["k10"] is None and 0.0 < free["bias_drift_var"] < 1.0
    far = with_parameters(f.model, {n: 1000.0 * f.values[n] for n in ("k01", "k10")})
    assert hybrid_log_likelihood(far, data) == pytest.approx(f.log_likelihood, abs=1e-4)
    share = f.values["k01"] / (f.values["k01"] + f.values["k10"])
    assert share == pytest.approx(0.75, abs=0.15)  # what the readings do tell
    for name in ("k01", "k10"):
        i = likelihood_interval(f, data, name)
        assert i.high_open and i.high == inf and i.low > 0.0
        assert wald_interval(f, name).high_open
    # a guess that is believed keeps both where a session can see them
    g = fit_hybrid(HybridModel(), data, prior_sd=1.0)
    assert g.at_edge == () and None not in g.std_errors and g.values["k01"] < 60.0


def test_one_rate_at_an_edge_or_alone_is_not_a_pair_without_bound():
    data = draw_sessions(HybridModel(k01=60.0, k10=20.0), ("fast", "precise") * 8, 6, 5)
    alone = fit_hybrid(HybridModel(k10=20.0), data, ("k01",))
    assert alone.at_edge == () and alone.std_errors[0] is not None
    calm = fit_hybrid(HybridModel(), draw_sessions(HybridModel(), ("fast", "precise") * 8, 6, 5), ("k01", "k10"))
    assert calm.at_edge == () and None not in calm.std_errors


def test_a_guess_keeps_the_estimate_off_the_edge_and_is_the_posterior_mode():
    data = [(("read",), (y,)) for y in (0.1, -0.2, 0.3, 0.05, -0.4, 0.2, 0.0, 0.1)]
    square = fsum(y * y for _plan, (y,) in data)

    def objective(v, sd):
        s = v + 0.5
        return -4.0 * log(2 * pi * s) - 0.5 * square / s - 0.5 * (log(v / 0.8) / sd) ** 2

    for sd in (0.5, 2.0):
        f = fit_hybrid(still(bias_prior_var=0.8), data, ("bias_prior_var",), prior_sd=sd)
        v = f.values["bias_prior_var"]
        assert f.converged and not f.at_edge and f.prior_sd == sd and f.std_errors[0] < sd
        best = max(objective(0.8 * exp(-k / 500.0), sd) for k in range(5000))
        assert best - 2 * TOLERANCE < objective(v, sd) < best + 1e-6
        assert f.log_likelihood == pytest.approx(-4.0 * log(2 * pi * (v + 0.5)) - 0.5 * square / (v + 0.5), abs=1e-9)


def test_what_the_readings_do_not_touch_stays_at_the_guess():
    truth = HybridModel()
    data = draw_sessions(truth, ("fast", "fast", "precise") * 4, 6, 12)
    f = fit_hybrid(truth, data, ("k01", "noise:reference"), prior_sd=1.5)
    assert f.values["noise:reference"] == pytest.approx(0.025, rel=1e-12)
    assert f.std_errors[1] == pytest.approx(1.5, rel=1e-9) and f.values["k01"] != 0.07


def test_the_guess_fades_and_binds(fitted):
    _truth, data, f = fitted
    loose = fit_hybrid(HybridModel(), data, prior_sd=25.0)
    assert loose.log_likelihood == pytest.approx(f.log_likelihood, abs=0.02)
    tight = fit_hybrid(HybridModel(), data, prior_sd=1e-3)
    own = hybrid_parameters(HybridModel())
    assert all(v == pytest.approx(own[n], rel=0.01) for n, v in tight.values.items())
    middle = fit_hybrid(HybridModel(), data, prior_sd=1.0)
    assert tight.log_likelihood < middle.log_likelihood < f.log_likelihood + 2 * TOLERANCE


# ------------------------------------------------------------------ refusals
def test_bad_input_is_refused(fitted):
    truth, data, f = fitted
    m = HybridModel()
    good = [(("fast",), (0.4,))]
    for bad in ([], [("fast", (0.5,))], [(("fast",), (0.5, 0.1))], [(("none",), (0.5,))], [((), ())], [1], 3):
        with pytest.raises(ValueError):
            hybrid_log_likelihood(m, bad)
    with pytest.raises(ValueError, match="finite"):
        hybrid_log_likelihood(m, [(("fast",), (inf,))])
    with pytest.raises(ValueError, match="likelihood must be"):
        hybrid_log_likelihood(m, good, likelihood="exact")
    for free in ((), ("k01", "k01"), ("k02",), "k01"):
        with pytest.raises(ValueError, match="free must"):
            fit_hybrid(m, good, free)
    with pytest.raises(ValueError, match="inside its range"):
        fit_hybrid(replace(m, bias_drift_var=0.0), good, ("bias_drift_var",))
    with pytest.raises(ValueError, match="inside its range"):
        fit_hybrid(m, good, ("bias_ar",))
    with pytest.raises(ValueError, match="say nothing about 'noise:reference'"):
        fit_hybrid(m, good, ("k01", "noise:reference"))
    with pytest.raises(ValueError, match="HybridModel"):
        hybrid_parameters(None)
    with pytest.raises(ValueError, match="not a free parameter"):
        wald_interval(f, "bias_ar")
    with pytest.raises(ValueError, match="level"):
        wald_interval(f, "k01", 1.0)
    with pytest.raises(ValueError, match="HybridFit"):
        wald_interval(m, "k01")
    with pytest.raises(ValueError, match="not the sessions"):
        likelihood_ratio(f, data[:-1], "k01", 0.1)
    with pytest.raises(ValueError, match="not the sessions"):
        likelihood_interval(f, draw_sessions(truth, CYCLE * 6, 20, 99), "k01")
    with pytest.raises(ValueError, match="inside its range"):
        likelihood_ratio(f, data, "k01", 0.0)
    for bad in (0.0, -1.0, inf, 30.0, "2"):
        with pytest.raises(ValueError, match="prior_sd"):
            fit_hybrid(m, good, ("k01",), prior_sd=bad)
    with pytest.raises(ValueError, match="without prior_sd"):
        likelihood_interval(fit_hybrid(m, good, ("k01",), prior_sd=1.0), good, "k01")


def test_a_pseudo_likelihood_gives_no_error_and_no_ratio():
    m = HybridModel()
    data = draw_sessions(m, CYCLE, 6, 11)
    f = fit_hybrid(m, data, ("bias_drift_var",), likelihood="linear")
    assert f.std_errors == (None,) and f.likelihood == "linear"
    with pytest.raises(ValueError, match="standard errors"):
        wald_interval(f, "bias_drift_var")
    with pytest.raises(ValueError, match="chi-square"):
        likelihood_ratio(f, data, "bias_drift_var", 0.01)


def test_planning_refuses_what_it_cannot_answer():
    m = HybridModel()
    known = session_information(m, ("fast", "fast"), ("k01", "noise:reference"), sessions=3)
    with pytest.raises(ValueError, match="no information"):
        known.sessions_for("noise:reference", 0.1)
    assert known.std_error("noise:reference", 5) == inf
    with pytest.raises(ValueError, match="not among"):
        known.std_error("k10", 5)
    for bad in (0, True, 2.0):
        with pytest.raises(ValueError, match="positive integer"):
            known.std_error("k01", bad)
        with pytest.raises(ValueError, match="sessions must be"):
            session_information(m, ("fast",), sessions=bad)
    for bad in (0.0, -1.0, inf):
        with pytest.raises(ValueError, match="positive number"):
            known.sessions_for("k01", bad)
