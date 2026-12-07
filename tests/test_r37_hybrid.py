"""R37 / roadmap R14-P1: switching linear-Gaussian hybrid -- exact mixture filter and particle filters.

Checked against the independent path-enumeration oracle ``tests/_hybrid_oracle.py`` (one
multivariate normal density per bit path, no Kalman recursion), against exact limits that stay
small for any length (known offset, frozen bit, memoryless offset) and against the generative
simulation ``tests/_hybrid_sim.py`` written from the verbal model.

Statistical tests use fixed seeds (deterministic on one platform) and bounds of four or more
standard errors, so a different platform's rounding cannot flip them.
"""

from __future__ import annotations

import random
from dataclasses import replace
from math import exp, fsum, log, sqrt

import _hybrid_oracle as oracle
import _hybrid_sim as sim
import pytest

from atomic_information_lab.gaussian import DEFAULT_GAUSSIAN_ACTIONS, GaussianAction
from atomic_information_lab.hybrid import (
    DEFAULT_HYBRID_MODEL,
    FILTER_KINDS,
    HYBRID_SCOPE,
    MAX_EXACT_COMPONENTS,
    PARTICLE_SCOPE,
    RESAMPLING_SCHEMES,
    HybridModel,
    HybridTrace,
    _optimal_resample,
    _resample_indices,
    exact_filter,
    fixed_lag_initial,
    particle_filter,
    simulate_session,
)
from atomic_information_lab.paired import stream_seed

TOL = 1e-9
M = DEFAULT_HYBRID_MODEL
ALT = HybridModel(k01=0.2, k10=0.31, prior_one=0.3, bias_prior_var=0.6, bias_drift_var=0.04, bias_ar=0.85)
KNOWN_OFFSET = replace(M, bias_prior_var=0.0, bias_drift_var=0.0)
FROZEN_BIT = replace(M, k01=0.0, k10=0.0)
MEMORYLESS = replace(M, bias_ar=0.0, bias_drift_var=0.05)
MIXED = ("fast", "precise", "reference", "fast", "fast", "precise", "reference")
PLANS = (MIXED, ("precise",) * 6, ("reference", "fast", "reference", "precise", "fast"))
SHORT = ("fast", "fast", "precise", "reference", "fast", "fast", "precise", "reference", "fast", "fast")
CYCLE = ("fast", "fast", "precise", "reference")
COLUMNS = ("current", "initial", "log_likelihood", "bias_mean", "bias_var")


def params(model: HybridModel) -> dict:
    return {
        "k01": model.k01,
        "k10": model.k10,
        "prior_one": model.prior_one,
        "bias_prior_var": model.bias_prior_var,
        "bias_drift_var": model.bias_drift_var,
        "bias_ar": model.bias_ar,
        "actions": {a.name: (a.backaction, a.noise_var, a.reads_reference) for a in model.actions},
    }


def sessions(model, plan, count, base):
    return [simulate_session(model, plan, stream_seed(base, i)) for i in range(count)]


def mse(traces, reference, column="current"):
    return fsum((getattr(a, column)[-1] - getattr(b, column)[-1]) ** 2 for a, b in zip(traces, reference, strict=True))


# ---------------------------------------------------------------------------------------------
# exact filter against the independent oracle
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model", [M, ALT], ids=["default", "alt"])
@pytest.mark.parametrize("plan", PLANS, ids=["mixed", "precise", "reference_first"])
def test_exact_filter_matches_the_path_enumeration_oracle(model, plan):
    for seed in range(3):
        s = simulate_session(model, plan, seed)
        trace = exact_filter(model, plan, s.readings)
        assert trace.scope == HYBRID_SCOPE and trace.kind == "exact" and trace.steps == len(plan)
        for t in range(1, len(plan) + 1):
            want = oracle.posterior(params(model), plan[:t], s.readings[:t])
            for column in COLUMNS:
                assert getattr(trace, column)[t - 1] == pytest.approx(want[column], abs=TOL), (column, t)
            cdf = oracle.predictive_cdf(params(model), plan[:t], s.readings[:t])
            assert trace.pit[t - 1] == pytest.approx(cdf, abs=TOL)


def test_exact_components_double_with_target_readings_only():
    # a component is (x0, x, mean). Only target readings split the mean; after a reference reading the
    # current bit is free for every mean (one more factor of two, once), and the next target reading
    # merges those pairs again.
    s = simulate_session(M, MIXED, 1)
    trace = exact_filter(M, MIXED, s.readings)
    targets, want = 0, []
    for name in MIXED:
        targets += name != "reference"
        want.append(2 ** (targets + 1) * (2 if name == "reference" else 1))
    assert trace.components == tuple(want) == (4, 8, 16, 16, 32, 64, 128)
    assert not any(trace.resampled)


def test_exact_filter_refuses_past_the_component_limit():
    plan = ("fast",) * 15
    s = simulate_session(M, plan, 2)
    assert exact_filter(M, plan[:14], s.readings[:14]).components[-1] == MAX_EXACT_COMPONENTS
    with pytest.raises(ValueError, match="use particle_filter"):
        exact_filter(M, plan, s.readings)


# ---------------------------------------------------------------------------------------------
# limits that stay exact for any length
# ---------------------------------------------------------------------------------------------


def test_known_offset_limit_is_a_four_state_hidden_markov_model_at_any_length():
    plan = CYCLE * 75
    s = simulate_session(KNOWN_OFFSET, plan, 3)
    trace = exact_filter(KNOWN_OFFSET, plan, s.readings)
    assert max(trace.components) <= 4
    current, initial, loglik = oracle.hmm_filter(params(KNOWN_OFFSET), plan, s.readings)
    assert trace.current == pytest.approx(current, abs=TOL)
    assert trace.initial == pytest.approx(initial, abs=TOL)
    assert trace.log_likelihood == pytest.approx(loglik, abs=1e-7)
    assert all(v == 0.0 for v in trace.bias_mean) and all(v == 0.0 for v in trace.bias_var)


def test_frozen_bit_limit_has_two_components_and_one_answer():
    plan = CYCLE * 75
    s = simulate_session(FROZEN_BIT, plan, 4)
    trace = exact_filter(FROZEN_BIT, plan, s.readings)
    assert max(trace.components) <= 2
    assert trace.current == pytest.approx(trace.initial, abs=1e-15)
    assert all(x == s.initial for x in s.states)
    want = oracle.posterior(params(FROZEN_BIT), plan[:8], s.readings[:8])
    for column in COLUMNS:
        assert getattr(trace, column)[7] == pytest.approx(want[column], abs=TOL)
    assert round(trace.current[-1]) == s.initial  # 300 readings identify the bit


def test_reference_readings_alone_say_nothing_about_the_bit():
    plan = ("reference",) * 6
    s = simulate_session(ALT, plan, 5)
    trace = exact_filter(ALT, plan, s.readings)
    step = oracle.transition(ALT.k01, ALT.k10, ALT.action("reference").backaction)
    p1 = ALT.prior_one
    for t in range(6):
        p1 = (1.0 - p1) * step[0][1] + p1 * step[1][1]
        assert trace.current[t] == pytest.approx(p1, abs=TOL)
        assert trace.initial[t] == pytest.approx(ALT.prior_one, abs=TOL)


# ---------------------------------------------------------------------------------------------
# metamorphic relations
# ---------------------------------------------------------------------------------------------


def test_swapping_the_bit_labels_mirrors_the_posterior():
    # x -> 1 - x, b -> -b: target readings y -> 1 - y, reference readings y -> -y, rates and prior swap
    mirrored = replace(ALT, k01=ALT.k10, k10=ALT.k01, prior_one=1.0 - ALT.prior_one)
    s = simulate_session(ALT, MIXED, 6)
    flipped = [(-y if name == "reference" else 1.0 - y) for name, y in zip(MIXED, s.readings, strict=True)]
    a, b = exact_filter(ALT, MIXED, s.readings), exact_filter(mirrored, MIXED, flipped)
    assert [1.0 - v for v in b.current] == pytest.approx(a.current, abs=1e-12)
    assert [1.0 - v for v in b.initial] == pytest.approx(a.initial, abs=1e-12)
    assert [-v for v in b.bias_mean] == pytest.approx(a.bias_mean, abs=1e-12)
    assert b.bias_var == pytest.approx(a.bias_var, abs=1e-12)
    assert b.log_likelihood == pytest.approx(a.log_likelihood, abs=1e-10)
    assert [1.0 - v for v in b.pit] == pytest.approx(a.pit, abs=1e-12)


def test_an_unused_action_in_the_catalogue_changes_nothing():
    wider = replace(M, actions=(*DEFAULT_GAUSSIAN_ACTIONS, GaussianAction("slow", 0.1, 0.5, 0.2)))
    s = simulate_session(M, MIXED, 7)
    assert simulate_session(wider, MIXED, 7).readings == s.readings
    assert exact_filter(wider, MIXED, s.readings) == exact_filter(M, MIXED, s.readings)
    for kind in FILTER_KINDS:
        a = particle_filter(M, MIXED, s.readings, particles=16, kind=kind, seed=1)
        assert particle_filter(wider, MIXED, s.readings, particles=16, kind=kind, seed=1) == a


# ---------------------------------------------------------------------------------------------
# discrete particle filter and its resampling
# ---------------------------------------------------------------------------------------------


def test_discrete_filter_is_exact_while_every_path_fits():
    s = simulate_session(M, SHORT, 8)
    want = exact_filter(M, SHORT, s.readings)
    got = particle_filter(M, SHORT, s.readings, particles=want.components[-1], kind="discrete", seed=1)
    assert got.scope == PARTICLE_SCOPE and not any(got.resampled)
    for column in (*COLUMNS, "pit", "ess", "components"):
        assert getattr(got, column) == pytest.approx(getattr(want, column), abs=1e-12)


def test_discrete_filter_is_exact_in_the_known_offset_limit_with_four_particles():
    plan = CYCLE * 75
    s = simulate_session(KNOWN_OFFSET, plan, 9)
    want = exact_filter(KNOWN_OFFSET, plan, s.readings)
    got = particle_filter(KNOWN_OFFSET, plan, s.readings, particles=4, kind="discrete", seed=1)
    assert got.current == pytest.approx(want.current, abs=1e-12)
    assert got.log_likelihood == pytest.approx(want.log_likelihood, abs=1e-9)


def test_discrete_filter_stays_close_once_it_has_to_cut():
    ss = sessions(M, SHORT, 40, 10)
    exact = [exact_filter(M, SHORT, s.readings) for s in ss]
    cut = [particle_filter(M, SHORT, s.readings, particles=16, kind="discrete", seed=i) for i, s in enumerate(ss)]
    assert all(any(t.resampled) for t in cut) and all(max(t.components) <= 16 for t in cut)
    assert mse(cut, exact) / len(ss) < 1e-4
    assert mse(cut, exact, "initial") / len(ss) < 1e-4


WEIGHT_SETS = (
    [0.4, 0.05, 0.05, 0.2, 0.1, 0.02, 0.08, 0.1],
    [0.125] * 8,
    [0.9, 0.02, 0.02, 0.02, 0.02, 0.01, 0.005, 0.005],
    [0.3, 0.3, 0.1, 0.1, 0.1, 0.05, 0.03, 0.02],
)


@pytest.mark.parametrize("weights", WEIGHT_SETS)
@pytest.mark.parametrize("n", [2, 3, 5, 7])
def test_optimal_resampling_is_unbiased_keeps_mass_and_returns_exactly_n(weights, n):
    grid = 4000
    mean = [0.0] * len(weights)
    for k in range(grid):
        out = _optimal_resample(weights, n, (k + 0.5) / grid)
        assert len(out) == n and [i for i, _w in out] == sorted({i for i, _w in out})
        assert fsum(w for _i, w in out) == pytest.approx(1.0, abs=1e-12)
        c = min(w for _i, w in out)
        for i, w in out:
            mean[i] += w / grid
            assert w == weights[i] or (w == c and weights[i] <= c + 1e-15)  # kept unchanged, or raised to c
    assert mean == pytest.approx(weights, abs=2.0 / grid)


def test_optimal_resampling_threshold_solves_its_equation():
    weights = WEIGHT_SETS[0]
    for n in (2, 3, 5, 7):
        out = dict(_optimal_resample(weights, n, 0.37))
        c = min(out.values())
        assert fsum(min(1.0, w / c) for w in weights) == pytest.approx(n, abs=1e-12)
        assert all(out.get(i) == w for i, w in enumerate(weights) if w > c)  # everything above c survives


# ---------------------------------------------------------------------------------------------
# sampled filters: resampling, likelihood, convergence
# ---------------------------------------------------------------------------------------------


class _Fixed:
    """Stands in for ``random.Random`` where one uniform draw decides everything."""

    def __init__(self, u):
        self.u = u

    def random(self):
        return self.u


def test_systematic_resampling_is_unbiased_over_its_one_draw():
    weights = [0.31, 0.02, 0.0, 0.27, 0.05, 0.35]
    n, grid = len(weights), 6000
    counts = [0.0] * n
    for k in range(grid):
        for i in _resample_indices(weights, "systematic", _Fixed((k + 0.5) / grid)):
            counts[i] += 1.0 / grid
    assert counts == pytest.approx([n * w for w in weights], abs=2.0 * n / grid)
    assert counts[2] == 0.0


@pytest.mark.parametrize("scheme", ["stratified", "multinomial"])
def test_stratified_and_multinomial_resampling_are_unbiased(scheme):
    weights = [0.31, 0.02, 0.0, 0.27, 0.05, 0.35]
    n, runs = len(weights), 20000
    rng = random.Random(11)
    counts = [0] * n
    for _ in range(runs):
        for i in _resample_indices(weights, scheme, rng):
            counts[i] += 1
    for c, w in zip(counts, weights, strict=True):
        assert abs(c / runs - n * w) <= 4.5 * sqrt(n * w * (1.0 - w) / runs)  # multinomial bound; stratified is tighter


@pytest.mark.parametrize("scheme", RESAMPLING_SCHEMES)
def test_resampling_never_selects_a_weightless_tail(scheme):
    weights = [0.5, 0.5 - 1e-17, 0.0, 0.0]  # sums to less than the last point through rounding
    for u in (0.0, 0.5, 1.0 - 2**-53):
        assert set(_resample_indices(weights, scheme, _Fixed(u))) <= {0, 1}


LIKELIHOOD_CASES = [(kind, scheme) for kind in ("bootstrap", "optimal") for scheme in RESAMPLING_SCHEMES]
LIKELIHOOD_CASES.append(("discrete", None))


@pytest.mark.parametrize(("kind", "scheme"), LIKELIHOOD_CASES)
def test_likelihood_estimate_is_unbiased_with_few_particles(kind, scheme):
    plan = SHORT[:8]
    s = simulate_session(M, plan, 12)
    exact = exact_filter(M, plan, s.readings).log_likelihood[-1]
    runs = 1500
    ratios = []
    for seed in range(runs):
        t = particle_filter(M, plan, s.readings, particles=8, kind=kind, seed=seed, resampling=scheme)
        ratios.append(exp(t.log_likelihood[-1] - exact))
    mean = fsum(ratios) / runs
    se = sqrt(fsum((r - mean) ** 2 for r in ratios) / (runs - 1) / runs)
    assert abs(mean - 1.0) <= 4.5 * se
    assert se < 0.03  # the bound above has teeth: a 10 % bias would be more than three standard errors
    logs = [log(r) for r in ratios]
    mean_log = fsum(logs) / runs
    se_log = sqrt(fsum((v - mean_log) ** 2 for v in logs) / (runs - 1) / runs)
    assert mean_log <= 4.5 * se_log  # Jensen: the logarithm of an unbiased estimate is not biased upward


@pytest.mark.parametrize("kind", ["bootstrap", "optimal"])
def test_sampled_filters_converge_to_the_exact_posterior(kind):
    ss = sessions(M, SHORT, 40, 13)
    exact = [exact_filter(M, SHORT, s.readings) for s in ss]
    err = {}
    for n in (32, 512):
        traces = [particle_filter(M, SHORT, s.readings, particles=n, kind=kind, seed=i) for i, s in enumerate(ss)]
        err[n] = mse(traces, exact) + mse(traces, exact, "initial")
    assert err[512] < err[32] / 4.0  # sixteen times the particles; the Monte Carlo rate predicts 1/16


def test_optimal_proposal_beats_the_bootstrap_proposal_at_equal_particles():
    ss = sessions(M, SHORT, 60, 14)
    exact = [exact_filter(M, SHORT, s.readings) for s in ss]
    err = {}
    for kind in ("bootstrap", "optimal"):
        traces = [particle_filter(M, SHORT, s.readings, particles=64, kind=kind, seed=i) for i, s in enumerate(ss)]
        err[kind] = mse(traces, exact)
    assert err["optimal"] < err["bootstrap"]


@pytest.mark.parametrize("kind", FILTER_KINDS)
@pytest.mark.parametrize("model", [KNOWN_OFFSET, MEMORYLESS], ids=["known_offset", "memoryless_offset"])
def test_particle_filters_track_an_exact_reference_over_300_readings(kind, model):
    plan = CYCLE * 75
    s = simulate_session(model, plan, 15)
    extra = model.bias_drift_var if model is MEMORYLESS else 0.0
    current, _initial, loglik = oracle.hmm_filter(params(model), plan, s.readings, emission_var_extra=extra)
    trace = particle_filter(model, plan, s.readings, particles=256, kind=kind, seed=1)
    errors = [abs(a - b) for a, b in zip(trace.current, current, strict=True)]
    assert fsum(errors) / len(errors) < 0.01
    assert fsum(errors[-75:]) / 75 < 0.02  # no drift away from the reference in the last quarter
    assert abs(trace.log_likelihood[-1] - loglik[-1]) < 3.0


def test_predictive_values_of_a_particle_filter_approach_the_exact_ones():
    s = simulate_session(M, SHORT, 16)
    want = exact_filter(M, SHORT, s.readings)
    for kind in ("bootstrap", "optimal"):
        got = particle_filter(M, SHORT, s.readings, particles=2048, kind=kind, seed=1)
        assert max(abs(a - b) for a, b in zip(got.pit, want.pit, strict=True)) < 0.03
        assert max(abs(a - b) for a, b in zip(got.bias_mean, want.bias_mean, strict=True)) < 0.03
        assert max(abs(a - b) for a, b in zip(got.bias_var, want.bias_var, strict=True)) < 0.01


def test_effective_sample_size_and_resampling_threshold():
    plan = CYCLE * 10
    s = simulate_session(M, plan, 17)
    for kind in ("bootstrap", "optimal"):
        never = particle_filter(M, plan, s.readings, particles=32, kind=kind, seed=1, ess_threshold=0.0)
        always = particle_filter(M, plan, s.readings, particles=32, kind=kind, seed=1, ess_threshold=1.0)
        default = particle_filter(M, plan, s.readings, particles=32, kind=kind, seed=1)
        assert not any(never.resampled)
        # threshold 1 resamples whenever the weights are unequal (equal weights: all particles are copies)
        assert all(r == (e < 32.0) for e, r in zip(always.ess, always.resampled, strict=True))
        assert 0 < sum(default.resampled) < sum(always.resampled) <= len(plan)
        for trace in (never, always, default):
            assert all(1.0 - 1e-9 <= e <= 32.0 + 1e-9 for e in trace.ess)
            assert all(c == 32 for c in trace.components)
        assert all(e < 16.0 for e, r in zip(default.ess, default.resampled, strict=True) if r)
        assert all(e >= 16.0 for e, r in zip(default.ess, default.resampled, strict=True) if not r)
        assert never.ess[-1] < 16.0  # without resampling the weights end below the default threshold


@pytest.mark.parametrize("kind", FILTER_KINDS)
def test_same_seed_same_trace_other_seed_other_trace(kind):
    plan = CYCLE * 10
    s = simulate_session(M, plan, 18)
    a = particle_filter(M, plan, s.readings, particles=24, kind=kind, seed=5)
    assert particle_filter(M, plan, list(s.readings), particles=24, kind=kind, seed=5) == a
    assert particle_filter(M, list(plan), s.readings, particles=24, kind=kind, seed=6) != a
    assert a.kind == kind and a.particles == 24 and a.scope == PARTICLE_SCOPE
    assert particle_filter(M, plan, s.readings, particles=24).kind == "discrete"  # the default


@pytest.mark.parametrize("prior", [0.0, 1.0])
def test_a_certain_prior_stays_certain(prior):
    model = replace(M, prior_one=prior)
    s = simulate_session(model, MIXED, 19)
    assert s.initial == int(prior)
    assert exact_filter(model, MIXED, s.readings).initial == pytest.approx([prior] * len(MIXED), abs=1e-12)
    for kind in FILTER_KINDS:
        trace = particle_filter(model, MIXED, s.readings, particles=9, kind=kind)
        assert trace.initial == pytest.approx([prior] * len(MIXED), abs=1e-12)


def test_uneven_prior_is_carried_by_the_weights_before_any_resampling():
    # nine particles, prior 0.3: five start at x0 = 0, four at x0 = 1; a reference reading leaves x0 alone
    plan = ("reference",)
    s = simulate_session(ALT, plan, 20)
    for kind in ("bootstrap", "optimal"):
        t = particle_filter(ALT, plan, s.readings, particles=9, kind=kind, seed=3, ess_threshold=0.0)
        assert t.initial[0] == pytest.approx(ALT.prior_one, abs=1e-12)


# ---------------------------------------------------------------------------------------------
# generator against the independent simulation; calibration
# ---------------------------------------------------------------------------------------------


def _moments(rows):
    n = len(rows)
    mean = fsum(rows) / n
    return mean, fsum((r - mean) ** 2 for r in rows) / (n - 1)


@pytest.mark.parametrize("model", [M, ALT], ids=["default", "alt"])
def test_generator_agrees_with_the_independent_simulation(model):
    plan = MIXED[:6]
    runs = 4000
    mine = [simulate_session(model, plan, stream_seed(21, i)) for i in range(runs)]
    other = [sim.simulate(params(model), plan, stream_seed(22, i)) for i in range(runs)]
    for t in (0, 3, 5):
        for a, b in (
            ([s.readings[t] for s in mine], [o[3][t] for o in other]),
            ([float(s.states[t]) for s in mine], [float(o[1][t]) for o in other]),
            ([s.offsets[t] for s in mine], [o[2][t] for o in other]),
            ([s.readings[t] ** 2 for s in mine], [o[3][t] ** 2 for o in other]),
            ([float(s.states[t] != s.initial) for s in mine], [float(o[1][t] != o[0]) for o in other]),
        ):
            (ma, va), (mb, vb) = _moments(a), _moments(b)
            assert abs(ma - mb) <= 4.5 * sqrt((va + vb) / runs)


def test_session_is_reproducible_and_well_formed():
    a, b = simulate_session(M, MIXED, 23), simulate_session(M, list(MIXED), 23)
    assert a == b and a != simulate_session(M, MIXED, 24)
    assert a.plan == MIXED and a.seed == 23 and a.initial in (0, 1)
    assert len(a.states) == len(a.offsets) == len(a.readings) == len(MIXED)
    assert set(a.states) <= {0, 1}
    empty = simulate_session(M, (), 1)
    assert empty.states == () and exact_filter(M, (), ()).steps == 0


def _calibration(variant=None, runs=3000):
    plan = MIXED[:6]
    num = den = num0 = den0 = excess = 0.0
    for i in range(runs):
        x0, xs, _bs, ys = sim.simulate(params(M), plan, stream_seed(25, i), variant=variant)
        trace = exact_filter(M, plan, ys)
        p, p0 = trace.current[-1], trace.initial[-1]
        num += xs[-1] - p
        den += p * (1.0 - p)
        num0 += x0 - p0
        den0 += p0 * (1.0 - p0)
        excess += (xs[-1] - p) ** 2 - p * (1.0 - p)
    return num / sqrt(den), num0 / sqrt(den0), excess / runs


def test_exact_posterior_is_calibrated_on_independently_simulated_sessions():
    z_current, z_initial, excess = _calibration()
    assert abs(z_current) < 4.0 and abs(z_initial) < 4.0
    assert abs(excess) < 0.01  # realised Brier score minus its expectation under the model


@pytest.mark.parametrize("variant", ["read_before_evolve", "noise_x3"])
def test_calibration_check_has_power_against_a_broken_story(variant):
    _z_current, _z_initial, excess = _calibration(variant)
    assert excess > 0.02


# ---------------------------------------------------------------------------------------------
# fixed lag, guards
# ---------------------------------------------------------------------------------------------


def test_fixed_lag_initial_reads_the_estimate_after_lag_readings():
    s = simulate_session(M, SHORT, 26)
    trace = exact_filter(M, SHORT, s.readings)
    assert fixed_lag_initial(trace, 1) == trace.initial[0]
    assert fixed_lag_initial(trace, 4) == trace.initial[3]
    assert fixed_lag_initial(trace, 10) == fixed_lag_initial(trace, 999) == trace.initial[-1]
    for bad in (0, -1, True, 2.0, "3"):
        with pytest.raises(ValueError):
            fixed_lag_initial(trace, bad)
    with pytest.raises(ValueError):
        fixed_lag_initial(exact_filter(M, (), ()), 1)
    with pytest.raises(ValueError):
        fixed_lag_initial("trace", 1)
    assert isinstance(trace, HybridTrace)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k01": -0.1},
        {"k10": float("inf")},
        {"k01": True},
        {"prior_one": 1.5},
        {"prior_one": float("nan")},
        {"bias_prior_var": -1e-9},
        {"bias_drift_var": -1.0},
        {"bias_ar": 1.01},
        {"bias_ar": -0.1},
        {"actions": ()},
        {"actions": (DEFAULT_GAUSSIAN_ACTIONS[0], DEFAULT_GAUSSIAN_ACTIONS[0])},
        {"actions": ("fast",)},
        {"k01": 1e308, "actions": (GaussianAction("hard", 1e10, 0.1, 1.0),)},
    ],
)
def test_model_validation_is_fail_closed(kwargs):
    with pytest.raises(ValueError):
        HybridModel(**kwargs)


def test_filters_and_generator_refuse_bad_input():
    s = simulate_session(M, MIXED, 27)
    ys = s.readings
    bad_calls = [
        lambda: exact_filter(M, MIXED, ys[:-1]),
        lambda: exact_filter(M, MIXED, (*ys[:-1], float("nan"))),
        lambda: exact_filter(M, MIXED, (*ys[:-1], float("inf"))),
        lambda: exact_filter(M, MIXED, (*ys[:-1], "1.0")),
        lambda: exact_filter(M, MIXED, 3.0),
        lambda: exact_filter(M, (*MIXED[:-1], "unknown"), ys),
        lambda: exact_filter(M, (*MIXED[:-1], 3), ys),
        lambda: exact_filter(M, "fast", ys[:1]),
        lambda: exact_filter(M, 7, ys),
        lambda: exact_filter("model", MIXED, ys),
        lambda: simulate_session(M, MIXED, -1),
        lambda: simulate_session(M, MIXED, True),
        lambda: simulate_session(M, MIXED, 1.0),
        lambda: simulate_session(M, ("stop",), 1),
        lambda: particle_filter(M, MIXED, ys, particles=1),
        lambda: particle_filter(M, MIXED, ys, particles=True),
        lambda: particle_filter(M, MIXED, ys, particles=8.0),
        lambda: particle_filter(M, MIXED, ys, particles=(1 << 16) + 1),
        lambda: particle_filter(M, MIXED, ys, particles=8, kind="exact"),
        lambda: particle_filter(M, MIXED, ys, particles=8, seed=-3),
        lambda: particle_filter(M, MIXED, ys, particles=8, kind="optimal", resampling="residual"),
        lambda: particle_filter(M, MIXED, ys, particles=8, kind="optimal", ess_threshold=1.5),
        lambda: particle_filter(M, MIXED, ys, particles=8, kind="bootstrap", ess_threshold=float("nan")),
        lambda: particle_filter(M, MIXED, ys, particles=8, resampling="systematic"),
        lambda: particle_filter(M, MIXED, ys, particles=8, kind="discrete", resampling="systematic"),
        lambda: particle_filter(M, MIXED, ys, particles=8, kind="discrete", ess_threshold=0.5),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("kind", [*FILTER_KINDS, "exact"])
def test_a_reading_beyond_every_density_raises_instead_of_dividing_by_zero(kind):
    plan = ("fast", "fast")
    ys = (0.3, 1e200)  # the squared residual overflows: every component has density zero
    with pytest.raises(ArithmeticError):
        if kind == "exact":
            exact_filter(M, plan, ys)
        else:
            particle_filter(M, plan, ys, particles=8, kind=kind)


def test_an_extreme_but_representable_reading_is_handled_in_the_log_domain():
    plan = ("fast", "fast", "reference")
    ys = (0.3, 60.0, 0.1)  # density about exp(-5000): underflows as a number, not as a logarithm
    want = exact_filter(M, plan, ys)
    assert want.log_likelihood[1] < -1000 and 0.0 <= want.current[-1] <= 1.0
    got = particle_filter(M, plan, ys, particles=64, kind="discrete")
    assert got.log_likelihood == pytest.approx(want.log_likelihood, abs=1e-9)
    for kind in ("bootstrap", "optimal"):
        trace = particle_filter(M, plan, ys, particles=4096, kind=kind, seed=1)
        assert trace.log_likelihood[-1] == pytest.approx(want.log_likelihood[-1], abs=0.5)
