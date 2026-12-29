"""R42: the filter that merges components (src/atomic_information_lab/hybrid_merge.py).

The moments are checked in exact rational arithmetic, the bound of one merge by integrating the
densities, the filter against two references that share no code with the package: the path sum
(short sessions) and the point-mass filter (long ones).
"""

import random
from fractions import Fraction
from math import exp, fsum, isfinite, pi, sqrt

import pytest
from _hybrid_grid import grid_filter
from _hybrid_oracle import posterior

from atomic_information_lab.gaussian import GaussianAction
from atomic_information_lab.hybrid import (
    HYBRID_SCOPE,
    HybridModel,
    _expand,
    _kalman,
    _prior_components,
    _steps,
    exact_filter,
    simulate_session,
)
from atomic_information_lab.hybrid_merge import (
    MAX_MERGE_WIDTH,
    MERGED_SCOPE,
    _merge,
    _two_points,
    component_limit,
    error_bound,
    merge_error,
    merged_filter,
)

PROBABILITIES = ("current", "initial")
COLUMNS = ("current", "initial", "bias_mean", "bias_var", "log_likelihood", "pit")
MODELS = {
    "default": HybridModel(),
    "ar": HybridModel(k01=0.12, k10=0.03, prior_one=0.3, bias_ar=0.9, bias_drift_var=0.03),
    "slow": HybridModel(k01=0.01, k10=0.02, prior_one=0.7, bias_prior_var=1.0, bias_drift_var=0.002),
}


def parameters(m):
    names = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")
    actions = {a.name: (a.backaction, a.noise_var, a.reads_reference) for a in m.actions}
    return {**{k: getattr(m, k) for k in names}, "actions": actions}


def draw_plan(rng, m, length):
    return tuple(rng.choice([a.name for a in m.actions]) for _ in range(length))


def largest(a, b, columns):
    return max(abs(x - y) for c in columns for x, y in zip(getattr(a, c), getattr(b, c), strict=True))


def draw_cell(rng, size, spread=1.0):
    return sorted((spread * rng.random(), rng.random() ** 3 + 1e-6) for _ in range(size))


# ------------------------------------------------------------------ one cell
@pytest.mark.parametrize("seed", range(20))
def test_two_points_keep_mass_mean_variance_and_third_moment_inside_the_cell(seed):
    rng = random.Random(seed)
    cell = draw_cell(rng, rng.randint(3, 40), spread=10.0 ** rng.uniform(-6, 2))
    reach = 1.7 * (cell[-1][0] - cell[0][0])
    out = _two_points(cell, reach)
    assert len(out) == 2
    assert all(cell[0][0] <= m <= cell[-1][0] and w > 0.0 for m, w in out)
    origin, scale = Fraction(cell[0][0]), Fraction(cell[-1][0]) - Fraction(cell[0][0])

    def moment(points, k):
        return sum(Fraction(w) * ((Fraction(m) - origin) / scale) ** k for m, w in points)

    for k in range(4):
        assert abs(moment(out, k) - moment(cell, k)) <= Fraction(1, 10**12) * moment(cell, 0)
    assert abs(moment(out, 4) - moment(cell, 4)) > Fraction(1, 10**7) * moment(cell, 0)  # and no more than that


def test_two_points_match_a_case_solved_by_hand():
    """Points -1, 0, 3 with weights 1/2, 1/4, 1/4: mean 1/4, variance 43/16, third central moment 135/32."""
    out = sorted(_two_points([(-1.0, 0.5), (0.0, 0.25), (3.0, 0.25)], 4.0))
    mean, var, third = 1 / 4, 43 / 16, 135 / 32
    root = sqrt((third / var) ** 2 + 4.0 * var)
    low, high = mean + 0.5 * (third / var - root), mean + 0.5 * (third / var + root)
    share = (mean - low) / (high - low)
    assert out[0] == pytest.approx((low, 1.0 - share), abs=1e-14)
    assert out[1] == pytest.approx((high, share), abs=1e-14)


def test_points_that_coincide_up_to_rounding_become_one():
    cell = [(1.0, 0.2), (1.0 + 2**-52, 0.3), (1.0 + 2**-51, 0.5)]
    assert _two_points(cell, 0.5) == [(pytest.approx(1.0, abs=1e-15), pytest.approx(1.0))]


def test_cells_are_short_and_small_cells_are_left_alone():
    comps = {(0, 0, 0.0): 0.1, (0, 0, 0.3): 0.1, (0, 0, 0.9): 0.1, (0, 1, 0.1): 0.2, (1, 1, 0.0): 0.5}
    assert _merge(dict(comps), 0.5) == comps  # 0.0 and 0.3 share a cell, two points stay as they are
    merged = _merge({(0, 0, 0.1 * k): 0.1 for k in range(10)}, 0.45)  # cells 0.0-0.4 and 0.5-0.9
    assert sorted(merged.values()) == pytest.approx([0.25] * 4)
    assert all((0.0 < m < 0.4) or (0.5 < m < 0.9) for _x0, _x, m in merged)


def test_merging_never_mixes_the_bits():
    comps = {(x0, x, 0.01 * k): 0.01 * (1 + x0 + 2 * x) for x0 in (0, 1) for x in (0, 1) for k in range(5)}
    merged = _merge(comps, 1.0)
    for x0 in (0, 1):
        for x in (0, 1):
            before = fsum(w for key, w in comps.items() if key[:2] == (x0, x))
            assert fsum(w for key, w in merged.items() if key[:2] == (x0, x)) == pytest.approx(before, rel=1e-14)


# ------------------------------------------------------------------ the bound of one merge
def total_variation(a, b, var, steps=4000):
    """TV distance of two mixtures ``sum w N(m, var)`` of equal mass, by the trapezoidal rule."""
    sd = sqrt(var)
    low = min(m for m, _w in a + b) - 9.0 * sd
    high = max(m for m, _w in a + b) + 9.0 * sd
    h = (high - low) / steps
    norm = 1.0 / sqrt(2.0 * pi * var)
    signed = a + [(m, -w) for m, w in b]
    total = 0.0
    for k in range(steps + 1):
        z = low + k * h
        total += abs(fsum(w * exp(-0.5 * (z - m) ** 2 / var) for m, w in signed))
    return 0.5 * h * norm * total


@pytest.mark.parametrize("width", [0.5, 1.0, 2.0, 4.0])
def test_one_merge_stays_below_its_bound(width):
    """Random cells of full length and the worst one found: mass at the ends and in the middle."""
    var = 0.04
    reach = width * sqrt(var)
    rng = random.Random(int(100 * width))
    cells = [draw_cell(rng, rng.randint(3, 12), reach) for _ in range(6)]
    worst_case = [(0.0, 0.25), (0.5 * reach, 0.5), (reach, 0.25)]
    distances = []
    for cell in [*cells, worst_case]:
        mass = fsum(w for _m, w in cell)
        cell = [(m, w / mass) for m, w in cell]
        distances.append(total_variation(cell, _two_points(cell, reach), var))
    assert max(distances) <= merge_error(width)
    assert distances[-1] == max(distances)
    if width <= 1.0:  # the bound is not idle: the worst case comes close to it
        assert distances[-1] >= 0.85 * merge_error(width)


def test_bound_constants():
    grid = [-12.0 + 0.001 * k for k in range(24001)]
    k4 = 0.001 * fsum(abs(z**4 - 6 * z**2 + 3) * exp(-0.5 * z * z) for z in grid) / sqrt(2.0 * pi)
    assert merge_error(1.0) == pytest.approx(k4 / 3072.0, rel=1e-6)
    assert merge_error(0.5) == pytest.approx(merge_error(1.0) / 16.0)
    assert error_bound(0) == error_bound(1) == 0.0
    assert error_bound(101, 1.0) == pytest.approx(200 * merge_error(1.0))
    assert error_bound(100_000, 4.0) == 1.0


# ------------------------------------------------------------------ the bound of the whole filter
def hidden_state(m, plan, readings, width):
    """Components and conditional variance after the last reading (``width`` None: exact)."""
    _names, steps = _steps(m, plan)
    comps, p_var = _prior_components(m), m.bias_prior_var
    for step, y in zip(steps, readings, strict=True):
        s, gain, p_var = _kalman(p_var, m.bias_ar, m.bias_drift_var, step[2])
        comps, _log, _pit = _expand(comps, step, y, m.bias_ar, s, gain)
        last = comps
        if width is not None:
            comps = _merge(comps, width * sqrt(p_var))
    return last, p_var


@pytest.mark.parametrize("width", [2.0, 4.0])
def test_average_total_variation_of_the_joint_posterior_stays_below_the_bound(width):
    """The theorem itself: TV over (x0, x, b), averaged over sessions drawn from the model."""
    m, length, sessions = MODELS["ar"], 8, 40
    distances = []
    for seed in range(sessions):
        plan = draw_plan(random.Random(seed), m, length)
        ys = simulate_session(m, plan, seed).readings
        exact, var = hidden_state(m, plan, ys, None)
        merged, _ = hidden_state(m, plan, ys, width)
        lines = [
            [[(mean, w) for (a, x, mean), w in comps.items() if (a, x) == line] for comps in (exact, merged)]
            for line in ((0, 0), (0, 1), (1, 0), (1, 1))
        ]
        distances.append(fsum(total_variation(a, b, var, steps=300) for a, b in lines))
    mean = fsum(distances) / sessions
    assert 0.0 < mean <= error_bound(length, width)


# ------------------------------------------------------------------ the filter against independent references
@pytest.mark.parametrize("name", sorted(MODELS))
def test_narrow_cells_reproduce_the_path_sum(name):
    m = MODELS[name]
    plan = ("fast", "precise") * 4 + ("reference", "fast")
    ys = simulate_session(m, plan, 11).readings
    merged = merged_filter(m, plan, ys, width=0.2)
    assert max(merged.components) < exact_filter(m, plan, ys).components[-1]  # something was merged
    for t in (3, 7, 10):
        want = posterior(parameters(m), plan[:t], ys[:t])
        assert merged.current[t - 1] == pytest.approx(want["current"], abs=1e-7)
        assert merged.initial[t - 1] == pytest.approx(want["initial"], abs=1e-7)
        assert merged.log_likelihood[t - 1] == pytest.approx(want["log_likelihood"], abs=1e-7)


def test_point_mass_filter_agrees_with_the_exact_filter_and_with_its_finer_grid():
    m = MODELS["ar"]
    plan = draw_plan(random.Random(5), m, 10)
    ys = simulate_session(m, plan, 5).readings
    exact = exact_filter(m, plan, ys)
    for step in (0.6, 0.3):
        grid = grid_filter(parameters(m), plan, ys, step=step)
        for column in ("current", "initial", "log_likelihood"):
            assert grid[column] == pytest.approx(list(getattr(exact, column)), abs=1e-11)
        assert grid["mean"] == pytest.approx(list(exact.bias_mean), abs=1e-11)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_long_sessions_against_the_point_mass_filter(name):
    """100 readings, where the path sum would need 2**101 terms; the error falls with the width."""
    m = MODELS[name]
    plan = draw_plan(random.Random(name), m, 100)
    ys = simulate_session(m, plan, 3).readings
    grid = grid_filter(parameters(m), plan, ys)
    errors = []
    for width in (1.0, 0.5, 0.125):
        t = merged_filter(m, plan, ys, width=width)
        errors.append(max(abs(a - b) for c in PROBABILITIES for a, b in zip(getattr(t, c), grid[c], strict=True)))
        assert t.log_likelihood[-1] == pytest.approx(grid["log_likelihood"][-1], abs=1e-2 * width**2)
    assert errors[0] < 1e-3 and errors[1] < 1e-4 and errors[2] < 1e-6
    assert errors[0] > errors[1] > errors[2]


def test_merged_equals_exact_while_no_cell_holds_three_points():
    m = MODELS["default"]
    plan = ("precise", "reference", "fast")
    ys = simulate_session(m, plan, 1).readings
    merged, exact = merged_filter(m, plan, ys, width=1e-6), exact_filter(m, plan, ys)
    assert largest(merged, exact, COLUMNS) == 0.0
    assert not any(merged.resampled) and merged.components == exact.components


# ------------------------------------------------------------------ size, determinism, symmetry
@pytest.mark.parametrize("width", [0.25, 1.0, 4.0])
def test_components_stay_below_the_limit_however_long_the_session(width):
    m = MODELS["slow"]
    plan = draw_plan(random.Random(9), m, 400)
    ys = simulate_session(m, plan, 9).readings
    trace = merged_filter(m, plan, ys, width=width)
    p_var, limits = m.bias_prior_var, []
    for name in plan:
        _s, _g, p_var = _kalman(p_var, m.bias_ar, m.bias_drift_var, m.action(name).noise_var)
        limits.append(component_limit(p_var, width))
    assert all(n <= top for n, top in zip(trace.components, limits, strict=True))
    assert max(trace.components[200:]) == pytest.approx(max(trace.components[:200]), rel=0.3)
    assert all(isfinite(v) for c in COLUMNS for v in getattr(trace, c))


def test_same_input_same_trace_and_the_metadata_say_what_it_is():
    m = MODELS["default"]
    plan = ("fast",) * 30
    ys = simulate_session(m, plan, 2).readings
    a = merged_filter(m, plan, ys)
    assert a == merged_filter(m, plan, ys, width=0.5)
    assert (a.kind, a.particles, a.scope) == ("merged", 0, MERGED_SCOPE) and a.scope != HYBRID_SCOPE
    assert any(a.resampled) and a.steps == 30


def test_swapping_the_two_values_of_the_bit():
    """y -> 1 - y, rates and prior exchanged: P(x = 1) -> 1 - P(x = 1), up to the error of the merges."""
    m = MODELS["ar"]
    twin = HybridModel(m.k10, m.k01, 1.0 - m.prior_one, m.bias_prior_var, m.bias_drift_var, m.bias_ar, m.actions)
    plan = ("fast", "precise") * 20
    ys = simulate_session(m, plan, 4).readings
    a = merged_filter(m, plan, ys, width=0.125)
    b = merged_filter(twin, plan, [1.0 - y for y in ys], width=0.125)
    assert max(abs(p + q - 1.0) for p, q in zip(a.current, b.current, strict=True)) < 1e-6
    assert a.log_likelihood[-1] == pytest.approx(b.log_likelihood[-1], abs=1e-5)


def test_known_offset_and_frozen_bit_need_no_merging():
    """Two anchors that are exact at any length."""
    known = HybridModel(bias_prior_var=0.0, bias_drift_var=0.0)
    frozen = HybridModel(k01=0.0, k10=0.0)
    plan = ("fast", "reference", "precise") * 20
    for m in (known, frozen):
        ys = simulate_session(m, plan, 8).readings
        assert largest(merged_filter(m, plan, ys, width=4.0), exact_filter(m, plan, ys), COLUMNS) == 0.0


def test_the_empty_plan_and_a_certain_prior():
    assert merged_filter(MODELS["default"], (), ()).steps == 0
    m = HybridModel(prior_one=1.0)
    trace = merged_filter(m, ("fast",) * 5, simulate_session(m, ("fast",) * 5, 1).readings)
    assert trace.initial == pytest.approx((1.0,) * 5)


def test_extreme_scales_do_not_break_the_arithmetic():
    actions = (GaussianAction("weak", 1.0, 1e6, 1.0), GaussianAction("sharp", 1.0, 1e-6, 1.0))
    m = HybridModel(bias_prior_var=1e-8, bias_drift_var=1e-10, actions=actions)
    plan = ("weak",) * 20 + ("sharp",) * 20
    trace = merged_filter(m, plan, simulate_session(m, plan, 6).readings)
    assert all(isfinite(v) for c in COLUMNS for v in getattr(trace, c))
    assert max(trace.components) <= component_limit(1e-11, 0.5)


# ------------------------------------------------------------------ fail-closed input
@pytest.mark.parametrize("width", [0.0, -1.0, float("nan"), float("inf"), True, "1", MAX_MERGE_WIDTH * 1.01])
def test_bad_width_is_refused(width):
    for call in (lambda: merged_filter(MODELS["default"], (), (), width=width), lambda: merge_error(width)):
        with pytest.raises(ValueError, match="width"):
            call()


@pytest.mark.parametrize("readings", [-1, 1.0, True, 100_001])
def test_bad_number_of_readings_is_refused(readings):
    with pytest.raises(ValueError, match="readings"):
        error_bound(readings)


@pytest.mark.parametrize("bias_var", [0.0, -1.0, float("nan")])
def test_bad_variance_is_refused(bias_var):
    with pytest.raises(ValueError, match="bias_var"):
        component_limit(bias_var)


def test_a_width_too_small_for_memory_is_refused():
    m = MODELS["slow"]
    plan = ("fast",) * 17
    with pytest.raises(ValueError, match="use a larger width"):
        merged_filter(m, plan, simulate_session(m, plan, 1).readings, width=1e-9)
