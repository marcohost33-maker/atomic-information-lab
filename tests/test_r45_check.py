"""R45: does an estimated hybrid model fit its readings (src/atomic_information_lab/hybrid_check.py)?

The normal scores are checked against the innovations of one multivariate normal density (a model without
flips) and against the merged filter (with flips); the combination of the measures by hand; the level where it is exact
(all parameters known); the score tests against likelihood-ratio tests that estimate the parameter in question; and that
every simulated data set gets an estimate of its own.
"""

import json
import random
from dataclasses import replace
from decimal import Decimal, localcontext
from math import exp, fsum, sqrt
from statistics import NormalDist

import pytest
from _hybrid_oracle import _cholesky

from atomic_information_lab.__main__ import main
from atomic_information_lab.hybrid import HybridModel, simulate_session
from atomic_information_lab.hybrid_check import (
    DEPARTURES,
    HYBRID_CHECK_SCOPE,
    _departures,
    _mean_and_spread,
    _nominal,
    _score_tests,
    _slopes,
    check_hybrid,
    predictive_scores,
)
from atomic_information_lab.hybrid_fit import (
    FREE,
    fit_hybrid,
    hybrid_log_likelihood,
    hybrid_parameters,
    with_parameters,
)
from atomic_information_lab.hybrid_merge import merged_filter
from atomic_information_lab.paired import stream_seed

CYCLE = ("fast", "precise", "reference", "fast", "fast")
STD = NormalDist()


def draw(model, plan, count, seed):
    return [(plan, simulate_session(model, plan, stream_seed(seed, i)).readings) for i in range(count)]


def louder(model, name, factor):
    """The model with the noise variance of one instrument multiplied by ``factor``."""
    changed = tuple(replace(a, noise_var=a.noise_var * factor) if a.name == name else a for a in model.actions)
    return replace(model, actions=changed)


# ------------------------------------------------------------------------------------------ scores
def test_scores_of_a_model_without_flips_are_the_innovations_of_a_normal_vector():
    """Covariance of the readings written down directly, its Cholesky factor inverted: no filter involved."""
    m = HybridModel(k01=0.0, k10=0.0, prior_one=0.0, bias_prior_var=0.7, bias_drift_var=0.05, bias_ar=0.9)
    plan = CYCLE * 3
    noise = {a.name: a.noise_var for a in m.actions}
    n = len(plan)
    offsets, var = [], 0.7
    for _ in range(n):
        var = 0.81 * var + 0.05
        offsets.append(var)
    cov = [
        [offsets[min(i, j)] * 0.9 ** abs(i - j) + (noise[plan[i]] if i == j else 0.0) for j in range(n)]
        for i in range(n)
    ]
    low = _cholesky(cov)
    ys = simulate_session(m, plan, 4).readings
    want: list[float] = []
    for i in range(n):
        want.append((ys[i] - fsum(low[i][j] * want[j] for j in range(i))) / low[i][i])
    assert predictive_scores(m, [(plan, ys)])[0] == pytest.approx(want, abs=1e-9)


@pytest.mark.parametrize("noise", [0.35, 5.6])
def test_scores_agree_with_the_merged_filter(noise):
    m = HybridModel()
    m = replace(m, actions=tuple(replace(a, noise_var=noise * a.noise_var) for a in m.actions))
    ys = simulate_session(m, CYCLE * 8, 7).readings
    got = predictive_scores(m, [(CYCLE * 8, ys)])[0]
    want = [STD.inv_cdf(u) for u in merged_filter(m, CYCLE * 8, ys).pit]
    assert got == pytest.approx(want, abs=0.06)  # one Gaussian per value of the bit is an approximation
    assert got[:2] == pytest.approx(want[:2], abs=1e-6)  # which begins after the second reading


def test_scores_keep_their_size_far_out():
    """Beyond 8 standard deviations 1 - F is lost in rounding; the smaller tail is not."""
    m = HybridModel(k01=0.0, k10=0.0, prior_one=0.0, bias_prior_var=0.5, bias_drift_var=0.0)
    s = sqrt(0.5 + 0.1)
    for z in (-20.0, -9.0, 9.0, 20.0):
        assert predictive_scores(m, [(("fast",), (z * s,))])[0][0] == pytest.approx(z, rel=1e-9)
    with pytest.raises(ValueError, match="too far away"):
        predictive_scores(m, [(("fast",) * 2, (1e200, 0.0))])
    with pytest.raises(ValueError, match="too far away"):
        check_hybrid(m, [(("fast",) * 2, (1e200, 0.0))], ())


# ------------------------------------------------------------------------------- measures and their combination
def test_mean_and_spread():
    mean, spread = _mean_and_spread([1.0, -1.0, 2.0, 0.0])
    assert mean == pytest.approx(1.0)
    c = 2.0 / 36.0
    assert spread == pytest.approx((1.5 ** (1 / 3) - (1 - c)) / sqrt(c))
    rng = random.Random(3)
    drawn = [_mean_and_spread([rng.gauss(0.0, 1.0) for _ in range(20)]) for _ in range(4000)]
    for k in (0, 1):
        assert abs(fsum(d[k] for d in drawn) / 4000) < 0.06
        assert fsum(d[k] ** 2 for d in drawn) / 4000 == pytest.approx(1.0, abs=0.08)


def test_departures_name_the_group_that_stands_out():
    plans = [("a", "b") * 5, ("b",) * 9, ("a",) * 4]
    calm = [[0.5, -0.5] * 5, [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0], [5.0, 5.0, 5.0, 5.0]]
    values = dict(zip(DEPARTURES, _departures(plans, calm), strict=False))
    assert values["mean"] == (pytest.approx(20.0 / sqrt(23)), 1, None)
    # neighbours inside a session only: 9 x -0.25, 7 x -1 and 0, 3 x 25
    assert values["serial"] == (pytest.approx((-2.25 - 7.0 + 75.0) / sqrt(9 + 8 + 3)), 1, None)
    assert values["extreme"] == (5.0, 23, None)
    assert values["instrument"][1:] == (4, "a")  # two instruments, mean and spread of each
    # the third session is wild but has fewer than eight readings; the calm first one departs in spread
    assert values["session"] == (pytest.approx(abs(_mean_and_spread(calm[0])[1])), 4, "0")
    assert _departures([("a",)], [[0.3]])[2:] == [(0.0, 0, None), (0.3, 1, None), (0.0, 0, None), (0.0, 0, None)]


def test_nominal_p_values():
    assert _nominal(1.959964, 1) == pytest.approx(0.05, abs=1e-7)
    assert _nominal(1.959964, 3) == pytest.approx(1.0 - 0.95**3, abs=1e-6)
    assert _nominal(9.0, 1000) == pytest.approx(1000 * _nominal(9.0, 1), rel=1e-9)  # nothing lost far out
    assert _nominal(0.0, 5) == 1.0 and _nominal(3.0, 0) == 1.0


# ------------------------------------------------------------------------------------------ score tests
@pytest.mark.parametrize(
    ("name", "factor"),
    [("bias_ar", 0.98), ("noise:fast", 1.15), ("noise:reference", 0.75), ("backaction:precise", 0.6)],
)
def test_score_tests_agree_with_likelihood_ratio_tests(name, factor):
    """The signed root of the likelihood ratio, which needs an estimate of the parameter, against the score test."""
    m, plan, free = HybridModel(), CYCLE * 12, ("k01", "k10", "bias_drift_var")
    lab = with_parameters(m, {name: hybrid_parameters(m)[name] * factor})
    data = draw(lab, plan, 16, 21)
    fit = fit_hybrid(m, data, free, likelihood="one-gaussian")
    tests = dict(_score_tests(fit.model, tuple(data), fit.free))
    assert set(tests) == set(hybrid_parameters(m)) - set(free)
    wider = fit_hybrid(lab, data, (*free, name), likelihood="one-gaussian")
    root = sqrt(2.0 * (wider.log_likelihood - fit.log_likelihood))
    if wider.values[name] < hybrid_parameters(m)[name]:
        root = -root
    assert abs(root) > 1.0
    assert tests[name] == pytest.approx(root, rel=0.25, abs=0.1)


def test_score_tests_in_closed_form_when_nothing_is_estimated():
    """One reading per session, no flips: y is normal with variance p + v, and its score for v is known."""
    m = HybridModel(k01=0.0, k10=0.0, prior_one=0.0, bias_prior_var=0.5, bias_drift_var=0.0)
    ys = [y for _plan, (y,) in draw(m, ("fast",), 40, 3)]
    s = 0.5 + 0.1
    slopes = [(y * y / s - 1.0) / (2.0 * s) for y in ys]
    want = fsum(slopes) / sqrt(fsum(v * v for v in slopes))
    tests = dict(_score_tests(m, tuple((("fast",), (y,)) for y in ys), ()))
    assert tests["noise:fast"] == pytest.approx(want, abs=1e-5)
    assert tests["bias_prior_var"] == pytest.approx(want, abs=1e-5)  # the same direction
    assert tests["noise:precise"] == 0.0  # never used, so nothing speaks against it


def test_what_the_estimated_parameters_can_explain_does_not_count():
    """With one reading per session the noise and the variance of the start cannot be told apart."""
    m = HybridModel(k01=0.0, k10=0.0, prior_one=0.0, bias_prior_var=0.5, bias_drift_var=0.0)
    data = tuple((("fast",), ys) for _plan, ys in draw(louder(m, "fast", 9.0), ("fast",), 200, 3))
    assert dict(_score_tests(m, data, ()))["noise:fast"] > 3.0
    assert dict(_score_tests(m, data, ("bias_prior_var",)))["noise:fast"] == 0.0


def test_at_an_end_of_its_range_a_parameter_can_be_wrong_in_one_direction_only():
    m = HybridModel()
    assert m.bias_ar == 1.0
    values = [dict(_score_tests(m, tuple(draw(m, CYCLE * 4, 4, 50 + i)), ()))["bias_ar"] for i in range(20)]
    assert max(values) == 0.0 and min(values) < 0.0 and 3 <= values.count(0.0) <= 17
    quiet = with_parameters(m, {"backaction:reference": 0.0})
    values = [
        dict(_score_tests(quiet, tuple(draw(quiet, CYCLE * 4, 4, 50 + i)), ()))["backaction:reference"]
        for i in range(20)
    ]
    assert min(values) == 0.0 and max(values) > 0.0 and 3 <= values.count(0.0) <= 17


def test_a_returning_offset_is_named_although_the_estimates_absorb_most_of_it():
    m, plan = HybridModel(), CYCLE * 12
    c = check_hybrid(m, draw(with_parameters(m, {"bias_ar": 0.9}), plan, 10, 31), ("bias_drift_var",), replicates=19)
    by_name = {d.name: d for d in c.departures}
    assert c.reject and c.largest.where == "bias_ar" and by_name["assumption"].p_value == 0.05
    assert c.score_tests["bias_ar"] < -3.0 and by_name["assumption"].value == -c.score_tests["bias_ar"]
    assert by_name["spread"].p_value > 0.05 and by_name["serial"].p_value > 0.05


# --------------------------------------------------------------------------------------------- the test
def busier(model, factors):
    """The model with the back-action of the instruments in ``factors`` multiplied."""
    changed = tuple(replace(a, backaction=a.backaction * factors.get(a.name, 1.0)) for a in model.actions)
    return replace(model, actions=changed)


def test_a_common_factor_on_all_back_actions_is_a_factor_on_the_rates():
    """Exact, for every plan: no reading can tell the two apart."""
    m = HybridModel(k01=0.05, k10=0.08)
    data = draw(m, CYCLE * 6, 3, 21)
    all_of_them = busier(m, dict.fromkeys(("fast", "precise", "reference"), 1.7))
    rates = replace(m, k01=0.05 * 1.7, k10=0.08 * 1.7)
    want = hybrid_log_likelihood(rates, data)
    assert hybrid_log_likelihood(all_of_them, data) == pytest.approx(want, abs=1e-9)
    assert abs(hybrid_log_likelihood(m, data) - want) > 0.01


def test_with_two_instruments_nobody_can_say_whose_back_action_is_wrong():
    m = HybridModel(k01=0.05, k10=0.08)
    data = draw(busier(m, {"precise": 6.0}), ("fast", "fast", "precise") * 30, 24, 22)
    c = check_hybrid(m, data)
    z = c.score_tests
    assert c.reject and abs(z["backaction:precise"]) > 4.0
    assert z["backaction:fast"] == pytest.approx(-z["backaction:precise"], rel=1e-7)
    assert c.suspects == ("backaction:fast", "backaction:precise")


def test_a_back_action_no_reading_can_show_is_not_suspected():
    """One instrument, both rates estimated: its back-action is a factor on the rates. Next to a rate of zero a
    difference quotient of it is rounding, and the score test made of that rejected a right model with p = 4e-7."""
    m = HybridModel(k01=1.4e-11, k10=1.4e-11, prior_one=0.4)
    data = draw(replace(m, k01=0.0, k10=0.0), ("fast",) * 20, 24, 25)
    assert dict(_score_tests(m, data, FREE))["backaction:fast"] == 0.0


def test_suspects_are_all_parameters_that_explain_the_readings_about_equally_well():
    c = check_hybrid(HybridModel(), draw(HybridModel(), CYCLE * 2, 2, 23), ())

    def suspects(z, level=0.05):
        tests = dict(zip(("a", "b", "c"), z, strict=True))
        worst = replace(c.departures[-1], nominal=_nominal(max(map(abs, z)), 3))
        return replace(c, departures=(*c.departures[:-1], worst), score_tests=tests, level=level).suspects

    # sqrt(25 - 3.8415) = 4.5998: a little more, a little less
    assert suspects((5.0, -4.6, 4.59)) == ("a", "b")
    assert suspects((0.1, -4.0, 4.0)) == ("b", "c")
    assert suspects((9.0, 5.0, -5.0)) == ("a",)
    # the largest of three at 2.8 has the nominal p-value 0.0153: too large for seven measures at 0.05, not at 0.2
    assert suspects((2.8, 0.0, 0.0)) == () and suspects((2.8, 0.0, 0.0), 0.2) == ("a",)


def exact_slopes(model, name, sessions, digits=False):
    """Slopes of ``log p(y_t | past)`` in one parameter: difference quotients of the filter in 120 digits."""

    def logs(value):
        par = {k: Decimal(v) for k, v in hybrid_parameters(model).items()} | {name: value}
        rho, start, out = par["bias_ar"], par["prior_one"], []
        reference = {a.name: a.reads_reference for a in model.actions}
        for plan, ys in sessions:
            state = [(1 - start, Decimal(0), par["bias_prior_var"]), (start, Decimal(0), par["bias_prior_var"])]
            for a, y in zip(plan, ys, strict=True):
                k01, k10, noise = (
                    par["k01"] * par[f"backaction:{a}"],
                    par["k10"] * par[f"backaction:{a}"],
                    par[f"noise:{a}"],
                )
                flips = (1 - (-k01 - k10).exp()) / (k01 + k10) if k01 + k10 else 1
                move = ((1 - k01 * flips, k01 * flips), (k10 * flips, 1 - k10 * flips))
                parts = ([], [])
                for x, (w, m, v) in enumerate(state):
                    pred = rho * rho * v + par["bias_drift_var"]
                    s = pred + noise
                    for to in (0, 1):
                        r = Decimal(y) - rho * m - (0 if reference[a] else to)
                        weight = w * move[x][to] / s.sqrt() * (-r * r / (2 * s)).exp()
                        parts[to].append((weight, rho * m + pred / s * r, pred * noise / s))
                total = sum(w for part in parts for w, _m, _v in part)
                out.append(total.ln())
                state = []
                for part in parts:
                    mass = sum(w for w, _m, _v in part)
                    mean = sum(w * m for w, m, _v in part) / (mass or 1)
                    var = sum(w * (v + (m - mean) ** 2) for w, m, v in part) / (mass or 1)
                    state.append((mass / total, mean, var))
        return out

    with localcontext() as context:
        context.prec = 120
        value = Decimal(hybrid_parameters(model)[name])
        h = (value or 1) * Decimal("1e-60")
        low, high = (h, 2 * h) if not value else (1 - 2 * h, 1 - h) if value == 1 else (value - h, value + h)
        slopes = [(b - a) / (high - low) for a, b in zip(logs(low), logs(high), strict=True)]
        return slopes if digits else list(map(float, slopes))


PARAMETERS = tuple(hybrid_parameters(HybridModel()))


@pytest.mark.parametrize("flips", [True, False])
@pytest.mark.parametrize("name", PARAMETERS)
def test_slopes_against_120_digits(name, flips):
    """Also at zero, at one, and at exp(-25) = 1.4e-11 and exp(25), where a search that runs to an end of a range stops.

    At the lower end a difference quotient in double precision is off by up to a tenth, whatever the step.
    """
    fixed = {"k01": 0.0, "k10": 0.0, "prior_one": 0.0}  # the bit is zero and stays it
    fast = {"k01": 0.8, "k10": 17.0, "backaction:precise": 3.5}  # a new bit at every reading
    data = draw(HybridModel() if flips else HybridModel(**fixed), CYCLE * 4, 3, 24)
    shares, low = name in ("bias_ar", "prior_one"), (1e-12,) if name.startswith("noise") else (0.0, 1.4e-11)
    for value in (*low, 1e-8, *((0.5, 0.97, 1.0) if shares else (1e-3, 0.3, 30.0, exp(25.0)))):
        for others in ({}, {"k01": 1.4e-11, "k10": 1.4e-11}, fixed, fast):
            if others is fast and name == "k01" and not value:
                continue  # what is left of a one falls by e^-17 per reading: at zero the likelihood bends on any scale
            m = with_parameters(HybridModel(), {**others, name: value})
            got, want = _slopes(m, data, name), exact_slopes(m, name, data)
            if not any(got):  # taken for rounding: the parameter does next to nothing
                assert max(map(abs, want)) < 1e-7, (value, others)
                continue
            miss = sqrt(fsum((a - b) ** 2 for a, b in zip(got, want, strict=True)))
            rounding = 1e-15 if others is fast else 0.0  # terms of size one that nearly cancel
            assert miss <= 1e-11 * sqrt(fsum(w * w for w in want)) + rounding, (value, others)


def _anywhere(r: random.Random) -> HybridModel:
    """A model with parameters from all over their ranges, the places included where a search stops."""

    def log10(low: float, high: float) -> float:
        return 10.0 ** r.uniform(low, high)

    edge = exp(-25.0)
    values = {n: r.choice((edge, log10(-9, -4), log10(-3, 0), log10(0, 1))) for n in ("k01", "k10")}
    values["prior_one"] = r.choice((edge, r.random(), r.random(), 1.0 - edge))
    values["bias_prior_var"] = r.choice((edge, log10(-3, 1)))
    values["bias_drift_var"] = r.choice((edge, log10(-6, 0)))
    values["bias_ar"] = r.choice((1.0, 1.0, 0.97, r.random()))
    for a in ("fast", "precise", "reference"):
        values[f"backaction:{a}"] = r.choice((1.0, 1.0, 0.0, log10(-1, 0.5)))
        values[f"noise:{a}"] = log10(-2, 0.5)
    return with_parameters(HybridModel(), values)


@pytest.mark.parametrize("seed", range(24))
def test_score_tests_against_120_digits_anywhere(seed):
    """Slopes, projection and sums in 120 digits; which columns count as rounding is taken from the module."""
    r = random.Random(seed)
    m = _anywhere(r)
    instruments = r.sample(("fast", "precise", "reference"), r.choice((1, 2, 3)))
    source = HybridModel(k01=r.choice((0.0, 0.07, 1.0)), k10=r.choice((0.0, 0.05, 1.0)))
    data = draw(source, tuple(r.choice(instruments) for _ in range(10)), 6, seed)
    free = tuple(n for n in FREE if n in r.sample(FREE, r.choice((1, 3, 5, 5))))
    own = hybrid_parameters(m)
    with localcontext() as context:
        context.prec = 120
        basis: list[list[Decimal]] = []

        def rest(name):
            column = exact_slopes(m, name, data, digits=True) if any(_slopes(m, data, name)) else [Decimal(0)]
            size = sum(v * v for v in column)
            for b in basis if size else ():
                c = sum(v * w for v, w in zip(column, b, strict=True))
                column = [v - c * w for v, w in zip(column, b, strict=True)]
            left = sum(v * v for v in column)
            return [v / left.sqrt() for v in column] if left > size * Decimal("1e-9") else None

        for name in free:
            column = rest(name)
            if column:
                basis.append(column)
        want = {n: float(sum(rest(n) or [Decimal(0)])) for n in own if n not in free}
    for n in want:
        if own[n] == 0.0:
            want[n] = max(0.0, want[n])
        elif own[n] == 1.0 and n in ("bias_ar", "prior_one"):
            want[n] = min(0.0, want[n])
    assert dict(_score_tests(m, data, free)) == pytest.approx(want, abs=2e-4)


def test_the_level_is_exact_when_nothing_is_estimated():
    """The observed row is one of 20 exchangeable ones: rejected at 5 % in one of 20 cases."""
    m, plan, hits, ranks = HybridModel(), CYCLE, 0, []
    for i in range(300):
        c = check_hybrid(m, draw(m, plan, 2, 1000 + i), (), replicates=19, seed=i)
        hits += c.reject
        ranks.append(c.p_value)
    assert 4 <= hits <= 29  # 15 expected; outside with probability below 1e-3
    assert fsum(ranks) / 300 == pytest.approx(0.525, abs=0.05)


def test_a_wrong_instrument_an_odd_session_and_a_glitch_are_named():
    m, plan = HybridModel(), CYCLE * 12
    noisy = check_hybrid(m, draw(louder(m, "reference", 6.0), plan, 6, 5), (), replicates=99)
    where = {d.name: d.where for d in noisy.departures}
    assert noisy.reject and where["instrument"] == "reference" and where["assumption"] == "noise:reference"
    assert noisy.score_tests["noise:reference"] > 5.0  # the noise is larger than assumed
    data = draw(m, plan, 6, 6)
    data[4] = draw(louder(louder(m, "fast", 4.0), "precise", 4.0), plan, 1, 7)[0]
    odd = check_hybrid(m, data, (), replicates=99)
    assert odd.reject and next(d for d in odd.departures if d.name == "session").where == "4"
    data = draw(m, plan, 6, 6)
    ys = list(data[2][1])
    ys[30] += 4.0
    data[2] = (plan, tuple(ys))
    glitch = check_hybrid(m, data, (), replicates=99)
    assert glitch.reject and glitch.largest.name == "extreme"
    assert next(d for d in glitch.departures if d.name == "extreme").p_value == 0.01
    assert not check_hybrid(m, draw(m, plan, 6, 6), (), replicates=99).reject


def test_estimation_is_repeated_for_every_simulated_data_set(monkeypatch):
    """The simulated rows come from new estimates: with the search switched off they would be those of ``free=()``."""
    from atomic_information_lab import hybrid_check as module

    m, plan = HybridModel(), CYCLE * 6
    data = draw(m, plan, 4, 11)
    free = ("k01", "bias_drift_var")
    seen = []
    real = module._maximise

    def watched(target, begin, guess=None):
        found = real(target, begin, guess=guess)
        seen.append((target.sessions, tuple(begin), tuple(found.u)))
        return found

    monkeypatch.setattr(module, "_maximise", watched)
    c = check_hybrid(m, data, free, replicates=19, seed=3)
    assert len(seen) == 19 and len({s for s, _b, _u in seen}) == 19 and len({u for _s, _b, u in seen}) == 19
    assert c.free == free and c.values == fit_hybrid(m, data, free, likelihood="one-gaussian").values
    # they begin at the estimate, the true value of the simulated sessions
    assert len({b for _s, b, _u in seen}) == 1
    simulated = draw_like(c, m, plan, 4, seed=3, replicate=0)
    assert seen[0][0] == simulated


def test_a_simulated_data_set_is_judged_under_its_own_estimate():
    """The first simulated p-value again, with the public estimator on the same simulated sessions."""
    m, plan = HybridModel(), CYCLE * 6
    free = ("k01", "bias_drift_var")
    c = check_hybrid(m, draw(m, plan, 4, 11), free, replicates=19, seed=3)
    simulated = draw_like(c, m, plan, 4, seed=3, replicate=0)
    own = check_hybrid(replace(m, **c.values), simulated, free)
    assert own.values != c.values
    assert c.simulated[0] == pytest.approx(own.largest.nominal, rel=1e-2)
    under_the_old_values = check_hybrid(replace(m, **c.values), simulated, ())
    assert abs(under_the_old_values.largest.nominal / c.simulated[0] - 1.0) > 0.05


def draw_like(check, start, plan, count, seed, replicate):
    model = replace(start, **check.values)
    return tuple((plan, simulate_session(model, plan, stream_seed(seed, replicate, i)).readings) for i in range(count))


def test_result_and_reproducibility():
    m, plan = HybridModel(), CYCLE * 6
    data = draw(m, plan, 4, 12)
    a, b = (check_hybrid(replace(m, k01=0.1), data, replicates=19, seed=5) for _ in range(2))
    assert a == b and a != check_hybrid(replace(m, k01=0.1), data, replicates=19, seed=6)
    assert [d.name for d in a.departures] == list(DEPARTURES) and a.scope == HYBRID_CHECK_SCOPE
    assert set(a.score_tests) == set(hybrid_parameters(m)) - set(FREE)
    assert (a.free, a.sessions, a.readings, a.replicates) == (FREE, 4, 120, 19)
    assert all(d.p_value * 20 == pytest.approx(round(d.p_value * 20)) for d in a.departures)
    assert a.reject is (a.p_value <= 0.05) and a.largest.nominal == min(d.nominal for d in a.departures)
    with_guess = check_hybrid(m, data, prior_sd=1.0, replicates=19)
    assert with_guess.at_edge == () and with_guess.converged and with_guess.unfinished == 0


def test_the_quick_check_is_the_smallest_nominal_p_value_times_seven():
    m, plan = HybridModel(), CYCLE * 6
    data = draw(m, plan, 4, 12)
    quick, full = (check_hybrid(replace(m, k01=0.1), data, replicates=r) for r in (0, 19))
    assert quick.values == full.values and quick.score_tests == full.score_tests
    assert [(d.value, d.nominal) for d in quick.departures] == [(d.value, d.nominal) for d in full.departures]
    assert quick.p_value == min(1.0, 7.0 * quick.largest.nominal) and quick.replicates == 0
    assert all(d.p_value is None for d in quick.departures) and quick.simulated == ()
    assert len(full.simulated) == 19
    assert full.p_value == (1 + sum(p <= full.largest.nominal for p in full.simulated)) / 20
    wrong = check_hybrid(m, draw(louder(m, "fast", 4.0), plan, 4, 12), (), replicates=0, level=1e-3)
    assert wrong.reject and wrong.p_value == 7.0 * wrong.largest.nominal < 1e-3


def test_the_quick_check_holds_its_level_when_nothing_is_estimated():
    m, plan = HybridModel(), CYCLE * 12
    hits = sum(check_hybrid(m, draw(m, plan, 4, 3000 + i), (), replicates=0).reject for i in range(200))
    assert hits <= 21  # 10 expected at most; more with probability below 1e-3


def test_bad_input_is_refused():
    m = HybridModel()
    data = draw(m, CYCLE, 2, 1)
    for bad in (18, 10000, 99.0, True, False, -1):
        with pytest.raises(ValueError, match="replicates"):
            check_hybrid(m, data, (), replicates=bad)
    for bad in (0.0, 1.0, 0.049, "x", float("nan")):
        with pytest.raises(ValueError, match="level"):
            check_hybrid(m, data, (), replicates=19, level=bad)
    for bad in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError, match="level"):
            check_hybrid(m, data, (), replicates=0, level=bad)
    for bad in (-1, 0.5, True):
        with pytest.raises(ValueError, match="seed"):
            check_hybrid(m, data, (), seed=bad)
    with pytest.raises(ValueError, match="needs free parameters"):
        check_hybrid(m, data, (), prior_sd=1.0)
    with pytest.raises(ValueError, match="free must"):
        check_hybrid(m, data, "k01")
    with pytest.raises(ValueError, match="pairs"):
        check_hybrid(m, 3, ())


# --------------------------------------------------------------------------------------- command line
def test_command_line(capsys, tmp_path):
    m, plan = HybridModel(), CYCLE * 4
    data = draw(m, plan, 4, 13)
    path = tmp_path / "sessions.json"
    path.write_text(json.dumps([{"plan": list(p), "readings": list(ys)} for p, ys in data]), encoding="utf-8")
    argv = ["hybrid-check", "--sessions", str(path), "--replicates", "19", "--seed", "4"]
    assert main([*argv, "--free", "k01,bias_drift_var", "--k01", "0.2", "--prior-sd", "1"]) == 0
    out = json.loads(capsys.readouterr().out)
    want = check_hybrid(
        HybridModel(k01=0.2), data, ("k01", "bias_drift_var"), prior_sd=1.0, replicates=19, seed=4, level=0.05
    )
    assert out["p_value"] == want.p_value and out["values"] == want.values and out["scope"] == HYBRID_CHECK_SCOPE
    assert [d["name"] for d in out["departures"]] == list(DEPARTURES) and out["suspects"] == list(want.suspects)
    assert main([*argv, "--known"]) == 0
    known = json.loads(capsys.readouterr().out)
    assert known["free"] == [] and known["p_value"] == check_hybrid(m, data, (), replicates=19, seed=4).p_value
    assert main(["hybrid-check", "--sessions", str(path), "--known", "--replicates", "0"]) == 0
    assert json.loads(capsys.readouterr().out)["p_value"] == check_hybrid(m, data, (), replicates=0).p_value
    assert "note" not in out and "note" not in known  # 80 readings, but simulated
    for extra, noted in (([], True), (["--known"], False)):
        assert main(["hybrid-check", "--sessions", str(path), "--free", "k01", *extra]) == 0
        assert ("note" in json.loads(capsys.readouterr().out)) is noted
    path.write_text(json.dumps([{"plan": list(p), "readings": list(ys)} for p, ys in data] * 3), encoding="utf-8")
    assert main(["hybrid-check", "--sessions", str(path), "--free", "k01"]) == 0
    assert "note" not in json.loads(capsys.readouterr().out)  # 240 readings
    for bad in (["--free", " "], ["--replicates", "5"], ["--known", "--prior-sd", "1"], ["--level", "0"]):
        assert main([*argv, *bad]) == 2
        assert "error:" in capsys.readouterr().err
