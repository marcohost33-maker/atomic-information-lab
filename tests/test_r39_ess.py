"""R39: the effective number of components, checked against the path-enumeration oracle.

The rules H34 to H37 of ``docs/HYBRID_LADDER_PROTOCOL.md`` predict from one figure that the
discrete filter reports about itself: ``1 / sum(w_i**2)`` over the components it holds after a
reading -- both successors of every component, merged where they coincide, *before* the set is
cut back to ``N``. The filters are tested elsewhere for what they estimate; this file tests the
figure itself, against weights that ``tests/_hybrid_oracle.py`` builds from the bit paths without
any recursion:

* for the exact filter at every reading, with and without reference readings;
* for the discrete filter with room for every component (it is then the exact filter);
* for the discrete filter with ``N = 4`` at the reading of its first cut, where the figure has
  to be the one of the eight components before the cut -- more than four, which no figure taken
  after the cut can be.
"""

from __future__ import annotations

from dataclasses import replace
from math import fsum

import _hybrid_oracle as oracle
import pytest

from atomic_information_lab.hybrid import (
    DEFAULT_HYBRID_MODEL,
    HybridModel,
    exact_filter,
    particle_filter,
    simulate_session,
)

M = DEFAULT_HYBRID_MODEL
ALT = HybridModel(k01=0.2, k10=0.31, prior_one=0.3, bias_prior_var=0.6, bias_drift_var=0.04, bias_ar=0.85)
MIXED = ("fast", "precise", "reference", "fast", "fast", "precise", "reference")
PLANS = (MIXED, ("precise",) * 6, ("reference", "fast", "reference", "precise", "fast"))
TOL = 1e-9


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


def noisy(model: HybridModel, factor: float) -> HybridModel:
    return replace(model, actions=tuple(replace(a, noise_var=a.noise_var * factor) for a in model.actions))


def oracle_ess(model, plan, readings) -> tuple[float, int]:
    weights = oracle.component_weights(params(model), plan, readings)
    assert fsum(weights.values()) == pytest.approx(1.0, abs=1e-12)
    return 1.0 / fsum(w * w for w in weights.values()), len(weights)


def test_oracle_components_reproduce_the_posterior_of_the_bit():
    """The weights used below are the oracle's own posterior, regrouped: same ``P(x = 1)``, ``P(x0 = 1)``."""
    for plan in PLANS:
        s = simulate_session(ALT, plan, 5)
        weights = oracle.component_weights(params(ALT), plan, s.readings)
        want = oracle.posterior(params(ALT), plan, s.readings)
        assert fsum(w for (_x0, x, _h), w in weights.items() if x == 1) == pytest.approx(want["current"], abs=1e-12)
        assert fsum(w for (x0, _x, _h), w in weights.items() if x0 == 1) == pytest.approx(want["initial"], abs=1e-12)


@pytest.mark.parametrize("model", [M, ALT, noisy(M, 8.0)], ids=["default", "alt", "noise-x8"])
@pytest.mark.parametrize("plan", PLANS, ids=["mixed", "precise", "reference_first"])
def test_exact_filter_reports_the_effective_number_of_its_components(model, plan):
    for seed in range(3):
        s = simulate_session(model, plan, seed)
        trace = exact_filter(model, plan, s.readings)
        for t in range(1, len(plan) + 1):
            ess, count = oracle_ess(model, plan[:t], s.readings[:t])
            assert trace.components[t - 1] == count, t
            assert trace.ess[t - 1] == pytest.approx(ess, rel=TOL), t
            assert 1.0 - TOL <= trace.ess[t - 1] <= count + TOL


@pytest.mark.parametrize("model", [ALT, noisy(M, 8.0)], ids=["alt", "noise-x8"])
def test_discrete_filter_with_room_for_every_component_reports_the_same_figure(model):
    s = simulate_session(model, MIXED, 2)
    trace = particle_filter(model, MIXED, s.readings, particles=512, kind="discrete", seed=1)
    assert not any(trace.resampled)
    for t in range(1, len(MIXED) + 1):
        ess, count = oracle_ess(model, MIXED[:t], s.readings[:t])
        assert trace.components[t - 1] == count and trace.ess[t - 1] == pytest.approx(ess, rel=TOL), t


def test_discrete_filter_reports_the_figure_before_its_cut():
    """``N = 4``, target readings only: after the second reading there are eight components and
    the filter cuts them back to four. Up to and including that reading its summary is exact, so
    the reported figure must be the oracle's for all eight -- here above 4, the largest value
    that four survivors could give. (A fast bit and noisy readings, so that the eight weights
    are of similar size.)"""
    model, plan = noisy(replace(M, k01=1.5, k10=1.5), 8.0), ("fast", "fast", "fast")
    found = 0
    for seed in range(40):
        s = simulate_session(model, plan, seed)
        ess, count = oracle_ess(model, plan[:2], s.readings[:2])
        if ess <= 4.5:
            continue
        found += 1
        trace = particle_filter(model, plan, s.readings, particles=4, kind="discrete", seed=seed)
        assert count == 8 and trace.resampled[:2] == (False, True) and trace.components[:2] == (4, 4)
        first, _ = oracle_ess(model, plan[:1], s.readings[:1])
        assert trace.ess[0] == pytest.approx(first, rel=TOL)
        assert trace.ess[1] == pytest.approx(ess, rel=TOL) and trace.ess[1] > 4.5
        # after a cut the filter is an approximation, but the figure stays within its range
        assert 1.0 - TOL <= trace.ess[2] <= 8.0 + TOL
    assert found >= 20


def test_the_figure_lies_between_one_and_twice_the_number_of_components_and_can_exceed_it():
    """Long plan at high noise: the figure of ``discrete-16`` exceeds 16 at some readings (it is
    taken over up to 32 successors) and never leaves ``[1, 32]``; for a sampled filter it is the
    usual effective sample size of ``N`` weights."""
    model, plan = noisy(M, 8.0), ("fast", "fast", "precise", "reference") * 25
    s = simulate_session(model, plan, 3)
    discrete = particle_filter(model, plan, s.readings, particles=16, kind="discrete", seed=4)
    assert all(1.0 - TOL <= e <= 32.0 + TOL for e in discrete.ess)
    assert max(discrete.ess) > 16.0 and sum(e > 16.0 for e in discrete.ess) >= 10
    sampled = particle_filter(model, plan, s.readings, particles=16, kind="optimal", seed=4)
    assert all(1.0 - TOL <= e <= 16.0 + TOL for e in sampled.ess)
