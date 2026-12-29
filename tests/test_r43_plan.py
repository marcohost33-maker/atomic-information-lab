"""R43: planning with STOP in the hybrid model (src/atomic_information_lab/hybrid_plan.py).

Checked against nested Simpson integrals over the path sum (tests/_hybrid_plan_oracle.py), against
simulated sessions, against limits with a known answer, and by the inequalities every correct dynamic programme obeys.
"""

import random
from dataclasses import replace
from math import fsum, sqrt

import _hybrid_plan_oracle as oracle
import pytest
from _hybrid_oracle import transition

from atomic_information_lab.gaussian import GaussianAction
from atomic_information_lab.hybrid import DEFAULT_HYBRID_MODEL, HybridModel, exact_filter, simulate_session
from atomic_information_lab.hybrid_plan import HybridBelief, HybridPlanner
from atomic_information_lab.model import STOP, Objective

OTHER = HybridModel(k01=0.2, k10=0.05, prior_one=0.3, bias_prior_var=1.0, bias_ar=0.9)
MODELS = {"default": DEFAULT_HYBRID_MODEL, "other": OTHER}


def parameters(m):
    names = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")
    actions = {a.name: (a.backaction, a.noise_var, a.reads_reference) for a in m.actions}
    return {**{k: getattr(m, k) for k in names}, "actions": actions}


def energies(m):
    return {a.name: a.energy for a in m.actions}


# ------------------------------------------------------------------ against the independent integral
@pytest.mark.parametrize("name", sorted(MODELS))
@pytest.mark.parametrize("alpha", [0.5, 0.2])
def test_one_reading_ahead_against_simpson_and_the_path_sum(name, alpha):
    m, objective = MODELS[name], (alpha, 0.012, 0.0)
    p = HybridPlanner(m, Objective(alpha=alpha))
    values = p.action_values(horizon=1)
    for a in energies(m):
        want = oracle.action_value(parameters(m), objective, energies(m), a, 1, (120,))
        assert values[a] == pytest.approx(want, abs=3e-8)
    assert p.solve(horizon=1).value == min(values.values())


@pytest.mark.parametrize("name", sorted(MODELS))
def test_two_readings_ahead_against_nested_simpson(name):
    """A fixed plan has no kink and agrees to four digits; the best continuation has, and agrees to three."""
    m, objective = MODELS[name], (0.5, 0.012, 0.0)
    p = HybridPlanner(m, step=0.25, width=0.5)
    values = p.action_values(horizon=2)
    want = oracle.action_value(parameters(m), objective, energies(m), "fast", 2, (60, 40))
    assert values["fast"] == pytest.approx(want, rel=2e-3)
    fixed = oracle.fixed_plan_value(parameters(m), objective, energies(m), ("reference", "fast"), (80, 80))
    assert p.fixed_plan_value(("reference", "fast")) == pytest.approx(fixed, rel=5e-5)


def test_a_policy_against_simulated_sessions():
    """The value of the look-ahead rule is the average loss it really has (exact filter, seeded sessions)."""
    m, horizon, sessions = OTHER, 2, 1500
    p = HybridPlanner(m)
    choose = p.lookahead_policy(2)
    stats = p.evaluate(choose, horizon)
    first = choose(p.initial_belief(), horizon)  # the same for every session
    losses, steps = [], []
    for seed in range(sessions):
        plan, belief = [], p.initial_belief()
        while len(plan) < horizon:
            a = choose(belief, horizon - len(plan)) if plan else first
            if a == STOP:
                break
            plan.append(a)
            ys = simulate_session(m, plan, seed).readings  # the same seed extends the same session
            belief = p.update(belief, a, ys[-1])
        s = simulate_session(m, plan, seed)
        trace = exact_filter(m, plan, s.readings)
        x = s.states[-1]
        cost = 0.012 * sum(m.action(a).energy for a in plan)
        losses.append(0.5 * (trace.initial[-1] - s.initial) ** 2 + 0.5 * (trace.current[-1] - x) ** 2 + cost)
        steps.append(len(plan))
    mean = fsum(losses) / sessions
    error = sqrt(fsum((v - mean) ** 2 for v in losses) / (sessions - 1) / sessions)
    assert abs(mean - stats.value) < 3.5 * error
    assert fsum(steps) / sessions == pytest.approx(stats.expected_steps, abs=0.05)


# ------------------------------------------------------------------ inequalities and identities
@pytest.mark.parametrize("name", sorted(MODELS))
def test_more_freedom_never_costs(name):
    p = HybridPlanner(MODELS[name])
    values = [p.solve(horizon=h).value for h in range(3)]
    assert values[0] >= values[1] >= values[2]
    greedy, ahead = (p.evaluate(p.lookahead_policy(d), 2) for d in (1, 2))
    fixed, _plan = p.best_fixed_plan(2)
    assert ahead.value == pytest.approx(values[2], abs=1e-9)
    assert greedy.value >= values[2] - 1e-9 and fixed >= values[2] - 1e-9
    for stats in (greedy, ahead):
        paid = p.objective.energy_lambda * stats.expected_energy
        assert stats.value == pytest.approx(stats.expected_terminal_loss + paid, abs=1e-12)


def test_one_step_ahead_a_calibration_carries_no_information_about_the_written_bit():
    """The offset is independent of the bits at the start, so for ``alpha = 1`` a reference reading is a pure cost."""
    rng = random.Random(43)
    for _ in range(25):
        m = HybridModel(
            k01=rng.uniform(0.0, 0.5),
            k10=rng.uniform(0.0, 0.5),
            prior_one=rng.uniform(0.05, 0.95),
            bias_prior_var=10 ** rng.uniform(-3, 2),
            bias_drift_var=10 ** rng.uniform(-4, -1),
            bias_ar=rng.uniform(0.5, 1.0),
        )
        p = HybridPlanner(m, Objective(alpha=1.0))  # the written bit: nothing but information counts
        values = p.action_values(horizon=1)
        cost = 0.012 * m.action("reference").energy
        assert values["reference"] == pytest.approx(values[STOP] + cost, abs=1e-9)
        assert p.lookahead_policy(1)(p.initial_belief(), 1) != "reference"


def test_the_greedy_rule_may_use_a_reference_reading_to_erase_the_bit():
    """The limit of the statement above: a strong decay to 0 makes the current bit known without reading it."""
    m = HybridModel(k01=0.0, k10=10.0, bias_prior_var=1000.0)
    now, written = (HybridPlanner(m, Objective(alpha=a)).solve(horizon=1) for a in (0.0, 1.0))
    assert now.action == "reference" and now.value < 0.02
    assert (written.action, written.value) == (STOP, 0.25)


def test_calibrating_first_pays_only_with_two_readings_in_view():
    m = replace(DEFAULT_HYBRID_MODEL, bias_prior_var=16.0)
    p = HybridPlanner(m)
    assert p.solve(horizon=1).action == STOP
    assert p.solve(horizon=2).action == "reference"
    assert p.evaluate(p.lookahead_policy(1), 2).value == 0.25
    assert p.solve(horizon=2).value < 0.12


def test_known_offset_and_no_noise_leave_the_loss_of_the_back_action():
    """The bit is read without error: x0 stays uncertain by exactly the chance of a flip before the reading."""
    k01, k10, q1 = 0.3, 0.1, 0.4
    exact = GaussianAction("exact", 1.0, 1e-6, 0.0)
    m = HybridModel(k01, k10, q1, bias_prior_var=0.0, bias_drift_var=0.0, actions=(exact,))
    p = HybridPlanner(m, Objective(alpha=1.0), step=0.25)
    move = transition(k01, k10, 1.0)
    q01, q10 = move[0][1], move[1][0]
    joint = [(1 - q1) * (1 - q01), (1 - q1) * q01, q1 * q10, q1 * (1 - q10)]  # (x0, x)
    want = joint[0] * joint[2] / (joint[0] + joint[2]) + joint[1] * joint[3] / (joint[1] + joint[3])
    assert p.fixed_plan_value(("exact",)) == pytest.approx(want, abs=1e-9)


def test_retention_weight_counts_the_flips():
    """With a retention price only, every reading costs its damage and the best rule never reads."""
    p = HybridPlanner(DEFAULT_HYBRID_MODEL, Objective(alpha=0.5, energy_lambda=0.0, retention_weight=5.0))
    assert p.solve(horizon=2).action == STOP
    free = HybridPlanner(DEFAULT_HYBRID_MODEL, Objective(alpha=0.5, energy_lambda=0.0))
    trace_flips = p.fixed_plan_value(("fast",)) - free.fixed_plan_value(("fast",))
    k01, k10 = 0.07, 0.045
    move = transition(k01, k10, 1.0)
    assert trace_flips == pytest.approx(5.0 * 0.5 * (move[0][1] + move[1][0]), abs=1e-9)


def test_finer_grid_and_narrower_cells_change_little():
    coarse, fine = HybridPlanner(OTHER), HybridPlanner(OTHER, step=0.125, width=0.25)
    assert coarse.solve(horizon=1).value == pytest.approx(fine.solve(horizon=1).value, abs=1e-6)
    assert coarse.solve(horizon=2).value == pytest.approx(fine.solve(horizon=2).value, rel=2e-3)


# ------------------------------------------------------------------ beliefs
def test_belief_after_readings_is_the_exact_posterior():
    m, plan = OTHER, ("fast", "reference", "precise", "fast")
    s = simulate_session(m, plan, 12)
    p = HybridPlanner(m, width=0.1)
    belief = p.initial_belief()
    for a, y in zip(plan, s.readings, strict=True):
        belief = p.update(belief, a, y)
    trace = exact_filter(m, plan, s.readings)
    q = belief.marginals()
    assert q["p_initial_one"] == pytest.approx(trace.initial[-1], abs=1e-9)
    assert q["p_current_one"] == pytest.approx(trace.current[-1], abs=1e-9)
    want = 0.5 * trace.initial[-1] * (1 - trace.initial[-1]) + 0.5 * trace.current[-1] * (1 - trace.current[-1])
    assert p.terminal_loss(belief) == pytest.approx(want, abs=1e-9)


@pytest.mark.parametrize(
    "components, bias_var, message",
    [
        ((), 0.1, "components"),
        (((0, 0, 0.0),), 0.1, "components"),
        (((0, 2, 0.0, 1.0),), 0.1, "bits"),
        (((0, 0, float("nan"), 1.0),), 0.1, "finite"),
        (((0, 0, 0.0, 1.5), (1, 1, 0.0, -0.5)), 0.1, "non-negative"),
        (((0, 0, 0.0, 0.5),), 0.1, "sum to one"),
        (((0, 0, 0.0, 1.0),), -0.1, "bias_var"),
    ],
)
def test_malformed_beliefs_are_refused(components, bias_var, message):
    with pytest.raises(ValueError, match=message):
        HybridBelief(components, bias_var)


def test_malformed_requests_are_refused():
    p = HybridPlanner(DEFAULT_HYBRID_MODEL)
    start = p.initial_belief()
    for call, message in (
        (lambda: HybridPlanner("model"), "HybridModel"),
        (lambda: HybridPlanner(DEFAULT_HYBRID_MODEL, "loss"), "Objective"),
        (lambda: HybridPlanner(DEFAULT_HYBRID_MODEL, step=0.0), "step"),
        (lambda: HybridPlanner(DEFAULT_HYBRID_MODEL, step=1e-9), "step"),
        (lambda: HybridPlanner(DEFAULT_HYBRID_MODEL, width=0.0), "width"),
        (lambda: p.solve(horizon=5), "horizon"),
        (lambda: p.solve(horizon=True), "horizon"),
        (lambda: p.solve((1.0,), 1), "HybridBelief"),
        (lambda: p.update(start, "nothing", 0.0), "unknown action"),
        (lambda: p.update(start, "fast", float("nan")), "finite"),
        (lambda: p.fixed_plan_value(("fast", "nothing")), "unknown action"),
        (lambda: p.lookahead_policy(0), "depth"),
    ):
        with pytest.raises(ValueError, match=message):
            call()


@pytest.mark.parametrize("noise_var", [1e-10, 1e-300])
def test_a_grid_too_large_for_the_memory_is_refused_before_it_is_built(noise_var):
    """Nearly noiseless readings of an offset that is known: the grid would need 1e6 points and more."""
    sharp = GaussianAction("sharp", backaction=0.01, noise_var=noise_var, energy=0.01)
    p = HybridPlanner(HybridModel(bias_prior_var=0.0, bias_drift_var=0.0, actions=(sharp,)))
    with pytest.raises(ValueError, match="grid points"):
        p.solve(horizon=2)
    assert p.solve(horizon=1).value <= p.solve(horizon=0).value  # one reading ahead needs no such grid


def test_the_smallest_step_and_a_sharp_reading_still_work():
    fine = HybridPlanner(DEFAULT_HYBRID_MODEL, step=1.0 / 64.0).solve(horizon=1).value
    assert fine == pytest.approx(HybridPlanner(DEFAULT_HYBRID_MODEL).solve(horizon=1).value, rel=1e-8)
    sharp = GaussianAction("sharp", backaction=0.01, noise_var=1e-4, energy=0.01)
    m = HybridModel(bias_prior_var=0.0, bias_drift_var=0.0, actions=(sharp,))
    assert HybridPlanner(m).solve(horizon=2).value < 0.05
