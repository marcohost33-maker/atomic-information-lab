"""Independent reference for planning in the hybrid model (shares no code with ``src/``).

Nothing recursive in the belief: the posterior after a set of readings is taken from the path sum of
``tests/_hybrid_oracle.py`` (one multivariate normal density per bit path), and the expectation over
the readings is Simpson's rule on a fixed interval, a different rule on other points than the
trapezoidal grid of the package. The value of a policy tree is written down as the nested integral
it is::

    V_h(d) = min( L(d),  min_a [ cost_a + integral p(d, y) / p(d) V_{h-1}(d, y) dy ] ),   d = plan and readings so far

Slow by design (every node recomputes all paths); for at most two readings.
"""

from __future__ import annotations

from math import exp, fsum, sqrt

from _hybrid_oracle import posterior


def loss(params, objective, plan, ys):
    alpha, _price, retention = objective
    if not plan:
        p = params["prior_one"]
        return p * (1.0 - p)
    q = posterior(params, plan, ys)
    written, now = q["initial"], q["current"]
    out = alpha * written * (1.0 - written) + (1.0 - alpha) * now * (1.0 - now)
    if retention:
        raise NotImplementedError("the path sum does not return P(x != x0)")
    return out


def density(params, plan, ys):
    return exp(posterior(params, plan, ys)["log_likelihood"]) if plan else 1.0


def simpson(f, low, high, n):
    """Composite Simpson rule with ``n`` (even) intervals."""
    h = (high - low) / n
    return h / 3.0 * fsum((1 if k in (0, n) else 4 if k % 2 else 2) * f(low + k * h) for k in range(n + 1))


def interval(params, plan):
    """Every reading lies in here up to about 1e-10 of its probability."""
    var = params["bias_prior_var"]
    for _ in plan:
        var = params["bias_ar"] ** 2 * var + params["bias_drift_var"]
    sd = sqrt(var + params["actions"][plan[-1]][1])
    return -6.5 * sd, 1.0 + 6.5 * sd


def action_value(params, objective, energies, action, horizon, intervals, plan=(), ys=()):
    after = (*plan, action)
    low, high = interval(params, after)
    here = density(params, plan, ys)

    def integrand(y):
        d = (*ys, y)
        p = density(params, after, d)
        return p * value(params, objective, energies, horizon - 1, intervals, after, d) if p > 1e-14 else 0.0

    return objective[1] * energies[action] + simpson(integrand, low, high, intervals[len(plan)]) / here


def value(params, objective, energies, horizon, intervals, plan=(), ys=()):
    options = [loss(params, objective, plan, ys)]
    if horizon > 0:
        options += [action_value(params, objective, energies, a, horizon, intervals, plan, ys) for a in energies]
    return min(options)


def fixed_plan_value(params, objective, energies, sequence, intervals, plan=(), ys=()):
    if not sequence:
        return loss(params, objective, plan, ys)
    after = (*plan, sequence[0])
    low, high = interval(params, after)

    def integrand(y):
        d = (*ys, y)
        p = density(params, after, d)
        return (
            p * fixed_plan_value(params, objective, energies, sequence[1:], intervals, after, d) if p > 1e-14 else 0.0
        )

    paid = objective[1] * energies[sequence[0]]
    return paid + simpson(integrand, low, high, intervals[len(plan)]) / density(params, plan, ys)
