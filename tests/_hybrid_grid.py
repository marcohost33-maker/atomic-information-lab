"""Second independent reference for the hybrid line: a point-mass filter, for sessions of any length.

``tests/_hybrid_oracle.py`` sums over all bit paths and ends after about a dozen readings. This one
never sees a path, a component or a Kalman recursion: it carries the four densities
``p(x0, x, b | y_1..y_t)`` on an equidistant grid in ``b`` and applies the definition of the model step
by step (transition of the bit, integral over the drift, likelihood of the reading) by the
trapezoidal rule (point-mass filter: Bucy & Senne 1971, doi:10.1016/0005-1098(71)90121-X).
It shares no code with ``src/``. For the smooth, rapidly decaying integrands here the trapezoidal
rule converges faster than any power of the step (Trefethen & Weideman 2014,
doi:10.1137/130932132); the grid step is a fraction of the narrowest Gaussian that occurs in an
integrand, and halving it is the check.

``params``: as in ``tests/_hybrid_oracle.py``; ``bias_prior_var`` and ``bias_drift_var`` must be positive.
"""

from __future__ import annotations

from math import ceil, exp, expm1, fsum, log, pi, sqrt


def _transition(k01, k10):
    total = k01 + k10
    if total == 0.0:
        return 0.0, 0.0
    moved = -expm1(-total)
    return k01 / total * moved, k10 / total * moved


def _density(z, var):
    return exp(-0.5 * z * z / var) / sqrt(2.0 * pi * var)


def grid_filter(params, plan, readings, step=0.6, tail=8.5):
    """``current``, ``initial``, ``mean``, ``log_likelihood`` (cumulative), one entry per reading, and ``points``."""
    rho, q, v0 = params["bias_ar"], params["bias_drift_var"], params["bias_prior_var"]
    if not (v0 > 0.0 and q > 0.0):
        raise ValueError("the point-mass filter needs positive variances")
    # narrowest integrand: a posterior of the offset (at least as narrow as given the bit path)
    # times the drift kernel seen as a function of the old offset
    post, wide = v0, v0
    narrow = []
    marginal = v0
    for name in plan:
        narrow.append(1.0 / (1.0 / post + rho * rho / q))
        prior = rho * rho * post + q
        noise = params["actions"][name][1]
        post = prior * noise / (prior + noise)
        marginal = rho * rho * marginal + q
        wide = max(wide, marginal)
    narrow.append(post)
    h = step * sqrt(min(narrow))
    half = ceil(tail * sqrt(wide) / h)
    grid = [j * h for j in range(-half, half + 1)]
    n = len(grid)
    one = params["prior_one"]
    f = {(x0, x): [0.0] * n for x0 in (0, 1) for x in (0, 1)}
    f[0, 0] = [(1.0 - one) * _density(b, v0) for b in grid]
    f[1, 1] = [one * _density(b, v0) for b in grid]
    kernel = []
    for b in grid:  # weights of the old offsets that can reach b
        reach = tail * sqrt(q)
        low, high = 0, n
        if rho > 0.0:
            low = min(n, max(0, ceil((b - reach) / rho / h) + half))
            high = max(low, min(n, ceil((b + reach) / rho / h) + half + 1))
        kernel.append((low, [h * _density(b - rho * grid[j], q) for j in range(low, high)]))
    out = {"current": [], "initial": [], "mean": [], "log_likelihood": [], "points": n}
    total_log = 0.0
    for name, y in zip(plan, readings, strict=True):
        backaction, noise, reads_reference = params["actions"][name]
        p01, p10 = _transition(params["k01"] * backaction, params["k10"] * backaction)
        new = {}
        for x0 in (0, 1):
            f0, f1 = f[x0, 0], f[x0, 1]
            moved = (
                [a * (1.0 - p01) + b * p10 for a, b in zip(f0, f1, strict=True)],
                [a * p01 + b * (1.0 - p10) for a, b in zip(f0, f1, strict=True)],
            )
            for x in (0, 1):
                signal = 0 if reads_reference else x
                new[x0, x] = [
                    _density(y - signal - b, noise)
                    * sum(k * g for k, g in zip(weights, moved[x][low : low + len(weights)], strict=True))
                    for b, (low, weights) in zip(grid, kernel, strict=True)
                ]
        mass = {key: h * fsum(values) for key, values in new.items()}
        evidence = fsum(mass.values())
        total_log += log(evidence)
        f = {key: [v / evidence for v in values] for key, values in new.items()}
        out["current"].append((mass[0, 1] + mass[1, 1]) / evidence)
        out["initial"].append((mass[1, 0] + mass[1, 1]) / evidence)
        out["mean"].append(h * fsum(b * v for values in f.values() for b, v in zip(grid, values, strict=True)))
        out["log_likelihood"].append(total_log)
    return out
