"""Independent reference for the hybrid line (shares no code with ``src/``).

Different algorithm from the package: no Kalman recursion, no component merging, no shared
conditional variance. For every bit path ``(x0, x_1 .. x_T)`` the readings are jointly Gaussian,

    y - h(path) ~ N(0, C),   C[s][t] = Cov(b_s, b_t) + [s == t] * noise_var_t,

with ``Cov(b_s, b_t) = rho**|t - s| * Var(b_min(s, t))`` and ``Var(b_t) = rho**2 * Var(b_{t-1}) + q``
written out directly, so the likelihood of a path is one T-variate normal density (Cholesky
factorisation of ``C``). The path prior uses a truncated Taylor series of the matrix exponential
of the generator (scaling and squaring), not the closed form of the package. Posterior
quantities are sums over all ``2**(T+1)`` paths; the offset and the one-step predictive
distribution are read off the joint Gaussian by conditioning (Schur complement).

``params``: dict with k01, k10, prior_one, bias_prior_var, bias_drift_var, bias_ar and
``actions`` = {name: (backaction, noise_var, reads_reference)}.
"""

from __future__ import annotations

from itertools import product
from math import erfc, exp, fsum, log, pi, sqrt


def transition(k01, k10, beta):
    """``exp(Q * beta)`` for ``Q = [[-k01, k01], [k10, -k10]]``: Taylor series with scaling and squaring."""
    scale = 1 << 12
    a = [[-k01 * beta / scale, k01 * beta / scale], [k10 * beta / scale, -k10 * beta / scale]]
    out = [[1.0, 0.0], [0.0, 1.0]]
    term = [[1.0, 0.0], [0.0, 1.0]]
    for n in range(1, 25):
        term = [[sum(term[i][k] * a[k][j] for k in range(2)) / n for j in range(2)] for i in range(2)]
        out = [[out[i][j] + term[i][j] for j in range(2)] for i in range(2)]
    for _ in range(12):
        out = [[sum(out[i][k] * out[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    return out


def _cholesky(c):
    n = len(c)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            acc = c[i][j] - fsum(low[i][k] * low[j][k] for k in range(j))
            low[i][j] = sqrt(acc) if i == j else acc / low[j][j]
    return low


def _forward(low, v):
    z = []
    for i, row in enumerate(low):
        z.append((v[i] - fsum(row[k] * z[k] for k in range(i))) / row[i])
    return z


def _covariances(params, plan):
    """``Var(b_t)`` for t = 0..T, ``Cov(b_s, b_t)`` for s, t = 1..T, and ``C`` = that plus the noise."""
    rho, q = params["bias_ar"], params["bias_drift_var"]
    var = [params["bias_prior_var"]]
    for _ in plan:
        var.append(rho * rho * var[-1] + q)
    n = len(plan)
    k = [[rho ** abs(t - s) * var[min(s, t) + 1] for t in range(n)] for s in range(n)]
    c = [[k[s][t] + (params["actions"][plan[s]][1] if s == t else 0.0) for t in range(n)] for s in range(n)]
    return k, c


def _paths(params, plan):
    """Every bit path ``(x0, x_1 .. x_T)`` with its prior probability."""
    mats = [transition(params["k01"], params["k10"], params["actions"][a][0]) for a in plan]
    for path in product((0, 1), repeat=len(plan) + 1):
        p = params["prior_one"] if path[0] else 1.0 - params["prior_one"]
        for t, m in enumerate(mats):
            p *= m[path[t]][path[t + 1]]
        if p > 0.0:
            yield path, p


def _shift(params, plan, path):
    """What the bit path adds to the readings: ``x_t`` for a target read, 0 for a reference read."""
    return [0.0 if params["actions"][a][2] else float(path[t + 1]) for t, a in enumerate(plan)]


def posterior(params, plan, ys):
    """Exact ``P(x_T = 1 | y)``, ``P(x0 = 1 | y)``, ``log p(y)``, mean and variance of ``b_T`` given ``y``."""
    n = len(plan)
    k, c = _covariances(params, plan)
    low = _cholesky(c)
    log_norm = -0.5 * n * log(2.0 * pi) - fsum(log(low[i][i]) for i in range(n))
    # E[b_T | y, path] = k_T^T C^-1 (y - h) = (L^-1 k_T) . (L^-1 (y - h));  Var = K_TT - |L^-1 k_T|^2
    lk = _forward(low, k[n - 1])
    var_b = k[n - 1][n - 1] - fsum(v * v for v in lk)
    rows = []
    for path, prior in _paths(params, plan):
        z = _forward(low, [y - h for y, h in zip(ys, _shift(params, plan, path), strict=True)])
        mean_b = fsum(a * b for a, b in zip(lk, z, strict=True))
        rows.append((path, log(prior) + log_norm - 0.5 * fsum(v * v for v in z), mean_b))
    top = max(r[1] for r in rows)
    weights = [exp(r[1] - top) for r in rows]
    total = fsum(weights)
    weights = [w / total for w in weights]
    mean_b = fsum(w * r[2] for w, r in zip(weights, rows, strict=True))
    return {
        "current": fsum(w for w, r in zip(weights, rows, strict=True) if r[0][-1] == 1),
        "initial": fsum(w for w, r in zip(weights, rows, strict=True) if r[0][0] == 1),
        "log_likelihood": top + log(total),
        "bias_mean": mean_b,
        "bias_var": var_b + fsum(w * (r[2] - mean_b) ** 2 for w, r in zip(weights, rows, strict=True)),
    }


def component_weights(params, plan, ys):
    """Posterior weights of the mixture components after the last reading, from the bit paths.

    Two paths are the same component when they agree in the written bit, in the current bit and
    in what they add to every reading: the offset given the path depends on the readings only
    through ``y - h(path)``, so such paths carry the same conditional offset and differ only in
    bits that a reference reading left unobserved. The weights are sums of path weights; no
    recursion and no merging by a computed mean is involved.
    """
    n = len(plan)
    _k, c = _covariances(params, plan)
    low = _cholesky(c)
    rows = []
    for path, prior in _paths(params, plan):
        shift = _shift(params, plan, path)
        z = _forward(low, [y - h for y, h in zip(ys, shift, strict=True)])
        rows.append(((path[0], path[n], tuple(shift)), log(prior) - 0.5 * fsum(v * v for v in z)))
    top = max(r[1] for r in rows)
    total = fsum(exp(r[1] - top) for r in rows)
    out = {}
    for key, value in rows:
        out.setdefault(key, []).append(exp(value - top) / total)
    return {key: fsum(parts) for key, parts in out.items()}


def predictive_cdf(params, plan, ys):
    """``P(Y_T <= y_T | y_1 .. y_{T-1})`` under the model (conditioning of the joint Gaussian per path)."""
    n = len(plan)
    _k, c = _covariances(params, plan)
    head = [row[: n - 1] for row in c[: n - 1]]
    low = _cholesky(head) if n > 1 else []
    lc = _forward(low, c[n - 1][: n - 1]) if n > 1 else []
    sd = sqrt(c[n - 1][n - 1] - fsum(v * v for v in lc))
    log_norm = -fsum(log(low[i][i]) for i in range(n - 1))
    rows = []
    for path, prior in _paths(params, plan):
        h = _shift(params, plan, path)
        z = _forward(low, [y - s for y, s in zip(ys[: n - 1], h[: n - 1], strict=True)]) if n > 1 else []
        mean = h[n - 1] + fsum(a * b for a, b in zip(lc, z, strict=True))
        rows.append(
            (log(prior) + log_norm - 0.5 * fsum(v * v for v in z), 0.5 * erfc(-(ys[n - 1] - mean) / sd / sqrt(2)))
        )
    top = max(r[0] for r in rows)
    weights = [exp(r[0] - top) for r in rows]
    return fsum(w * r[1] for w, r in zip(weights, rows, strict=True)) / fsum(weights)


def hmm_filter(params, plan, ys, emission_var_extra=0.0):
    """Forward filter over ``(x0, x)`` for a model whose readings are independent given the bit path.

    Covers two limits of the hybrid model: a known offset (all offset variances zero) and a
    memoryless offset (``bias_ar = 0``, ``bias_prior_var`` irrelevant after the first step; then
    ``emission_var_extra = bias_drift_var``). Returns the lists of ``P(x_t = 1 | y_1..y_t)`` and
    ``P(x0 = 1 | y_1..y_t)`` and the cumulative log-likelihood.
    """
    belief = {(0, 0): 1.0 - params["prior_one"], (1, 1): params["prior_one"]}
    current, initial, loglik, acc = [], [], [], 0.0
    for name, y in zip(plan, ys, strict=True):
        beta, noise_var, is_ref = params["actions"][name]
        m = transition(params["k01"], params["k10"], beta)
        var = noise_var + emission_var_extra
        new = {}
        for (x0, x), w in belief.items():
            for xn in (0, 1):
                mean = 0.0 if is_ref else float(xn)
                dens = exp(-0.5 * (y - mean) ** 2 / var) / sqrt(2.0 * pi * var)
                new[(x0, xn)] = new.get((x0, xn), 0.0) + w * m[x][xn] * dens
        total = fsum(new.values())
        belief = {k: v / total for k, v in new.items()}
        acc += log(total)
        current.append(belief.get((0, 1), 0.0) + belief.get((1, 1), 0.0))
        initial.append(belief.get((1, 0), 0.0) + belief.get((1, 1), 0.0))
        loglik.append(acc)
    return current, initial, loglik
