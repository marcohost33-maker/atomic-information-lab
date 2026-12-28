"""Deterministic filter for the hybrid model by moment-matched merging, with a proven error bound.

``hybrid.exact_filter`` carries one Gaussian component per bit path and stops after about fourteen
target readings; ``hybrid.particle_filter`` goes on by discarding components at random. This module
goes on by *merging*: components that lie close together, measured in their own standard
deviation, are replaced by at most two that keep their mass, mean, variance and third moment.

Why merging fits this model
---------------------------
Given the bit path, the offset ``b`` is Gaussian with a variance ``P_t`` that is the same for every
path; only the conditional mean differs (``hybrid.py``). So the filter is a discrete measure on
four lines ``(x0, x)``, one point per component, blurred by one common Gaussian ``N(0, P_t)``.
Two facts make it small:

* **The points stay within an interval of length 1.** With gain ``g`` and ``rho = bias_ar`` a reading
  maps a mean ``m`` to ``(1 - g) rho m + g (y - x)``, so the spread ``S`` of all means obeys
  ``S <= (1 - g) rho S + g <= 1`` once it is at most 1, and it starts at 0. Cutting each line
  greedily into cells no longer than ``width * sqrt(P_t)`` therefore needs at most
  ``1 + 1 / (width * sqrt(P_t))`` cells, and two points per cell give at most
  ``8 (1 + 1 / (width * sqrt(P_t)))`` components, *whatever the length of the session*
  (``component_limit``).
* **Two points per cell are a Gauss quadrature rule.** The two-point rule of the points in a cell is
  exact for every cubic. What a later reading can see of a point is a function
  ``F(m) = E[phi(b) | b ~ N(m, P)]`` with ``|phi| <= 1``, whose fourth derivative is at most
  ``K / P**2``, ``K = E|Z**4 - 6 Z**2 + 3| = 2.8006...`` for a standard normal ``Z``. The error term
  of the rule is ``F''''/4!`` times the integral of ``(m - n1)**2 (m - n2)**2``, and that integral is
  at most ``(width**2 P / 8)**2`` times the mass of the cell (the nodes of the Gauss rule minimise
  it among all quadratics with leading coefficient one; compare with the Chebyshev one).

Error bound
-----------
One merge changes the filter distribution by at most ``K * width**4 / 3072`` in total variation
(``merge_error``; 9.1e-4 for ``width = 1``, 5.7e-5 for 0.5). Merging keeps the mass, so the filter
with merging defines a proper joint law of readings and hidden state. Replacing exact steps by
merged ones, one at a time, changes that joint law by at most one ``merge_error`` each (a Markov
kernel does not increase total variation), and conditioning on the readings costs a factor two on
average. Hence, for readings drawn from the model, after ``T`` readings::

    E[ TV(merged posterior, exact posterior) ]  <=  2 (T - 1) K width**4 / 3072     (error_bound)

for every parameter setting, without a mixing assumption: the error grows at most linearly in
the length, and halving the width divides the bound by 16. It is a statement about the average over sessions,
not about each one, and it is loose: for ``width = 0.5`` and 100 readings it says 0.011.
``width`` therefore plays the role the number of particles plays in ``particle_filter``, except
that nothing is random: the same input gives the same trace, and a rounding difference that
moves a component into the neighbouring cell changes the result by the size of a merge error,
not by another random path. To judge one session, compare two widths.

Related work: reducing the support of a measure cell by cell while keeping its low moments is
recombination (Litterer & Lyons 2012, doi:10.1214/11-AAP786); merging components of a Gaussian
mixture goes back to Gaussian sum filters (Alspach & Sorenson 1972, doi:10.1109/TAC.1972.1100034)
and is usually done with one component per group and moments up to the second (Runnalls 2007,
doi:10.1109/TAES.2007.4383588). The common variance of this model is what allows two components
that keep the third moment and need no change of their variance. The argument needs the offset to
be one-dimensional; in ``d`` dimensions the number of cells grows like ``(1 / width)**d``.

Figures carry ``scope = MERGED_SCOPE``: a deterministic approximation inside the assumed model.
Model error is not quantified.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import copysign, exp, floor, fsum, pi, sqrt

from .hybrid import (
    MAX_EXACT_COMPONENTS,
    MAX_HYBRID_STEPS,
    HybridModel,
    HybridTrace,
    _expand,
    _kalman,
    _Key,
    _prior_components,
    _readings,
    _Recorder,
    _steps,
    _summary,
)
from .model import _finite

__all__ = [
    "MERGED_SCOPE",
    "DEFAULT_MERGE_WIDTH",
    "MAX_MERGE_WIDTH",
    "merged_filter",
    "merge_error",
    "error_bound",
    "component_limit",
]

MERGED_SCOPE = "DETERMINISTIC_APPROXIMATION_SWITCHING_LINEAR_GAUSSIAN"
DEFAULT_MERGE_WIDTH = 0.5
MAX_MERGE_WIDTH = 4.0
_SAME_POINT = 1e-24  # variance of a cell in units of its squared length below which it is one point


def _hermite4_abs_mean() -> float:
    """``E|Z**4 - 6 Z**2 + 3|`` for a standard normal ``Z``, from the antiderivative ``-(z**3 - 3 z) phi(z)``."""
    lower, upper = sqrt(3.0 - sqrt(6.0)), sqrt(3.0 + sqrt(6.0))  # the positive roots

    def g(z: float) -> float:
        return (z**3 - 3.0 * z) * exp(-0.5 * z * z) / sqrt(2.0 * pi)

    return 4.0 * (g(upper) - g(lower))


_K4 = _hermite4_abs_mean()


def _width(width: float) -> float:
    if not _finite(width) or not 0.0 < width <= MAX_MERGE_WIDTH:
        raise ValueError(f"need 0 < width <= {MAX_MERGE_WIDTH}")
    return float(width)


def merge_error(width: float = DEFAULT_MERGE_WIDTH) -> float:
    """Upper bound on the total variation one merge adds, for any model and any readings."""
    return _K4 * _width(width) ** 4 / 3072.0


def error_bound(readings: int, width: float = DEFAULT_MERGE_WIDTH) -> float:
    """Upper bound on ``E[TV(merged, exact)]`` after ``readings`` readings drawn from the model (at most 1).

    It bounds the mean absolute error of ``P(x = 1 | .)``, of ``P(x0 = 1 | .)`` and of the posterior
    probability of any other event of the hidden state at that reading.
    """
    if isinstance(readings, bool) or not isinstance(readings, int) or not 0 <= readings <= MAX_HYBRID_STEPS:
        raise ValueError(f"readings must be an integer in 0..{MAX_HYBRID_STEPS}")
    return min(1.0, 2.0 * max(0, readings - 1) * merge_error(width))


def component_limit(bias_var: float, width: float = DEFAULT_MERGE_WIDTH) -> int:
    """Most components a merge can leave when the conditional variance of the offset is ``bias_var``."""
    if not _finite(bias_var) or not bias_var > 0.0:
        raise ValueError("bias_var must be a positive finite number")
    cells = 1.0 / (_width(width) * sqrt(bias_var))
    if not _finite(cells) or cells > MAX_EXACT_COMPONENTS:
        return MAX_EXACT_COMPONENTS
    return 8 * (1 + floor(cells))


def _two_points(cell: Sequence[tuple[float, float]], reach: float) -> list[tuple[float, float]]:
    """At most two points with the mass, mean, variance and third moment of ``cell``, inside its range.

    ``cell`` holds ``(position, weight)`` in ascending order. In units of the standard deviation the
    two nodes are the roots of ``z**2 - g z - 1`` with ``g`` the skewness, and a node ``z`` carries
    the share ``1 / (1 + z**2)`` of the mass.
    """
    origin = cell[0][0]
    top = (cell[-1][0] - origin) / reach
    mass = fsum(w for _m, w in cell)
    points = [((m - origin) / reach, w / mass) for m, w in cell]
    mean = fsum(w * d for d, w in points)
    var = fsum(w * (d - mean) ** 2 for d, w in points)
    if var <= _SAME_POINT:
        return [(origin + reach * mean, mass)]
    sd = sqrt(var)
    half = fsum(w * ((d - mean) / sd) ** 3 for d, w in points) / 2.0
    far = half + copysign(sqrt(1.0 + half * half), half)  # the root without cancellation
    out = []
    for z in (far, -1.0 / far):
        d = min(top, max(0.0, mean + sd * z))  # rounding must not leave the range of the cell
        out.append((origin + reach * d, mass / (1.0 + z * z)))
    return out


def _merge(comps: dict[_Key, float], reach: float) -> dict[_Key, float]:
    """Cut every line ``(x0, x)`` into cells no longer than ``reach`` and leave at most two points in each.

    The cells are laid greedily from the lowest point up, which covers the points with the fewest
    intervals of that length. A cell of one or two points is left as it is.
    """
    lines: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for (x0, x, m), w in comps.items():
        lines.setdefault((x0, x), []).append((m, w))
    out: dict[_Key, float] = {}
    for (x0, x), points in lines.items():
        points.sort()
        start = 0
        while start < len(points):
            stop = start + 1
            while stop < len(points) and points[stop][0] - points[start][0] <= reach:
                stop += 1
            cell = points[start:stop]
            for m, w in cell if len(cell) <= 2 else _two_points(cell, reach):
                out[x0, x, m] = out.get((x0, x, m), 0.0) + w
            start = stop
    return out


def merged_filter(
    model: HybridModel, plan: Sequence[str], readings: Sequence[float], *, width: float = DEFAULT_MERGE_WIDTH
) -> HybridTrace:
    """Posterior after every reading, components merged within cells of ``width`` standard deviations.

    Deterministic, any length of ``plan``. ``width`` trades accuracy for time: the error falls with
    its fourth power (``error_bound``), the number of components grows with its inverse. The
    columns of the trace are those of ``exact_filter``; ``resampled`` says whether components
    were merged after the reading, ``components`` how many are carried on, ``particles`` is 0.
    """
    width = _width(width)
    _names, steps = _steps(model, plan)
    ys = _readings(readings, len(steps))
    comps = _prior_components(model)
    p_var = model.bias_prior_var
    rec = _Recorder()
    for t, (step, y) in enumerate(zip(steps, ys, strict=True), start=1):
        s, gain, p_var = _kalman(p_var, model.bias_ar, model.bias_drift_var, step[2])
        comps, log_inc, pit = _expand(comps, step, y, model.bias_ar, s, gain)
        summary = _summary(comps, p_var)
        before = len(comps)
        reach = width * sqrt(p_var)
        if reach > 0.0 and before > 2:
            comps = _merge(comps, reach)
        if len(comps) > MAX_EXACT_COMPONENTS:
            raise ValueError(
                f"merging at width {width} leaves {len(comps)} components after reading {t} "
                f"(limit {MAX_EXACT_COMPONENTS}); use a larger width"
            )
        rec.add(summary, log_inc, pit, len(comps) < before, len(comps))
    return rec.trace("merged", 0, MERGED_SCOPE)
