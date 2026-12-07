"""Generative simulation of the hybrid model, written from the verbal model only.

Third derivation next to the package (closed-form two-state kernel, inversion sampling,
Kalman recursion) and the oracle (matrix series, joint normal density): here nothing is a
matrix and nothing is a density. Each run lets the hidden quantities evolve as the module
docstring of ``hybrid.py`` describes them:

1. ``x0`` is 1 with probability ``prior_one``; ``x = x0``; the offset ``b`` is normal with
   variance ``bias_prior_var``;
2. per reading: ``x`` jumps with exponential holding times at rate ``k01 * backaction`` (from 0)
   or ``k10 * backaction`` (from 1) for one time unit (Gillespie); then ``b`` becomes
   ``bias_ar * b`` plus a normal step of variance ``bias_drift_var``; then the reading is
   ``x + b`` (target) or ``b`` (reference) plus normal noise of variance ``noise_var``.

It shares no code with the package or the oracle, imports only the standard library and
draws its normal numbers with ``random.gauss`` (the package inverts ``random.random``).
The agreement it can show is statistical, not exact.
"""

from __future__ import annotations

import math
import random

# (name, backaction, noise_var, is_reference) -- transcribed from the Gaussian action catalogue
DEFAULT_ACTIONS = (
    ("fast", 1.0, 0.1, False),
    ("precise", 3.5, 0.03, False),
    ("reference", 0.55, 0.025, True),
)


def _evolve(rng: random.Random, x: int, up: float, down: float) -> int:
    """Two-state continuous-time jump process over one time unit (Gillespie)."""
    t = 0.0
    while True:
        rate = up if x == 0 else down
        if rate <= 0.0:
            return x
        t += rng.expovariate(rate)
        if t > 1.0:
            return x
        x ^= 1


def simulate(params, plan, seed, actions=DEFAULT_ACTIONS, *, variant=None):
    """One session: ``(x0, [x_1..x_T], [b_1..b_T], [y_1..y_T])``.

    ``params``: dict with k01, k10, prior_one, bias_prior_var, bias_drift_var, bias_ar.
    ``variant`` deliberately breaks the story for power controls only:
    ``"read_before_evolve"`` (the reading sees the bit before it evolves),
    ``"noise_x3"`` (three times the noise variance).
    """
    if variant not in (None, "read_before_evolve", "noise_x3"):
        raise ValueError(f"unknown variant {variant!r}")
    rng = random.Random(seed)
    by_name = {a[0]: a for a in actions}
    x0 = 1 if rng.random() < params["prior_one"] else 0
    x = x0
    b = rng.gauss(0.0, math.sqrt(params["bias_prior_var"]))
    xs, bs, ys = [], [], []
    for name in plan:
        _, backaction, noise_var, is_reference = by_name[name]
        seen = x
        x = _evolve(rng, x, params["k01"] * backaction, params["k10"] * backaction)
        if variant != "read_before_evolve":
            seen = x
        b = params["bias_ar"] * b + rng.gauss(0.0, math.sqrt(params["bias_drift_var"]))
        if variant == "noise_x3":
            noise_var = 3.0 * noise_var
        y = (0.0 if is_reference else float(seen)) + b + rng.gauss(0.0, math.sqrt(noise_var))
        xs.append(x)
        bs.append(b)
        ys.append(y)
    return x0, xs, bs, ys
