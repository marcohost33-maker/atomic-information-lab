"""Planning with STOP in the hybrid model: which reading next, and when to stop.

The discrete planner (``planner.py``) sums over binary outcomes; in the linear-Gaussian model
(``gaussian.py``) the posterior variances do not depend on the data, so the best rule is a fixed plan. In
the hybrid model (``hybrid.py``) the reading is a real number *and* the uncertainty about the bit
depends on it, so the recursion needs an integral over the reading::

    V_0(b) = L(b)
    V_h(b) = min( L(b),  min_a [ lambda * E_a + integral p(y | b, a) V_{h-1}(b after y) dy ] )

with the loss of the discrete line (``model.Objective``)::

    L(b) = alpha Var(x0) + (1 - alpha) Var(x) + retention_weight P(x != x0).

How it is computed
------------------
* **Belief**: the components of ``hybrid_merge.py`` (merged with ``width``) and the conditional variance
  of the offset, which no reading changes. This is what makes the recursion affordable: without
  merging the number of components doubles with every reading.
* **Integral**: the trapezoidal rule on an equidistant grid of ``step`` standard deviations of the reading,
  out to ``TAIL`` standard deviations around every component. The predictive density is a
  Gaussian mixture; for one reading ahead the integrand is analytic and the rule converges faster than any power of
  the step (Trefethen & Weideman 2014, doi:10.1137/130932132). From two readings ahead ``V_{h-1}`` has kinks
  where the best option changes, and the error falls like ``step**2``; the value of a suboptimal rule
  jumps where the rule changes its mind, and its error falls like ``step`` only. Halving ``step`` and
  ``width`` is the check; ``docs/HYBRID_PLANNING_RESULTS.json`` contains it for every figure.
* **Cost**: about ``(actions * nodes)**(h - 1)`` belief updates, with some 40 to 60 nodes; hence
  ``MAX_HYBRID_HORIZON``.

A structural fact worth knowing before using a one-step rule: a reference reading says something
about the offset only, and before the first target reading the offset is independent of both bits. One
step ahead it therefore carries no information, whatever the model: for the written bit
(``alpha = 1``) it is a pure cost, and otherwise it can help only through its back-action, by driving
the current bit towards a known value. A one-step ("greedy") rule thus never starts with a reference
reading *for the sake of calibrating*; that takes a rule that looks at least two readings ahead.

Figures carry ``scope = HYBRID_PLAN_SCOPE``: numerical approximations inside the assumed model
with known parameters. Model error is not quantified.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product
from math import ceil, exp, floor, fsum, isfinite, pi, sqrt

from .hybrid import HybridModel, _expand, _kalman, _Key, _prior_components, _steps
from .hybrid_merge import _merge, _width
from .model import STOP, Objective, _finite
from .planner import TIE_TOL, Decision, PolicyStats, _pick

__all__ = [
    "HYBRID_PLAN_SCOPE",
    "MAX_HYBRID_HORIZON",
    "HybridBelief",
    "HybridPlanner",
]

HYBRID_PLAN_SCOPE = "NUMERICAL_DYNAMIC_PROGRAMMING_SWITCHING_LINEAR_GAUSSIAN"
MAX_HYBRID_HORIZON = 4
TAIL = 7.0  # standard deviations of the reading covered beyond every component
MIN_STEP = 1.0 / 64.0  # far beyond what the rule needs; without a limit a tiny step exhausts the memory
MAX_NODES = 1 << 12  # readings of one integral; reached when the noise is tiny against the distance 1 of the levels

_LINES = ((0, 0), (0, 1), (1, 0), (1, 1))


@dataclass(frozen=True)
class HybridBelief:
    """Posterior over ``(x0, x, b)``: weighted components ``(x0, x, mean)`` with one common variance."""

    components: tuple[tuple[int, int, float, float], ...]  # (x0, x, conditional mean, weight)
    bias_var: float

    def __post_init__(self) -> None:
        rows = tuple(tuple(c) for c in self.components)
        object.__setattr__(self, "components", rows)
        if not rows or any(len(c) != 4 for c in rows):
            raise ValueError("a belief needs components (x0, x, mean, weight)")
        if any(c[0] not in (0, 1) or c[1] not in (0, 1) or not _finite(c[2], c[3]) or c[3] < 0.0 for c in rows):
            raise ValueError("components need bits, a finite mean and a non-negative weight")
        if not _finite(self.bias_var) or self.bias_var < 0.0:
            raise ValueError("bias_var must be a non-negative finite number")
        if abs(fsum(c[3] for c in rows) - 1.0) > 1e-9:
            raise ValueError("weights must sum to one")

    def marginals(self) -> dict[str, float]:
        p = {line: fsum(w for x0, x, _m, w in self.components if (x0, x) == line) for line in _LINES}
        return {
            "p_initial_one": p[1, 0] + p[1, 1],
            "p_current_one": p[0, 1] + p[1, 1],
            "p_changed": p[0, 1] + p[1, 0],
        }


HybridPolicy = Callable[[HybridBelief, int], str]


class HybridPlanner:
    """Dynamic programming for one model and objective; ``step`` and ``width`` set the accuracy."""

    def __init__(
        self,
        model: HybridModel,
        objective: Objective | None = None,
        *,
        step: float = 0.5,
        width: float = 1.0,
    ) -> None:
        if type(model) is not HybridModel:
            raise ValueError("model must be a HybridModel")
        objective = Objective() if objective is None else objective
        if type(objective) is not Objective:
            raise ValueError("objective must be an Objective")
        if not _finite(step) or not MIN_STEP <= step <= 1.0:
            raise ValueError(f"need {MIN_STEP} <= step <= 1")
        self.model = model
        self.objective = objective
        self.step = float(step)
        self.width = _width(width)
        names = tuple(a.name for a in model.actions)
        self._steps = dict(zip(names, _steps(model, names)[1], strict=True))
        self._costs = {a.name: objective.energy_lambda * a.energy for a in model.actions}
        if not all(isfinite(c) for c in self._costs.values()):
            raise ArithmeticError("non-finite action cost")

    # -------------------------------------------------------------------------------- beliefs
    def initial_belief(self) -> HybridBelief:
        return _public(_prior_components(self.model), self.model.bias_prior_var)

    def update(self, belief: HybridBelief, action: str, y: float) -> HybridBelief:
        """The belief after the reading ``y`` of ``action``, with its components merged."""
        self._check(belief, action)
        if not _finite(y):
            raise ValueError("a reading must be a finite real number")
        comps, _density, var = self._after(_private(belief), belief.bias_var, action, float(y))
        return _public(comps, var)

    def terminal_loss(self, belief: HybridBelief) -> float:
        self._check(belief)
        return self._loss(_private(belief))

    # -------------------------------------------------------------------------------- planning
    def solve(self, belief: HybridBelief | None = None, horizon: int = 2) -> Decision:
        """Smallest expected loss with at most ``horizon`` more readings, and what to do first."""
        belief = self._start(belief, horizon)
        return self._solve(_private(belief), belief.bias_var, horizon)

    def action_values(self, belief: HybridBelief | None = None, horizon: int = 2) -> dict[str, float]:
        """Value of every option (STOP, or an action followed by the best continuation)."""
        belief = self._start(belief, horizon)
        comps, var = _private(belief), belief.bias_var
        out = {STOP: self._loss(comps)}
        if horizon > 0:
            out |= {a: self._action_value(comps, var, a, horizon) for a in self._steps}
        return out

    def lookahead_policy(self, depth: int) -> HybridPolicy:
        """Choose as if at most ``depth`` readings were left, then look again (``depth=1``: the greedy rule)."""
        if type(depth) is not int or not 1 <= depth <= MAX_HYBRID_HORIZON:
            raise ValueError(f"depth must be an integer in 1..{MAX_HYBRID_HORIZON}")

        def choose(belief: HybridBelief, remaining: int) -> str:
            return self._solve(_private(belief), belief.bias_var, min(depth, remaining)).action

        return choose

    def evaluate(self, policy: HybridPolicy, horizon: int, belief: HybridBelief | None = None) -> PolicyStats:
        """Expected value, readings, energy and terminal loss of ``policy(belief, remaining)``."""
        belief = self._start(belief, horizon)

        def run(comps: dict[_Key, float], var: float, left: int) -> tuple[float, float, float, float]:
            name = policy(_public(comps, var), left) if left > 0 else STOP
            if name == STOP:
                loss = self._loss(comps)
                return loss, 0.0, 0.0, loss
            action = self.model.action(name)
            parts = [(1.0, (self._costs[name], 1.0, action.energy, 0.0))]
            after = self._kalman(var, name)[2]
            for y, weight in self._nodes(comps, var, name):
                post, density, _var = self._after(comps, var, name, y)
                parts.append((weight * density, run(post, after, left - 1)))
            return tuple(fsum(p * v[k] for p, v in parts) for k in range(4))  # type: ignore[return-value]

        return PolicyStats(*run(_private(belief), belief.bias_var, horizon))

    def fixed_plan_value(self, sequence: Sequence[str], belief: HybridBelief | None = None) -> float:
        """Expected loss and energy of carrying out ``sequence`` whatever the readings say."""
        names = tuple(sequence)
        belief = self._start(belief, len(names))
        for name in names:
            self._check(belief, name)

        def run(comps: dict[_Key, float], var: float, k: int) -> float:
            if k == len(names):
                return self._loss(comps)
            if k == len(names) - 1:
                return self._costs[names[k]] + self._loss_after(comps, var, names[k])
            after = self._kalman(var, names[k])[2]
            parts = [self._costs[names[k]]]
            for y, weight in self._nodes(comps, var, names[k]):
                post, density, _var = self._after(comps, var, names[k], y)
                parts.append(weight * density * run(post, after, k + 1))
            return fsum(parts)

        return run(_private(belief), belief.bias_var, 0)

    def best_fixed_plan(self, horizon: int, belief: HybridBelief | None = None) -> tuple[float, tuple[str, ...]]:
        """Best sequence of at most ``horizon`` readings (the shorter one on ties)."""
        belief = self._start(belief, horizon)
        best = self._loss(_private(belief)), ()
        for n in range(1, horizon + 1):
            for sequence in product(self._steps, repeat=n):
                value = self.fixed_plan_value(sequence, belief)
                if value < best[0] - TIE_TOL:
                    best = value, sequence
        return best

    # -------------------------------------------------------------------------------- internals
    def _check(self, belief: HybridBelief, action: str | None = None) -> None:
        if type(belief) is not HybridBelief:
            raise ValueError("belief must be a HybridBelief")
        if action is not None and action not in self._steps:
            raise ValueError(f"unknown action {action!r}")

    def _start(self, belief: HybridBelief | None, horizon: int) -> HybridBelief:
        if type(horizon) is not int or not 0 <= horizon <= MAX_HYBRID_HORIZON:
            raise ValueError(f"horizon must be an integer in 0..{MAX_HYBRID_HORIZON}")
        belief = self.initial_belief() if belief is None else belief
        self._check(belief)
        return belief

    def _kalman(self, var: float, action: str) -> tuple[float, float, float]:
        return _kalman(var, self.model.bias_ar, self.model.bias_drift_var, self._steps[action][2])

    def _after(
        self, comps: dict[_Key, float], var: float, action: str, y: float
    ) -> tuple[dict[_Key, float], float, float]:
        """Merged components after the reading, its density, and the new variance."""
        s, gain, after = self._kalman(var, action)
        post, log_density, _pit = _expand(comps, self._steps[action], y, self.model.bias_ar, s, gain)
        reach = self.width * sqrt(after)
        if reach > 0.0 and len(post) > 2:
            post = _merge(post, reach)
        return post, exp(log_density), after

    def _nodes(self, comps: dict[_Key, float], var: float, action: str) -> list[tuple[float, float]]:
        """Readings of the trapezoidal rule and their common weight."""
        s = self._kalman(var, action)[0]
        h, reach, rho = self.step * sqrt(s), TAIL * sqrt(s), self.model.bias_ar
        means = [rho * m for _x0, _x, m in comps]
        first = min(means) - reach
        last = max(means) + (0.0 if self._steps[action][3] else 1.0) + reach
        if not last - first <= MAX_NODES * h:
            raise ValueError(
                f"the noise of {action!r} (standard deviation {sqrt(s):.3g} of the reading) needs more than "
                f"{MAX_NODES} grid points at step {self.step}; use a larger step"
            )
        low, high = floor(first / h), ceil(last / h)
        return [(j * h, h) for j in range(low, high + 1)]

    def _loss(self, comps: dict[_Key, float]) -> float:
        p = [fsum(w for (x0, x, _m), w in comps.items() if (x0, x) == line) for line in _LINES]
        return self._loss_of(*p)

    def _loss_of(self, p00: float, p01: float, p10: float, p11: float) -> float:
        """Loss times mass of an unnormalised belief with these masses of ``(x0, x)``."""
        mass = p00 + p01 + p10 + p11
        if mass <= 0.0:
            return 0.0
        o = self.objective
        written = (p10 + p11) * (p00 + p01) / mass
        now = (p01 + p11) * (p00 + p10) / mass
        return o.alpha * written + (1.0 - o.alpha) * now + o.retention_weight * (p01 + p10)

    def _loss_after(self, comps: dict[_Key, float], var: float, action: str) -> float:
        """``integral p(y) L(belief after y) dy`` for a last reading: no component is formed or merged."""
        p01, p10, _noise, is_ref = self._steps[action]
        s = self._kalman(var, action)[0]
        h, rho = self.step * sqrt(s), self.model.bias_ar
        reach = TAIL * sqrt(s)
        scale = self.step / sqrt(2.0 * pi)  # h times the normalising constant of N(., s)
        mass: dict[int, list[float]] = {}
        for (x0, x, m), w in comps.items():
            for new, chance in ((0, 1.0 - p01), (1, p01)) if x == 0 else ((0, p10), (1, 1.0 - p10)):
                centre = rho * m + (0.0 if is_ref else new)
                share, line = w * chance * scale, 2 * x0 + new
                if share == 0.0:
                    continue
                for j in range(ceil((centre - reach) / h), floor((centre + reach) / h) + 1):
                    z = j * h - centre
                    cell = mass.get(j)
                    if cell is None:
                        cell = mass[j] = [0.0, 0.0, 0.0, 0.0]
                    cell[line] += share * exp(-0.5 * z * z / s)
        return fsum(self._loss_of(*cell) for cell in mass.values())

    def _action_value(self, comps: dict[_Key, float], var: float, action: str, horizon: int) -> float:
        cost = self._costs[action]
        if horizon == 1:
            return cost + self._loss_after(comps, var, action)
        after = self._kalman(var, action)[2]
        parts = [cost]
        for y, weight in self._nodes(comps, var, action):
            post, density, _var = self._after(comps, var, action, y)
            parts.append(weight * density * self._solve(post, after, horizon - 1).value)
        return fsum(parts)

    def _solve(self, comps: dict[_Key, float], var: float, horizon: int) -> Decision:
        loss = self._loss(comps)
        if horizon == 0 or loss <= min(self._costs.values()):  # no reading can pay for itself
            return Decision(loss, STOP)
        options = [(loss, STOP)]
        options += [(self._action_value(comps, var, a, horizon), a) for a in self._steps]
        return _pick(options)


def _private(belief: HybridBelief) -> dict[_Key, float]:
    out: dict[_Key, float] = {}
    for x0, x, m, w in belief.components:
        if w > 0.0:
            out[x0, x, m] = out.get((x0, x, m), 0.0) + w
    return out


def _public(comps: dict[_Key, float], var: float) -> HybridBelief:
    return HybridBelief(tuple((x0, x, m, w) for (x0, x, m), w in comps.items()), var)
