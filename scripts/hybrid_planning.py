"""When to read, with what, and when to stop, in the hybrid model (R43): exact small-horizon figures.

No random number and no prediction: a deterministic dynamic programme
(``src/atomic_information_lab/hybrid_plan.py``) on a grid of models, the default model with

* the prior variance of the sensor offset at 1/64, 1/16, 1/4 (default), 1, 4 and 16, and
* the noise variance of every action at one half, one and two times its default.

For at most one, two and three readings and per model:

``optimal``  the best rule that may look at every reading (and stop after it),
``greedy``   the rule that compares stopping with one more reading, again and again,
``two_step`` the rule that looks at most two readings ahead, again and again,
``fixed``    the best sequence fixed in advance, whatever the readings say.

``adaptivity`` is the share of the fixed plan's loss that looking at the data saves; ``price_of_greed`` and
``price_of_two_steps`` are what the two short-sighted rules lose relative to the optimum. Every value is
computed on two grids; the finer one is reported and ``check`` is the largest relative difference to the
coarser one.

    python scripts/hybrid_planning.py --jobs 4          writes docs/HYBRID_PLANNING_RESULTS.json
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_journal import write_atomic  # noqa: E402

from atomic_information_lab.hybrid import DEFAULT_HYBRID_MODEL, HybridModel  # noqa: E402
from atomic_information_lab.hybrid_plan import HYBRID_PLAN_SCOPE, HybridPlanner  # noqa: E402

SCHEMA = "ail-hybrid-planning-v1"
RESULTS = ROOT / "docs" / "HYBRID_PLANNING_RESULTS.json"
OFFSET_VARIANCES = (1 / 64, 1 / 16, 1 / 4, 1.0, 4.0, 16.0)
NOISE_FACTORS = (0.5, 1.0, 2.0)
HORIZONS = (1, 2, 3)
GRIDS = {"coarse": {"step": 0.5, "width": 1.0}, "fine": {"step": 0.25, "width": 0.5}}


def model_of(offset_variance: float, noise_factor: float) -> HybridModel:
    actions = tuple(replace(a, noise_var=a.noise_var * noise_factor) for a in DEFAULT_HYBRID_MODEL.actions)
    return replace(DEFAULT_HYBRID_MODEL, bias_prior_var=offset_variance, actions=actions)


def figures(model: HybridModel, horizon: int, grid: dict) -> dict:
    p = HybridPlanner(model, **grid)
    best = p.solve(horizon=horizon)
    greedy = p.evaluate(p.lookahead_policy(1), horizon)
    two_step = p.evaluate(p.lookahead_policy(2), horizon)
    fixed, sequence = p.best_fixed_plan(horizon)
    return {
        "optimal": best.value,
        "first_action": best.action,
        "greedy": greedy.value,
        "greedy_first_action": p.solve(horizon=1).action,
        "greedy_readings": greedy.expected_steps,
        "two_step": two_step.value,
        "two_step_readings": two_step.expected_steps,
        "fixed": fixed,
        "fixed_plan": list(sequence),
    }


def _work(job) -> dict:
    offset_variance, noise_factor, horizon, name = job
    return figures(model_of(offset_variance, noise_factor), horizon, GRIDS[name])


VALUES = ("optimal", "greedy", "two_step", "fixed")


def cell(offset_variance: float, noise_factor: float, horizon: int, coarse: dict, fine: dict) -> dict:
    return {
        "offset_variance": offset_variance,
        "noise_factor": noise_factor,
        "horizon": horizon,
        **fine,
        "adaptivity": 1.0 - fine["optimal"] / fine["fixed"],
        "price_of_greed": fine["greedy"] / fine["optimal"] - 1.0,
        "price_of_two_steps": fine["two_step"] / fine["optimal"] - 1.0,
        "check": max(abs(coarse[k] / fine[k] - 1.0) for k in VALUES),
        "same_choices": all(coarse[k] == fine[k] for k in ("first_action", "greedy_first_action", "fixed_plan")),
    }


def run(jobs: int = 1, horizons=HORIZONS) -> dict:
    grid = [(v, f, h) for h in reversed(horizons) for v in OFFSET_VARIANCES for f in NOISE_FACTORS]
    work = [(*g, name) for name in ("fine", "coarse") for g in grid]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            done = dict(zip(work, pool.map(_work, work, chunksize=1), strict=True))
    else:
        done = {job: _work(job) for job in work}
    cells = [cell(*g, done[*g, "coarse"], done[*g, "fine"]) for g in sorted(grid, key=lambda g: (g[2], g[0], g[1]))]
    return {
        "schema": SCHEMA,
        "status": "deterministic; no prediction was registered",
        "scope": HYBRID_PLAN_SCOPE,
        "loss_without_reading": 0.25,
        "grids": GRIDS,
        "largest_check": max(c["check"] for c in cells),
        "cells": cells,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args(argv)
    write_atomic(RESULTS, json.dumps(run(args.jobs), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
