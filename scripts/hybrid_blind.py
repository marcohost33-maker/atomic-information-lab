"""Runner for the pre-registered R38 campaigns (docs/HYBRID_BLIND_PROTOCOL.md): a blind follow-up of R37.

R37 confirmed sixteen predictions on one parameter set and one plan per campaign, and none of
them was blind. This runner

* draws twelve parameter sets with their plans by a fixed rule from the registered seed and runs
  the filters on them for the first time in the registered run (campaigns D, E, F), and
* puts two questions that R37 left open on its own setting under sharper rules (G1, G2).

Modes
-----
(no option)          the registered run; writes docs/HYBRID_BLIND_RESULTS.json
``--stdout``         the same, printed instead of written
``--replay-r37``     plumbing check on figures that are already public: the per-session functions
                     of this runner, fed with the random streams of R37, must reproduce stored
                     figures of docs/HYBRID_RESULTS.json; prints one PASS/FAIL line per figure
``--structure-only`` dry run on *pilot* settings (another seed, scaled-down session counts) that
                     prints whether the output is complete and finite -- never a figure or a
                     verdict; ``--scale`` and ``--base-seed`` are accepted only in this mode
``--settings``       print the drawn settings and their digest (no filter is run)

Sessions are independent and every random stream is derived from the base seed with
``stream_seed``, so ``--jobs`` only changes the wall-clock time, never a number.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import ceil, exp, fsum, isfinite, sqrt
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from atomic_information_lab.hybrid import (  # noqa: E402
    DEFAULT_HYBRID_MODEL,
    FILTER_KINDS,
    PARTICLE_SCOPE,
    HybridModel,
    exact_filter,
    fixed_lag_initial,
    particle_filter,
    simulate_session,
)
from atomic_information_lab.paired import (  # noqa: E402
    holm,
    mean_interval,
    paired_difference,
    predictive_check,
    ratio_of_means,
    stream_seed,
)

SCHEMA = "ail-hybrid-blind-v1"
STATUS = "pre-registered; campaigns D, E, F blind (settings never run before), G1, G2 not blind"
BASE_SEED = 3820261207  # round 38, 2026-12-07; never used before this run
PILOT_SEED = 900038  # structure-only dry run; draws other settings
R37_SEED = 20261207  # only for --replay-r37
RESULTS = ROOT / "docs" / "HYBRID_BLIND_RESULTS.json"
PROTOCOL = ROOT / "docs" / "HYBRID_BLIND_PROTOCOL.md"

# ---------------------------------------------------------------------------------------------
# settings: twelve parameter sets with plans, drawn by a fixed rule
# ---------------------------------------------------------------------------------------------

N_SETTINGS = 12
N_ANCHORED = 8  # settings 0..7: plans with reference readings; 8..11: plans without any
DEFAULT = DEFAULT_HYBRID_MODEL
RANGES = {  # (low, high, scale); centred on the R37 defaults
    "k01": (DEFAULT.k01 / 3.0, DEFAULT.k01 * 3.0, "log"),
    "k10": (DEFAULT.k10 / 3.0, DEFAULT.k10 * 3.0, "log"),
    "prior_one": (0.2, 0.8, "linear"),
    "bias_prior_var": (DEFAULT.bias_prior_var / 4.0, DEFAULT.bias_prior_var * 4.0, "log"),
    "bias_drift_var": (DEFAULT.bias_drift_var / 10.0, DEFAULT.bias_drift_var * 10.0, "log"),
    "noise_factor": (0.25, 4.0, "log"),
}
AR_RANGE = (0.9, 1.0)  # with probability one half; otherwise the random walk (bias_ar = 1)
SHORT_READINGS = 10
SHORT_MIN_TARGET = 5
CYCLE_READINGS = 4
CYCLE_MIN_TARGET = 2
LONG_REPEAT = 50  # 200 readings
VERY_LONG_REPEAT = 500  # 2000 readings
LAG_DECAY = 3.0  # the lag is the number of readings after which exp(-decay) of the bit's memory is left
MAX_LAG = 100


def _round(value: float) -> float:
    """Four significant digits: removes the last-bit differences of ``pow`` between platforms."""
    return float(f"{value:.4g}")


def _draw(u: float, low: float, high: float, scale: str) -> float:
    return _round(low * (high / low) ** u if scale == "log" else low + (high - low) * u)


def _action(u: float, anchored: bool) -> str:
    if anchored:
        return "fast" if u < 0.4 else ("precise" if u < 0.7 else "reference")
    return "fast" if u < 0.6 else "precise"


def _plan(rng: random.Random, length: int, min_target: int, anchored: bool) -> list[str]:
    """Drawn again until it has ``min_target`` target readings and, if anchored, a reference reading."""
    while True:
        plan = [_action(rng.random(), anchored) for _ in range(length)]
        targets = sum(name != "reference" for name in plan)
        if targets >= min_target and (targets < length) == anchored:
            return plan


def lag_of(k01: float, k10: float, cycle: list[str]) -> int:
    """Readings after which ``exp(-LAG_DECAY)`` of the bit's correlation with its start is left."""
    backaction = fsum(DEFAULT.action(name).backaction for name in cycle) / len(cycle)
    return min(MAX_LAG, ceil(LAG_DECAY / ((k01 + k10) * backaction)))


def draw_setting(base: int, index: int) -> dict:
    """Setting ``index`` of the run with base seed ``base`` (a fixed number of draws, in this order)."""
    rng = random.Random(stream_seed(base, 0, index))
    st = {"index": index, "anchored": index < N_ANCHORED}
    for name in ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var"):
        st[name] = _draw(rng.random(), *RANGES[name])
    walk, ar = rng.random() < 0.5, _draw(rng.random(), *AR_RANGE, "linear")
    st["bias_ar"] = 1.0 if walk else ar
    st["noise_factor"] = _draw(rng.random(), *RANGES["noise_factor"])
    st["short_plan"] = _plan(rng, SHORT_READINGS, SHORT_MIN_TARGET, st["anchored"])
    st["long_cycle"] = _plan(rng, CYCLE_READINGS, CYCLE_MIN_TARGET, st["anchored"])
    st["lag"] = lag_of(st["k01"], st["k10"], st["long_cycle"])
    return st


def draw_settings(base: int = BASE_SEED) -> list[dict]:
    return [draw_setting(base, i) for i in range(N_SETTINGS)]


def settings_digest(settings: list[dict]) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def model_of(st: dict) -> HybridModel:
    actions = tuple(replace(a, noise_var=a.noise_var * st["noise_factor"]) for a in DEFAULT.actions)
    return HybridModel(
        k01=st["k01"],
        k10=st["k10"],
        prior_one=st["prior_one"],
        bias_prior_var=st["bias_prior_var"],
        bias_drift_var=st["bias_drift_var"],
        bias_ar=st["bias_ar"],
        actions=actions,
    )


# ---------------------------------------------------------------------------------------------
# campaign constants
# ---------------------------------------------------------------------------------------------

SESSIONS = {"D": 2000, "E": 400, "E_subset": 40, "F": 500, "G1": 400, "G2": 8000}
MINIMUM = {"D": 30, "E": 30, "E_subset": 2, "F": 30, "G1": 30, "G2": 30}
CHUNK = {"D": 500, "E": 120, "F": 125, "G1": 20, "G2": 1000}
D_CELLS = tuple((kind, n) for n in (16, 64) for kind in FILTER_KINDS)
E_CELLS = (("discrete", 16), ("discrete", 64), ("optimal", 256), ("bootstrap", 256))
E_REFERENCE = ("discrete", 1024)
E_EXTRA = (("optimal", 4096), ("discrete", 4096))  # first E_subset sessions of every setting only
E_PAIRS = (("optimal-256", "discrete-64"), ("bootstrap-256", "discrete-64"))
F_CELLS = (("discrete", 16), ("discrete", 64))
G1_CELL = ("discrete", 64)
G1_REFERENCE = ("discrete", 1024)
G1_BLOCK = 200
G1_LAG = 16
R37_SHORT_PLAN = ("fast", "fast", "precise", "reference", "fast", "fast", "precise", "reference", "fast", "fast")
R37_CYCLE = ("fast", "fast", "precise", "reference")
G2_CELLS = tuple((kind, n) for kind in ("optimal", "bootstrap") for n in (64, 256, 1024))
LEVEL = 0.05
FAMILY_LEVEL = 0.01  # family-wise level of the two-sided z limits of H19 and H20
MIN_POSITIVE = 10  # of twelve settings (H17, H21)
MIN_FACTOR_SETTINGS = 9  # of twelve settings (H18)
FACTOR = 10.0
POOLED_Z = 3.0
CROSS_FAMILY_FACTOR = 6.0
LOGLIK_MEAN_LIMIT = 0.1
LOGLIK_SD_LIMIT = 0.5
SETTLE_LIMIT = 0.01
GROWTH_LIMIT = 2.0
RATE_FACTOR = 4.0  # MSE(N) / MSE(4 N) under the Monte Carlo rate


def _label(cell) -> str:
    return f"{cell[0]}-{cell[1]}"


def _mean(values) -> float:
    return fsum(values) / len(values)


def _sd(values) -> float:
    m = _mean(values)
    return sqrt(fsum((v - m) ** 2 for v in values) / (len(values) - 1))


def _verdict(ok: bool) -> str:
    return "CONFIRMED" if ok else "REFUTED"


def _paired(a, b) -> dict:
    d = paired_difference(a, b)
    return {"difference": d.difference, "std_error": d.std_error, "low": d.low, "high": d.high, "p_value": d.p_value}


def _z_of_mean(values, centre: float = 0.0) -> dict:
    """Mean with its distance from ``centre`` in standard errors (0 when every value equals ``centre``)."""
    iv = mean_interval(values)
    if iv.std_error > 0.0:
        z = (iv.mean - centre) / iv.std_error
    else:
        z = 0.0 if iv.mean == centre else float("inf")
    return {"mean": iv.mean, "std_error": iv.std_error, "z": z}


def _ratio(a, b) -> dict:
    r = ratio_of_means(a, b)
    return {"ratio": r.ratio, "log_std_error": r.log_std_error, "low": r.low, "high": r.high}


def z_limit(tests: int, family_level: float = FAMILY_LEVEL) -> float:
    """Two-sided Bonferroni limit: ``tests`` standard-normal scores exceed it with probability ``family_level``."""
    return NormalDist().inv_cdf(1.0 - family_level / (2.0 * tests))


def rejection_limit(sessions: int, level: float = LEVEL) -> float:
    return level + 3.0 * sqrt(level * (1.0 - level) / sessions)


def holm_counts(tests: dict) -> dict:
    """Holm over all ``tests`` at once; marks each and counts rejected positive and negative differences."""
    names = list(tests)
    for name, r in zip(names, holm([tests[n]["p_value"] for n in names], LEVEL), strict=True):
        tests[name]["holm_rejected"] = r
    return {
        "positive_rejected": sum(t["holm_rejected"] and t["difference"] > 0.0 for t in tests.values()),
        "negative_rejected": sum(t["holm_rejected"] and t["difference"] < 0.0 for t in tests.values()),
    }


def pooled_z(tests) -> float:
    """Sum of the differences of independent settings divided by the standard error of that sum."""
    tests = list(tests)
    se = sqrt(fsum(t["std_error"] ** 2 for t in tests))
    total = fsum(t["difference"] for t in tests)
    if se > 0.0:
        return total / se
    return 0.0 if total == 0.0 else (float("inf") if total > 0.0 else float("-inf"))


# ---------------------------------------------------------------------------------------------
# what is kept of one session
# ---------------------------------------------------------------------------------------------


def short_session(model, plan, cells, session_seed: int, filter_seeds) -> dict:
    """One session of a short plan: every cell against the exact filter at the last reading.

    Per cell: squared error of ``P(x = 1)``, squared error of ``P(x0 = 1)``, ratio of the
    likelihood estimate to the exact likelihood, and the identity gaps
    ``(X - q)^2 - (X - p)^2 - (p - q)^2`` for the current and for the written bit.
    """
    s = simulate_session(model, plan, session_seed)
    exact = exact_filter(model, plan, s.readings)
    p, p0, x, x0 = exact.current[-1], exact.initial[-1], s.states[-1], s.initial
    row = {"components": float(exact.components[-1])}
    for cell, seed in zip(cells, filter_seeds, strict=True):
        t = particle_filter(model, plan, s.readings, particles=cell[1], kind=cell[0], seed=seed)
        q, q0 = t.current[-1], t.initial[-1]
        row[_label(cell)] = {
            "sq_current": (p - q) ** 2,
            "sq_initial": (p0 - q0) ** 2,
            "ratio": exp(t.log_likelihood[-1] - exact.log_likelihood[-1]),
            "gap_current": (x - q) ** 2 - (x - p) ** 2 - (p - q) ** 2,
            "gap_initial": (x0 - q0) ** 2 - (x0 - p0) ** 2 - (p0 - q0) ** 2,
        }
    return row


def long_session(
    model,
    plan,
    cells,
    reference,
    lag: int,
    session_seed: int,
    filter_seeds,
    reference_seed: int,
    extra=(),
    extra_seeds=(),
    block: int | None = None,
) -> dict:
    """One session of a long plan: every cell against the truth and against a reference filter.

    ``extra`` cells are only compared with the reference (mean squared difference of
    ``P(x = 1)`` over all readings). With ``block`` the squared error is also kept per block.
    """
    n = len(plan)
    quarter = n // 4
    s = simulate_session(model, plan, session_seed)
    t0 = time.perf_counter()
    ref = particle_filter(model, plan, s.readings, particles=reference[1], kind=reference[0], seed=reference_seed)
    ref_seconds = time.perf_counter() - t0
    row = {
        "reference": {
            "brier": _mean([(x - p) ** 2 for x, p in zip(s.states, ref.current, strict=True)]),
            "entropy": _mean([p * (1.0 - p) for p in ref.current]),
            "settle": abs(fixed_lag_initial(ref, lag) - ref.initial[-1]),
            "reject": float(predictive_check(ref.pit, LEVEL).reject),
            "seconds": ref_seconds,
        }
    }
    for cell, seed in zip(cells, filter_seeds, strict=True):
        t0 = time.perf_counter()
        t = particle_filter(model, plan, s.readings, particles=cell[1], kind=cell[0], seed=seed)
        seconds = time.perf_counter() - t0
        sq = [(a - b) ** 2 for a, b in zip(t.current, ref.current, strict=True)]
        lagged = fixed_lag_initial(t, lag)
        out = {
            "brier": _mean([(x - q) ** 2 for x, q in zip(s.states, t.current, strict=True)]),
            "sq": _mean(sq),
            "sq_q1": _mean(sq[:quarter]),
            "sq_q4": _mean(sq[3 * quarter :]),
            "loglik_error": t.log_likelihood[-1] - ref.log_likelihood[-1],
            "reject": float(predictive_check(t.pit, LEVEL).reject),
            "brier_initial_last": (s.initial - t.initial[-1]) ** 2,
            "brier_initial_lag": (s.initial - lagged) ** 2,
            "sq_initial_last": (ref.initial[-1] - t.initial[-1]) ** 2,
            "sq_initial_lag": (ref.initial[-1] - lagged) ** 2,
            "collapsed": 1.0 if t.initial[-1] in (0.0, 1.0) else 0.0,
            "seconds": seconds,
        }
        if block is not None:
            out["sq_blocks"] = [_mean(sq[j : j + block]) for j in range(0, n, block)]
        row[_label(cell)] = out
    for cell, seed in zip(extra, extra_seeds, strict=True):
        t = particle_filter(model, plan, s.readings, particles=cell[1], kind=cell[0], seed=seed)
        row["extra-" + _label(cell)] = _mean([(a - b) ** 2 for a, b in zip(t.current, ref.current, strict=True)])
    return row


def lag_session(model, plan, cells, lag: int, session_seed: int, filter_seeds) -> dict:
    """One session of a very long plan: the written bit, ancestry estimate against fixed-lag estimate."""
    s = simulate_session(model, plan, session_seed)
    row = {}
    for cell, seed in zip(cells, filter_seeds, strict=True):
        t = particle_filter(model, plan, s.readings, particles=cell[1], kind=cell[0], seed=seed)
        row[_label(cell)] = {
            "brier_initial_last": (s.initial - t.initial[-1]) ** 2,
            "brier_initial_lag": (s.initial - fixed_lag_initial(t, lag)) ** 2,
            "collapsed": 1.0 if t.initial[-1] in (0.0, 1.0) else 0.0,
        }
    return row


# ---------------------------------------------------------------------------------------------
# work units (campaign, setting, sessions start..stop); streams (base, campaign, setting, ...)
# ---------------------------------------------------------------------------------------------


def _work(job) -> tuple:
    campaign, index, start, stop, base, st, subset = job
    t0 = time.perf_counter()
    rows = []
    if campaign == "D":
        model, plan = model_of(st), st["short_plan"]
        for i in range(start, stop):
            seeds = [stream_seed(base, 1, index, 1000 + k, i) for k in range(len(D_CELLS))]
            rows.append(short_session(model, plan, D_CELLS, stream_seed(base, 1, index, i), seeds))
    elif campaign == "E":
        model, plan = model_of(st), st["long_cycle"] * LONG_REPEAT
        for i in range(start, stop):
            seeds = [stream_seed(base, 2, index, 1000 + k, i) for k in range(len(E_CELLS))]
            extra = E_EXTRA if i < subset else ()
            extra_seeds = [stream_seed(base, 2, index, 2000 + k, i) for k in range(len(extra))]
            rows.append(
                long_session(
                    model,
                    plan,
                    E_CELLS,
                    E_REFERENCE,
                    st["lag"],
                    stream_seed(base, 2, index, i),
                    seeds,
                    stream_seed(base, 2, index, 999, i),
                    extra,
                    extra_seeds,
                )
            )
    elif campaign == "F":
        model, plan = model_of(st), st["long_cycle"] * VERY_LONG_REPEAT
        for i in range(start, stop):
            seeds = [stream_seed(base, 3, index, 1000 + k, i) for k in range(len(F_CELLS))]
            rows.append(lag_session(model, plan, F_CELLS, st["lag"], stream_seed(base, 3, index, i), seeds))
    elif campaign == "G1":
        plan = R37_CYCLE * VERY_LONG_REPEAT
        for i in range(start, stop):
            rows.append(
                long_session(
                    DEFAULT,
                    plan,
                    (G1_CELL,),
                    G1_REFERENCE,
                    G1_LAG,
                    stream_seed(base, 4, i),
                    [stream_seed(base, 4, 1000, i)],
                    stream_seed(base, 4, 999, i),
                    block=G1_BLOCK,
                )
            )
    elif campaign == "G2":
        for i in range(start, stop):
            seeds = [stream_seed(base, 5, 1000 + k, i) for k in range(len(G2_CELLS))]
            rows.append(short_session(DEFAULT, R37_SHORT_PLAN, G2_CELLS, stream_seed(base, 5, i), seeds))
    else:
        raise ValueError(f"unknown campaign {campaign!r}")
    return campaign, index, start, rows, time.perf_counter() - t0


def _jobs(counts: dict, settings: list[dict], base: int) -> list[tuple]:
    def chunks(campaign: str, total: int, first: int = 0):
        edges = sorted({0, total, *([first] if 0 < first < total else []), *range(first, total, CHUNK[campaign])})
        return list(zip(edges, edges[1:], strict=False))

    jobs = []
    for start, stop in chunks("G1", counts["G1"]):
        jobs.append(("G1", -1, start, stop, base, None, 0))
    for st in settings:
        for start, stop in chunks("E", counts["E"], counts["E_subset"]):
            jobs.append(("E", st["index"], start, stop, base, st, counts["E_subset"]))
    for st in settings:
        if st["anchored"]:
            for start, stop in chunks("F", counts["F"]):
                jobs.append(("F", st["index"], start, stop, base, st, 0))
    for st in settings:
        for start, stop in chunks("D", counts["D"]):
            jobs.append(("D", st["index"], start, stop, base, st, 0))
    for start, stop in chunks("G2", counts["G2"]):
        jobs.append(("G2", -1, start, stop, base, None, 0))
    return jobs


def _collect(done) -> tuple[dict, dict]:
    """Rows per (campaign, setting) in session order, and the summed seconds per campaign."""
    parts: dict = {}
    seconds: dict = {}
    for campaign, index, start, rows, secs in done:
        parts.setdefault((campaign, index), []).append((start, rows))
        seconds[campaign] = seconds.get(campaign, 0.0) + secs
    rows = {
        key: [r for _start, chunk in sorted(value, key=lambda c: c[0]) for r in chunk] for key, value in parts.items()
    }
    return rows, seconds


# ---------------------------------------------------------------------------------------------
# aggregation and decision rules
# ---------------------------------------------------------------------------------------------


def _col(rows, cell: str, key: str) -> list[float]:
    return [r[cell][key] for r in rows]


def aggregate_d(rows) -> dict:
    labels = [_label(c) for c in D_CELLS]
    mse = {c: _mean(_col(rows, c, "sq_current")) for c in labels}
    ratios = {c: _col(rows, c, "ratio") for c in labels}
    return {
        "sessions": len(rows),
        "exact_components": _mean([r["components"] for r in rows]),
        "mse_current": mse,
        "mse_initial": {c: _mean(_col(rows, c, "sq_initial")) for c in labels},
        "optimal_minus_discrete_16": _paired(
            _col(rows, "optimal-16", "sq_current"), _col(rows, "discrete-16", "sq_current")
        ),
        "bootstrap_minus_optimal_16": _paired(
            _col(rows, "bootstrap-16", "sq_current"), _col(rows, "optimal-16", "sq_current")
        ),
        "factor_optimal_over_discrete_16": (
            mse["optimal-16"] / mse["discrete-16"] if mse["discrete-16"] > 0.0 else None
        ),
        "likelihood_ratio": {c: {**_z_of_mean(ratios[c], 1.0), "sd": _sd(ratios[c])} for c in labels},
        "identity_gap_current": {c: _z_of_mean(_col(rows, c, "gap_current")) for c in labels},
        "identity_gap_initial": {c: _z_of_mean(_col(rows, c, "gap_initial")) for c in labels},
    }


def aggregate_e(rows, subset: int) -> dict:
    labels = [_label(c) for c in E_CELLS]
    ref = [r["reference"] for r in rows]
    cells = {}
    for c in labels:
        errors = _col(rows, c, "loglik_error")
        cells[c] = {
            "mse_current": _mean(_col(rows, c, "sq")),
            "mse_current_first_quarter": _mean(_col(rows, c, "sq_q1")),
            "mse_current_last_quarter": _mean(_col(rows, c, "sq_q4")),
            "brier_current": _mean(_col(rows, c, "brier")),
            "loglik_error_mean": _mean(errors),
            "loglik_error_sd": _sd(errors),
            "check_rejection_rate": _mean(_col(rows, c, "reject")),
            "initial_collapsed_share": _mean(_col(rows, c, "collapsed")),
            "mse_initial_last": _mean(_col(rows, c, "sq_initial_last")),
            "mse_initial_lag": _mean(_col(rows, c, "sq_initial_lag")),
            "brier_initial_last_minus_lag": _paired(
                _col(rows, c, "brier_initial_last"), _col(rows, c, "brier_initial_lag")
            ),
            "seconds_per_session": _mean(_col(rows, c, "seconds")),
        }
    head = rows[:subset]
    return {
        "sessions": len(rows),
        "subset_sessions": len(head),
        "reference": {
            "cell": _label(E_REFERENCE),
            "brier_current": _mean([r["brier"] for r in ref]),
            "expected_brier_current": _mean([r["entropy"] for r in ref]),
            "calibration": _paired([r["brier"] for r in ref], [r["entropy"] for r in ref]),
            "mean_abs_change_after_lag": _mean([r["settle"] for r in ref]),
            "check_rejection_rate": _mean([r["reject"] for r in ref]),
            "seconds_per_session": _mean([r["seconds"] for r in ref]),
        },
        "cells": cells,
        "mse_against_reference": {
            f"{a}-minus-{b}": _paired(_col(rows, a, "sq"), _col(rows, b, "sq")) for a, b in E_PAIRS
        },
        "brier": {f"{a}-minus-{b}": _paired(_col(rows, a, "brier"), _col(rows, b, "brier")) for a, b in E_PAIRS},
        "subset": {
            "mse_optimal_256": _mean(_col(head, "optimal-256", "sq")),
            "mse_discrete_64": _mean(_col(head, "discrete-64", "sq")),
            **{"mse_" + _label(c).replace("-", "_"): _mean([r["extra-" + _label(c)] for r in head]) for c in E_EXTRA},
        },
    }


def aggregate_f(rows) -> dict:
    out = {"sessions": len(rows)}
    for c in (_label(c) for c in F_CELLS):
        out[c] = {
            "brier_initial_last_minus_lag": _paired(
                _col(rows, c, "brier_initial_last"), _col(rows, c, "brier_initial_lag")
            ),
            "brier_initial_last": _mean(_col(rows, c, "brier_initial_last")),
            "brier_initial_lag": _mean(_col(rows, c, "brier_initial_lag")),
            "initial_collapsed_share": _mean(_col(rows, c, "collapsed")),
        }
    return out


def aggregate_g1(rows) -> dict:
    cell = _label(G1_CELL)
    blocks = [r[cell]["sq_blocks"] for r in rows]
    n_blocks = len(blocks[0])
    half = n_blocks // 2
    early = [_mean(b[1:half]) for b in blocks]  # blocks 2..5: readings 201..1000
    late = [_mean(b[half:]) for b in blocks]  # blocks 6..10: readings 1001..2000
    return {
        "sessions": len(rows),
        "readings": n_blocks * G1_BLOCK,
        "cell": cell,
        "reference": _label(G1_REFERENCE),
        "mse_current_by_block": [_mean([b[j] for b in blocks]) for j in range(n_blocks)],
        "late_over_early": _ratio(late, early),
        "late_minus_early": _paired(late, early),
        "last_block_over_second_block": _ratio([b[-1] for b in blocks], [b[1] for b in blocks]),
        "initial_collapsed_share": _mean(_col(rows, cell, "collapsed")),
        "loglik_error_mean": _mean(_col(rows, cell, "loglik_error")),
        "loglik_error_sd": _sd(_col(rows, cell, "loglik_error")),
    }


def aggregate_g2(rows) -> dict:
    labels = [_label(c) for c in G2_CELLS]
    factors = {}
    for kind in ("optimal", "bootstrap"):
        for a, b in ((64, 256), (256, 1024)):
            factors[f"{kind}-{a}-to-{b}"] = _ratio(
                _col(rows, f"{kind}-{a}", "sq_current"), _col(rows, f"{kind}-{b}", "sq_current")
            )
    return {
        "sessions": len(rows),
        "readings": len(R37_SHORT_PLAN),
        "mse_current": {c: _mean(_col(rows, c, "sq_current")) for c in labels},
        "mse_factors": factors,
    }


def decide(d: list[dict], e: list[dict], f: dict, g1: dict, g2: dict, settings: list[dict]) -> dict:
    """The thirteen verdicts from the aggregated figures (rules of docs/HYBRID_BLIND_PROTOCOL.md)."""
    anchored = [st["index"] for st in settings if st["anchored"]]
    name = "s{:02d}".format

    h17_tests = {name(i): dict(d[i]["optimal_minus_discrete_16"]) for i in range(len(d))}
    h17 = holm_counts(h17_tests)
    factors = {name(i): d[i]["factor_optimal_over_discrete_16"] for i in range(len(d))}
    h18 = sum(v is None or v >= FACTOR for v in factors.values())
    cells = [_label(c) for c in D_CELLS]
    lr = {f"{name(i)}/{c}": d[i]["likelihood_ratio"][c]["z"] for i in range(len(d)) for c in cells}
    gaps = {
        f"{name(i)}/{c}/{which}": d[i][f"identity_gap_{which}"][c]["z"]
        for i in range(len(d))
        for c in cells
        for which in ("current", "initial")
    }
    lr_limit, gap_limit = z_limit(len(lr)), z_limit(len(gaps))

    h21_tests = {
        f"{pair}/{name(i)}": dict(e[i]["mse_against_reference"][pair])
        for pair in (f"{a}-minus-{b}" for a, b in E_PAIRS)
        for i in range(len(e))
    }
    h21 = holm_counts(h21_tests)
    h21_by_pair = {
        pair: sum(
            t["holm_rejected"] and t["difference"] > 0.0 for key, t in h21_tests.items() if key.startswith(pair + "/")
        )
        for pair in (f"{a}-minus-{b}" for a, b in E_PAIRS)
    }
    h22 = {
        pair: pooled_z(e[i]["brier"][pair] for i in range(len(e))) for pair in (f"{a}-minus-{b}" for a, b in E_PAIRS)
    }
    large = "mse_" + _label(E_EXTRA[0]).replace("-", "_")  # the sampled filter with many particles
    h23 = {
        name(i): {"mse_optimal_256": e[i]["subset"]["mse_optimal_256"], "mse_optimal_large": e[i]["subset"][large]}
        for i in anchored
    }
    h24 = {
        name(i): {k: e[i]["cells"]["discrete-64"][k] for k in ("loglik_error_mean", "loglik_error_sd")}
        for i in anchored
    }
    h25 = {name(i): e[i]["reference"]["mean_abs_change_after_lag"] for i in anchored}
    h26 = {name(i): e[i]["cells"]["discrete-64"]["check_rejection_rate"] for i in range(len(e))}
    h26_limit = rejection_limit(e[0]["sessions"])

    h27 = {}
    for c in (_label(c) for c in F_CELLS):
        tests = {name(i): dict(f[i][c]["brier_initial_last_minus_lag"]) for i in anchored}
        h27[c] = {"pooled_z": pooled_z(tests.values()), **holm_counts(tests), "tests": tests}

    growth = g1["late_over_early"]
    rate = g2["mse_factors"]["optimal-256-to-1024"]
    return {
        "H17": {
            "verdict": _verdict(h17["positive_rejected"] >= MIN_POSITIVE and h17["negative_rejected"] == 0),
            **h17,
            "tests": h17_tests,
        },
        "H18": {
            "verdict": _verdict(h18 >= MIN_FACTOR_SETTINGS),
            "settings_with_factor_at_least_10": h18,
            "factors": factors,
        },
        "H19": {"verdict": _verdict(all(abs(z) <= lr_limit for z in lr.values())), "limit": lr_limit, "z": lr},
        "H20": {"verdict": _verdict(all(abs(z) <= gap_limit for z in gaps.values())), "limit": gap_limit, "z": gaps},
        "H21": {
            "verdict": _verdict(all(v >= MIN_POSITIVE for v in h21_by_pair.values()) and h21["negative_rejected"] == 0),
            "positive_rejected_by_pair": h21_by_pair,
            "negative_rejected": h21["negative_rejected"],
            "tests": h21_tests,
        },
        "H22": {"verdict": _verdict(all(z >= POOLED_Z for z in h22.values())), "pooled_z": h22},
        "H23": {
            "verdict": _verdict(
                all(CROSS_FAMILY_FACTOR * v["mse_optimal_large"] <= v["mse_optimal_256"] for v in h23.values())
            ),
            "settings": h23,
        },
        "H24": {
            "verdict": _verdict(
                all(
                    abs(v["loglik_error_mean"]) < LOGLIK_MEAN_LIMIT and v["loglik_error_sd"] < LOGLIK_SD_LIMIT
                    for v in h24.values()
                )
            ),
            "settings": h24,
        },
        "H25": {"verdict": _verdict(all(v < SETTLE_LIMIT for v in h25.values())), "mean_abs_change_after_lag": h25},
        "H26": {
            "verdict": _verdict(all(v <= h26_limit for v in h26.values())),
            "limit": h26_limit,
            "rejection_rates": h26,
        },
        "H27": {
            "verdict": _verdict(all(v["pooled_z"] >= POOLED_Z and v["negative_rejected"] == 0 for v in h27.values())),
            "cells": h27,
        },
        "H28": {"verdict": _verdict(growth["high"] < GROWTH_LIMIT), "late_over_early": growth},
        "H29": {"verdict": _verdict(rate["low"] <= RATE_FACTOR <= rate["high"]), "optimal_256_to_1024": rate},
    }


# ---------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(scale: float = 1.0, jobs: int = 1, base: int = BASE_SEED) -> dict:
    counts = {name: max(MINIMUM[name], round(n * scale)) for name, n in SESSIONS.items()}
    counts["E_subset"] = min(counts["E_subset"], counts["E"])
    settings = draw_settings(base)
    work = _jobs(counts, settings, base)
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            done = list(pool.map(_work, work, chunksize=1))
    else:
        done = [_work(job) for job in work]
    rows, seconds = _collect(done)
    d = [aggregate_d(rows[("D", st["index"])]) for st in settings]
    e = [aggregate_e(rows[("E", st["index"])], counts["E_subset"]) for st in settings]
    f = {st["index"]: aggregate_f(rows[("F", st["index"])]) for st in settings if st["anchored"]}
    g1 = aggregate_g1(rows[("G1", -1)])
    g2 = aggregate_g2(rows[("G2", -1)])
    module_dir = ROOT / "src" / "atomic_information_lab"
    return {
        "schema": SCHEMA,
        "status": STATUS,
        "scope": PARTICLE_SCOPE,
        "setting": {
            "base_seed": base,
            "scale": scale,
            "sessions": counts,
            "settings": settings,
            "settings_digest": settings_digest(settings),
            "anchored_settings": N_ANCHORED,
            "readings": {
                "short": SHORT_READINGS,
                "long": CYCLE_READINGS * LONG_REPEAT,
                "very_long": CYCLE_READINGS * VERY_LONG_REPEAT,
            },
            "d_cells": [_label(c) for c in D_CELLS],
            "e_cells": [_label(c) for c in E_CELLS],
            "e_reference": _label(E_REFERENCE),
            "e_extra": [_label(c) for c in E_EXTRA],
            "f_cells": [_label(c) for c in F_CELLS],
            "g1_cell": _label(G1_CELL),
            "g1_reference": _label(G1_REFERENCE),
            "g2_cells": [_label(c) for c in G2_CELLS],
            "level": LEVEL,
        },
        "provenance": {
            "git_head": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
            "sha256_protocol": _sha(PROTOCOL) if PROTOCOL.exists() else "missing",
            "sha256_runner": _sha(Path(__file__)),
            "sha256_hybrid": _sha(module_dir / "hybrid.py"),
            "sha256_paired": _sha(module_dir / "paired.py"),
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "predictions": decide(d, e, f, g1, g2, settings),
        "campaigns": {
            "D": {"settings": d},
            "E": {"settings": e},
            "F": {"settings": {f"s{i:02d}": v for i, v in f.items()}},
            "G1": g1,
            "G2": g2,
        },
        "cpu_seconds_machine_dependent": seconds,
    }


# ---------------------------------------------------------------------------------------------
# plumbing checks that show no new figure
# ---------------------------------------------------------------------------------------------


def _leaves(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _leaves(value, f"{path}/{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _leaves(value, f"{path}/{i}")
    else:
        yield path, node


def structure_report(out: dict) -> dict:
    """What may be seen of a dry run: completeness and finiteness, no figure and no verdict."""
    numbers = [v for _p, v in _leaves(out) if isinstance(v, float)]
    verdicts = [p.get("verdict") for p in out["predictions"].values()]
    return {
        "schema": out["schema"],
        "base_seed": out["setting"]["base_seed"],
        "sessions": out["setting"]["sessions"],
        "settings": len(out["setting"]["settings"]),
        "predictions": sorted(out["predictions"], key=lambda k: int(k[1:])),
        "every_prediction_has_a_verdict": all(v in ("CONFIRMED", "REFUTED") for v in verdicts),
        "numbers": len(numbers),
        "non_finite_numbers": sum(not isfinite(v) for v in numbers),
        "missing_values": sum(v is None for _p, v in _leaves(out)),
        "campaign_sessions": {
            "D": [s["sessions"] for s in out["campaigns"]["D"]["settings"]],
            "E": [s["sessions"] for s in out["campaigns"]["E"]["settings"]],
            "F": [s["sessions"] for s in out["campaigns"]["F"]["settings"].values()],
            "G1": out["campaigns"]["G1"]["sessions"],
            "G2": out["campaigns"]["G2"]["sessions"],
        },
        "cpu_seconds_machine_dependent": out["cpu_seconds_machine_dependent"],
    }


def _replay_a(chunk) -> list:
    start, stop, cells, ks = chunk
    return [
        short_session(
            DEFAULT,
            R37_SHORT_PLAN,
            cells,
            stream_seed(R37_SEED, 1, i),
            [stream_seed(R37_SEED, 1, 1000 + k, i) for k in ks],
        )
        for i in range(start, stop)
    ]


def _replay_b(chunk) -> list:
    start, stop, cells, ks = chunk
    return [
        long_session(
            DEFAULT,
            R37_CYCLE * LONG_REPEAT,
            cells,
            ("discrete", 1024),
            16,
            stream_seed(R37_SEED, 2, i),
            [stream_seed(R37_SEED, 2, 1000 + k, i) for k in ks],
            stream_seed(R37_SEED, 2, 999, i),
        )
        for i in range(start, stop)
    ]


def replay_r37(jobs: int = 1, sessions_b: int | None = None) -> list[tuple[str, float, float]]:
    """``(figure, stored, recomputed)`` for figures of docs/HYBRID_RESULTS.json recomputed with this runner.

    Campaign A: the three cells with 16 particles (all 2000 sessions). Campaign B: discrete-16 and
    discrete-64 against discrete-1024 (all 500 sessions; ``sessions_b`` is for tests of the code
    path only and then compares nothing of campaign B).
    """
    stored = json.loads((ROOT / "docs" / "HYBRID_RESULTS.json").read_text(encoding="utf-8"))
    a_cells = (("bootstrap", 16), ("optimal", 16), ("discrete", 16))  # indices 0, 1, 2 in the R37 runner
    b_cells = (("discrete", 16), ("discrete", 64))  # indices 6, 7 in the R37 runner
    n_a = stored["campaigns"]["A"]["sessions"]
    n_b = stored["campaigns"]["B"]["sessions"] if sessions_b is None else sessions_b
    work_a = [(s, min(n_a, s + 250), a_cells, (0, 1, 2)) for s in range(0, n_a, 250)]
    work_b = [(s, min(n_b, s + 25), b_cells, (6, 7)) for s in range(0, n_b, 25)]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows_b = [r for part in pool.map(_replay_b, work_b, chunksize=1) for r in part]
            rows_a = [r for part in pool.map(_replay_a, work_a, chunksize=1) for r in part]
    else:
        rows_a = [r for part in map(_replay_a, work_a) for r in part]
        rows_b = [r for part in map(_replay_b, work_b) for r in part]
    out = []
    sa, pa = stored["campaigns"]["A"], stored["predictions"]
    for c in (_label(c) for c in a_cells):
        out.append((f"A/mse_current/{c}", sa["mse_current"][c], _mean(_col(rows_a, c, "sq_current"))))
        out.append((f"H3/mean ratio/{c}", pa["H3"]["likelihood_ratio"][c]["mean"], _mean(_col(rows_a, c, "ratio"))))
        out.append((f"H4/mean gap/{c}", pa["H4"]["identity_gap"][c]["mean"], _mean(_col(rows_a, c, "gap_current"))))
    if sessions_b is None:
        sb = stored["campaigns"]["B"]
        out.append(
            (
                "B/reference/brier",
                sb["reference"]["brier_current_all"],
                _mean([r["reference"]["brier"] for r in rows_b]),
            )
        )
        out.append(
            ("H11/settle", pa["H11"]["mean_abs_change_after_lag"], _mean([r["reference"]["settle"] for r in rows_b]))
        )
        for c in (_label(c) for c in b_cells):
            for theirs, mine in (
                ("mse_current_all", "sq"),
                ("mse_current_first_quarter", "sq_q1"),
                ("mse_current_last_quarter", "sq_q4"),
                ("brier_current_all", "brier"),
                ("mse_initial_last", "sq_initial_last"),
                ("mse_initial_lag", "sq_initial_lag"),
                ("initial_collapsed_share", "collapsed"),
                ("loglik_error_mean", "loglik_error"),
            ):
                out.append((f"B/{c}/{theirs}", sb["cells"][c][theirs], _mean(_col(rows_b, c, mine))))
        h10 = _paired(
            _col(rows_b, "discrete-64", "brier_initial_last"), _col(rows_b, "discrete-64", "brier_initial_lag")
        )
        out.append(("H10/difference", pa["H10"]["last_minus_lag"]["difference"], h10["difference"]))
        out.append(("H10/std_error", pa["H10"]["last_minus_lag"]["std_error"], h10["std_error"]))
    return out


def same(stored: float, recomputed: float, rel: float = 1e-9) -> bool:
    return abs(stored - recomputed) <= rel * max(abs(stored), abs(recomputed)) or stored == recomputed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stdout", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="work units to run in parallel (does not change any number)")
    ap.add_argument("--replay-r37", action="store_true")
    ap.add_argument("--structure-only", action="store_true")
    ap.add_argument("--settings", action="store_true")
    ap.add_argument("--scale", type=float, default=None, help="only with --structure-only")
    ap.add_argument("--base-seed", type=int, default=None, help="only with --structure-only")
    args = ap.parse_args(argv)
    if (args.scale is not None or args.base_seed is not None) and not args.structure_only:
        ap.error("--scale and --base-seed are accepted only together with --structure-only")
    if sum((args.replay_r37, args.structure_only, args.settings)) > 1:
        ap.error("--replay-r37, --structure-only and --settings are exclusive")
    if args.settings:
        settings = draw_settings()
        sys.stdout.write(
            json.dumps({"settings": settings, "settings_digest": settings_digest(settings)}, indent=1) + "\n"
        )
        return 0
    if args.replay_r37:
        ok = True
        for figure, stored, recomputed in replay_r37(args.jobs):
            good = same(stored, recomputed)
            ok = ok and good
            print(f"{'PASS' if good else 'FAIL'}  {figure}  stored={stored!r}  recomputed={recomputed!r}")
        return 0 if ok else 1
    if args.structure_only:
        base = PILOT_SEED if args.base_seed is None else args.base_seed
        if base == BASE_SEED:
            ap.error("the registered seed is not available for a dry run")
        out = run(0.05 if args.scale is None else args.scale, args.jobs, base)
        sys.stdout.write(json.dumps(structure_report(out), indent=1) + "\n")
        return 0
    out = json.dumps(run(1.0, args.jobs, BASE_SEED), indent=1) + "\n"
    if args.stdout:
        sys.stdout.write(out)
    else:
        RESULTS.write_text(out, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
