"""Runner for the pre-registered R42 campaign (docs/HYBRID_MERGE_PROTOCOL.md): merging against sampling.

R37 to R41 compared particle filters with each other. This run puts two deterministic opponents on
the same ground, 64 new base settings at six noise levels, sessions of 100 readings:

* ``merged_filter`` (``src/atomic_information_lab/hybrid_merge.py``), at most two components per cell,
* the textbook filter with one Gaussian per pair of bits (``one_gaussian_filter`` below),

and tests again what R41 left open about the self-diagnosis rule. Both become possible with a near-exact
reference for long sessions, ``merged_filter`` with a width of 1/16, whose accuracy the run itself
controls: against a point-mass filter that shares no code or idea with it (``tests/_hybrid_grid.py``, long
sessions) and against the exact filter, which shares everything but the merging (short ones). Every
filter is scored by its mean squared distance to that reference, not by its Brier score against the
simulated bit: same expectation of a difference (R40 protocol), without the noise of the bit.

Campaigns
---------
P  pilot: ``E_32`` and ``E_128`` of every cell on their own random streams, no score
L  long sessions, all filters, scored against the reference
G  control: reference against the point-mass filter, long sessions
X  control: reference against the exact filter, short plans

Modes
-----
``--journal FILE``   the registered run; restartable, writes docs/HYBRID_MERGE_RESULTS.json at the end
``--explore FILE``   the same functions on *pilot* base settings with fewer sessions; writes FILE
``--settings``       print the drawn base settings and the digest of the design (no filter is run)

Every random stream is derived from the base seed with ``stream_seed``; ``--jobs`` and restarts
change the wall-clock time, never a number.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from math import copysign, exp, fsum, log, log2, log10, pi, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in ("src", "scripts", "tests"):
    sys.path.insert(0, str(ROOT / folder))

import hybrid_blind as hb  # noqa: E402
import hybrid_contest as hc  # noqa: E402
import hybrid_transfer as ht  # noqa: E402
from _hybrid_grid import grid_filter  # noqa: E402
from run_journal import run_journalled, write_atomic  # noqa: E402

from atomic_information_lab.hybrid import _steps, exact_filter, particle_filter, simulate_session  # noqa: E402
from atomic_information_lab.hybrid_merge import MERGED_SCOPE, merged_filter  # noqa: E402
from atomic_information_lab.paired import holm, median_interval, sign_test, stream_seed  # noqa: E402

SCHEMA = "ail-hybrid-merge-v1"
STATUS = "pre-registered; base settings never run before"
BASE_SEED = 4220261228  # round 42, 2026-12-28; never used before this run
PILOT_SEED = 900042  # exploration; draws other base settings
RESULTS = ROOT / "docs" / "HYBRID_MERGE_RESULTS.json"
PROTOCOL = ROOT / "docs" / "HYBRID_MERGE_PROTOCOL.md"

# ---------------------------------------------------------------------------------------------
# design and constants (docs/HYBRID_MERGE_PROTOCOL.md)
# ---------------------------------------------------------------------------------------------

LEVELS = hc.LEVELS
N_BASES = hc.N_BASES
READINGS = ht.CYCLE_READINGS * hc.LONG_REPEAT
SESSIONS = {"P": 60, "L": 100, "G": 1, "X": 2}  # per cell
EXPLORE = {"P": 20, "L": 20, "G": 1, "X": 2}
CHUNK = {"P": 60, "L": 10, "G": 1, "X": 2}
CAMPAIGN = {"P": 1, "L": 2, "G": 3, "X": 4}  # part of every stream
PARTICLES = (32, 128)
SAMPLED = (("discrete", 32), ("optimal", 128), ("discrete", 128), ("optimal", 512))
WIDTHS = (2.0, 1.0, 0.5)
REFERENCE_WIDTH = 0.0625
PAIR = {32: ("optimal-128", "discrete-32"), 128: ("optimal-512", "discrete-128")}  # as in R40 and R41
BEST_SAMPLED = ("discrete-128", "optimal-512")  # the opponents of the deterministic filters
ONE = "one-gaussian"

ZONES = {  # name: limits on E_N / N; thresholds 9/16 of R38, 3/8 and 3/4 post hoc from R41
    "low": (0.0, 3 / 8),
    "band": (3 / 8, 9 / 16),
    "middle": (9 / 16, 3 / 4),
    "high": (3 / 4, 4.0),
}
LEVEL = 0.05  # Holm over all sign tests
CONTROL_LEVEL = 0.01  # Holm over the tests of the control
TOLERANCE = 1e-6  # largest admitted difference of the reference to an independent computation
FLOOR = 1e-30  # mean squared differences at the level of rounding
GAIN = 5.0  # H52: lower limit of the median of log10(error ratio)
ORDER = (3.5, 4.5)  # H53: the interval of the median order must lie inside
MIN_CLUSTERS = 10  # non-zero values a sign test needs to reach Holm's first limit 0.05/13
SIGN_TESTS = {  # id: ((test, expected sign), ...); one Holm family
    "H52": (("merged/discrete-128", 1), ("merged/optimal-512", 1)),
    "H54": (("one/discrete-128", 1), ("one/optimal-512", 1)),
    "H55": (("cells/low/32", 1), ("cells/low/128", 1)),
    "H56": (("cells/high/32", -1), ("cells/high/128", -1)),
    "H57": (("cells/band/32", 1),),
    "H58": (
        ("sessions/low/32", 1),
        ("sessions/low/128", 1),
        ("sessions/high/32", -1),
        ("sessions/high/128", -1),
    ),
}
FORECAST = {f"H{i}": 0.5 for i in range(52, 59)}  # placeholders of the draft; set after the exploration


def label_of(width: float) -> str:
    return f"merged-w{width:g}"


def zone_of(share: float) -> str:
    return next(name for name, (low, high) in ZONES.items() if low <= share < high)


# ---------------------------------------------------------------------------------------------
# filters and sessions
# ---------------------------------------------------------------------------------------------


def one_gaussian_filter(model, plan, readings) -> dict:
    """One Gaussian per pair ``(x0, x)``: after every reading the two that meet are moment-matched.

    The filter of Kim (1994, doi:10.1016/0304-4076(94)90036-1; second-order generalised
    pseudo-Bayes) for this model: update every pair, then collapse. Weight, mean and variance are kept,
    nothing else; four components at most. (The interacting multiple model filter of Blom &
    Bar-Shalom 1988, doi:10.1109/9.1299, is related but mixes before the update.)
    """
    _names, steps = _steps(model, plan)
    comps = {
        (0, 0): (1.0 - model.prior_one, 0.0, model.bias_prior_var),
        (1, 1): (model.prior_one, 0.0, model.bias_prior_var),
    }
    rho, out, total_log = model.bias_ar, {"current": [], "initial": [], "log_likelihood": []}, 0.0
    for (p01, p10, noise, is_ref), y in zip(steps, readings, strict=True):
        parts: dict = {}
        for (x0, x), (w, m, p) in comps.items():
            prior = rho * rho * p + model.bias_drift_var
            s = prior + noise
            for new, chance in ((0, 1.0 - p01), (1, p01)) if x == 0 else ((0, p10), (1, 1.0 - p10)):
                r = y - rho * m - (0 if is_ref else new)
                weight = w * chance * exp(-0.5 * r * r / s) / sqrt(2.0 * pi * s)
                parts.setdefault((x0, new), []).append((weight, rho * m + prior / s * r, prior * noise / s))
        evidence = fsum(w for part in parts.values() for w, _m, _p in part)
        total_log += log(evidence)
        comps = {}
        for key, part in parts.items():
            mass = fsum(w for w, _m, _p in part)
            if mass > 0.0:
                mean = fsum(w * m for w, m, _p in part) / mass
                comps[key] = mass / evidence, mean, fsum(w * (p + (m - mean) ** 2) for w, m, p in part) / mass
        out["current"].append(fsum(w for (_x0, x), (w, _m, _p) in comps.items() if x == 1))
        out["initial"].append(fsum(w for (x0, _x), (w, _m, _p) in comps.items() if x0 == 1))
        out["log_likelihood"].append(total_log)
    return out


def _square(a, b) -> float:
    return fsum((x - y) ** 2 for x, y in zip(a, b, strict=True)) / len(a)


def _largest(a, b) -> float:
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def _column(trace, name: str):
    return trace[name] if isinstance(trace, dict) else getattr(trace, name)


def _score(trace, reference, seconds: float) -> dict:
    return {
        "current": _square(_column(trace, "current"), reference.current),
        "initial": _square(_column(trace, "initial"), reference.initial),
        "log_likelihood": abs(_column(trace, "log_likelihood")[-1] - reference.log_likelihood[-1]),
        "seconds": seconds,
    }


def _timed(fn, *args, **kwargs):
    start = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - start


def long_session(model, plan, session_seed: int, filter_seeds) -> dict:
    """Mean squared distance of every filter to the reference, and what the control needs."""
    s = simulate_session(model, plan, session_seed)
    reference, seconds = _timed(merged_filter, model, plan, s.readings, width=REFERENCE_WIDTH)
    row: dict = {"scores": {}, "ess": {}, "seconds_reference": seconds}
    against_bit = {}
    for (kind, n), seed in zip(SAMPLED, filter_seeds, strict=True):
        t, seconds = _timed(particle_filter, model, plan, s.readings, particles=n, kind=kind, seed=seed)
        row["scores"][f"{kind}-{n}"] = _score(t, reference, seconds)
        against_bit[f"{kind}-{n}"] = ht.brier(t.current, s.states)
        if kind == "discrete":
            row["ess"][str(n)] = hb._mean(t.ess)
    for width in WIDTHS:
        t, seconds = _timed(merged_filter, model, plan, s.readings, width=width)
        row["scores"][label_of(width)] = _score(t, reference, seconds)
    t, seconds = _timed(one_gaussian_filter, model, plan, s.readings)
    row["scores"][ONE] = _score(t, reference, seconds)
    row["calibration"] = ht.brier(reference.current, s.states) - hb._mean([p * (1.0 - p) for p in reference.current])
    row["y_minus_t"] = {
        str(n): (against_bit[a] - against_bit[b]) - (row["scores"][a]["current"] - row["scores"][b]["current"])
        for n, (a, b) in PAIR.items()
    }
    return row


def pilot_session(model, plan, session_seed: int, filter_seeds) -> dict:
    return hc.pilot_session(model, plan, session_seed, filter_seeds)


def parameters(model) -> dict:
    """The model in the form of the independent references."""
    names = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")
    actions = {a.name: (a.backaction, a.noise_var, a.reads_reference) for a in model.actions}
    return {**{name: getattr(model, name) for name in names}, "actions": actions}


def _distance(a, b) -> dict:
    """Largest difference over the readings of ``P(x = 1)`` or ``P(x0 = 1)``, and of the log-likelihood."""
    return {
        "probability": max(_largest(_column(a, c), _column(b, c)) for c in ("current", "initial")),
        "log_likelihood": _largest(_column(a, "log_likelihood"), _column(b, "log_likelihood")),
    }


def grid_session(model, plan, session_seed: int) -> dict:
    readings = simulate_session(model, plan, session_seed).readings
    grid, seconds = _timed(grid_filter, parameters(model), plan, readings)
    reference = merged_filter(model, plan, readings, width=REFERENCE_WIDTH)
    square = {"reference": _square(reference.current, grid["current"])}
    for width in WIDTHS:
        square[label_of(width)] = _square(merged_filter(model, plan, readings, width=width).current, grid["current"])
    return {**_distance(reference, grid), "square_to_grid": square, "points": grid["points"], "seconds": seconds}


def exact_session(model, plan, session_seed: int) -> dict:
    readings = simulate_session(model, plan, session_seed).readings
    exact = exact_filter(model, plan, readings)
    out = _distance(merged_filter(model, plan, readings, width=REFERENCE_WIDTH), exact)
    return {**out, "components": exact.components[-1]}


# ---------------------------------------------------------------------------------------------
# work units [campaign, base setting, level, start, stop, seed, setting]
# ---------------------------------------------------------------------------------------------


def _work(job) -> dict:
    campaign, index, level, start, stop, seed, st = job
    begin = time.perf_counter()
    model, number = hb.model_of(st), CAMPAIGN[campaign]
    plan = st["short_plan"] if campaign == "X" else st["long_cycle"] * hc.LONG_REPEAT
    filters = {"P": len(PARTICLES), "L": len(SAMPLED)}.get(campaign, 0)
    rows = []
    for i in range(start, stop):
        own = stream_seed(seed, number, index, level, i)
        seeds = [stream_seed(seed, number, index, level, 1000 + k, i) for k in range(filters)]
        if campaign == "P":
            rows.append(pilot_session(model, plan, own, seeds))
        elif campaign == "L":
            rows.append(long_session(model, plan, own, seeds))
        else:
            rows.append((grid_session if campaign == "G" else exact_session)(model, plan, own))
    return {"cell": [campaign, index, level], "rows": rows, "seconds": time.perf_counter() - begin}


def work_list(bases: list[dict], sessions: dict, seed: int) -> list[list]:
    """Every unit of the run, the costly noise levels first."""
    work = []
    for campaign, count in sessions.items():
        for level in reversed(range(len(LEVELS))):
            for base in bases:
                st = hc.cell_setting(base, level)
                for start in range(0, count, CHUNK[campaign]):
                    stop = min(count, start + CHUNK[campaign])
                    work.append([campaign, base["index"], level, start, stop, seed, st])
    return work


def _mean_and_error(values: list[float]) -> dict:
    """Mean over the sessions of one cell and its standard error; only pooled over many cells for a test."""
    n, mean = len(values), hb._mean(values)
    return {"mean": mean, "std_error": sqrt(fsum((v - mean) ** 2 for v in values) / (n - 1) / n)}


def aggregate_l(rows: list[dict], pilot_ess: dict) -> dict:
    """Means per filter; per ``N`` the zone of the cell and the counts of its sessions by their own zone."""
    labels = list(rows[0]["scores"])
    out = {
        "sessions": len(rows),
        "scores": {c: {k: hb._mean([r["scores"][c][k] for r in rows]) for k in rows[0]["scores"][c]} for c in labels},
        "seconds_reference": hb._mean([r["seconds_reference"] for r in rows]),
        "calibration": _mean_and_error([r["calibration"] for r in rows]),
        "y_minus_t": {str(n): _mean_and_error([r["y_minus_t"][str(n)] for r in rows]) for n in PARTICLES},
        "rule": {},
    }
    for n, (a, b) in PAIR.items():
        by_zone = {zone: [0, 0, 0] for zone in ZONES}  # sessions, discrete closer, sampled closer
        for r in rows:
            count = by_zone[zone_of(r["ess"][str(n)] / n)]
            d = r["scores"][a]["current"] - r["scores"][b]["current"]
            count[0] += 1
            count[1] += d > 0.0
            count[2] += d < 0.0
        out["rule"][str(n)] = {
            "pilot_ess": pilot_ess[str(n)],
            "ess": hb._mean([r["ess"][str(n)] for r in rows]),
            "zone": zone_of(pilot_ess[str(n)] / n),
            "difference": out["scores"][a]["current"] - out["scores"][b]["current"],
            "sessions_by_own_zone": by_zone,
        }
    return out


# ---------------------------------------------------------------------------------------------
# control and verdicts
# ---------------------------------------------------------------------------------------------


def _pooled(parts: list[dict]) -> dict:
    """Mean and z of the pooled sessions of several cells of equal size (each: mean, std_error, n)."""
    mean = hb._mean([p["mean"] for p in parts])
    error = sqrt(fsum(p["std_error"] ** 2 for p in parts)) / len(parts)
    z = mean / error if error > 0.0 else copysign(1e9, mean) if mean else 0.0
    return {"mean": mean, "std_error": error, "z": z, "p_value": ht._two_sided(z)}


def control(cells: list[dict], g_cells: list[dict], x_cells: list[dict]) -> dict:
    """The reference against the grid and the exact filter, and against the simulated bit (18 tests)."""
    tests = {}
    for level in range(len(LEVELS)):
        rows = [c for c in cells if c["level"] == level]
        tests[f"calibration/x{LEVELS[level]:g}"] = _pooled([c["calibration"] for c in rows])
        for n in PARTICLES:
            tests[f"unbiased/{n}/x{LEVELS[level]:g}"] = _pooled([c["y_minus_t"][str(n)] for c in rows])
    rejected = holm([t["p_value"] for t in tests.values()], CONTROL_LEVEL)
    for t, r in zip(tests.values(), rejected, strict=True):
        t["holm_rejected"] = r
    grid, exact = (max(c["probability"] for c in part) for part in (g_cells, x_cells))
    return {
        "pass": grid <= TOLERANCE and exact <= TOLERANCE and not any(rejected),
        "tolerance": TOLERANCE,
        "largest_difference_to_grid": grid,
        "largest_difference_to_exact": exact,
        "level": CONTROL_LEVEL,
        "tests": tests,
    }


def base_errors(cells: list[dict], column: str = "current") -> dict:
    """Per filter and base setting: mean squared distance to the reference, averaged over the levels."""
    groups: dict = {}
    for c in cells:
        for name, score in c["scores"].items():
            groups.setdefault(name, {}).setdefault(c["base"], []).append(score[column])
    return {name: {b: hb._mean(v) for b, v in sorted(g.items())} for name, g in groups.items()}


def cell_values(cells: list[dict], zone: str, n: int) -> dict:
    """Per base setting: mean of ``optimal-4N`` minus ``discrete-N`` over its cells in ``zone``."""
    groups: dict = {}
    for c in cells:
        if c["rule"][str(n)]["zone"] == zone:
            groups.setdefault(c["base"], []).append(c["rule"][str(n)]["difference"])
    return {b: hb._mean(v) for b, v in sorted(groups.items())}


def session_values(cells: list[dict], zone: str, n: int) -> dict:
    """Per base setting: share of the sessions in ``zone`` (own ``E_N``) with ``discrete-N`` closer, minus 1/2."""
    groups: dict = {}
    for c in cells:
        total, ahead, behind = c["rule"][str(n)]["sessions_by_own_zone"][zone]
        g = groups.setdefault(c["base"], [0, 0, 0])
        for k, v in enumerate((total, ahead, behind)):
            g[k] += v
    return {b: (g[1] - g[2]) / (2.0 * g[0]) for b, g in sorted(groups.items()) if g[0]}


def test_values(name: str, cells: list[dict]) -> dict:
    """Values per base setting behind the sign test ``name``."""
    kind, rest = name.split("/", 1)
    if kind in ("merged", "one"):
        e = base_errors(cells)
        own = e[label_of(1.0) if kind == "merged" else ONE]
        return {b: e[rest][b] - own[b] for b in own}
    zone, n = rest.split("/")
    return (cell_values if kind == "cells" else session_values)(cells, zone, int(n))


test_values.__test__ = False  # not a test, whatever its name says to a collector


def run_sign_test(values: dict, expected: int) -> dict:
    v = list(values.values())
    s = sign_test(v, [0.0] * len(v)) if v else None
    ahead, behind = (s.positive, s.negative) if s else (0, 0)
    return {
        "base_settings": len(v),
        "positive": ahead,
        "negative": behind,
        "p_value": s.p_value if s else 1.0,
        "median": median_interval(v).median if len(v) >= MIN_CLUSTERS else None,
        "expected_sign": expected,
        "sign_as_expected": (ahead - behind) * expected > 0,
        "enough": ahead + behind >= MIN_CLUSTERS,
    }


def _interval(values: list[float]) -> dict:
    m = median_interval(values)
    return {"median": m.median, "low": m.low, "high": m.high, "coverage": m.coverage, "smallest": min(values)}


def _ratio(a: float, b: float) -> float:
    """``a / b`` for errors; below ``FLOOR`` (rounding) an error counts as ``FLOOR``, so no logarithm fails."""
    return max(a, FLOOR) / max(b, FLOOR)


def gains(cells: list[dict], own: str) -> dict:
    """``log10`` of the error of each of the best sampled filters over the error of ``own``."""
    e = base_errors(cells)
    return {name: _interval([log10(_ratio(e[name][b], e[own][b])) for b in e[own]]) for name in BEST_SAMPLED}


def order_of_convergence(cells: list[dict], wide: float, narrow: float) -> dict:
    """Median over base settings of the exponent ``p`` in ``root mean squared error ~ width**p``."""
    e = base_errors(cells)
    a, b = e[label_of(wide)], e[label_of(narrow)]
    return _interval([0.5 * log2(_ratio(a[k], b[k])) / log2(wide / narrow) for k in a])


def decide(cells: list[dict], g_cells: list[dict], x_cells: list[dict]) -> dict:
    gate = control(cells, g_cells, x_cells)
    tests = {name: run_sign_test(test_values(name, cells), sign) for t in SIGN_TESTS.values() for name, sign in t}
    for t, r in zip(tests.values(), holm([t["p_value"] for t in tests.values()], LEVEL), strict=True):
        t["holm_rejected"] = r
        t["rejected_against_the_prediction"] = r and t["enough"] and not t["sign_as_expected"]
    predictions: dict = {}
    for hid, members in SIGN_TESTS.items():
        part = {name: tests[name] for name, _sign in members}
        ok = all(t["holm_rejected"] and t["sign_as_expected"] and t["enough"] for t in part.values())
        predictions[hid] = {"confirmed": ok, "tests": part}
    size = gains(cells, label_of(1.0))
    predictions["H52"]["log10_gain"] = size
    predictions["H52"]["confirmed"] &= all(g["low"] >= GAIN for g in size.values())
    order = order_of_convergence(cells, 1.0, 0.5)
    predictions["H53"] = {"confirmed": ORDER[0] <= order["low"] and order["high"] <= ORDER[1], "order": order}
    out = {}
    for hid in sorted(predictions):
        p = predictions[hid]
        ok = p.pop("confirmed")
        verdict = hb._verdict(ok)
        out[hid] = {"verdict": verdict, "stated_probability": FORECAST[hid], **p}
        if not gate["pass"]:
            out[hid] |= {"verdict": "VOID", "verdict_without_control": verdict}
    return {"control": gate, "predictions": out}


SLICES = (0.0, 0.125, 0.25, 0.375, 0.4375, 0.5, 0.5625, 0.625, 0.6875, 0.75, 0.875, 1.0, 4.0)


def describe(cells: list[dict]) -> dict:
    """Figures reported without a prediction."""
    out: dict = {"errors": {}, "slices": {}, "not_tested": {}}
    for column in ("current", "initial", "log_likelihood", "seconds"):
        for name, by_base in base_errors(cells, column).items():
            values = list(by_base.values())
            entry = {"mean": hb._mean(values), "median": _interval(values)["median"], "largest": max(values)}
            out["errors"].setdefault(name, {})[column] = entry
    out["seconds_reference"] = hb._mean([c["seconds_reference"] for c in cells])
    out["log10_gain"] = {name: gains(cells, name) for name in (label_of(2.0), label_of(0.5), ONE)}
    out["order_from_2_to_1"] = order_of_convergence(cells, 2.0, 1.0)
    for name in ("cells/band/128", "cells/middle/32", "cells/middle/128"):
        out["not_tested"][name] = run_sign_test(test_values(name, cells), 0)
    for zone in ("band", "middle"):
        for n in PARTICLES:
            name = f"sessions/{zone}/{n}"
            out["not_tested"][name] = run_sign_test(test_values(name, cells), 0)
    for n, (a, b) in PAIR.items():
        for low, high in zip(SLICES, SLICES[1:], strict=False):
            rows = [c for c in cells if low <= c["rule"][str(n)]["pilot_ess"] / n < high]
            ratio = [log2(_ratio(c["scores"][a]["current"], c["scores"][b]["current"])) for c in rows]
            out["slices"][f"{n}/{low:g} to {high:g}"] = {
                "cells": len(rows),
                "discrete_closer": sum(r > 0.0 for r in ratio),
                "median_log2_ratio": sorted(ratio)[len(ratio) // 2] if ratio else None,
            }
    return out


# ---------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------


def _files() -> dict:
    module = ROOT / "src" / "atomic_information_lab"
    return {
        "runner": Path(__file__),
        "r38_runner": Path(hb.__file__),
        "r39_runner": Path(ht.hl.__file__),
        "r40_runner": Path(ht.__file__),
        "r41_runner": Path(hc.__file__),
        "journal": ROOT / "scripts" / "run_journal.py",
        "point_mass_filter": ROOT / "tests" / "_hybrid_grid.py",
        "gaussian": module / "gaussian.py",
        "hybrid": module / "hybrid.py",
        "hybrid_merge": module / "hybrid_merge.py",
        "model": module / "model.py",
        "paired": module / "paired.py",
    }


def identity(seed: int, sessions: dict) -> dict:
    """Everything that can change a number of the run."""
    digests = {name: hb._sha(path) for name, path in _files().items()}
    return {
        "schema": SCHEMA,
        "seed": seed,
        "sessions": sessions,
        "digests": digests,
        "python": platform.python_version(),
    }


def provenance() -> dict:
    return {
        "git_head": hb._git("rev-parse", "HEAD"),
        "dirty": bool(hb._git("status", "--porcelain", "--untracked-files=no")),
        "sha256": {
            "protocol": hb._sha(PROTOCOL) if PROTOCOL.exists() else "missing",
            **{name: hb._sha(path) for name, path in _files().items()},
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def run(seed: int, sessions: dict, journal: Path, jobs: int = 1, bases: list[dict] | None = None) -> dict:
    bases = hc.draw_bases(seed) if bases is None else bases
    before = provenance()  # what the workers load, not what lies there when they are done
    done = run_journalled(_work, work_list(bases, sessions, seed), journal, identity(seed, sessions), jobs)
    if provenance() != before:
        raise RuntimeError("commit, tree or files changed during the run; restore them and resume from the journal")
    rows: dict = {}
    seconds = dict.fromkeys(sessions, 0.0)
    for unit in done:  # in the order of the work list, so the sessions of a cell stay in order
        campaign, index, level = unit["cell"]
        rows.setdefault((campaign, index, level), []).extend(unit["rows"])
        seconds[campaign] += unit["seconds"]
    grid = [(b["index"], level) for b in bases for level in range(len(LEVELS))]
    p_cells, l_cells = [], []
    for index, level in grid:
        head = hc._head(index, level)
        part = rows["P", index, level]
        ess = {str(n): hb._mean([r[str(n)] for r in part]) for n in PARTICLES}
        p_cells.append({**head, "sessions": len(part), "ess": ess})
        l_cells.append({**head, **aggregate_l(rows["L", index, level], ess)})
    g_cells, x_cells = (
        [
            {
                **hc._head(index, level),
                "sessions": len(rows[c, index, level]),
                "probability": max(r["probability"] for r in rows[c, index, level]),
                "log_likelihood": max(r["log_likelihood"] for r in rows[c, index, level]),
                **({"square_to_grid": rows[c, index, level][0]["square_to_grid"]} if c == "G" else {}),
            }
            for index, level in grid
        ]
        for c in "GX"
    )
    decision = decide(l_cells, g_cells, x_cells)
    reported = describe(l_cells)
    names = ["reference", *(label_of(w) for w in WIDTHS)]
    reported["mean_square_to_grid"] = {k: hb._mean([c["square_to_grid"][k] for c in g_cells]) for k in names}
    return {
        "schema": SCHEMA,
        "status": STATUS if seed == BASE_SEED else "exploration on pilot base settings; no verdict counts",
        "scope": MERGED_SCOPE,
        "setting": {
            "base_seed": seed,
            "sessions": sessions,
            "levels": list(LEVELS),
            "bases": bases,
            "design_digest": hc.design_digest(bases),
            "readings": {"short": ht.SHORT_READINGS, "long": READINGS},
            "filters": [hb._label(c) for c in SAMPLED] + [label_of(w) for w in WIDTHS] + [ONE],
            "reference_width": REFERENCE_WIDTH,
            "level": LEVEL,
            "control_level": CONTROL_LEVEL,
        },
        "provenance": before,
        "control": decision["control"],
        "predictions": decision["predictions"],
        "forecast": ht.forecast_score(decision["predictions"]),
        "reported": reported,
        "campaigns": {
            "P": {"cells": p_cells},
            "L": {"cells": l_cells},
            "G": {"cells": g_cells},
            "X": {"cells": x_cells},
        },
        "cpu_seconds_machine_dependent": seconds,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--journal", type=Path, help="journal of the registered run (outside the repository)")
    mode.add_argument("--explore", type=Path, help="pilot base settings; result file")
    mode.add_argument("--settings", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="work units to run in parallel (does not change any number)")
    args = ap.parse_args(argv)
    if args.settings:
        bases = hc.draw_bases(BASE_SEED)
        design = {"levels": list(LEVELS), "bases": bases, "design_digest": hc.design_digest(bases)}
        sys.stdout.write(json.dumps(design, indent=1) + "\n")
        return 0
    seed, sessions, target, journal = BASE_SEED, SESSIONS, RESULTS, args.journal
    if args.explore:
        seed, sessions, target = PILOT_SEED, EXPLORE, args.explore
        journal = args.explore.with_suffix(".journal")
    write_atomic(target, json.dumps(run(seed, sessions, journal, args.jobs), indent=1, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
