"""Runner for the pre-registered R37 campaigns (docs/HYBRID_PROTOCOL.md).

Writes docs/HYBRID_RESULTS.json (or stdout with --stdout). Every random stream is derived from
``BASE_SEED`` with ``stream_seed``; the three campaigns are independent of each other, so
``--jobs`` only changes the wall-clock time, never a number. ``--scale`` and ``--base-seed`` are
for dry runs of the code path (other session counts, other random numbers); with either of them
the results file is not written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import exp, fsum
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from atomic_information_lab.hybrid import (  # noqa: E402
    DEFAULT_HYBRID_MODEL,
    FILTER_KINDS,
    PARTICLE_SCOPE,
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
    stream_seed,
)

SCHEMA = "ail-hybrid-campaigns-v1"
BASE_SEED = 20261207
MODEL = DEFAULT_HYBRID_MODEL
SHORT_PLAN = ("fast", "fast", "precise", "reference", "fast", "fast", "precise", "reference", "fast", "fast")
CYCLE = ("fast", "fast", "precise", "reference")
LONG_REPEAT = 50
LONG_PLAN = CYCLE * LONG_REPEAT
SESSIONS = {"A": 2000, "B": 500, "C": 400}
A_PARTICLES = (16, 64, 256)
B_CELLS = (
    ("bootstrap", 16),
    ("bootstrap", 64),
    ("bootstrap", 256),
    ("optimal", 16),
    ("optimal", 64),
    ("optimal", 256),
    ("discrete", 16),
    ("discrete", 64),
    ("discrete", 256),
)
B_REFERENCE = ("discrete", 1024)
LAG = 16
C_FILTER = ("discrete", 64)
C_SAMPLED = (("optimal", 256), ("bootstrap", 256))
LEVEL = 0.05
JUMP_AT = 100  # zero-based index: the offset jumps before reading 101
JUMPS = (0.5, 1.5)
SCENARIOS = {
    "more_dynamics": replace(MODEL, k01=3 * MODEL.k01, k10=3 * MODEL.k10),
    "more_drift": replace(MODEL, bias_drift_var=10 * MODEL.bias_drift_var),
    "noise_x2": replace(MODEL, actions=tuple(replace(a, noise_var=2 * a.noise_var) for a in MODEL.actions)),
}
Z_LIMIT = 3.5


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _verdict(ok: bool) -> str:
    return "CONFIRMED" if ok else "REFUTED"


def _label(cell) -> str:
    return f"{cell[0]}-{cell[1]}"


def _mean(values) -> float:
    return fsum(values) / len(values)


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


def _brier_window(states, forecasts, lo: int, hi: int) -> float:
    """Mean squared error of the forecasts for readings ``lo+1 .. hi`` of one session."""
    return fsum((states[t] - forecasts[t]) ** 2 for t in range(lo, hi)) / (hi - lo)


def _holm_positive(tests: dict) -> bool:
    """Every paired difference is positive and rejected by Holm's procedure at the 5 % level."""
    names = list(tests)
    rejected = holm([tests[n]["p_value"] for n in names], LEVEL)
    for name, r in zip(names, rejected, strict=True):
        tests[name]["holm_rejected"] = r
    return all(rejected) and all(tests[n]["difference"] > 0.0 for n in names)


# ---------------------------------------------------------------------------------------------
# campaign A: short sequences with the exact filter as reference
# ---------------------------------------------------------------------------------------------


def campaign_a(sessions: int, base: int = BASE_SEED) -> dict:
    cells = [(kind, n) for n in A_PARTICLES for kind in FILTER_KINDS]
    sq = {c: [] for c in cells}
    ratio = {c: [] for c in cells}
    gap = {c: [] for c in cells}
    for i in range(sessions):
        s = simulate_session(MODEL, SHORT_PLAN, stream_seed(base, 1, i))
        exact = exact_filter(MODEL, SHORT_PLAN, s.readings)
        p, x = exact.current[-1], s.states[-1]
        for k, cell in enumerate(cells):
            kind, n = cell
            t = particle_filter(
                MODEL, SHORT_PLAN, s.readings, particles=n, kind=kind, seed=stream_seed(base, 1, 1000 + k, i)
            )
            q = t.current[-1]
            sq[cell].append((p - q) ** 2)
            ratio[cell].append(exp(t.log_likelihood[-1] - exact.log_likelihood[-1]))
            gap[cell].append((x - q) ** 2 - (x - p) ** 2 - (p - q) ** 2)
    mse = {c: _mean(sq[c]) for c in cells}

    h1_tests = {f"optimal-minus-discrete-{n}": _paired(sq[("optimal", n)], sq[("discrete", n)]) for n in A_PARTICLES}
    h1_tests["bootstrap-minus-optimal-16"] = _paired(sq[("bootstrap", 16)], sq[("optimal", 16)])
    h1 = _holm_positive(h1_tests)
    proposal = {
        f"bootstrap-minus-optimal-{n}": _paired(sq[("bootstrap", n)], sq[("optimal", n)]) for n in A_PARTICLES[1:]
    }

    h2_factors = {
        f"{kind}-{a}-to-{b}": (mse[(kind, a)] / mse[(kind, b)] if mse[(kind, b)] > 0.0 else float("inf"))
        for kind in ("bootstrap", "optimal")
        for a, b in zip(A_PARTICLES, A_PARTICLES[1:], strict=False)
    }
    h3 = {_label(c): _z_of_mean(ratio[c], 1.0) for c in cells}
    h4 = {_label(c): _z_of_mean(gap[c]) for c in cells}
    return {
        "sessions": sessions,
        "readings": len(SHORT_PLAN),
        "mse_current": {_label(c): mse[c] for c in cells},
        "proposal_effect_not_predicted": proposal,
        "predictions": {
            "H1": {"verdict": _verdict(h1), "tests": h1_tests},
            "H2": {"verdict": _verdict(all(f >= 2.5 for f in h2_factors.values())), "mse_factors": h2_factors},
            "H3": {"verdict": _verdict(all(abs(v["z"]) <= Z_LIMIT for v in h3.values())), "likelihood_ratio": h3},
            "H4": {"verdict": _verdict(all(abs(v["z"]) <= Z_LIMIT for v in h4.values())), "identity_gap": h4},
        },
    }


# ---------------------------------------------------------------------------------------------
# campaign B: long sequences
# ---------------------------------------------------------------------------------------------


def campaign_b(sessions: int, base: int = BASE_SEED) -> dict:
    n_read = len(LONG_PLAN)
    q = n_read // 4
    cols = (
        "brier_all",
        "brier_q2",
        "brier_q4",
        "sq_all",
        "sq_q1",
        "sq_q4",
        "brier_initial_last",
        "brier_initial_lag",
        "sq_initial_last",
        "sq_initial_lag",
        "collapsed",
        "ess_q1",
        "ess_q4",
        "resampling_steps",
        "loglik_error",
    )
    data = {c: {col: [] for col in cols} for c in B_CELLS}
    seconds = dict.fromkeys(B_CELLS, 0.0)
    ref_seconds = 0.0
    settle, ref_brier, ref_entropy = [], [], []
    for i in range(sessions):
        s = simulate_session(MODEL, LONG_PLAN, stream_seed(base, 2, i))
        t0 = time.perf_counter()
        ref = particle_filter(
            MODEL,
            LONG_PLAN,
            s.readings,
            particles=B_REFERENCE[1],
            kind=B_REFERENCE[0],
            seed=stream_seed(base, 2, 999, i),
        )
        ref_seconds += time.perf_counter() - t0
        settle.append(abs(fixed_lag_initial(ref, LAG) - ref.initial[-1]))
        ref_brier.append(_brier_window(s.states, ref.current, 0, n_read))
        ref_entropy.append(_mean([p * (1.0 - p) for p in ref.current]))
        for k, cell in enumerate(B_CELLS):
            kind, n = cell
            t0 = time.perf_counter()
            t = particle_filter(
                MODEL, LONG_PLAN, s.readings, particles=n, kind=kind, seed=stream_seed(base, 2, 1000 + k, i)
            )
            seconds[cell] += time.perf_counter() - t0
            d = data[cell]
            sq = [(a - b) ** 2 for a, b in zip(t.current, ref.current, strict=True)]
            lagged = fixed_lag_initial(t, LAG)
            d["brier_all"].append(_brier_window(s.states, t.current, 0, n_read))
            d["brier_q2"].append(_brier_window(s.states, t.current, q, 2 * q))
            d["brier_q4"].append(_brier_window(s.states, t.current, 3 * q, n_read))
            d["sq_all"].append(_mean(sq))
            d["sq_q1"].append(_mean(sq[:q]))
            d["sq_q4"].append(_mean(sq[3 * q :]))
            d["brier_initial_last"].append((s.initial - t.initial[-1]) ** 2)
            d["brier_initial_lag"].append((s.initial - lagged) ** 2)
            d["sq_initial_last"].append((ref.initial[-1] - t.initial[-1]) ** 2)
            d["sq_initial_lag"].append((ref.initial[-1] - lagged) ** 2)
            d["collapsed"].append(1.0 if t.initial[-1] in (0.0, 1.0) else 0.0)
            d["ess_q1"].append(_mean(t.ess[:q]))
            d["ess_q4"].append(_mean(t.ess[3 * q :]))
            d["resampling_steps"].append(float(sum(t.resampled)))
            d["loglik_error"].append(t.log_likelihood[-1] - ref.log_likelihood[-1])

    sampled = [c for c in B_CELLS if c[0] != "discrete"]
    h5 = {_label(c): _mean(data[c]["ess_q4"]) / _mean(data[c]["ess_q1"]) for c in sampled}
    drift = {_label(c): _paired(data[c]["brier_q4"], data[c]["brier_q2"]) for c in B_CELLS}
    h6 = {_label(c): drift[_label(c)] for c in B_CELLS if c[1] >= 64}
    h7_tests = {
        "bootstrap-minus-optimal-16": _paired(data[("bootstrap", 16)]["brier_all"], data[("optimal", 16)]["brier_all"]),
        "optimal-minus-discrete-16": _paired(data[("optimal", 16)]["brier_all"], data[("discrete", 16)]["brier_all"]),
    }
    h7 = _holm_positive(h7_tests)
    h8 = {}
    for name, a, b in (
        ("bootstrap-minus-optimal-16", ("bootstrap", 16), ("optimal", 16)),
        ("optimal-minus-discrete-16", ("optimal", 16), ("discrete", 16)),
    ):
        gaps = [
            (ba - bb) - (sa - sb)
            for ba, bb, sa, sb in zip(
                data[a]["brier_all"], data[b]["brier_all"], data[a]["sq_all"], data[b]["sq_all"], strict=True
            )
        ]
        h8[name] = {**_z_of_mean(gaps), "mse_difference": _mean(data[a]["sq_all"]) - _mean(data[b]["sq_all"])}
    h9_tests = {
        f"{kind}-64": _paired(data[(kind, 64)]["brier_initial_last"], data[(kind, 64)]["brier_initial_lag"])
        for kind in ("bootstrap", "optimal")
    }
    h9 = _holm_positive(h9_tests)
    h10 = _paired(data[("discrete", 64)]["brier_initial_last"], data[("discrete", 64)]["brier_initial_lag"])
    h11 = _mean(settle)

    def describe(cell) -> dict:
        d = data[cell]
        mean_err = _mean(d["loglik_error"])
        return {
            "mse_current_all": _mean(d["sq_all"]),
            "mse_current_first_quarter": _mean(d["sq_q1"]),
            "mse_current_last_quarter": _mean(d["sq_q4"]),
            "brier_current_all": _mean(d["brier_all"]),
            "mse_initial_last": _mean(d["sq_initial_last"]),
            "mse_initial_lag": _mean(d["sq_initial_lag"]),
            "initial_collapsed_share": _mean(d["collapsed"]),
            "ess_first_quarter": _mean(d["ess_q1"]),
            "ess_last_quarter": _mean(d["ess_q4"]),
            "resampling_steps": _mean(d["resampling_steps"]),
            "loglik_error_mean": mean_err,
            "loglik_error_sd": (fsum((v - mean_err) ** 2 for v in d["loglik_error"]) / (sessions - 1)) ** 0.5,
        }

    return {
        "sessions": sessions,
        "readings": n_read,
        "reference": {
            "cell": _label(B_REFERENCE),
            "brier_current_all": _mean(ref_brier),
            "expected_brier_current_all": _mean(ref_entropy),
            "calibration": _paired(ref_brier, ref_entropy),
        },
        "cells": {_label(c): describe(c) for c in B_CELLS},
        "last_minus_second_quarter_all_cells": drift,
        "timing_seconds_per_session": {
            **{_label(c): seconds[c] / sessions for c in B_CELLS},
            _label(B_REFERENCE) + "-reference": ref_seconds / sessions,
        },
        "predictions": {
            "H5": {"verdict": _verdict(all(0.8 <= r <= 1.25 for r in h5.values())), "ess_ratio": h5},
            "H6": {"verdict": _verdict(all(v["high"] < 0.01 for v in h6.values())), "last_minus_second_quarter": h6},
            "H7": {"verdict": _verdict(h7), "tests": h7_tests},
            "H8": {"verdict": _verdict(all(abs(v["z"]) <= Z_LIMIT for v in h8.values())), "identity_gap": h8},
            "H9": {"verdict": _verdict(h9), "tests": h9_tests},
            "H10": {"verdict": _verdict(-0.005 < h10["low"] and h10["high"] < 0.005), "last_minus_lag": h10},
            "H11": {"verdict": _verdict(h11 < 0.002), "mean_abs_change_after_lag": h11},
        },
    }


# ---------------------------------------------------------------------------------------------
# campaign C: falsification from the readings alone, sessions outside the model
# ---------------------------------------------------------------------------------------------


def campaign_c(sessions: int, base: int = BASE_SEED) -> dict:
    n_read = len(LONG_PLAN)
    half = n_read // 2
    kind, n = C_FILTER

    def check(model, readings, seed, cell=C_FILTER):
        return particle_filter(model, LONG_PLAN, readings, particles=cell[1], kind=cell[0], seed=seed)

    rejections = {"nominal-" + _label(C_FILTER): 0.0}
    rejections.update({"nominal-" + _label(c): 0.0 for c in C_SAMPLED})
    rejections.update({f"jump_{size}": 0.0 for size in JUMPS})
    rejections.update(dict.fromkeys(SCENARIOS, 0.0))
    window = {"nominal": [], **{f"jump_{size}": [] for size in JUMPS}}
    for i in range(sessions):
        s = simulate_session(MODEL, LONG_PLAN, stream_seed(base, 3, 0, i))
        seed = stream_seed(base, 3, 1000, i)
        t = check(MODEL, s.readings, seed)
        rejections["nominal-" + _label(C_FILTER)] += predictive_check(t.pit, LEVEL).reject
        window["nominal"].append(_brier_window(s.states, t.current, JUMP_AT, JUMP_AT + 20))
        for k, cell in enumerate(C_SAMPLED):
            ts = check(MODEL, s.readings, stream_seed(base, 3, 1001 + k, i), cell)
            rejections["nominal-" + _label(cell)] += predictive_check(ts.pit, LEVEL).reject
        for size in JUMPS:
            ys = tuple(y + (size if j >= JUMP_AT else 0.0) for j, y in enumerate(s.readings))
            tj = check(MODEL, ys, seed)
            rejections[f"jump_{size}"] += predictive_check(tj.pit, LEVEL).reject
            window[f"jump_{size}"].append(_brier_window(s.states, tj.current, JUMP_AT, JUMP_AT + 20))

    transfer = {}
    for k, (name, generator) in enumerate(SCENARIOS.items(), start=1):
        nominal_scores, informed_scores = [], []
        for i in range(sessions):
            s = simulate_session(generator, LONG_PLAN, stream_seed(base, 3, k, i))
            seed = stream_seed(base, 3, 1000, k, i)
            t = check(MODEL, s.readings, seed)
            rejections[name] += predictive_check(t.pit, LEVEL).reject
            nominal_scores.append(_brier_window(s.states, t.current, half, n_read))
            informed_scores.append(_brier_window(s.states, check(generator, s.readings, seed).current, half, n_read))
        transfer[name] = _paired(nominal_scores, informed_scores)
    rates = {name: count / sessions for name, count in rejections.items()}

    size_limit = LEVEL + 3.0 * (LEVEL * (1.0 - LEVEL) / sessions) ** 0.5
    h12 = {name: rate for name, rate in rates.items() if name.startswith("nominal-")}
    h13 = {name: rates[name] for name in ("more_drift", "noise_x2", "jump_1.5")}
    h14 = {"more_dynamics": rates["more_dynamics"], "jump_0.5": rates["jump_0.5"]}
    h15 = _holm_positive(transfer)
    h16 = _paired(window["jump_0.5"], window["nominal"])
    return {
        "sessions": sessions,
        "readings": n_read,
        "filter": _label(C_FILTER),
        "level": LEVEL,
        "rejection_rates": rates,
        "jump_cost_after_jump": {f"jump_{size}": _paired(window[f"jump_{size}"], window["nominal"]) for size in JUMPS},
        "predictions": {
            "H12": {
                "verdict": _verdict(all(r <= size_limit for r in h12.values())),
                "limit": size_limit,
                "rejection_rates": h12,
            },
            "H13": {"verdict": _verdict(all(r >= 0.8 for r in h13.values())), "rejection_rates": h13},
            "H14": {
                "verdict": _verdict(h14["more_dynamics"] < 0.6 and h14["jump_0.5"] < 0.2),
                "rejection_rates": h14,
            },
            "H15": {"verdict": _verdict(h15), "nominal_minus_informed": transfer},
            "H16": {
                "verdict": _verdict(h16["difference"] > 0.0 and h16["p_value"] < LEVEL),
                "jumped_minus_unjumped": h16,
            },
        },
    }


CAMPAIGNS = {"A": campaign_a, "B": campaign_b, "C": campaign_c}


def _run_one(job):
    name, sessions, base = job
    t0 = time.perf_counter()
    out = CAMPAIGNS[name](sessions, base)
    return name, out, time.perf_counter() - t0


def run(scale: float = 1.0, jobs: int = 1, base: int = BASE_SEED) -> dict:
    counts = {name: max(30, round(n * scale)) for name, n in SESSIONS.items()}
    work = [(name, counts[name], base) for name in CAMPAIGNS]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            done = list(pool.map(_run_one, work))
    else:
        done = [_run_one(job) for job in work]
    campaigns = {name: out for name, out, _secs in done}
    predictions = {}
    for name in CAMPAIGNS:
        predictions.update(campaigns[name].pop("predictions"))
    module_dir = ROOT / "src" / "atomic_information_lab"
    return {
        "schema": SCHEMA,
        "scope": PARTICLE_SCOPE,
        "setting": {
            "base_seed": base,
            "scale": scale,
            "sessions": counts,
            "short_plan": list(SHORT_PLAN),
            "long_plan_cycle": list(CYCLE),
            "long_plan_repeat": LONG_REPEAT,
            "a_particles": list(A_PARTICLES),
            "b_cells": [_label(c) for c in B_CELLS],
            "b_reference": _label(B_REFERENCE),
            "lag": LAG,
            "c_filter": _label(C_FILTER),
            "c_sampled": [_label(c) for c in C_SAMPLED],
            "level": LEVEL,
            "jump_before_reading": JUMP_AT + 1,
            "jumps": list(JUMPS),
            "scenarios": sorted(SCENARIOS),
        },
        "provenance": {
            "git_head": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
            "sha256_protocol": _sha(ROOT / "docs" / "HYBRID_PROTOCOL.md"),
            "sha256_runner": _sha(Path(__file__)),
            "sha256_hybrid": _sha(module_dir / "hybrid.py"),
            "sha256_paired": _sha(module_dir / "paired.py"),
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "predictions": dict(sorted(predictions.items(), key=lambda kv: int(kv[0][1:]))),
        "campaigns": campaigns,
        "wall_seconds_machine_dependent": {name: secs for name, _out, secs in done},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stdout", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="campaigns to run in parallel (does not change any number)")
    ap.add_argument("--scale", type=float, default=1.0, help="dry run with scaled session counts (stdout only)")
    ap.add_argument("--base-seed", type=int, default=BASE_SEED, help="dry run with other random numbers (stdout only)")
    args = ap.parse_args()
    if (args.scale != 1.0 or args.base_seed != BASE_SEED) and not args.stdout:
        ap.error("--scale and --base-seed are for dry runs: combine them with --stdout")
    out = json.dumps(run(args.scale, args.jobs, args.base_seed), indent=2) + "\n"
    if args.stdout:
        sys.stdout.write(out)
    else:
        (ROOT / "docs" / "HYBRID_RESULTS.json").write_text(out, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
