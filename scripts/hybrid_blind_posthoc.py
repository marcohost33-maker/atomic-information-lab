"""Exploratory look at the refuted predictions of the blind run (post hoc, NOT pre-registered).

The registered run (docs/HYBRID_BLIND_RESULTS.json) refuted four of thirteen predictions. This
script was written after those results were seen. It describes three things the registered
figures cannot show by themselves, and its numbers carry no confirmatory weight:

``tails``
    H17 failed on significance, not on direction. For every setting the squared errors of
    ``optimal-16`` in campaign D are recomputed from the registered sessions (same streams, so
    the mean must equal the stored one), and their median and the share of the largest sessions
    in the sum are reported.
``exact_lag``
    H25 measured how far the reference's ``P(x0 = 1)`` moves after the setting's lag. Where the
    lag is shorter than the longest plan the exact filter can carry, the same change is computed
    exactly (own sessions), together with what ``discrete-1024`` gives on those sessions.
``reference_particles``
    For the four settings with the largest registered change: is that change a property of the
    posterior, or of the number of particles of the reference? 200 readings, own sessions,
    ``discrete`` with 256, 1024 and 4096 particles, and the Brier scores of the written bit
    against the truth for the estimate after the last reading and for the one frozen at the lag.
``ranks``
    Rank correlations over the twelve settings between stored registered figures and the
    setting's parameters (no run). Twelve points and several descriptors: hypotheses, no more.

Own base seed 900039 for ``exact_lag`` and ``reference_particles``; never the registered seed
for a new session. Writes docs/HYBRID_BLIND_POSTHOC.json (or stdout with --stdout). ``--jobs``
only changes the wall-clock time, never a number.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import fsum
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from atomic_information_lab.hybrid import (  # noqa: E402
    DEFAULT_HYBRID_MODEL,
    PARTICLE_SCOPE,
    HybridModel,
    exact_filter,
    fixed_lag_initial,
    particle_filter,
    simulate_session,
)
from atomic_information_lab.paired import mean_interval, paired_difference, stream_seed  # noqa: E402

SCHEMA = "ail-hybrid-blind-posthoc-v1"
STATUS = "exploratory, post hoc, not pre-registered"
SEED = 900039  # not the registered seed 3820261207
REGISTERED = ROOT / "docs" / "HYBRID_BLIND_RESULTS.json"
OUTPUT = ROOT / "docs" / "HYBRID_BLIND_POSTHOC.json"
TAIL_CELL = ("optimal", 16)
TAIL_CELL_INDEX = 1  # position of optimal-16 among the cells of campaign D (its filter stream)
MAX_TARGETS = 13  # 2^14 mixture components, twice that directly after a reference reading
EXACT_SESSIONS = 400
EXACT_REFERENCE = ("discrete", 1024)
PARTICLE_SESSIONS = 100
PARTICLE_NUMBERS = (256, 1024, 4096)
PARTICLE_SETTINGS = 4  # the settings with the largest registered change after the lag
LONG_REPEAT = 50  # 200 readings
RANK_PARAMETERS = ("noise_factor", "k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar", "lag")


def _mean(values) -> float:
    return fsum(values) / len(values)


def _interval(values) -> dict:
    iv = mean_interval(values)
    return {"mean": iv.mean, "std_error": iv.std_error, "low": iv.low, "high": iv.high}


def _paired(a, b) -> dict:
    d = paired_difference(a, b)
    return {"difference": d.difference, "std_error": d.std_error, "low": d.low, "high": d.high, "p_value": d.p_value}


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def registered() -> dict:
    return json.loads(REGISTERED.read_text(encoding="utf-8"))


def model_of(st: dict) -> HybridModel:
    """The model of a stored setting (the noise factor multiplies the noise variance of every action)."""
    actions = tuple(replace(a, noise_var=a.noise_var * st["noise_factor"]) for a in DEFAULT_HYBRID_MODEL.actions)
    names = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")
    return HybridModel(**{name: st[name] for name in names}, actions=actions)


def exact_prefix(cycle, max_targets: int = MAX_TARGETS) -> tuple[str, ...]:
    """Longest prefix of the repeated cycle with at most ``max_targets`` target readings."""
    plan: list[str] = []
    targets = 0
    while True:
        name = cycle[len(plan) % len(cycle)]
        if name != "reference":
            if targets == max_targets:
                return tuple(plan)
            targets += 1
        plan.append(name)


def tails(st: dict, base: int, sessions: int) -> dict:
    """Squared errors of ``optimal-16`` on the registered sessions of campaign D for one setting."""
    model, plan, index = model_of(st), tuple(st["short_plan"]), st["index"]
    sq = []
    for i in range(sessions):
        s = simulate_session(model, plan, stream_seed(base, 1, index, i))
        exact = exact_filter(model, plan, s.readings)
        t = particle_filter(
            model,
            plan,
            s.readings,
            particles=TAIL_CELL[1],
            kind=TAIL_CELL[0],
            seed=stream_seed(base, 1, index, 1000 + TAIL_CELL_INDEX, i),
        )
        sq.append((exact.current[-1] - t.current[-1]) ** 2)
    ordered = sorted(sq, reverse=True)
    total = fsum(sq)
    percent = max(1, sessions // 100)
    return {
        "sessions": sessions,
        "mean": total / sessions,
        "median": 0.5 * (ordered[(sessions - 1) // 2] + ordered[sessions // 2]),
        "largest": ordered[0],
        "share_of_largest_session": ordered[0] / total,
        "share_of_largest_percent": fsum(ordered[:percent]) / total,
        "sessions_in_largest_percent": percent,
        "sessions_above_1e-3": sum(v > 1e-3 for v in sq),
    }


def exact_lag(st: dict, sessions: int, max_targets: int = MAX_TARGETS, reference=EXACT_REFERENCE) -> dict:
    """Change of the exact ``P(x0 = 1)`` between the lag and the end of the longest exact plan."""
    plan, lag, index = exact_prefix(st["long_cycle"], max_targets), st["lag"], st["index"]
    out = {"lag": lag, "readings": len(plan), "checkable": lag < len(plan)}
    if not out["checkable"]:
        return out
    model = model_of(st)
    change, change_ref, gap = [], [], []
    for i in range(sessions):
        s = simulate_session(model, plan, stream_seed(SEED, 1, index, i))
        exact = exact_filter(model, plan, s.readings)
        ref = particle_filter(
            model, plan, s.readings, particles=reference[1], kind=reference[0], seed=stream_seed(SEED, 1, index, 999, i)
        )
        change.append(abs(exact.initial[lag - 1] - exact.initial[-1]))
        change_ref.append(abs(fixed_lag_initial(ref, lag) - ref.initial[-1]))
        gap.append(abs(ref.initial[-1] - exact.initial[-1]))
    return {
        **out,
        "sessions": sessions,
        "readings_after_lag": len(plan) - lag,
        "exact_mean_abs_change": _interval(change),
        "exact_largest_change": max(change),
        "reference": f"{reference[0]}-{reference[1]}",
        "reference_mean_abs_change": _mean(change_ref),
        "reference_mean_abs_error_at_end": _mean(gap),
    }


def reference_particles(st: dict, sessions: int, numbers=PARTICLE_NUMBERS, repeat: int = LONG_REPEAT) -> dict:
    """The change after the lag as the discrete filter with ``numbers`` particles sees it, on 200 readings."""
    model, plan, lag, index = model_of(st), tuple(st["long_cycle"]) * repeat, st["lag"], st["index"]
    change = {n: [] for n in numbers}
    last = {n: [] for n in numbers}
    brier_last = {n: [] for n in numbers}
    brier_lag = {n: [] for n in numbers}
    collapsed = dict.fromkeys(numbers, 0)
    for i in range(sessions):
        s = simulate_session(model, plan, stream_seed(SEED, 2, index, i))
        for k, n in enumerate(numbers):
            t = particle_filter(
                model, plan, s.readings, particles=n, kind="discrete", seed=stream_seed(SEED, 2, index, 100 + k, i)
            )
            frozen, final = fixed_lag_initial(t, lag), t.initial[-1]
            change[n].append(abs(frozen - final))
            last[n].append(final)
            brier_last[n].append((s.initial - final) ** 2)
            brier_lag[n].append((s.initial - frozen) ** 2)
            collapsed[n] += final in (0.0, 1.0)
    cells = {
        f"discrete-{n}": {
            "mean_abs_change_after_lag": _interval(change[n]),
            "collapsed_share": collapsed[n] / sessions,
            "brier_initial_last": _mean(brier_last[n]),
            "brier_initial_lag": _mean(brier_lag[n]),
            "brier_initial_last_minus_lag": _paired(brier_last[n], brier_lag[n]),
        }
        for n in numbers
    }
    pairs = {
        f"discrete-{a}-against-discrete-{b}": _mean([abs(x - y) for x, y in zip(last[a], last[b], strict=True)])
        for a, b in zip(numbers, numbers[1:], strict=False)
    }
    return {
        "lag": lag,
        "readings": len(plan),
        "sessions": sessions,
        "cells": cells,
        "mean_abs_difference_of_final_estimates": pairs,
    }


def _ranks(values) -> list[float]:
    """Ranks from 0, ties get the mean of their positions."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    j = 0
    while j < len(order):
        k = j
        while k + 1 < len(order) and values[order[k + 1]] == values[order[j]]:
            k += 1
        for m in range(j, k + 1):
            out[order[m]] = 0.5 * (j + k)
        j = k + 1
    return out


def spearman(a, b) -> float:
    """Rank correlation (Pearson correlation of the ranks)."""
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = _mean(ra), _mean(rb)
    num = fsum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    den = (fsum((x - ma) ** 2 for x in ra) * fsum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den


def ranks(results: dict) -> dict:
    """Rank correlations over the settings between registered figures and the setting's parameters."""
    settings = results["setting"]["settings"]
    d, e = results["campaigns"]["D"]["settings"], results["campaigns"]["E"]["settings"]
    discrete = [x["cells"]["discrete-64"]["mse_current"] for x in e]
    optimal = [x["cells"]["optimal-256"]["mse_current"] for x in e]
    ratio = [a / b for a, b in zip(optimal, discrete, strict=True)]
    change = [x["reference"]["mean_abs_change_after_lag"] for x in e]
    figures = {
        "mse_discrete_64": discrete,
        "mse_optimal_256": optimal,
        "ratio_optimal_256_over_discrete_64": ratio,
        "change_after_lag": change,
    }
    against = {name: [st[name] for st in settings] for name in RANK_PARAMETERS}
    against["short_plan_mse_discrete_16"] = [x["mse_current"]["discrete-16"] for x in d]
    against["reference_brier"] = [x["reference"]["brier_current"] for x in e]
    return {
        "settings": len(settings),
        "ratio_optimal_256_over_discrete_64": ratio,
        "spearman": {f: {name: spearman(v, w) for name, w in against.items()} for f, v in figures.items()},
    }


def _unit(job):
    part, st, kwargs = job
    if part == "tails":
        return part, st["index"], tails(st, **kwargs)
    if part == "exact_lag":
        return part, st["index"], exact_lag(st, **kwargs)
    return part, st["index"], reference_particles(st, **kwargs)


def run(
    jobs: int = 1,
    tail_settings=None,
    tail_sessions: int | None = None,
    exact_settings=None,
    exact_sessions: int = EXACT_SESSIONS,
    max_targets: int = MAX_TARGETS,
    exact_reference=EXACT_REFERENCE,
    particle_settings=None,
    particle_sessions: int = PARTICLE_SESSIONS,
    particle_numbers=PARTICLE_NUMBERS,
    repeat: int = LONG_REPEAT,
) -> dict:
    results = registered()
    settings = results["setting"]["settings"]
    base = results["setting"]["base_seed"]
    everything = range(len(settings))
    if particle_settings is None:
        change = [x["reference"]["mean_abs_change_after_lag"] for x in results["campaigns"]["E"]["settings"]]
        particle_settings = sorted(sorted(everything, key=lambda i: -change[i])[:PARTICLE_SETTINGS])
    tail_sessions = tail_sessions or results["setting"]["sessions"]["D"]
    work = [
        (
            "reference_particles",
            settings[i],
            {"sessions": particle_sessions, "numbers": particle_numbers, "repeat": repeat},
        )
        for i in particle_settings
    ]
    work += [
        (
            "exact_lag",
            settings[i],
            {"sessions": exact_sessions, "max_targets": max_targets, "reference": exact_reference},
        )
        for i in (everything if exact_settings is None else exact_settings)
    ]
    work += [
        ("tails", settings[i], {"base": base, "sessions": tail_sessions})
        for i in (everything if tail_settings is None else tail_settings)
    ]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            done = list(pool.map(_unit, work, chunksize=1))
    else:
        done = [_unit(job) for job in work]
    parts: dict = {"tails": {}, "exact_lag": {}, "reference_particles": {}}
    for part, index, value in done:
        parts[part][f"s{index:02d}"] = value
    for part in parts:
        parts[part] = dict(sorted(parts[part].items()))
    return {
        "schema": SCHEMA,
        "status": STATUS,
        "scope": PARTICLE_SCOPE,
        "setting": {
            "seed": SEED,
            "registered_seed_used_only_for": "tails (recomputation of registered sessions of campaign D)",
            "tail_cell": f"{TAIL_CELL[0]}-{TAIL_CELL[1]}",
            "tail_sessions": tail_sessions,
            "exact_sessions": exact_sessions,
            "exact_max_target_readings": max_targets,
            "particle_sessions": particle_sessions,
            "particle_numbers": list(particle_numbers),
            "particle_settings": [f"s{i:02d}" for i in particle_settings],
            "readings": len(settings[0]["long_cycle"]) * repeat,
        },
        "provenance": {
            "git_head": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
            "sha256_registered_results": hashlib.sha256(REGISTERED.read_bytes()).hexdigest(),
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        **parts,
        "ranks": ranks(results),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stdout", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="units to run in parallel (does not change any number)")
    args = ap.parse_args()
    out = json.dumps(run(jobs=args.jobs), indent=2) + "\n"
    if args.stdout:
        sys.stdout.write(out)
    else:
        OUTPUT.write_text(out, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
