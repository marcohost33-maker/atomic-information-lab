"""Exploratory long-run check of the R37 filters (post hoc, NOT pre-registered).

Campaign B of the registered run (docs/HYBRID_RESULTS.json) left a question open: against the
reference, the error of the discrete filter grew from the first to the last quarter of 200
readings (N = 64: 1.1e-7 to 2.3e-6). This script follows the filters over a sequence ten times
longer and reports every quantity per block of 200 readings, so that growth and saturation can be
told apart. It was written after the registered results were seen: its numbers are descriptive
and carry no confirmatory weight. It uses its own base seed, never the registered one.

Writes docs/HYBRID_LONG_RUN.json (or stdout with --stdout). Sessions are independent, so
``--jobs`` only changes the wall-clock time, never a number.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from math import fsum
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from atomic_information_lab.hybrid import (  # noqa: E402
    DEFAULT_HYBRID_MODEL,
    PARTICLE_SCOPE,
    fixed_lag_initial,
    particle_filter,
    simulate_session,
)
from atomic_information_lab.paired import paired_difference, predictive_check, stream_seed  # noqa: E402

SCHEMA = "ail-hybrid-long-run-v1"
STATUS = "exploratory, post hoc, not pre-registered"
BASE_SEED = 900006  # not the registered seed 20261207
MODEL = DEFAULT_HYBRID_MODEL
CYCLE = ("fast", "fast", "precise", "reference")
REPEAT = 500  # 2000 readings
BLOCK = 200
SESSIONS = 40
CELLS = (("discrete", 16), ("discrete", 64), ("optimal", 256), ("bootstrap", 256))
REFERENCE = ("discrete", 1024)
LAG = 16
LEVEL = 0.05


def _label(cell) -> str:
    return f"{cell[0]}-{cell[1]}"


def _mean(values) -> float:
    return fsum(values) / len(values)


def _blocks(values, block: int) -> list[float]:
    return [_mean(values[j : j + block]) for j in range(0, len(values), block)]


def _paired(a, b) -> dict:
    d = paired_difference(a, b)
    return {"difference": d.difference, "std_error": d.std_error, "low": d.low, "high": d.high, "p_value": d.p_value}


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _session(job) -> dict:
    """Everything that is kept of one session (streams: session ``(base, i)``, filter ``(base, 1000 + k, i)``)."""
    i, base, repeat, block, cells, reference, lag = job
    plan = CYCLE * repeat
    s = simulate_session(MODEL, plan, stream_seed(base, i))
    ref = particle_filter(
        MODEL, plan, s.readings, particles=reference[1], kind=reference[0], seed=stream_seed(base, 999, i)
    )
    ref_lag = fixed_lag_initial(ref, lag)
    row = {
        "reference": {
            "brier": _blocks([(x - p) ** 2 for x, p in zip(s.states, ref.current, strict=True)], block),
            "expected_brier": _blocks([p * (1.0 - p) for p in ref.current], block),
            "reject": float(predictive_check(ref.pit, LEVEL).reject),
            "initial_shift": abs(ref.initial[-1] - ref_lag),
        }
    }
    for k, cell in enumerate(cells):
        t = particle_filter(
            MODEL, plan, s.readings, particles=cell[1], kind=cell[0], seed=stream_seed(base, 1000 + k, i)
        )
        row[_label(cell)] = {
            "mse": _blocks([(a - b) ** 2 for a, b in zip(t.current, ref.current, strict=True)], block),
            "ess": _blocks(t.ess, block),
            "reject": float(predictive_check(t.pit, LEVEL).reject),
            "initial_last": (ref_lag - t.initial[-1]) ** 2,
            "initial_lag": (ref_lag - fixed_lag_initial(t, lag)) ** 2,
            "collapsed": 1.0 if t.initial[-1] in (0.0, 1.0) else 0.0,
            "loglik_error": t.log_likelihood[-1] - ref.log_likelihood[-1],
        }
    return row


def run(
    sessions: int = SESSIONS,
    repeat: int = REPEAT,
    block: int = BLOCK,
    cells=CELLS,
    reference=REFERENCE,
    lag: int = LAG,
    base: int = BASE_SEED,
    jobs: int = 1,
) -> dict:
    readings = len(CYCLE) * repeat
    if readings % block or readings // block < 4:
        raise ValueError("need at least four whole blocks")
    work = [(i, base, repeat, block, tuple(cells), tuple(reference), lag) for i in range(sessions)]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(_session, work))
    else:
        rows = [_session(job) for job in work]
    n_blocks = readings // block

    def per_block(name: str, key: str) -> list[float]:
        return [_mean([r[name][key][j] for r in rows]) for j in range(n_blocks)]

    def column(name: str, key: str) -> list[float]:
        return [r[name][key] for r in rows]

    out_cells = {}
    for cell in cells:
        name = _label(cell)
        errors = column(name, "loglik_error")
        mean_err = _mean(errors)
        out_cells[name] = {
            "mse_current_by_block": per_block(name, "mse"),
            "ess_by_block": per_block(name, "ess"),
            "last_block_minus_second_block": _paired(
                [r[name]["mse"][-1] for r in rows], [r[name]["mse"][1] for r in rows]
            ),
            "second_half_minus_blocks_2_to_5": _paired(
                [_mean(r[name]["mse"][n_blocks // 2 :]) for r in rows],
                [_mean(r[name]["mse"][1 : n_blocks // 2]) for r in rows],
            ),
            "check_rejection_rate": _mean(column(name, "reject")),
            "initial_collapsed_share": _mean(column(name, "collapsed")),
            "mse_initial_last": _mean(column(name, "initial_last")),
            "mse_initial_lag": _mean(column(name, "initial_lag")),
            "loglik_error_mean": mean_err,
            "loglik_error_sd": (fsum((v - mean_err) ** 2 for v in errors) / (sessions - 1)) ** 0.5,
        }
    return {
        "schema": SCHEMA,
        "status": STATUS,
        "scope": PARTICLE_SCOPE,
        "setting": {
            "base_seed": base,
            "sessions": sessions,
            "readings": readings,
            "block": block,
            "cycle": list(CYCLE),
            "cells": [_label(c) for c in cells],
            "reference": _label(reference),
            "lag": lag,
            "level": LEVEL,
        },
        "provenance": {
            "git_head": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "reference": {
            "brier_current_by_block": per_block("reference", "brier"),
            "expected_brier_current_by_block": per_block("reference", "expected_brier"),
            "calibration": _paired(
                [_mean(r["reference"]["brier"]) for r in rows], [_mean(r["reference"]["expected_brier"]) for r in rows]
            ),
            "check_rejection_rate": _mean(column("reference", "reject")),
            "mean_abs_change_of_initial_after_lag": _mean(column("reference", "initial_shift")),
        },
        "cells": out_cells,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stdout", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="sessions to run in parallel (does not change any number)")
    args = ap.parse_args()
    out = json.dumps(run(jobs=args.jobs), indent=2) + "\n"
    if args.stdout:
        sys.stdout.write(out)
    else:
        (ROOT / "docs" / "HYBRID_LONG_RUN.json").write_text(out, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
