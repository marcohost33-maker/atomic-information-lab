"""Runner for the pre-registered R39 campaigns (docs/HYBRID_LADDER_PROTOCOL.md): a noise ladder.

R38 found that the advantage of the discrete filter over a sampled filter with four times the
particles is not a constant of the model and can be reversed (docs/FINDINGS.md, N-64), and it
left open where that happens. This runner

* draws eight new parameter sets with their plans by the rule of R38 from a new seed and puts
  each of them on five fixed levels of measurement noise (campaign L, 200 readings, against a
  reference filter; campaign S, ten readings, against the exact filter), and
* records for every discrete filter its own effective number of components, a figure the filter
  has without any reference, to test whether it tells on which side of the reversal a cell lies.

Modes
-----
(no option)          the registered run; writes docs/HYBRID_LADDER_RESULTS.json
``--stdout``         the same, printed instead of written
``--replay-r38``     plumbing check on figures that are already public: the per-session function
                     of this runner, fed with the random streams of R38, must reproduce stored
                     figures of docs/HYBRID_BLIND_RESULTS.json; prints one PASS/FAIL line per figure
``--structure-only`` dry run on *pilot* settings (another seed, scaled-down session counts) that
                     prints whether the output is complete and finite -- never a figure or a
                     verdict; ``--scale`` and ``--base-seed`` are accepted only in this mode
``--settings``       print the drawn base settings and the digest of the design (no filter is run)

Sessions are independent and every random stream is derived from the base seed with
``stream_seed``, so ``--jobs`` only changes the wall-clock time, never a number.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from math import inf, isfinite
from pathlib import Path
from statistics import median
from sys import float_info

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import hybrid_blind as hb  # noqa: E402

from atomic_information_lab.hybrid import PARTICLE_SCOPE, particle_filter, simulate_session  # noqa: E402
from atomic_information_lab.paired import holm, sign_test, spearman, stream_seed  # noqa: E402

SCHEMA = "ail-hybrid-ladder-v1"
STATUS = "pre-registered; base settings never run before; the noise levels are fixed, not drawn"
BASE_SEED = 3920261208  # round 39, 2026-12-08; never used before this run
PILOT_SEED = 900391  # structure-only dry run; draws other base settings
RESULTS = ROOT / "docs" / "HYBRID_LADDER_RESULTS.json"
PROTOCOL = ROOT / "docs" / "HYBRID_LADDER_PROTOCOL.md"
R38_RESULTS = hb.RESULTS

# ---------------------------------------------------------------------------------------------
# design: eight base settings (rule of R38, new seed) times five noise levels
# ---------------------------------------------------------------------------------------------

BASE_INDICES = (0, 1, 2, 3, 8, 9, 10, 11)  # R38 rule: an index below 8 has reference readings
LEVELS = (0.5, 1.0, 2.0, 4.0, 8.0)  # factor on the noise variance of every action
DROPPED = ("noise_factor", "lag")  # drawn by the R38 rule, not used here


def strip(setting: dict) -> dict:
    """A setting drawn by the R38 rule without its noise factor (the ladder replaces it) and its lag."""
    return {key: value for key, value in setting.items() if key not in DROPPED}


def draw_bases(base: int = BASE_SEED) -> list[dict]:
    return [strip(hb.draw_setting(base, index)) for index in BASE_INDICES]


def design_digest(bases: list[dict]) -> str:
    design = {"levels": list(LEVELS), "bases": bases}
    return hashlib.sha256(json.dumps(design, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def cell_setting(base: dict, level: int) -> dict:
    return dict(base, noise_factor=LEVELS[level])


def cell_name(index: int, level: int) -> str:
    return f"s{index:02d}/x{LEVELS[level]:g}"


# ---------------------------------------------------------------------------------------------
# campaign constants
# ---------------------------------------------------------------------------------------------

SESSIONS = {"L": 300, "L_subset": 40, "S": 1000}
MINIMUM = {"L": 30, "L_subset": 2, "S": 30}
CHUNK = {"L": 50, "S": 500}
L_CELLS = (("discrete", 16), ("discrete", 64), ("optimal", 64), ("optimal", 256))
L_REFERENCE = ("discrete", 1024)
L_EXTRA = (("optimal", 4096), ("discrete", 4096))  # highest level, first L_subset sessions only
S_CELLS = (("discrete", 16), ("optimal", 16))
PAIRS = {  # (sampled filter, discrete filter); a positive difference favours the discrete filter
    "64": ("optimal-256", "discrete-64"),  # comparable cost
    "16": ("optimal-64", "discrete-16"),  # comparable cost
    "equal": ("optimal-64", "discrete-64"),  # equal number of components
}
DIAGNOSTIC = {"64": "discrete-64", "16": "discrete-16"}  # whose effective number of components
PARTICLES = {"64": 64, "16": 16}

# decision rules (docs/HYBRID_LADDER_PROTOCOL.md); a share (a, b) of n cells means ceil(a * n / b)
LEVEL = hb.LEVEL
REVERSED_SHARE = (5, 8)  # H31: of the base settings, at the highest level
ADVANTAGE_SHARE = (15, 16)  # H32: of the cells of the two lowest levels
EQUAL_SHARE = (17, 20)  # H33: of all cells
RANK_LIMIT = -0.95  # H34
THRESHOLD = (9, 16)  # H35, H36: the discrete filter is predicted to be ahead iff E_N < 9 N / 16
RULE_SHARE = {"64": (9, 10), "16": (17, 20)}  # H35, H36: of all cells
SAFE = (1, 4)  # H37: the zone E_N <= N / 4 ...
SAFE_RATIO = 2.0  # ... in which the ratio is at least 2 ...
SAFE_MIN_SHARE = (1, 5)  # ... and which holds at least a fifth of the cells
BRIER_Z_TOP = -4.0  # H38: pooled z at the highest level (sampled filter ahead)
BRIER_Z_LOW = 3.0  # H38: pooled z at the lowest level (discrete filter ahead)
REFERENCE_FACTOR = 4.0  # H39
FORECAST = {  # stated probabilities, fixed with the rules
    "H30": 0.9,
    "H31": 0.65,
    "H32": 0.9,
    "H33": 0.8,
    "H34": 0.7,
    "H35": 0.7,
    "H36": 0.85,
    "H37": 0.85,
    "H38": 0.9,
    "H39": 0.75,
    "H40": 0.95,
    "H41": 0.85,
}


def need(share: tuple[int, int], count: int) -> int:
    """The smallest whole number that is at least ``share[0] / share[1]`` of ``count``."""
    return -(-share[0] * count // share[1])


def _sign(a, b) -> dict:
    t = sign_test(a, b)
    return {"positive": t.positive, "negative": t.negative, "ties": t.ties, "share": t.share, "p_value": t.p_value}


def _ratio(a, b) -> dict | None:
    """Ratio of the two means with its interval; ``None`` when a mean is not positive."""
    if not hb._mean(a) > 0.0 or not hb._mean(b) > 0.0:
        return None
    return hb._ratio(a, b)


def _mark(tests: dict) -> dict:
    """Holm over all ``tests`` at once (level ``LEVEL``); marks each test."""
    names = list(tests)
    for name, rejected in zip(names, holm([tests[n]["p_value"] for n in names], LEVEL), strict=True):
        tests[name]["holm_rejected"] = rejected
    return tests


def _side(test: dict) -> int:
    """+1 / -1: Holm-rejected with the first sample larger / smaller; 0: not rejected."""
    if not test["holm_rejected"]:
        return 0
    if "difference" in test:
        return 1 if test["difference"] > 0.0 else -1
    return 1 if test["positive"] > test["negative"] else -1


# ---------------------------------------------------------------------------------------------
# what is kept of one session
# ---------------------------------------------------------------------------------------------


def ladder_session(
    model,
    plan,
    cells,
    reference,
    session_seed: int,
    filter_seeds,
    reference_seed: int,
    extra=(),
    extra_seeds=(),
) -> dict:
    """One session of a long plan: every cell against the truth and against a reference filter.

    Per cell: ``sq`` = mean squared difference of ``P(x = 1)`` to the reference over all readings,
    ``brier`` = mean squared difference to the hidden bit, ``ess`` = the filter's own effective
    number of components, ``1 / sum(w_i**2)`` after a reading and before the cut or resampling,
    averaged over the readings. ``extra`` cells are only compared with the reference.
    """
    s = simulate_session(model, plan, session_seed)
    t0 = time.perf_counter()
    ref = particle_filter(model, plan, s.readings, particles=reference[1], kind=reference[0], seed=reference_seed)
    row = {
        "reference": {
            "brier": hb._mean([(x - p) ** 2 for x, p in zip(s.states, ref.current, strict=True)]),
            "ess": hb._mean(ref.ess),
            "seconds": time.perf_counter() - t0,
        }
    }
    for cell, seed in zip(cells, filter_seeds, strict=True):
        t0 = time.perf_counter()
        t = particle_filter(model, plan, s.readings, particles=cell[1], kind=cell[0], seed=seed)
        seconds = time.perf_counter() - t0
        row[hb._label(cell)] = {
            "sq": hb._mean([(a - b) ** 2 for a, b in zip(t.current, ref.current, strict=True)]),
            "brier": hb._mean([(x - q) ** 2 for x, q in zip(s.states, t.current, strict=True)]),
            "ess": hb._mean(t.ess),
            "seconds": seconds,
        }
    for cell, seed in zip(extra, extra_seeds, strict=True):
        t = particle_filter(model, plan, s.readings, particles=cell[1], kind=cell[0], seed=seed)
        row["extra-" + hb._label(cell)] = hb._mean([(a - b) ** 2 for a, b in zip(t.current, ref.current, strict=True)])
    return row


# ---------------------------------------------------------------------------------------------
# work units (campaign, base setting, level, sessions start..stop); streams (seed, campaign, ...)
# ---------------------------------------------------------------------------------------------


def _work(job) -> tuple:
    campaign, index, level, start, stop, seed, st, subset = job
    t0 = time.perf_counter()
    model = hb.model_of(st)
    rows = []
    if campaign == "L":
        plan = st["long_cycle"] * hb.LONG_REPEAT
        top = level == len(LEVELS) - 1
        for i in range(start, stop):
            seeds = [stream_seed(seed, 1, index, level, 1000 + k, i) for k in range(len(L_CELLS))]
            extra = L_EXTRA if top and i < subset else ()
            extra_seeds = [stream_seed(seed, 1, index, level, 2000 + k, i) for k in range(len(extra))]
            rows.append(
                ladder_session(
                    model,
                    plan,
                    L_CELLS,
                    L_REFERENCE,
                    stream_seed(seed, 1, index, level, i),
                    seeds,
                    stream_seed(seed, 1, index, level, 999, i),
                    extra,
                    extra_seeds,
                )
            )
    elif campaign == "S":
        plan = st["short_plan"]
        for i in range(start, stop):
            seeds = [stream_seed(seed, 2, index, level, 1000 + k, i) for k in range(len(S_CELLS))]
            rows.append(hb.short_session(model, plan, S_CELLS, stream_seed(seed, 2, index, level, i), seeds))
    else:
        raise ValueError(f"unknown campaign {campaign!r}")
    return campaign, index, level, start, rows, time.perf_counter() - t0


def _jobs(counts: dict, bases: list[dict], seed: int) -> list[tuple]:
    def chunks(campaign: str, total: int, first: int = 0):
        edges = sorted({0, total, *([first] if 0 < first < total else []), *range(first, total, CHUNK[campaign])})
        return list(zip(edges, edges[1:], strict=False))

    top = len(LEVELS) - 1
    jobs = []
    for level in reversed(range(len(LEVELS))):  # the costly units (highest level, large filters) first
        for base in bases:
            st = cell_setting(base, level)
            for start, stop in chunks("L", counts["L"], counts["L_subset"] if level == top else 0):
                jobs.append(("L", base["index"], level, start, stop, seed, st, counts["L_subset"]))
    for level in range(len(LEVELS)):
        for base in bases:
            st = cell_setting(base, level)
            for start, stop in chunks("S", counts["S"]):
                jobs.append(("S", base["index"], level, start, stop, seed, st, 0))
    return jobs


def _collect(done) -> tuple[dict, dict]:
    """Rows per (campaign, base setting, level) in session order, and the summed seconds per campaign."""
    parts: dict = {}
    seconds: dict = {}
    for campaign, index, level, start, rows, secs in done:
        parts.setdefault((campaign, index, level), []).append((start, rows))
        seconds[campaign] = seconds.get(campaign, 0.0) + secs
    rows = {
        key: [r for _start, chunk in sorted(value, key=lambda c: c[0]) for r in chunk] for key, value in parts.items()
    }
    return rows, seconds


# ---------------------------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------------------------


def _col(rows, cell: str, key: str) -> list[float]:
    return [r[cell][key] for r in rows]


def aggregate_l(rows, subset: int, top: bool) -> dict:
    labels = [hb._label(c) for c in L_CELLS]
    ref = [r["reference"] for r in rows]
    cells = {
        c: {
            "mse": hb._mean(_col(rows, c, "sq")),
            "median": median(_col(rows, c, "sq")),
            "brier": hb._mean(_col(rows, c, "brier")),
            "ess": hb._mean(_col(rows, c, "ess")),
            "seconds_per_session": hb._mean(_col(rows, c, "seconds")),
        }
        for c in labels
    }
    pairs = {}
    for name, (a, b) in PAIRS.items():
        sq_a, sq_b = _col(rows, a, "sq"), _col(rows, b, "sq")
        pairs[name] = {
            "mse": hb._paired(sq_a, sq_b),
            "ratio": _ratio(sq_a, sq_b),
            "sign": _sign(sq_a, sq_b),
            "brier": hb._paired(_col(rows, a, "brier"), _col(rows, b, "brier")),
        }
    out = {
        "sessions": len(rows),
        "reference": {
            "cell": hb._label(L_REFERENCE),
            "brier": hb._mean([r["brier"] for r in ref]),
            "ess": hb._mean([r["ess"] for r in ref]),
            "seconds_per_session": hb._mean([r["seconds"] for r in ref]),
        },
        "cells": cells,
        "pairs": pairs,
    }
    if top:
        head = rows[:subset]
        out["subset"] = {
            "sessions": len(head),
            "mse_optimal_256": hb._mean(_col(head, "optimal-256", "sq")),
            "mse_discrete_64": hb._mean(_col(head, "discrete-64", "sq")),
            **{
                "mse_" + hb._label(c).replace("-", "_"): hb._mean([r["extra-" + hb._label(c)] for r in head])
                for c in L_EXTRA
            },
        }
    return out


def aggregate_s(rows) -> dict:
    d, o = _col(rows, "discrete-16", "sq_current"), _col(rows, "optimal-16", "sq_current")
    mse_d, mse_o = hb._mean(d), hb._mean(o)
    return {
        "sessions": len(rows),
        "exact_components": hb._mean([r["components"] for r in rows]),
        "mse": {"discrete-16": mse_d, "optimal-16": mse_o},
        "median": {"discrete-16": median(d), "optimal-16": median(o)},
        "factor_optimal_over_discrete": mse_o / mse_d if mse_d > 0.0 else None,
        "optimal_minus_discrete": hb._paired(o, d),
        "sign": _sign(o, d),
    }


# ---------------------------------------------------------------------------------------------
# decision rules
# ---------------------------------------------------------------------------------------------


def _name(cell: dict) -> str:
    return cell_name(cell["base"], cell["level"])


def _means(cell: dict, pair: str) -> tuple[float, float]:
    a, b = PAIRS[pair]
    return cell["cells"][a]["mse"], cell["cells"][b]["mse"]


def _r(cell: dict, pair: str) -> float:
    """MSE of the sampled filter over MSE of the discrete filter; a zero denominator counts as infinite."""
    a, b = _means(cell, pair)
    return a / b if b > 0.0 else inf


def _json_ratio(value: float) -> float | None:
    return value if isfinite(value) else None


def _below(c1: dict, c2: dict, pair: str) -> bool:
    """Is the ratio of ``c1`` strictly below that of ``c2``? (cross-multiplied; no division)"""
    a1, b1 = _means(c1, pair)
    a2, b2 = _means(c2, pair)
    return a1 * b2 < a2 * b1


def decide(l_cells: list[dict], s_cells: list[dict]) -> dict:
    """The twelve verdicts from the aggregated figures (rules of docs/HYBRID_LADDER_PROTOCOL.md)."""
    bases = sorted({c["base"] for c in l_cells})
    levels = sorted({c["level"] for c in l_cells})
    if len(l_cells) != len(bases) * len(levels) or len(levels) != len(LEVELS) or len(s_cells) != len(l_cells):
        raise ValueError("the cells do not form the full grid of base settings and levels")
    by = {(c["base"], c["level"]): c for c in l_cells}
    low, top = levels[0], levels[-1]
    families = {
        (pair, kind): _mark({_name(c): dict(c["pairs"][pair][kind]) for c in l_cells})
        for pair in PAIRS
        for kind in ("mse", "sign")
    }
    sides = {key: {cell: _side(test) for cell, test in tests.items()} for key, tests in families.items()}

    def at(level: int) -> list[str]:
        return [_name(by[b, level]) for b in bases]

    # H30: the ratio falls along the ladder
    falls = {}
    for b in bases:
        c = [by[b, level] for level in levels]
        falls[f"s{b:02d}"] = (
            _below(c[1], c[0], "64")
            and _below(c[2], c[1], "64")
            and _below(c[3], c[2], "64")
            and _below(c[4], c[2], "64")
        )
    ratios = {pair: {_name(c): _r(c, pair) for c in l_cells} for pair in PAIRS}

    # H31: reversed at the highest level; H32: ahead at the two lowest
    reversed_top = sum(sides["64", "mse"][cell] == -1 for cell in at(top))
    low_cells = [cell for level in levels[:2] for cell in at(level)]
    ahead_low = sum(
        families["64", "mse"][cell]["difference"] > 0.0 and sides["64", "sign"][cell] == 1 for cell in low_cells
    )

    # H33: equal number of components
    equal_positive = sum(v == 1 for v in sides["equal", "mse"].values())
    equal_negative = sum(v == -1 for v in sides["equal", "mse"].values())

    # H34 to H37: the filter's own effective number of components
    ess = {pair: {_name(c): c["cells"][DIAGNOSTIC[pair]]["ess"] for c in l_cells} for pair in DIAGNOSTIC}
    cells = list(ess["64"])
    # an infinite ratio ranks above every finite one (the rank correlation takes finite numbers only)
    rank = spearman([ess["64"][c] for c in cells], [min(ratios["64"][c], float_info.max) for c in cells])
    rule, zone = {}, {}
    for pair, n in PARTICLES.items():
        predicted = {c: THRESHOLD[1] * ess[pair][c] < THRESHOLD[0] * n for c in cells}
        ahead = {c: families[pair, "mse"][c]["difference"] > 0.0 for c in cells}
        wrong = [c for c in cells if predicted[c] != ahead[c]]
        rule[pair] = {
            "threshold": THRESHOLD[0] * n / THRESHOLD[1],
            "correct": len(cells) - len(wrong),
            "required": need(RULE_SHARE[pair], len(cells)),
            "wrong": wrong,
        }
        inside = [c for c in cells if SAFE[1] * ess[pair][c] <= SAFE[0] * n]
        zone[pair] = {
            "limit": SAFE[0] * n / SAFE[1],
            "cells": len(inside),
            "required_cells": need(SAFE_MIN_SHARE, len(cells)),
            "smallest_ratio": _json_ratio(min((ratios[pair][c] for c in inside), default=inf)),
            "below": [c for c in inside if ratios[pair][c] < SAFE_RATIO],
        }

    # H38: without the reference; H39: the reference at the highest level
    brier = {
        "top": hb.pooled_z(by[b, top]["pairs"]["16"]["brier"] for b in bases),
        "low": hb.pooled_z(by[b, low]["pairs"]["16"]["brier"] for b in bases),
    }
    reference = {
        _name(by[b, top]): {
            "mse_optimal_256": by[b, top]["subset"]["mse_optimal_256"],
            "mse_optimal_large": by[b, top]["subset"]["mse_" + hb._label(L_EXTRA[0]).replace("-", "_")],
        }
        for b in bases
    }

    # H40: short plans, sign test; H41: the two tests do not contradict each other
    short = _mark({_name(c): dict(c["sign"]) for c in s_cells})
    short_ahead = sum(_side(t) == 1 for t in short.values())
    contradictions = [c for c in cells if sides["64", "mse"][c] * sides["64", "sign"][c] == -1]

    out = {
        "H30": {
            "verdict": hb._verdict(all(falls.values())),
            "falls": falls,
            "ratios": {c: _json_ratio(v) for c, v in ratios["64"].items()},
        },
        "H31": {
            "verdict": hb._verdict(reversed_top >= need(REVERSED_SHARE, len(bases))),
            "negative_rejected_at_highest_level": reversed_top,
            "required": need(REVERSED_SHARE, len(bases)),
            "tests": {c: families["64", "mse"][c] for c in at(top)},
        },
        "H32": {
            "verdict": hb._verdict(ahead_low >= need(ADVANTAGE_SHARE, len(low_cells))),
            "ahead_at_two_lowest_levels": ahead_low,
            "required": need(ADVANTAGE_SHARE, len(low_cells)),
            "tests": {c: {"mse": families["64", "mse"][c], "sign": families["64", "sign"][c]} for c in low_cells},
        },
        "H33": {
            "verdict": hb._verdict(equal_negative == 0 and equal_positive >= need(EQUAL_SHARE, len(cells))),
            "positive_rejected": equal_positive,
            "negative_rejected": equal_negative,
            "required": need(EQUAL_SHARE, len(cells)),
            "tests": families["equal", "mse"],
        },
        "H34": {"verdict": hb._verdict(rank <= RANK_LIMIT), "rank_correlation": rank, "limit": RANK_LIMIT},
        "H35": {"verdict": hb._verdict(rule["64"]["correct"] >= rule["64"]["required"]), **rule["64"]},
        "H36": {"verdict": hb._verdict(rule["16"]["correct"] >= rule["16"]["required"]), **rule["16"]},
        "H37": {
            "verdict": hb._verdict(all(not z["below"] and z["cells"] >= z["required_cells"] for z in zone.values())),
            "ratio_required": SAFE_RATIO,
            "zones": zone,
        },
        "H38": {
            "verdict": hb._verdict(brier["top"] <= BRIER_Z_TOP and brier["low"] >= BRIER_Z_LOW),
            "pooled_z": brier,
            "limits": {"top": BRIER_Z_TOP, "low": BRIER_Z_LOW},
        },
        "H39": {
            "verdict": hb._verdict(
                all(REFERENCE_FACTOR * v["mse_optimal_large"] <= v["mse_optimal_256"] for v in reference.values())
            ),
            "factor_required": REFERENCE_FACTOR,
            "cells": reference,
        },
        "H40": {
            "verdict": hb._verdict(short_ahead == len(short)),
            "discrete_closer_and_rejected": short_ahead,
            "required": len(short),
            "tests": short,
        },
        "H41": {
            "verdict": hb._verdict(not contradictions),
            "contradictions": contradictions,
            "sides": {c: {"mse": sides["64", "mse"][c], "sign": sides["64", "sign"][c]} for c in cells},
        },
    }
    for key, p in FORECAST.items():
        out[key] = {"stated_probability": p, **out[key]}
    return out


def diagnostic_table(l_cells: list[dict]) -> dict:
    """Per cell: effective numbers of components and the ratios they are compared with (for reading)."""
    return {
        cell_name(c["base"], c["level"]): {
            "ess_discrete_64": c["cells"]["discrete-64"]["ess"],
            "ess_discrete_16": c["cells"]["discrete-16"]["ess"],
            "ratio_64": _json_ratio(_r(c, "64")),
            "ratio_16": _json_ratio(_r(c, "16")),
            "ratio_equal": _json_ratio(_r(c, "equal")),
        }
        for c in l_cells
    }


def forecast_score(predictions: dict) -> dict:
    """How the stated probabilities did: Brier score of the twelve forecasts."""
    hits = [1.0 if p["verdict"] == "CONFIRMED" else 0.0 for p in predictions.values()]
    stated = [p["stated_probability"] for p in predictions.values()]
    return {
        "confirmed": int(sum(hits)),
        "expected": hb._mean(stated) * len(stated),
        "brier": hb._mean([(q - h) ** 2 for q, h in zip(stated, hits, strict=True)]),
        "brier_if_exactly_right": hb._mean([q * (1.0 - q) for q in stated]),
    }


# ---------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------


def _counts(scale: float) -> dict:
    counts = {key: max(MINIMUM[key], round(n * scale)) for key, n in SESSIONS.items()}
    counts["L_subset"] = min(counts["L_subset"], counts["L"])
    return counts


def run_design(bases: list[dict], counts: dict, seed: int, jobs: int = 1) -> tuple[list[dict], list[dict], dict]:
    """Both campaigns on ``bases`` times ``LEVELS``; aggregated cells of L and of S, CPU seconds."""
    work = _jobs(counts, bases, seed)
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            done = list(pool.map(_work, work, chunksize=1))
    else:
        done = [_work(job) for job in work]
    rows, seconds = _collect(done)
    top = len(LEVELS) - 1
    l_cells, s_cells = [], []
    for base in bases:
        for level in range(len(LEVELS)):
            head = {
                "name": cell_name(base["index"], level),
                "base": base["index"],
                "level": level,
                "noise_factor": LEVELS[level],
            }
            l_cells.append({**head, **aggregate_l(rows["L", base["index"], level], counts["L_subset"], level == top)})
            s_cells.append({**head, **aggregate_s(rows["S", base["index"], level])})
    return l_cells, s_cells, seconds


def run(scale: float = 1.0, jobs: int = 1, base: int = BASE_SEED) -> dict:
    counts = _counts(scale)
    bases = draw_bases(base)
    l_cells, s_cells, seconds = run_design(bases, counts, base, jobs)
    predictions = decide(l_cells, s_cells)
    module_dir = ROOT / "src" / "atomic_information_lab"
    return {
        "schema": SCHEMA,
        "status": STATUS,
        "scope": PARTICLE_SCOPE,
        "setting": {
            "base_seed": base,
            "scale": scale,
            "sessions": counts,
            "base_indices": list(BASE_INDICES),
            "levels": list(LEVELS),
            "bases": bases,
            "design_digest": design_digest(bases),
            "readings": {"short": hb.SHORT_READINGS, "long": hb.CYCLE_READINGS * hb.LONG_REPEAT},
            "l_cells": [hb._label(c) for c in L_CELLS],
            "l_reference": hb._label(L_REFERENCE),
            "l_extra": [hb._label(c) for c in L_EXTRA],
            "s_cells": [hb._label(c) for c in S_CELLS],
            "pairs": {key: list(value) for key, value in PAIRS.items()},
            "level": LEVEL,
        },
        "provenance": {
            "git_head": hb._git("rev-parse", "HEAD"),
            "dirty": bool(hb._git("status", "--porcelain", "--untracked-files=no")),
            "sha256_protocol": hb._sha(PROTOCOL) if PROTOCOL.exists() else "missing",
            "sha256_runner": hb._sha(Path(__file__)),
            "sha256_r38_runner": hb._sha(Path(hb.__file__)),
            "sha256_hybrid": hb._sha(module_dir / "hybrid.py"),
            "sha256_paired": hb._sha(module_dir / "paired.py"),
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "predictions": predictions,
        "forecast": forecast_score(predictions),
        "diagnostic": diagnostic_table(l_cells),
        "campaigns": {"L": {"cells": l_cells}, "S": {"cells": s_cells}},
        "cpu_seconds_machine_dependent": seconds,
    }


# ---------------------------------------------------------------------------------------------
# plumbing checks that show no new figure
# ---------------------------------------------------------------------------------------------


def structure_report(out: dict) -> dict:
    """What may be seen of a dry run: completeness and finiteness, no figure and no verdict."""
    leaves = list(hb._leaves(out))
    numbers = [v for _p, v in leaves if isinstance(v, float)]
    verdicts = [p.get("verdict") for p in out["predictions"].values()]
    return {
        "schema": out["schema"],
        "base_seed": out["setting"]["base_seed"],
        "sessions": out["setting"]["sessions"],
        "bases": len(out["setting"]["bases"]),
        "levels": len(out["setting"]["levels"]),
        "predictions": sorted(out["predictions"], key=lambda k: int(k[1:])),
        "every_prediction_has_a_verdict": all(v in ("CONFIRMED", "REFUTED") for v in verdicts),
        "every_prediction_has_a_probability": all("stated_probability" in p for p in out["predictions"].values()),
        "numbers": len(numbers),
        "non_finite_numbers": sum(not isfinite(v) for v in numbers),
        "missing_values": sum(v is None for _p, v in leaves),
        "campaign_cells": {key: len(value["cells"]) for key, value in out["campaigns"].items()},
        "campaign_sessions": {
            key: sorted({c["sessions"] for c in value["cells"]}) for key, value in out["campaigns"].items()
        },
        "subset_sessions": sorted({c["subset"]["sessions"] for c in out["campaigns"]["L"]["cells"] if "subset" in c}),
        "cpu_seconds_machine_dependent": out["cpu_seconds_machine_dependent"],
    }


R38_REPLAY_SETTINGS = (0, 8)  # one with and one without reference readings
R38_E_CELLS = hb.E_CELLS  # the position of a cell in this tuple is part of its R38 stream


def _replay(job) -> list:
    index, st, start, stop = job
    base = hb.BASE_SEED
    model, plan = hb.model_of(st), st["long_cycle"] * hb.LONG_REPEAT
    cells = (("discrete", 64), ("optimal", 256))
    rows = []
    for i in range(start, stop):
        seeds = [stream_seed(base, 2, index, 1000 + R38_E_CELLS.index(c), i) for c in cells]
        rows.append(
            ladder_session(
                model,
                plan,
                cells,
                hb.E_REFERENCE,
                stream_seed(base, 2, index, i),
                seeds,
                stream_seed(base, 2, index, 999, i),
            )
        )
    return rows


def replay_r38(jobs: int = 1, settings=R38_REPLAY_SETTINGS) -> list[tuple[str, float, float]]:
    """(figure, stored, recomputed): ``ladder_session`` on the registered streams of R38, campaign E.

    The stored figures are the means over the first forty sessions of a setting (``subset``).
    """
    stored = json.loads(R38_RESULTS.read_text(encoding="utf-8"))
    drawn = stored["setting"]["settings"]
    work = []
    for index in settings:
        sessions = stored["campaigns"]["E"]["settings"][index]["subset_sessions"]
        step = max(1, sessions // max(1, jobs))
        work += [(index, drawn[index], a, min(sessions, a + step)) for a in range(0, sessions, step)]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            done = list(pool.map(_replay, work, chunksize=1))
    else:
        done = [_replay(job) for job in work]
    out = []
    for index in settings:
        rows = [r for job, part in zip(work, done, strict=True) if job[0] == index for r in part]
        subset = stored["campaigns"]["E"]["settings"][index]["subset"]
        for key, cell in (("mse_discrete_64", "discrete-64"), ("mse_optimal_256", "optimal-256")):
            out.append((f"E/s{index:02d}/subset/{key}", subset[key], hb._mean(_col(rows, cell, "sq"))))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stdout", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="work units to run in parallel (does not change any number)")
    ap.add_argument("--replay-r38", action="store_true")
    ap.add_argument("--structure-only", action="store_true")
    ap.add_argument("--settings", action="store_true")
    ap.add_argument("--scale", type=float, default=None, help="only with --structure-only")
    ap.add_argument("--base-seed", type=int, default=None, help="only with --structure-only")
    args = ap.parse_args(argv)
    if (args.scale is not None or args.base_seed is not None) and not args.structure_only:
        ap.error("--scale and --base-seed are accepted only together with --structure-only")
    if sum((args.replay_r38, args.structure_only, args.settings)) > 1:
        ap.error("--replay-r38, --structure-only and --settings are exclusive")
    if args.settings:
        bases = draw_bases()
        design = {"levels": list(LEVELS), "bases": bases, "design_digest": design_digest(bases)}
        sys.stdout.write(json.dumps(design, indent=1) + "\n")
        return 0
    if args.replay_r38:
        ok = True
        for figure, stored, recomputed in replay_r38(args.jobs):
            good = hb.same(stored, recomputed)
            ok = ok and good
            print(f"{'PASS' if good else 'FAIL'}  {figure}  stored={stored!r}  recomputed={recomputed!r}")
        return 0 if ok else 1
    if args.structure_only:
        base = PILOT_SEED if args.base_seed is None else args.base_seed
        if base == BASE_SEED:
            ap.error("the registered seed is not available for a dry run")
        out = run(0.1 if args.scale is None else args.scale, args.jobs, base)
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
