"""Runner for the pre-registered R40 campaigns (docs/HYBRID_TRANSFER_PROTOCOL.md): a transfer test.

R38 and R39 found a rule that tells from the discrete filter's own weights on which side of the
reversal a cell lies: ``discrete-N`` is ahead of ``optimal-4N`` exactly if its effective number of
components ``E_N`` is below ``9 N / 16`` (fitted on R38, right in 80 of 80 cells of R39). The
review of R39 (NR-01 to NR-03, docs/HYBRID_LADDER_PROTOCOL.md) named three weaknesses of that
evidence: it was judged against a reference filter of the same family, its 40 cells were counted
as if they were independent, and its thresholds were fitted on neighbouring data. This runner

* draws twenty new base settings, ten by the rule of R38 and ten from a wider box outside it,
  with new plan lengths, and puts each on six fixed noise levels (120 cells),
* scores every filter against the simulated bit, whose expected Brier difference between two
  filters equals their difference against the exact posterior (no reference filter is run),
* keeps the thresholds of R38 and R39 as they were, for two new numbers of particles, and
* tests the rule with the base setting as the unit: one value per base setting and an exact
  sign-flip test over the base settings, four such tests under one Holm family.

Campaign S, on short plans where the exact filter runs, is a positive control of the scoring: it
compares the Brier difference against the simulated bit with the difference against the exact
posterior. If the control fails, every verdict is VOID.

Modes
-----
(no option)          the registered run; writes docs/HYBRID_TRANSFER_RESULTS.json
``--stdout``         the same, printed instead of written
``--replay-r39``     plumbing check on figures that are already public: the per-session function
                     of this runner, fed with the random streams of R39, must reproduce stored
                     Brier scores of docs/HYBRID_LADDER_RESULTS.json; prints PASS/FAIL per figure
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
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from math import erfc, fsum, isfinite, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import hybrid_blind as hb  # noqa: E402
import hybrid_ladder as hl  # noqa: E402

from atomic_information_lab.hybrid import PARTICLE_SCOPE, exact_filter, particle_filter, simulate_session  # noqa: E402
from atomic_information_lab.paired import (  # noqa: E402
    cluster_t_test,
    holm,
    sign_flip_test,
    spearman,
    stream_seed,
)

SCHEMA = "ail-hybrid-transfer-v1"
STATUS = "pre-registered; base settings never run before; thresholds of R38 and R39 kept unchanged"
BASE_SEED = 4020261215  # round 40, 2026-12-15; never used before this run
PILOT_SEED = 900040  # exploration and structure-only dry run; draws other base settings
RESULTS = ROOT / "docs" / "HYBRID_TRANSFER_RESULTS.json"
PROTOCOL = ROOT / "docs" / "HYBRID_TRANSFER_PROTOCOL.md"
R39_RESULTS = hl.RESULTS

# ---------------------------------------------------------------------------------------------
# design: twenty base settings (ten inside the region of R38, ten outside), six noise levels
# ---------------------------------------------------------------------------------------------

N_BASES = 20  # the most clusters ``sign_flip_test`` enumerates
N_INSIDE = 10  # indices 0..9: the ranges of R38; 10..19: the wide box, at least two values outside
CONTINUOUS = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var")
INSIDE = {name: hb.RANGES[name] for name in CONTINUOUS}
DEFAULT = hb.DEFAULT
WIDE = {  # (low, high, scale); centred on the R37 defaults like the ranges of R38, but wider
    "k01": (DEFAULT.k01 / 9.0, DEFAULT.k01 * 9.0, "log"),
    "k10": (DEFAULT.k10 / 9.0, DEFAULT.k10 * 9.0, "log"),
    "prior_one": (0.05, 0.95, "linear"),
    "bias_prior_var": (DEFAULT.bias_prior_var / 16.0, DEFAULT.bias_prior_var * 16.0, "log"),
    "bias_drift_var": (DEFAULT.bias_drift_var / 30.0, DEFAULT.bias_drift_var * 30.0, "log"),
}
AR = {"inside": hb.AR_RANGE, "outside": (0.8, 1.0)}  # with probability one half; else the random walk
MIN_OUTSIDE = 2  # of the five continuous values, outside the ranges of R38 (wide box only)
MAX_ATTEMPTS = 1000  # draws of the wide box before giving up (never reached for the seeds used)
SHORT_READINGS = 12
SHORT_MIN_TARGET = 6
CYCLE_READINGS = 5
CYCLE_MIN_TARGET = 2
LONG_REPEAT = 20  # 100 readings
LEVELS = (0.35, 0.7, 1.4, 2.8, 5.6, 11.2)  # factor on the noise variance of every action


def stratum_of(index: int) -> str:
    return "inside" if index < N_INSIDE else "outside"


def outside_count(values: dict) -> int:
    """How many of the five continuous values lie outside the ranges of R38."""
    return sum(not INSIDE[name][0] <= values[name] <= INSIDE[name][1] for name in CONTINUOUS)


def draw_base(base: int, index: int) -> dict:
    """Base setting ``index`` of the run with base seed ``base`` (a fixed order of draws).

    Inside: one draw of the five values and of the offset's autoregression from the ranges of
    R38. Outside: the same draws from the wide box, repeated until at least ``MIN_OUTSIDE`` of
    the five values lie outside the ranges of R38. Then the short plan and the cycle, by the plan
    rule of R38 with the lengths of this run. Even indices have reference readings.
    """
    rng = random.Random(stream_seed(base, 0, index))
    stratum = stratum_of(index)
    ranges = INSIDE if stratum == "inside" else WIDE
    attempts = 0
    while True:
        attempts += 1
        values = {name: hb._draw(rng.random(), *ranges[name]) for name in CONTINUOUS}
        walk, ar = rng.random() < 0.5, hb._draw(rng.random(), *AR[stratum], "linear")
        if stratum == "inside" or outside_count(values) >= MIN_OUTSIDE:
            break
        if attempts == MAX_ATTEMPTS:
            raise RuntimeError(f"no base setting {index} outside the region after {MAX_ATTEMPTS} draws")
    anchored = index % 2 == 0
    st = {"index": index, "stratum": stratum, "anchored": anchored, "attempts": attempts, **values}
    st["bias_ar"] = 1.0 if walk else ar
    st["short_plan"] = hb._plan(rng, SHORT_READINGS, SHORT_MIN_TARGET, anchored)
    st["long_cycle"] = hb._plan(rng, CYCLE_READINGS, CYCLE_MIN_TARGET, anchored)
    return st


def draw_bases(base: int = BASE_SEED) -> list[dict]:
    return [draw_base(base, index) for index in range(N_BASES)]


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

SESSIONS = {"L": 1000, "S": 500}
MINIMUM = {"L": 30, "S": 30}
CHUNK = {"L": 125, "S": 250}
FILTERS = (("discrete", 32), ("optimal", 32), ("optimal", 128), ("discrete", 128), ("optimal", 512))
PAIRS = {  # (sampled filter, discrete filter); a positive difference favours the discrete filter
    "32": ("optimal-128", "discrete-32"),  # four times the particles; the rule's pair for N = 32
    "128": ("optimal-512", "discrete-128"),  # four times the particles; the rule's pair for N = 128
    "eq32": ("optimal-32", "discrete-32"),  # equal number of components, equal deterministic cost
    "eq128": ("optimal-128", "discrete-128"),
}
RULE_PAIRS = {"32": 32, "128": 128}  # pair -> N of its discrete filter
EQUAL_PAIRS = ("eq32", "eq128")

# decision rules (docs/HYBRID_TRANSFER_PROTOCOL.md), all fixed before the exploration
LEVEL = hb.LEVEL  # 0.05: Holm over the 120 cells of a pair, and over the four cluster tests
CONTROL_LEVEL = 0.01  # Holm over the tests of the positive control
THRESHOLD = hl.THRESHOLD  # (9, 16): discrete-N is predicted to be ahead iff E_N < 9 N / 16 (R38, R39)
SAFE = hl.SAFE  # (1, 4): the zone E_N <= N / 4 (R39)
BASELINE = 8  # the noise baseline predicts discrete-N ahead iff noise factor < sqrt(N / 8)
MIN_CLUSTERS = 8  # base settings that must contribute to a cluster test
BALANCED = (9, 10)  # H46: balanced accuracy among decided cells, for each N
MIN_DECIDED_SIDE = 3  # H46: decided cells on each side, for each N
SAFE_MIN = 24  # H47: (cell, N) in the zone, of 240
NEAR = 0.05  # reported: (cell, N) with E_N within 5 % of the threshold
CLUSTER_TESTS = {  # id: (what the cluster value is, predicted sign); "ahead"/"behind" pool both N
    "H42": ("ahead", 1),
    "H43": ("behind", -1),
    "H44": ("equal", 1),
    "H45": ("rule-over-baseline", 1),
}
DESCRIBED_CLUSTER_VALUES = ("ahead-32", "behind-32", "ahead-128", "behind-128")  # reported, no verdict
FORECAST = {  # stated probabilities, set after the exploration on pilot settings (the rules were fixed before it)
    "H42": 0.95,
    "H43": 0.8,
    "H44": 0.95,
    "H45": 0.85,
    "H46": 0.1,
    "H47": 0.85,
}


def rule_side(ess: float, n: int) -> int:
    """+1 (discrete-N predicted ahead) iff ``E_N < 9 N / 16``; -1 otherwise (cross-multiplied)."""
    return 1 if THRESHOLD[1] * ess < THRESHOLD[0] * n else -1


def baseline_side(noise_factor: float, n: int) -> int:
    """+1 iff ``noise factor < sqrt(N / 8)``, the noise level alone (fitted on R39 by eye)."""
    return 1 if BASELINE * noise_factor * noise_factor < n else -1


def in_safe_zone(ess: float, n: int) -> bool:
    return SAFE[1] * ess <= SAFE[0] * n


# ---------------------------------------------------------------------------------------------
# what is kept of one session
# ---------------------------------------------------------------------------------------------


def brier(forecasts, outcomes) -> float:
    """Mean over the readings of ``(q_t - y_t)**2``; ``y_t`` may be a bit or a probability."""
    return hb._mean([(q - y) ** 2 for q, y in zip(forecasts, outcomes, strict=True)])


def brier_difference(a, b, outcomes) -> float:
    """Mean over the readings of ``(a_t - y_t)**2 - (b_t - y_t)**2``."""
    return hb._mean([(p - y) ** 2 - (q - y) ** 2 for p, q, y in zip(a, b, outcomes, strict=True)])


def long_session(model, plan, filters, session_seed: int, filter_seeds) -> dict:
    """One session of a long plan: every filter against the simulated bit (no reference filter).

    Per filter: ``brier`` = mean squared difference of ``P(x = 1)`` to the simulated current bit,
    ``ess`` = the filter's own effective number of components (after a reading, before the cut
    or resampling) averaged over the readings, ``seconds`` = run time (machine-dependent).
    """
    s = simulate_session(model, plan, session_seed)
    row = {}
    for cell, seed in zip(filters, filter_seeds, strict=True):
        t0 = time.perf_counter()
        t = particle_filter(model, plan, s.readings, particles=cell[1], kind=cell[0], seed=seed)
        seconds = time.perf_counter() - t0
        row[hb._label(cell)] = {"brier": brier(t.current, s.states), "ess": hb._mean(t.ess), "seconds": seconds}
    return row


def control_session(model, plan, filters, session_seed: int, filter_seeds) -> dict:
    """One session of a short plan: per pair the Brier difference against the bit and against ``T``.

    ``T`` is the exact filter's ``P(x = 1)``. ``y`` = mean over the readings of
    ``(A - x)^2 - (B - x)^2`` with the simulated bit ``x``, ``t`` = the same with ``T`` in place
    of ``x``; given the readings, ``y`` has expectation ``t`` (docs/HYBRID_TRANSFER_PROTOCOL.md).
    """
    s = simulate_session(model, plan, session_seed)
    exact = exact_filter(model, plan, s.readings)
    current = {}
    for cell, seed in zip(filters, filter_seeds, strict=True):
        current[hb._label(cell)] = particle_filter(
            model, plan, s.readings, particles=cell[1], kind=cell[0], seed=seed
        ).current
    row = {"components": float(exact.components[-1])}
    for name, (a, b) in PAIRS.items():
        row[name] = {
            "y": brier_difference(current[a], current[b], s.states),
            "t": brier_difference(current[a], current[b], exact.current),
        }
    return row


# ---------------------------------------------------------------------------------------------
# work units (campaign, base setting, level, sessions start..stop); streams (seed, campaign, ...)
# ---------------------------------------------------------------------------------------------


def _work(job) -> tuple:
    campaign, index, level, start, stop, seed, st = job
    t0 = time.perf_counter()
    model = hb.model_of(st)
    rows = []
    number = {"L": 1, "S": 2}[campaign]
    plan = st["long_cycle"] * LONG_REPEAT if campaign == "L" else st["short_plan"]
    session = long_session if campaign == "L" else control_session
    for i in range(start, stop):
        seeds = [stream_seed(seed, number, index, level, 1000 + k, i) for k in range(len(FILTERS))]
        rows.append(session(model, plan, FILTERS, stream_seed(seed, number, index, level, i), seeds))
    return campaign, index, level, start, rows, time.perf_counter() - t0


def _jobs(counts: dict, bases: list[dict], seed: int) -> list[tuple]:
    jobs = []
    for campaign in ("L", "S"):
        for level in reversed(range(len(LEVELS))):  # the costly units (high noise) first
            for base in bases:
                st = cell_setting(base, level)
                total = counts[campaign]
                for start in range(0, total, CHUNK[campaign]):
                    jobs.append((campaign, base["index"], level, start, min(total, start + CHUNK[campaign]), seed, st))
    return jobs


def _collect(done) -> tuple[dict, dict]:
    return hl._collect(done)


# ---------------------------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------------------------


def _z(test: dict) -> float:
    """Mean over standard error; 0 when the standard error is 0 (no evidence either way)."""
    return test["difference"] / test["std_error"] if test["std_error"] > 0.0 else 0.0


def _two_sided(z: float) -> float:
    return erfc(abs(z) / sqrt(2.0))


def aggregate_l(rows) -> dict:
    labels = [hb._label(c) for c in FILTERS]
    cells = {
        c: {
            "brier": hb._mean(hl._col(rows, c, "brier")),
            "ess": hb._mean(hl._col(rows, c, "ess")),
            "seconds_per_session": hb._mean(hl._col(rows, c, "seconds")),
        }
        for c in labels
    }
    pairs = {}
    for name, (a, b) in PAIRS.items():
        test = hb._paired(hl._col(rows, a, "brier"), hl._col(rows, b, "brier"))
        pairs[name] = {"brier": {**test, "z": _z(test)}}
    return {"sessions": len(rows), "cells": cells, "pairs": pairs}


def aggregate_s(rows) -> dict:
    out = {"sessions": len(rows), "exact_components": hb._mean([r["components"] for r in rows])}
    for name in PAIRS:
        y = [r[name]["y"] for r in rows]
        t = [r[name]["t"] for r in rows]
        out[name] = {
            "y": hb._z_of_mean(y),
            "t": hb._z_of_mean(t),
            "y_minus_t": hb._z_of_mean([u - v for u, v in zip(y, t, strict=True)]),
        }
    return out


# ---------------------------------------------------------------------------------------------
# decision rules
# ---------------------------------------------------------------------------------------------


def _name(cell: dict) -> str:
    return cell_name(cell["base"], cell["level"])


def _grid(cells: list[dict]) -> tuple[list[int], dict]:
    bases = sorted({c["base"] for c in cells})
    levels = sorted({c["level"] for c in cells})
    by = {(c["base"], c["level"]): c for c in cells}
    if len(by) != len(cells) or levels != list(range(len(LEVELS))) or len(cells) != len(bases) * len(levels):
        raise ValueError("the cells do not form the full grid of base settings and levels")
    return bases, by


def _pool(tests: list[dict]) -> dict:
    """Mean of independent cell means with equal session counts, its standard error, z and p."""
    k = len(tests)
    mean = fsum(t["mean"] for t in tests) / k
    se = sqrt(fsum(t["std_error"] ** 2 for t in tests)) / k
    z = mean / se if se > 0.0 else 0.0
    return {"mean": mean, "std_error": se, "z": z, "p_value": _two_sided(z)}


def control(s_cells: list[dict]) -> dict:
    """Positive control of the scoring: does the Brier difference against the bit estimate that against T?

    Per base setting and pair, the six cells pooled; per pair, all cells pooled. Holm at
    ``CONTROL_LEVEL`` over these tests; the control passes if none is rejected.
    """
    bases, by = _grid(s_cells)
    tests = {}
    for pair in PAIRS:
        for b in bases:
            tests[f"s{b:02d}/{pair}"] = _pool([by[b, lv][pair]["y_minus_t"] for lv in range(len(LEVELS))])
        tests[f"all/{pair}"] = _pool([c[pair]["y_minus_t"] for c in s_cells])
    names = list(tests)
    rejected = holm([tests[n]["p_value"] for n in names], CONTROL_LEVEL)
    for name, r in zip(names, rejected, strict=True):
        tests[name]["holm_rejected"] = r
    return {
        "pass": not any(rejected),
        "level": CONTROL_LEVEL,
        "tests": tests,
        "largest_abs_z": max(abs(t["z"]) for t in tests.values()),
    }


def cell_table(l_cells: list[dict]) -> dict:
    """Per cell: the figures the rules use, the predicted sides and the Holm-decided sides."""
    _grid(l_cells)
    families = {pair: hl._mark({_name(c): dict(c["pairs"][pair]["brier"]) for c in l_cells}) for pair in PAIRS}
    table = {}
    for c in l_cells:
        name = _name(c)
        row = {"base": c["base"], "level": c["level"], "noise_factor": c["noise_factor"]}
        for pair in PAIRS:
            test = families[pair][name]
            row[f"z_{pair}"] = test["z"]
            row[f"decided_{pair}"] = hl._side(test)
        for n in RULE_PAIRS.values():
            ess = c["cells"][f"discrete-{n}"]["ess"]
            row[f"ess_{n}"] = ess
            row[f"rule_{n}"] = rule_side(ess, n)
            row[f"baseline_{n}"] = baseline_side(c["noise_factor"], n)
            row[f"safe_{n}"] = in_safe_zone(ess, n)
        table[name] = row
    return table


def cluster_values(table: dict, bases: list[int]) -> dict:
    """Per base setting, the value each cluster test uses (``None``: no cell on that side)."""
    out = {}
    for b in bases:
        rows = [r for r in table.values() if r["base"] == b]
        v = {}
        for side, label in ((1, "ahead"), (-1, "behind")):
            both = [r[f"z_{pair}"] for r in rows for pair, n in RULE_PAIRS.items() if r[f"rule_{n}"] == side]
            v[label] = hb._mean(both) if both else None
            v[f"cells_{label}"] = len(both)
            for pair, n in RULE_PAIRS.items():
                one = [r[f"z_{pair}"] for r in rows if r[f"rule_{n}"] == side]
                v[f"{label}-{n}"] = hb._mean(one) if one else None
        v["equal"] = hb._mean([r[f"z_{pair}"] for r in rows for pair in EQUAL_PAIRS])
        terms = [
            (r[f"rule_{n}"] - r[f"baseline_{n}"]) / 2 * r[f"z_{pair}"] for r in rows for pair, n in RULE_PAIRS.items()
        ]
        disagree = sum(r[f"rule_{n}"] != r[f"baseline_{n}"] for r in rows for n in RULE_PAIRS.values())
        v["rule-over-baseline"] = hb._mean(terms) if disagree else None
        v["cells_disagreeing"] = disagree
        out[f"s{b:02d}"] = v
    return out


def _cluster_test(values: list[float], predicted: int) -> dict:
    flip = sign_flip_test(values) if values else None
    t = cluster_t_test(values) if len(values) >= 2 else None
    return {
        "clusters": len(values),
        "sum": flip.total if flip else 0.0,
        "p_value": flip.p_value if flip else 1.0,
        "predicted_sign": predicted,
        "t_test": {"t": t.t, "df": t.df, "p_value": t.p_value} if t and isfinite(t.t) else None,
    }


def _accuracy(rows: list[dict], n: int, pair: str) -> dict:
    decided = [r for r in rows if r[f"decided_{pair}"] != 0]
    out = {"decided": len(decided), "undecided": len(rows) - len(decided)}
    shares = []
    for side, label in ((1, "ahead"), (-1, "behind")):
        group = [r for r in decided if r[f"decided_{pair}"] == side]
        right = sum(r[f"rule_{n}"] == side for r in group)
        out[f"decided_{label}"], out[f"right_{label}"] = len(group), right
        shares.append(right / len(group) if group else None)
    out["balanced_accuracy"] = None if None in shares else (shares[0] + shares[1]) / 2.0
    return out


def decide(l_cells: list[dict], s_cells: list[dict]) -> dict:
    """The six verdicts from the aggregated figures (rules of docs/HYBRID_TRANSFER_PROTOCOL.md)."""
    bases, _by = _grid(l_cells)
    if sorted({c["base"] for c in s_cells}) != bases or len(s_cells) != len(l_cells):
        raise ValueError("campaigns L and S must cover the same grid")
    gate = control(s_cells)
    table = cell_table(l_cells)
    clusters = cluster_values(table, bases)

    tests = {}
    for hid, (key, predicted) in CLUSTER_TESTS.items():
        values = [v[key] for v in clusters.values() if v[key] is not None]
        tests[hid] = _cluster_test(values, predicted)
    rejected = holm([t["p_value"] for t in tests.values()], LEVEL)
    t_rejected = holm([t["t_test"]["p_value"] if t["t_test"] else 1.0 for t in tests.values()], LEVEL)
    predictions = {}
    for (hid, t), r, tr in zip(tests.items(), rejected, t_rejected, strict=True):
        sign = (t["sum"] > 0.0) - (t["sum"] < 0.0)
        ok = r and sign == t["predicted_sign"] and t["clusters"] >= MIN_CLUSTERS
        predictions[hid] = {
            "verdict": hb._verdict(ok),
            "cluster_value": CLUSTER_TESTS[hid][0],
            **t,
            "holm_rejected": r,
            "t_test_holm_rejected": tr,
            "required_clusters": MIN_CLUSTERS,
        }

    rows = list(table.values())
    acc = {str(n): _accuracy(rows, n, pair) for pair, n in RULE_PAIRS.items()}
    ok = all(
        a["balanced_accuracy"] is not None
        and BALANCED[1] * a["balanced_accuracy"] >= BALANCED[0]
        and min(a["decided_ahead"], a["decided_behind"]) >= MIN_DECIDED_SIDE
        for a in acc.values()
    )
    predictions["H46"] = {
        "verdict": hb._verdict(ok),
        "accuracy": acc,
        "required_balanced_accuracy": BALANCED[0] / BALANCED[1],
        "required_decided_per_side": MIN_DECIDED_SIDE,
    }
    zone = [(name, n, pair) for name, r in table.items() for pair, n in RULE_PAIRS.items() if r[f"safe_{n}"]]
    behind = [f"{name}/N{n}" for name, n, pair in zone if table[name][f"decided_{pair}"] == -1]
    ahead = sum(table[name][f"decided_{pair}"] == 1 for name, _n, pair in zone)
    predictions["H47"] = {
        "verdict": hb._verdict(not behind and len(zone) >= SAFE_MIN),
        "zone": len(zone),
        "required_zone": SAFE_MIN,
        "decided_ahead_in_zone": ahead,
        "decided_behind_in_zone": behind,
    }
    for p, hid in zip(predictions.values(), predictions, strict=True):
        p["stated_probability"] = FORECAST[hid]
        if not gate["pass"]:
            p["verdict_without_control"] = p["verdict"]
            p["verdict"] = "VOID"
    return {"control": gate, "predictions": predictions, "cells": table, "clusters": clusters}


def forecast_score(predictions: dict) -> dict:
    scored = {k: p for k, p in predictions.items() if p["verdict"] != "VOID"}
    if not scored:
        return {"scored": 0}
    hits = [p["verdict"] == "CONFIRMED" for p in scored.values()]
    stated = [p["stated_probability"] for p in scored.values()]
    return {
        "scored": len(scored),
        "confirmed": int(sum(hits)),
        "expected": fsum(stated),
        "brier": hb._mean([(q - h) ** 2 for q, h in zip(stated, hits, strict=True)]),
        "brier_if_exactly_right": hb._mean([q * (1.0 - q) for q in stated]),
    }


def describe(decision: dict, l_cells: list[dict], s_cells: list[dict], bases: list[dict]) -> dict:
    """Figures reported without a prediction (no verdict depends on them)."""
    table = decision["cells"]
    rows = list(table.values())
    stratum = {b["index"]: b["stratum"] for b in bases}
    out = {"rule": {}, "baseline": {}, "rank_correlation": {}, "seconds_per_session": {}}
    for pair, n in RULE_PAIRS.items():
        groups = {"all": rows, **{s: [r for r in rows if stratum[r["base"]] == s] for s in ("inside", "outside")}}
        for name, rs in groups.items():
            out["rule"][f"{n}/{name}"] = {
                "point_side_right": sum((r[f"z_{pair}"] > 0.0) == (r[f"rule_{n}"] == 1) for r in rs),
                "cells": len(rs),
                **_accuracy(rs, n, pair),
            }
            out["baseline"][f"{n}/{name}"] = {
                "point_side_right": sum((r[f"z_{pair}"] > 0.0) == (r[f"baseline_{n}"] == 1) for r in rs),
                "cells": len(rs),
            }
        limit = THRESHOLD[0] * n / THRESHOLD[1]
        out.setdefault("near_threshold", {})[str(n)] = sorted(
            name for name, r in table.items() if abs(r[f"ess_{n}"] - limit) <= NEAR * limit
        )
        ess = [r[f"ess_{n}"] / n for r in rows]
        z = [r[f"z_{pair}"] for r in rows]
        out["rank_correlation"][str(n)] = spearman(ess, z)
    clusters = decision["clusters"]
    signs = {"ahead": 1, "behind": -1, "equal": 1, "rule-over-baseline": 1}
    out["cluster_tests"] = {}
    for key in DESCRIBED_CLUSTER_VALUES:
        values = [v[key] for v in clusters.values() if v[key] is not None]
        out["cluster_tests"][key] = _cluster_test(values, signs[key.split("-")[0]])
    for name in ("inside", "outside"):
        for key, _predicted in CLUSTER_TESTS.values():
            values = [v[key] for c, v in clusters.items() if stratum[int(c[1:])] == name and v[key] is not None]
            out["cluster_tests"][f"{key}/{name}"] = _cluster_test(values, signs[key])
    for label in (hb._label(c) for c in FILTERS):
        out["seconds_per_session"][label] = hb._mean([c["cells"][label]["seconds_per_session"] for c in l_cells])
    out["control_power"] = {
        pair: {
            "z_against_bit": [c[pair]["y"]["z"] for c in s_cells],
            "z_against_exact": [c[pair]["t"]["z"] for c in s_cells],
        }
        for pair in PAIRS
    }
    return out


# ---------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------


def _counts(scale: float) -> dict:
    return {key: max(MINIMUM[key], round(n * scale)) for key, n in SESSIONS.items()}


def run_design(bases: list[dict], counts: dict, seed: int, jobs: int = 1) -> tuple[list[dict], list[dict], dict]:
    """Both campaigns on ``bases`` times ``LEVELS``; aggregated cells of L and of S, CPU seconds."""
    work = _jobs(counts, bases, seed)
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            done = list(pool.map(_work, work, chunksize=1))
    else:
        done = [_work(job) for job in work]
    rows, seconds = _collect(done)
    l_cells, s_cells = [], []
    for base in bases:
        for level in range(len(LEVELS)):
            head = {
                "name": cell_name(base["index"], level),
                "base": base["index"],
                "level": level,
                "noise_factor": LEVELS[level],
            }
            l_cells.append({**head, **aggregate_l(rows["L", base["index"], level])})
            s_cells.append({**head, **aggregate_s(rows["S", base["index"], level])})
    return l_cells, s_cells, seconds


def run(scale: float = 1.0, jobs: int = 1, base: int = BASE_SEED) -> dict:
    counts = _counts(scale)
    bases = draw_bases(base)
    l_cells, s_cells, seconds = run_design(bases, counts, base, jobs)
    decision = decide(l_cells, s_cells)
    module_dir = ROOT / "src" / "atomic_information_lab"
    return {
        "schema": SCHEMA,
        "status": STATUS,
        "scope": PARTICLE_SCOPE,
        "setting": {
            "base_seed": base,
            "scale": scale,
            "sessions": counts,
            "levels": list(LEVELS),
            "bases": bases,
            "design_digest": design_digest(bases),
            "readings": {"short": SHORT_READINGS, "long": CYCLE_READINGS * LONG_REPEAT},
            "filters": [hb._label(c) for c in FILTERS],
            "pairs": {key: list(value) for key, value in PAIRS.items()},
            "level": LEVEL,
            "control_level": CONTROL_LEVEL,
        },
        "provenance": {
            "git_head": hb._git("rev-parse", "HEAD"),
            "dirty": bool(hb._git("status", "--porcelain", "--untracked-files=no")),
            "sha256_protocol": hb._sha(PROTOCOL) if PROTOCOL.exists() else "missing",
            "sha256_runner": hb._sha(Path(__file__)),
            "sha256_r38_runner": hb._sha(Path(hb.__file__)),
            "sha256_r39_runner": hb._sha(Path(hl.__file__)),
            "sha256_hybrid": hb._sha(module_dir / "hybrid.py"),
            "sha256_paired": hb._sha(module_dir / "paired.py"),
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "control": decision["control"],
        "predictions": decision["predictions"],
        "forecast": forecast_score(decision["predictions"]),
        "clusters": decision["clusters"],
        "diagnostic": decision["cells"],
        "reported": describe(decision, l_cells, s_cells, bases),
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
        "every_prediction_has_a_verdict": all(v in ("CONFIRMED", "REFUTED", "VOID") for v in verdicts),
        "every_prediction_has_a_probability": all("stated_probability" in p for p in out["predictions"].values()),
        "numbers": len(numbers),
        "non_finite_numbers": sum(not isfinite(v) for v in numbers),
        "campaign_cells": {key: len(value["cells"]) for key, value in out["campaigns"].items()},
        "campaign_sessions": {
            key: sorted({c["sessions"] for c in value["cells"]}) for key, value in out["campaigns"].items()
        },
        "cpu_seconds_machine_dependent": out["cpu_seconds_machine_dependent"],
    }


R39_REPLAY = ((0, 0), (8, 0))  # (base setting, level) of R39: one with and one without reference readings
R39_FILTERS = hl.L_CELLS  # the position of a filter in this tuple is part of its R39 stream


def _replay(job) -> list:
    index, level, st, start, stop = job
    seed = hl.BASE_SEED
    model, plan = hb.model_of(st), st["long_cycle"] * hb.LONG_REPEAT
    rows = []
    for i in range(start, stop):
        seeds = [stream_seed(seed, 1, index, level, 1000 + k, i) for k in range(len(R39_FILTERS))]
        rows.append(long_session(model, plan, R39_FILTERS, stream_seed(seed, 1, index, level, i), seeds))
    return rows


def replay_r39(jobs: int = 1, cells=R39_REPLAY) -> list[tuple[str, float, float]]:
    """(figure, stored, recomputed): ``long_session`` on the registered streams of R39, campaign L.

    The stored figures are the Brier scores (against the simulated bit) of the four filters of
    campaign L of R39, means over all sessions of a cell.
    """
    stored = json.loads(R39_RESULTS.read_text(encoding="utf-8"))
    bases = {b["index"]: b for b in stored["setting"]["bases"]}
    by = {(c["base"], c["level"]): c for c in stored["campaigns"]["L"]["cells"]}
    sessions = stored["setting"]["sessions"]["L"]
    work = []
    for index, level in cells:
        st = hl.cell_setting(bases[index], level)
        step = max(1, sessions // max(1, jobs))
        work += [(index, level, st, a, min(sessions, a + step)) for a in range(0, sessions, step)]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            done = list(pool.map(_replay, work, chunksize=1))
    else:
        done = [_replay(job) for job in work]
    out = []
    for index, level in cells:
        rows = [r for job, part in zip(work, done, strict=True) if job[:2] == (index, level) for r in part]
        for cell in (hb._label(c) for c in R39_FILTERS):
            out.append(
                (
                    f"L/{hl.cell_name(index, level)}/{cell}/brier",
                    by[index, level]["cells"][cell]["brier"],
                    hb._mean(hl._col(rows, cell, "brier")),
                )
            )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stdout", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="work units to run in parallel (does not change any number)")
    ap.add_argument("--replay-r39", action="store_true")
    ap.add_argument("--structure-only", action="store_true")
    ap.add_argument("--settings", action="store_true")
    ap.add_argument("--scale", type=float, default=None, help="only with --structure-only")
    ap.add_argument("--base-seed", type=int, default=None, help="only with --structure-only")
    args = ap.parse_args(argv)
    if (args.scale is not None or args.base_seed is not None) and not args.structure_only:
        ap.error("--scale and --base-seed are accepted only together with --structure-only")
    if sum((args.replay_r39, args.structure_only, args.settings)) > 1:
        ap.error("--replay-r39, --structure-only and --settings are exclusive")
    if args.settings:
        bases = draw_bases()
        design = {"levels": list(LEVELS), "bases": bases, "design_digest": design_digest(bases)}
        sys.stdout.write(json.dumps(design, indent=1) + "\n")
        return 0
    if args.replay_r39:
        ok = True
        for figure, stored, recomputed in replay_r39(args.jobs):
            good = hb.same(stored, recomputed)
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
