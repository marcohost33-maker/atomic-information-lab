"""Runner for the pre-registered R44 campaign (docs/HYBRID_FIT_PROTOCOL.md): estimating the hybrid model.

Everything from R37 to R43 took the parameters of the hybrid model as known. This run estimates five of them (two
rates, the share of ones, two variances) from 24 sessions of 100 readings on 64 new base settings at three noise levels,
starting every time from the same guess, and asks

* whether the exact likelihood is needed for that, or one of two cheaper ones does,
* whether two rules made for planning hold: the loss of an estimate is ``d / (2 N)`` nats per session, and the
  standard errors computed before any measurement are the ones that occur,
* whether likelihood-ratio intervals cover, and
* what a guess is worth that is not only a starting point but a prior.

One work unit is one cell (base setting, noise level). Its random streams: ``train`` sessions the parameters are
estimated from, ``test`` fresh sessions on which the estimates are judged, ``score`` sessions for the derivatives at the
truth, a ``control`` session for the comparison with the point-mass filter, ``guess`` the signs of the wrong guess,
``plan`` the simulations of a planner.

Modes
-----
``--journal FILE``   the registered run; restartable, writes docs/HYBRID_FIT_RESULTS.json at the end
``--explore FILE``   the same functions on *pilot* base settings, fewer of them; writes FILE
``--settings``       print the drawn base settings and the digest of the design (nothing is estimated)

Every random stream is derived from the base seed with ``stream_seed``; ``--jobs`` and restarts
change the wall-clock time, never a number.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from math import ceil, fsum, inf, sqrt
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
for folder in ("src", "scripts", "tests"):
    sys.path.insert(0, str(ROOT / folder))

import hybrid_blind as hb  # noqa: E402
import hybrid_contest as hc  # noqa: E402
import hybrid_merge_campaign as hm  # noqa: E402
import hybrid_transfer as ht  # noqa: E402
from _hybrid_grid import grid_filter  # noqa: E402
from run_journal import run_journalled, write_atomic  # noqa: E402

from atomic_information_lab import hybrid_fit as hf  # noqa: E402
from atomic_information_lab.estimation import _solve  # noqa: E402
from atomic_information_lab.hybrid import simulate_session  # noqa: E402
from atomic_information_lab.hybrid_merge import merged_filter  # noqa: E402
from atomic_information_lab.likelihood_profile import chi2_1_quantile  # noqa: E402
from atomic_information_lab.paired import (  # noqa: E402
    holm,
    share_interval,
    sign_test,
    stream_seed,
)

SCHEMA = "ail-hybrid-fit-v1"
STATUS = "pre-registered; base settings never run before"
BASE_SEED = 4420261228  # round 44, 2026-12-28; never used before this run
PILOT_SEED = 900047  # exploration; draws other base settings
RESULTS = ROOT / "docs" / "HYBRID_FIT_RESULTS.json"
PROTOCOL = ROOT / "docs" / "HYBRID_FIT_PROTOCOL.md"

# ---------------------------------------------------------------------------------------------
# design and constants (docs/HYBRID_FIT_PROTOCOL.md)
# ---------------------------------------------------------------------------------------------

LEVELS = (0, 2, 4)  # of the six noise levels of R40: factors 0.35, 1.4 and 5.6
N_BASES = hc.N_BASES
EXPLORE_BASES = 20
READINGS = ht.CYCLE_READINGS * hc.LONG_REPEAT
FREE = hf.FREE
DIMENSION = len(FREE)
TRAIN, FEW = 24, 8  # sessions of an estimate; the short one uses the first eight of the same sessions
TEST, POSTERIOR = 100, 30  # fresh sessions for the likelihood, and the first of them for the posterior of the bits
SCORE = 200  # sessions for the scores at the truth
PLANNED = 50  # simulated sessions behind a planned standard error
STREAM = {"train": 1, "test": 2, "score": 3, "control": 4, "guess": 5, "plan": 6}
JUDGE_WIDTH = 0.5  # of the likelihood that judges the estimates
PRIOR_SD = 2.0
SHIFT = 2.0  # distance of the wrong guess from the truth in every coordinate: a factor of 7.4, up or down at random

LEVEL = 0.05  # Holm over the five sign tests
CONTROL_LEVEL = 0.01  # Holm over the tests of the control
GRID_VARIANCE = 1e-3  # smallest variance for which the point-mass filter is run
TOLERANCE = 0.01  # largest admitted error of the judging likelihood, nats per session
SEARCH = 0.1  # nats; H59: what another search may find beyond the estimate
Z95 = 1.959963984540054
MOST = 0.95  # H59, H60: share of the cells
LOST = 0.25  # nats, a tenth of d/2; H60: what the estimate of the one-Gaussian likelihood may lose on its sessions
MANY = 1000  # sessions; H60: up to there its lasting bias costs no more than the statistical error
RISK = (0.8, 1.4)  # H62: 2 N loss / d
PLANNABLE = ("k01", "k10", "bias_drift_var")  # H63; the other two show themselves once per session
KNOWN = 0.3  # largest planned standard error for which H63 speaks
SQUARE = (0.8, 1.5)  # H63: mean square of (estimate - truth) / planned standard error
COVER = (0.92, 0.985)  # H64: coverage of 95 % intervals
MIN_CLUSTERS = 8  # non-zero values a sign test needs to reach Holm's first limit 0.05/5
MIN_BASES = 30  # base settings an interval needs
SIGN_TESTS = {  # id: (what is compared, worse arm, better arm); a positive value means the prediction
    "H61": ("loss", "linear", "merged"),
    "H65": ("loss", "merged", "guess"),
    "H66": ("written", "merged", "guess"),
    "H67": ("loss", "merged", "wrong-guess"),
    "H68": ("loss", "three", "guess"),
}
FORECAST = {  # stated probabilities, set after the exploration on pilot settings
    "H59": 0.95,
    "H60": 0.94,
    "H61": 0.98,
    "H62": 0.9,
    "H63": 0.85,
    "H64": 0.78,
    "H65": 0.97,
    "H66": 0.95,
    "H67": 0.83,
    "H68": 0.98,
}


# ---------------------------------------------------------------------------------------------
# one cell
# ---------------------------------------------------------------------------------------------


def guess_of(model):
    """The model with its five free parameters at the centre of the box the settings are drawn from."""
    return hf.with_parameters(model, {name: getattr(hb.DEFAULT, name) for name in FREE})


def wrong_guess_of(model, signs):
    """The model with every free coordinate at the distance ``SHIFT`` from the truth."""
    moved = zip(FREE, _coordinates(model), signs, strict=True)
    return hf.with_parameters(model, {n: hf._from_coordinate(n, u + sign * SHIFT) for n, u, sign in moved})


def fits_of(model, train, wrong) -> dict:
    """Every way of estimating that is compared: label -> (fit, seconds)."""
    guess = guess_of(model)
    arms = {
        "merged": (guess, train, {}),
        "one-gaussian": (guess, train, {"likelihood": "one-gaussian"}),
        "linear": (guess, train, {"likelihood": "linear"}),
        "few": (guess, train[:FEW], {}),
        "guess": (guess, train, {"prior_sd": PRIOR_SD}),
        "wrong-guess": (wrong, train, {"prior_sd": PRIOR_SD}),
        "three": (guess, train, {"free": ("k01", "k10", "bias_drift_var")}),
        "from-truth": (model, train, {"likelihood": "one-gaussian"}),  # only to see whether the search found the top
        "from-wrong-guess": (wrong, train, {"likelihood": "one-gaussian"}),
    }
    return {name: hm._timed(hf.fit_hybrid, start, data, **options) for name, (start, data, options) in arms.items()}


def _coordinates(model) -> list[float]:
    own = hf.hybrid_parameters(model)
    return [hf._to_coordinate(name, own[name]) for name in FREE]


def _sum(rows, k: int) -> list[float]:
    return [fsum(column[k * READINGS : (k + 1) * READINGS]) for column in rows]


def _columns(target, u) -> list[list[float]]:
    """Score of every reading at ``u``, one column per coordinate."""
    out = []
    for j in range(DIMENSION):
        up, down = (target.increments([*u[:j], u[j] + d, *u[j + 1 :]]) for d in (hf.STEP, -hf.STEP))
        out.append([(a - b) / (2.0 * hf.STEP) for a, b in zip(up, down, strict=True)])
    return out


def found_with_prior(model, wrong, fit, train) -> float:
    """Gain in nats when the search with a prior around a wrong guess is repeated from the truth."""
    centre, pairs = _coordinates(wrong), hf._sessions(wrong, train)
    target = hf._Target(wrong, pairs, FREE, "merged", hf.DEFAULT_FIT_WIDTH, centre, PRIOR_SD)
    return hf._maximise(target, _coordinates(model), guess=centre).value - target.value(_coordinates(fit.model))


def scores_at_the_truth(model, sessions) -> dict:
    """Information of one session, means of the scores, and the lasting bias of the one-Gaussian likelihood.

    With ``d`` the expected score of the one-Gaussian likelihood at the truth and ``I`` the information, its estimate
    tends to a point at the distance ``I**-1 d`` from the truth, worth ``d' I**-1 d / 2`` nats per session. ``d`` is
    the mean difference to the exact score, which has mean zero.
    """
    pairs, u, n = hf._sessions(model, sessions), _coordinates(model), len(sessions)
    exact = _columns(hf._Target(model, pairs, FREE, "merged", JUDGE_WIDTH), u)
    cheap = _columns(hf._Target(model, pairs, FREE, "one-gaussian", 1.0), u)
    info = [[fsum(a * b for a, b in zip(p, q, strict=True)) / n for q in exact] for p in exact]
    own = [_sum(exact, k) for k in range(n)]
    gap = [[b - a for a, b in zip(s, _sum(cheap, k), strict=True)] for k, s in enumerate(own)]
    inverse = [_solve(info, [1.0 if i == j else 0.0 for i in range(DIMENSION)]) for j in range(DIMENSION)]
    bias = None if None in inverse else squared_mean(gap, inverse)
    return {
        "information": info,
        "std_error_of_one_session": [
            sqrt(c[j]) if c is not None and c[j] > 0.0 else None for j, c in enumerate(inverse)
        ],
        "bias_square": None if bias is None else bias["mean"],
        "bias_square_std_error": None if bias is None else bias["std_error"],
        "score": [hm._mean_and_error([s[j] for s in own]) for j in range(DIMENSION)],
    }


def squared_mean(vectors: list[list[float]], metric: list[list[float]]) -> dict:
    """Unbiased estimate of ``m' M m`` for the mean ``m`` of independent vectors, with its jackknife standard error.

    The mean of ``g_i' M g_j`` over all pairs of different vectors; unlike the square of the mean it is not
    raised by the noise of the vectors.
    """

    def form(v) -> float:
        return fsum(a * fsum(m * b for m, b in zip(row, v, strict=True)) for a, row in zip(v, metric, strict=True))

    n, own = len(vectors), [form(v) for v in vectors]
    total, diagonal = [fsum(c) for c in zip(*vectors, strict=True)], fsum(own)
    without = [
        (form([t - g for t, g in zip(total, v, strict=True)]) - (diagonal - q)) / ((n - 1) * (n - 2))
        for v, q in zip(vectors, own, strict=True)
    ]
    middle = hb._mean(without)
    spread = fsum((w - middle) ** 2 for w in without)
    return {"mean": (form(total) - diagonal) / (n * (n - 1)), "std_error": sqrt((n - 1) / n * spread)}


def planned_errors(model, plan, seed: int, names=FREE) -> dict:
    """Standard errors of one session that a planner computes who believes ``model``; None without information."""
    known = hf.session_information(model, plan, names, sessions=PLANNED, seed=seed)
    errors = {name: known.std_error(name, 1) for name in names}
    return {name: errors[name] if errors.get(name, inf) < inf else None for name in FREE}


def losses(model, models: dict, sessions) -> dict:
    """Per arm: nats per fresh session lost against the truth; mean and standard error."""
    truth = [hf.hybrid_log_likelihood(model, [s], width=JUDGE_WIDTH) for s in sessions]
    out = {}
    for name, m in models.items():
        out[name] = hm._mean_and_error(
            [t - hf.hybrid_log_likelihood(m, [s], width=JUDGE_WIDTH) for t, s in zip(truth, sessions, strict=True)]
        )
    return out


def posterior_errors(model, models: dict, sessions) -> dict:
    """Per arm: mean squared distance to the posterior under the true parameters.

    ``current``: of the bit now, over all readings; ``written``: of the bit at the start, after the last reading.
    This is what the wrong parameters add to the expected Brier score.
    """
    rows: dict = {name: {"current": [], "written": []} for name in models}
    for plan, ys in sessions:
        own = merged_filter(model, plan, ys, width=1.0)
        for name, m in models.items():
            t = merged_filter(m, plan, ys, width=1.0)
            rows[name]["current"].append(hm._square(t.current, own.current))
            rows[name]["written"].append((t.initial[-1] - own.initial[-1]) ** 2)
    return {name: {k: hb._mean(v) for k, v in r.items()} for name, r in rows.items()}


def judge_error(model, fitted, session) -> float:
    """Largest difference of the judging likelihood to the point-mass filter, at the truth and at the estimate."""
    plan, ys = session
    out = []
    for m in (model, fitted):
        # the grid takes minutes for a variance next to zero; there the narrowest merging takes its place
        smallest = min(m.bias_prior_var, m.bias_drift_var)
        if smallest > GRID_VARIANCE:
            reference = grid_filter(hm.parameters(m), plan, ys)["log_likelihood"][-1]
        else:
            reference = hf.hybrid_log_likelihood(m, [session], width=hm.REFERENCE_WIDTH)
        out.append(abs(hf.hybrid_log_likelihood(m, [session], width=JUDGE_WIDTH) - reference))
    return max(out)


def _describe_fit(fit, seconds: float) -> dict:
    return {
        "values": fit.values,
        "std_errors": dict(zip(fit.free, fit.std_errors, strict=True)),
        "at_edge": list(fit.at_edge),
        "converged": fit.converged,
        "reason": fit.reason,
        "iterations": fit.iterations,
        "log_likelihood": fit.log_likelihood,
        "seconds": seconds,
    }


def _work(job) -> dict:
    index, level, seed, st = job
    begin = time.perf_counter()
    model = hb.model_of(st)
    plan = tuple(st["long_cycle"] * hc.LONG_REPEAT)

    def draw(name: str, count: int) -> list:
        seeds = [stream_seed(seed, STREAM[name], index, level, i) for i in range(count)]
        return [(plan, simulate_session(model, plan, s).readings) for s in seeds]

    signs = [1 if stream_seed(seed, STREAM["guess"], index, level, j) % 2 else -1 for j in range(DIMENSION)]
    train, test, score = draw("train", TRAIN), draw("test", TEST), draw("score", SCORE)
    wrong = wrong_guess_of(model, signs)
    fits = fits_of(model, train, wrong)
    best = fits["merged"][0]
    truth = hf.hybrid_parameters(model)
    models = {name: fit.model for name, (fit, _s) in fits.items() if not name.startswith("from-")}
    models["nothing"] = guess_of(model)  # no estimate at all
    few, begun = fits["few"][0], stream_seed(seed, STREAM["plan"], index, level)
    wald = {name: hf.wald_interval(best, name) for name in FREE}
    return {
        "base": index,
        "level": level,
        "noise_factor": hc.LEVELS[level],
        "sessions": {
            "train": len(train),
            "few": len(train[:FEW]),
            "test": len(test),
            "posterior": len(test[:POSTERIOR]),
            "score": len(score),
            "planned": PLANNED,
            "readings": len(plan),
        },
        "truth": {name: truth[name] for name in FREE},
        "signs": signs,
        "fits": {name: _describe_fit(fit, seconds) for name, (fit, seconds) in fits.items()},
        "log_likelihood_of_truth": hf.hybrid_log_likelihood(model, train),
        "lost_by_one_gaussian": best.log_likelihood - hf.hybrid_log_likelihood(fits["one-gaussian"][0].model, train),
        "found_with_prior": found_with_prior(model, wrong, fits["wrong-guess"][0], train),
        "likelihood_ratio": {name: hf.likelihood_ratio(best, train, name, truth[name]) for name in FREE},
        "wald": {
            n: {"low": i.low, "high": None if i.high_open else i.high, "open": i.low_open} for n, i in wald.items()
        },
        "loss": losses(model, models, test),
        "posterior": posterior_errors(model, models, test[:POSTERIOR]),
        "truth_scores": scores_at_the_truth(model, score),
        "planned_at": {
            "guess": planned_errors(guess_of(model), plan, begun),
            "few": planned_errors(few.model, plan, begun, tuple(n for n in FREE if n not in few.at_edge)),
        },
        "judge_error": judge_error(model, best.model, draw("control", 1)[0]),
        "seconds": time.perf_counter() - begin,
    }


def work_list(bases: list[dict], seed: int) -> list[list]:
    """Every cell, the costly noise levels first."""
    return [[b["index"], level, seed, hc.cell_setting(b, level)] for level in reversed(LEVELS) for b in bases]


# ---------------------------------------------------------------------------------------------
# control and verdicts
# ---------------------------------------------------------------------------------------------


def _by_base(cells: list[dict], value) -> list[float]:
    """Mean of ``value(cell)`` over the noise levels, one figure per base setting; None is left out."""
    groups: dict = {}
    for c in cells:
        v = value(c)
        if v is not None:
            groups.setdefault(c["base"], []).append(v)
    return [hb._mean(v) for _b, v in sorted(groups.items())]


def control(cells: list[dict]) -> dict:
    """The judging likelihood against another computation; scores with mean zero at the truth (15 tests)."""
    tests = {}
    for level in LEVELS:
        rows = [c for c in cells if c["level"] == level]
        for j, name in enumerate(
            FREE
        ):  # not scaled by the information of the same sessions, which would shift the mean
            tests[f"{name}/x{hc.LEVELS[level]:g}"] = hm._pooled([c["truth_scores"]["score"][j] for c in rows])
    rejected = holm([t["p_value"] for t in tests.values()], CONTROL_LEVEL)
    for t, r in zip(tests.values(), rejected, strict=True):
        t["holm_rejected"] = r
    largest = max(c["judge_error"] for c in cells)
    return {
        "pass": largest <= TOLERANCE and not any(rejected),
        "tolerance": TOLERANCE,
        "largest_error_of_the_judge": largest,
        "level": CONTROL_LEVEL,
        "tests": tests,
    }


def _share(hits: list[bool]) -> dict:
    s = share_interval(sum(hits), len(hits))
    return {"cells": len(hits), "hits": sum(hits), "share": s.share, "low": s.low, "high": s.high}


def _interval(values: list[float]) -> dict:
    """95 % normal interval for the mean; with few base settings it is shown but decides nothing."""
    n = len(values)
    if n < 2:
        return {"base_settings": n, "mean": values[0] if n else None, "low": None, "high": None, "enough": False}
    mean = hb._mean(values)
    half = Z95 * hb._sd(values) / sqrt(n)
    return {"base_settings": n, "mean": mean, "low": mean - half, "high": mean + half, "enough": n >= MIN_BASES}


def _inside(interval: dict, limits: tuple[float, float]) -> bool:
    return interval["enough"] and limits[0] <= interval["low"] and interval["high"] <= limits[1]


def arm_value(cell: dict, what: str, arm: str) -> float:
    return cell["loss"][arm]["mean"] if what == "loss" else cell["posterior"][arm][what]


def compare(cells: list[dict], what: str, worse: str, better: str) -> dict:
    values = _by_base(cells, lambda c: arm_value(c, what, worse) - arm_value(c, what, better))
    s = sign_test(values, [0.0] * len(values))
    return {
        "what": what,
        "worse": worse,
        "better": better,
        "base_settings": len(values),
        "as_predicted": s.positive,
        "against": s.negative,
        "p_value": s.p_value,
        "median": median(values),
        "mean": {arm: hb._mean([arm_value(c, what, arm) for c in cells]) for arm in (worse, better)},
        "enough": s.positive + s.negative >= MIN_CLUSTERS,
    }


def risk(cell: dict, arm: str, sessions: int) -> float:
    """Loss in units of ``d / (2 N)``."""
    return 2.0 * sessions * cell["loss"][arm]["mean"] / DIMENSION


def planned_squares(cell: dict, limit: float = KNOWN) -> list[float]:
    """((estimate - truth) / planned standard error)**2 of the ``PLANNABLE`` where that error is at most ``limit``."""
    out = []
    for name, one in zip(FREE, cell["truth_scores"]["std_error_of_one_session"], strict=True):
        if name in PLANNABLE and one is not None and one / sqrt(TRAIN) <= limit:
            gap = hf._to_coordinate(name, cell["fits"]["merged"]["values"][name])
            gap -= hf._to_coordinate(name, cell["truth"][name])
            out.append((gap * sqrt(TRAIN) / one) ** 2)
    return out


def covered(cell: dict, name: str) -> bool:
    return cell["likelihood_ratio"][name] <= chi2_1_quantile(0.95)


def _found_more(cell: dict) -> float:
    """What other searches found beyond the estimates: three from other starting points, five with one value held."""
    own = cell["fits"]["one-gaussian"]["log_likelihood"]
    elsewhere = max(cell["fits"][k]["log_likelihood"] for k in ("from-truth", "from-wrong-guess")) - own
    return max(elsewhere, cell["found_with_prior"], -0.5 * min(cell["likelihood_ratio"].values()))


def decide(cells: list[dict]) -> dict:
    gate = control(cells)
    predictions: dict = {}
    search = _share([_found_more(c) <= SEARCH and c["fits"]["merged"]["converged"] for c in cells])
    predictions["H59"] = {"confirmed": search["share"] >= MOST, "search": search}
    lost = _share([c["lost_by_one_gaussian"] <= LOST for c in cells])
    squares = [c["truth_scores"]["bias_square"] for c in cells]
    bias = _share([v is not None and v <= DIMENSION / MANY for v in squares])
    predictions["H60"] = {
        "confirmed": lost["share"] >= MOST and bias["share"] >= MOST,
        "lost_little": lost,
        "bias_small": bias,
    }
    tests = {hid: compare(cells, *spec) for hid, spec in SIGN_TESTS.items()}
    for t, r in zip(tests.values(), holm([t["p_value"] for t in tests.values()], LEVEL), strict=True):
        t["holm_rejected"] = r
        t["rejected_against_the_prediction"] = r and t["enough"] and t["against"] > t["as_predicted"]
    for hid, t in tests.items():
        ok = t["holm_rejected"] and t["enough"] and t["as_predicted"] > t["against"]
        predictions[hid] = {"confirmed": ok, "test": t}
    law = _interval(_by_base(cells, lambda c: risk(c, "merged", TRAIN)))
    predictions["H62"] = {"confirmed": _inside(law, RISK), "loss_over_d_by_2n": law}
    square = _interval(_by_base(cells, lambda c: hb._mean(v) if (v := planned_squares(c)) else None))
    predictions["H63"] = {"confirmed": _inside(square, SQUARE), "mean_square": square}
    cover = _interval(_by_base(cells, lambda c: hb._mean([float(covered(c, n)) for n in FREE])))
    predictions["H64"] = {"confirmed": _inside(cover, COVER), "coverage": cover}
    out = {}
    for hid in sorted(predictions):
        p = predictions[hid]
        ok = p.pop("confirmed")
        verdict = hb._verdict(ok)
        out[hid] = {"verdict": verdict, "stated_probability": FORECAST[hid], **p}
        if not gate["pass"]:
            out[hid] |= {"verdict": "VOID", "verdict_without_control": verdict}
    return {"control": gate, "predictions": out}


def _ratio_of_sessions(cells: list[dict], belief: str, name: str) -> dict:
    """Sessions a planner asks for who believes the guess (or the estimate from few sessions), over those needed."""
    j, ratios = FREE.index(name), []
    for c in cells:
        planned, needed = c["planned_at"][belief][name], c["truth_scores"]["std_error_of_one_session"][j]
        if planned is not None and needed is not None:
            ratios.append((planned / needed) ** 2)
    ratios.sort()
    n = len(ratios)
    return {
        "cells": n,
        **{f"quantile_{q}": ratios[min(n - 1, n * q // 100)] for q in (5, 25, 50, 75, 95)},
        "within_a_factor_of_2": sum(0.5 <= r <= 2.0 for r in ratios),
    }


def describe(cells: list[dict]) -> dict:
    """Figures reported without a prediction."""
    arms = list(cells[0]["loss"])
    out: dict = {"arms": {}, "by_level": {}, "parameters": {}}
    for arm in arms:
        out["arms"][arm] = {
            "loss": hb._mean([c["loss"][arm]["mean"] for c in cells]),
            "loss_median": median(c["loss"][arm]["mean"] for c in cells),
            **{k: hb._mean([c["posterior"][arm][k] for c in cells]) for k in ("current", "written")},
        }
        if arm != "nothing":
            out["arms"][arm] |= {
                "seconds": hb._mean([c["fits"][arm]["seconds"] for c in cells]),
                "cells_with_an_edge": sum(bool(c["fits"][arm]["at_edge"]) for c in cells),
                "not_converged": sum(not c["fits"][arm]["converged"] for c in cells),
            }
    for level in LEVELS:
        rows = [c for c in cells if c["level"] == level]
        out["by_level"][f"x{hc.LEVELS[level]:g}"] = {
            "risk": {
                "merged": hb._mean([risk(c, "merged", TRAIN) for c in rows]),
                "few": hb._mean([risk(c, "few", FEW) for c in rows]),
                "guess": hb._mean([risk(c, "guess", TRAIN) for c in rows]),
            },
            "written": {arm: hb._mean([c["posterior"][arm]["written"] for c in rows]) for arm in arms},
            "current": {arm: hb._mean([c["posterior"][arm]["current"] for c in rows]) for arm in arms},
        }
    for j, name in enumerate(FREE):
        errors = [c["truth_scores"]["std_error_of_one_session"][j] for c in cells]
        need = sorted((e / 0.2) ** 2 for e in errors if e is not None)
        wald = [c["wald"][name] for c in cells]
        inside = [
            w["low"] <= c["truth"][name] and (w["high"] is None or c["truth"][name] <= w["high"])
            for w, c in zip(wald, cells, strict=True)
        ]
        out["parameters"][name] = {
            "at_edge": sum(name in c["fits"]["merged"]["at_edge"] for c in cells),
            "covered_by_likelihood_ratio": _share([covered(c, name) for c in cells]),
            "covered_by_wald": _share(inside),
            "wald_open": sum(w["open"] for w in wald),
            "sessions_for_20_percent": {
                "lower_quartile": need[len(need) // 4],
                "median": need[len(need) // 2],
                "upper_quartile": need[3 * len(need) // 4],
            },
            "planned_within_limit": sum(e is not None and e / sqrt(TRAIN) <= KNOWN for e in errors),
        }
    out["loss_over_d_by_2n_few"] = _interval(_by_base(cells, lambda c: risk(c, "few", FEW)))
    known = [c["truth_scores"] for c in cells if c["truth_scores"]["bias_square"] is not None]
    squares = sorted(t["bias_square"] for t in known)
    high = squares[ceil(0.95 * len(squares)) - 1]
    out["bias_of_one_gaussian"] = {  # single values are noisy, so no statement rests on the largest one
        "cells": len(known),
        "positive": sum(v > 0.0 for v in squares),
        "above_two_std_errors": sum(t["bias_square"] > 2.0 * t["bias_square_std_error"] for t in known),
        "surely_above_the_limit": sum(
            t["bias_square"] - 2.0 * t["bias_square_std_error"] > DIMENSION / MANY for t in known
        ),
        "median": median(squares),
        "quantile_95": high,
        "sessions_until_it_counts_at_the_quantile": DIMENSION / high if high > 0.0 else None,
    }
    out["sessions_planned_over_needed"] = {
        belief: {name: _ratio_of_sessions(cells, belief, name) for name in PLANNABLE} for belief in ("guess", "few")
    }
    out["lost_by_one_gaussian"] = {
        "median": median(c["lost_by_one_gaussian"] for c in cells),
        "largest": max(c["lost_by_one_gaussian"] for c in cells),
    }
    out["search"] = {
        "largest_find_elsewhere": max(_found_more(c) for c in cells),
        "cells_more_than_0.01": sum(_found_more(c) > 0.01 for c in cells),
    }
    out["not_tested"] = {
        f"{what}/{worse}/{better}": compare(cells, what, worse, better)
        for what, worse, better in (
            ("current", "merged", "guess"),
            ("written", "merged", "wrong-guess"),
            ("written", "three", "guess"),
            ("written", "nothing", "merged"),
            ("written", "nothing", "guess"),
            ("loss", "one-gaussian", "merged"),
        )
    }
    return out


# ---------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------


def _files() -> dict:
    module = ROOT / "src" / "atomic_information_lab"
    names = ("estimation", "gaussian", "hybrid", "hybrid_fit", "hybrid_merge", "identifiability")
    names += ("likelihood_profile", "model", "paired")
    return {
        "runner": Path(__file__),
        "r38_runner": Path(hb.__file__),
        "r39_runner": Path(ht.hl.__file__),
        "r40_runner": Path(ht.__file__),
        "r41_runner": Path(hc.__file__),
        "r42_runner": Path(hm.__file__),
        "journal": ROOT / "scripts" / "run_journal.py",
        "point_mass_filter": ROOT / "tests" / "_hybrid_grid.py",
        **{name: module / f"{name}.py" for name in names},
    }


def identity(seed: int, bases: list[dict]) -> dict:
    """Everything that can change a number of the run."""
    return {
        "schema": SCHEMA,
        "seed": seed,
        "bases": len(bases),
        "digests": {name: hb._sha(path) for name, path in _files().items()},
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


def run(seed: int, bases: list[dict], journal: Path, jobs: int = 1) -> dict:
    before = provenance()  # what the workers load, not what lies there when they are done
    cells = run_journalled(_work, work_list(bases, seed), journal, identity(seed, bases), jobs)
    if provenance() != before:
        raise RuntimeError("commit, tree or files changed during the run; restore them and resume from the journal")
    cells = sorted(cells, key=lambda c: (c["base"], c["level"]))
    decision = decide(cells)
    return {
        "schema": SCHEMA,
        "status": STATUS if seed == BASE_SEED else "exploration on pilot base settings; no verdict counts",
        "scope": hf.HYBRID_FIT_SCOPE,
        "setting": {
            "base_seed": seed,
            "levels": [hc.LEVELS[k] for k in LEVELS],
            "bases": bases,
            "design_digest": hc.design_digest(bases),
            "free": list(FREE),
            "sessions": {
                "train": TRAIN,
                "few": FEW,
                "test": TEST,
                "posterior": POSTERIOR,
                "score": SCORE,
                "planned": PLANNED,
            },
            "readings": READINGS,
            "judge_width": JUDGE_WIDTH,
            "guess": {name: getattr(hb.DEFAULT, name) for name in FREE},
            "prior_sd": PRIOR_SD,
            "shift": SHIFT,
            "level": LEVEL,
            "control_level": CONTROL_LEVEL,
        },
        "provenance": before,
        "control": decision["control"],
        "predictions": decision["predictions"],
        "forecast": ht.forecast_score(decision["predictions"]),
        "reported": describe(cells),
        "cells": cells,
        "cpu_seconds_machine_dependent": fsum(c["seconds"] for c in cells),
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
        design = {"levels": [hc.LEVELS[k] for k in LEVELS], "bases": bases, "design_digest": hc.design_digest(bases)}
        sys.stdout.write(json.dumps(design, indent=1) + "\n")
        return 0
    seed, bases, target, journal = BASE_SEED, hc.draw_bases(BASE_SEED), RESULTS, args.journal
    if args.explore:
        seed, bases, target = PILOT_SEED, hc.draw_bases(PILOT_SEED)[:EXPLORE_BASES], args.explore
        journal = args.explore.with_suffix(".journal")
    write_atomic(target, json.dumps(run(seed, bases, journal, args.jobs), indent=1, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
