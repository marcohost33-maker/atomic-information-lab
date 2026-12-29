"""Runner for the pre-registered R46 campaign (docs/HYBRID_DESIGN_PROTOCOL.md): which plan settles the parameters?

A session has 100 readings, twenty times a cycle of five. There are 51 cycles of three instruments that are not
rotations of each other. This run asks on 64 new base settings whether one fixed cycle does as well as the cycle that
somebody would choose who knows the true parameters, and what a cycle that settles the rates best misses when an
assumption about an instrument is wrong.

One work unit is one cell: a base setting and a noise level. It holds the information of all 51 cycles at the true
parameters, one estimate per arm and number of sessions, and at one level per base setting the quick check of R45.

Modes
-----
``--journal FILE``   the registered run; restartable, writes docs/HYBRID_DESIGN_RESULTS.json at the end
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
from itertools import product
from math import exp, fsum, inf, log
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in ("src", "scripts", "tests"):
    sys.path.insert(0, str(ROOT / folder))

import hybrid_blind as hb  # noqa: E402
import hybrid_contest as hc  # noqa: E402
import hybrid_fit_campaign as fc  # noqa: E402
from run_journal import run_journalled, write_atomic  # noqa: E402

from atomic_information_lab import hybrid_check as ck  # noqa: E402
from atomic_information_lab import hybrid_fit as hf  # noqa: E402
from atomic_information_lab.estimation import _solve  # noqa: E402
from atomic_information_lab.hybrid import simulate_session  # noqa: E402
from atomic_information_lab.paired import holm, sign_test, stream_seed  # noqa: E402

SCHEMA = "ail-hybrid-design-v1"
STATUS = "pre-registered; base settings never run before"
BASE_SEED = 4620261229  # round 46, 2026-12-29; never used before this run
PILOT_SEED = 900061  # exploration; draws other base settings
RESULTS = ROOT / "docs" / "HYBRID_DESIGN_RESULTS.json"
PROTOCOL = ROOT / "docs" / "HYBRID_DESIGN_PROTOCOL.md"

# ---------------------------------------------------------------------------------------------
# design and constants (docs/HYBRID_DESIGN_PROTOCOL.md)
# ---------------------------------------------------------------------------------------------

LEVELS = fc.LEVELS
EXPLORE_BASES = 8
FREE = hf.FREE
RATES = ("k01", "k10", "bias_drift_var")
READINGS = fc.READINGS
LETTERS = {"f": "fast", "p": "precise", "r": "reference"}
MIXED, OTHER, SHARP = "frppr", "frfrp", "ppppr"  # fixed cycles: the candidate, the best for all five, for the rates
ARMS = ("mixed", "other", "sharp", "random", "chosen_all", "chosen_rates")
MANY, FEW = 24, 8  # sessions of an estimate; the few are the first of the many
INFORMATION = 48  # simulated sessions behind the information of a cycle
CUT = 3.0  # largest error of a coordinate that counts: a factor of 20
KINDS = {"right": None, "backaction": ("backaction:precise", 2.5), "noise": ("noise:precise", 1.6)}
STREAM = {"information": 1, "data": 2, "check": 3}
ALPHA = 0.05

LEVEL = 0.05  # Holm over the four sign tests
RIGHT_MOST = 14  # control: rejections among 128 right laboratories; more have probability 0.002 at a level of 0.05
NO_WORSE = 1.25  # H77: upper end of the interval of the ratio of losses
RATES_NO_WORSE = 1.5  # H81
NOISE_LOSS = -0.2  # H83: lower end of the interval of the difference of the shares
SIGN_TESTS = {  # id: (parameters, sessions, worse arm, better arm)
    "H78": ("all", MANY, "random", "mixed"),
    "H79": ("all", MANY, "sharp", "mixed"),
    "H80": ("rates", FEW, "mixed", "sharp"),
}
FORECAST = {  # stated probabilities, set after the exploration on pilot settings
    "H77": 0.95,
    "H78": 0.95,
    "H79": 0.94,
    "H80": 0.83,
    "H81": 0.93,
    "H82": 0.98,
    "H83": 0.85,
}


# ---------------------------------------------------------------------------------------------
# plans and their information
# ---------------------------------------------------------------------------------------------


def cycles() -> list[str]:
    """The 51 cycles of five readings that are not rotations of each other, each by its first rotation."""
    words = ("".join(w) for w in product("fpr", repeat=hc.ht.CYCLE_READINGS))
    return [w for w in words if w == min(w[i:] + w[:i] for i in range(len(w)))]


def plan_of(cycle: str) -> tuple[str, ...]:
    return tuple(LETTERS[c] for c in cycle) * (READINGS // len(cycle))


def draw(model, cycle: str, seed: int, sessions: int) -> list:
    plan = plan_of(cycle)
    return [(plan, simulate_session(model, plan, stream_seed(seed, s)).readings) for s in range(sessions)]


def information(model, cycle: str, seed: int) -> list[list[float]]:
    """Mean outer product of the scores of the readings, per session, in the coordinates of the estimate."""
    data = hf._sessions(model, draw(model, cycle, seed, INFORMATION))
    own, columns = hf.hybrid_parameters(model), []
    for name in FREE:
        scale = own[name] * (1.0 - own[name]) if name == "prior_one" else own[name]
        columns.append([scale * v for v in ck._slopes(model, data, name)])
    return [[fsum(a * b for a, b in zip(p, q, strict=True)) / INFORMATION for q in columns] for p in columns]


def variances(info: list[list[float]]) -> dict:
    """What one session leaves open: mean variance of all five coordinates, and the largest among the rates."""
    k = len(info)
    inverse = [_solve(info, [1.0 if i == j else 0.0 for i in range(k)]) for j in range(k)]
    if any(c is None or not c[j] > 0.0 for j, c in enumerate(inverse)):
        return {"all": None, "rates": None}
    own = {name: inverse[j][j] for j, name in enumerate(FREE)}
    return {"all": fsum(own.values()) / k, "rates": max(own[n] for n in RATES)}


# ---------------------------------------------------------------------------------------------
# one cell
# ---------------------------------------------------------------------------------------------


def loss(errors: dict, names) -> float:
    """Mean squared error of the coordinates; one that ran away counts as an error of ``CUT``."""
    return fsum(min(abs(errors[n]), CUT) ** 2 for n in names) / len(names)


def estimate(model, cycle: str, seed: int, sessions: int) -> dict:
    fit = hf.fit_hybrid(fc.guess_of(model), draw(model, cycle, seed, sessions), likelihood="one-gaussian")
    truth = hf.hybrid_parameters(model)
    errors = {n: hf._to_coordinate(n, fit.values[n]) - hf._to_coordinate(n, truth[n]) for n in FREE}
    return {
        "errors": errors,
        "all": loss(errors, FREE),
        "rates": loss(errors, RATES),
        "at_edge": list(fit.at_edge),
        "converged": fit.converged,
    }


def laboratory(model, kind: str):
    if KINDS[kind] is None:
        return model
    name, factor = KINDS[kind]
    return hf.with_parameters(model, {name: factor * hf.hybrid_parameters(model)[name]})


def _work(job) -> dict:
    index, level, seed, st = job
    started, model = time.perf_counter(), hb.model_of(st)
    base = [seed, index, level]
    known = {}
    for cycle in cycles():
        known[cycle] = variances(information(model, cycle, stream_seed(*base, STREAM["information"])))

    def best(what: str) -> str:
        return min(known, key=lambda c: (inf if known[c][what] is None else known[c][what], c))

    plans = dict(zip(ARMS, (MIXED, OTHER, SHARP), strict=False))
    plans["random"] = "".join(name[0] for name in st["long_cycle"])
    plans |= {"chosen_all": best("all"), "chosen_rates": best("rates")}
    data, fits = stream_seed(*base, STREAM["data"]), {}
    for sessions in (MANY, FEW):
        done: dict = {}
        for arm in ARMS:
            if plans[arm] not in done:
                done[plans[arm]] = estimate(model, plans[arm], data, sessions)
            fits[f"{arm}/{sessions}"] = done[plans[arm]]
    checks = {}
    if level == LEVELS[index % len(LEVELS)]:
        for kind in KINDS:
            truth = laboratory(model, kind)
            for arm in ("mixed", "sharp"):
                sample = draw(truth, plans[arm], stream_seed(*base, STREAM["check"]), MANY)
                checks[f"{kind}/{arm}"] = ck.check_hybrid(fc.guess_of(model), sample).p_value
    return {
        "base": index,
        "level": level,
        "noise_factor": st["noise_factor"],
        "truth": {n: st[n] for n in FREE},
        "information": known,
        "plans": plans,
        "fits": fits,
        "checks": checks,
        "seconds": time.perf_counter() - started,
    }


def work_list(bases: list[dict], seed: int) -> list[list]:
    return [[b["index"], level, seed, hc.cell_setting(b, level)] for level in LEVELS for b in bases]


# ---------------------------------------------------------------------------------------------
# decision rules
# ---------------------------------------------------------------------------------------------


def log_ratios(cells: list[dict], what: str, sessions: int, over: str, under: str) -> list[float]:
    """Per base setting: mean over the levels of the logarithm of the ratio of two losses."""
    return fc._by_base(
        cells, lambda c: log(c["fits"][f"{over}/{sessions}"][what] / c["fits"][f"{under}/{sessions}"][what])
    )


def ratio(cells: list[dict], what: str, sessions: int, over: str, under: str) -> dict:
    values = fc._interval(log_ratios(cells, what, sessions, over, under))
    return {
        "what": what,
        "sessions": sessions,
        "over": over,
        "under": under,
        **{k: v if v is None else exp(v) for k, v in values.items() if k in ("mean", "low", "high")},
        "enough": values["enough"],
    }


def rejected(cells: list[dict], kind: str, arm: str) -> list[float]:
    """One value per base setting, in their order: 1 if the check rejects."""
    rows = sorted((c for c in cells if c["checks"]), key=lambda c: c["base"])
    return [float(c["checks"][f"{kind}/{arm}"] <= ALPHA) for c in rows]


def _signs(values: list[float]) -> dict:
    s = sign_test(values, [0.0] * len(values))
    enough = s.positive + s.negative >= fc.MIN_CLUSTERS
    return {"as_predicted": s.positive, "against": s.negative, "p_value": s.p_value, "enough": enough}


def control(cells: list[dict]) -> dict:
    """The check keeps its level on both fixed plans, and three times the sessions make a better estimate."""
    right = rejected(cells, "right", "mixed") + rejected(cells, "right", "sharp")
    more = fc._interval(
        fc._by_base(cells, lambda c: log(c["fits"][f"mixed/{FEW}"]["all"] / c["fits"][f"mixed/{MANY}"]["all"]))
    )
    ok = sum(right) <= RIGHT_MOST and more["low"] is not None and more["low"] > 0.0
    return {
        "right_laboratories": len(right),
        "rejected": int(sum(right)),
        "most": RIGHT_MOST,
        "log_loss_few_over_many": more,
        "pass": ok,
        "enough": len(right) == 2 * hc.N_BASES,
    }


def decide(cells: list[dict]) -> dict:
    gate, predictions = control(cells), {}
    for hid, what, rival, limit in (
        ("H77", "all", "chosen_all", NO_WORSE),
        ("H81", "rates", "chosen_rates", RATES_NO_WORSE),
    ):
        r = ratio(cells, what, MANY, "mixed", rival)
        predictions[hid] = {"confirmed": r["enough"] and r["high"] <= limit, "ratio": r}
    tests = {hid: _signs(log_ratios(cells, *rule)) for hid, rule in SIGN_TESTS.items()}
    found = {k: {a: rejected(cells, k, a) for a in ("mixed", "sharp")} for k in KINDS}
    tests["H82"] = _signs([a - b for a, b in zip(*found["backaction"].values(), strict=True)])
    for t, r in zip(tests.values(), holm([t["p_value"] for t in tests.values()], LEVEL), strict=True):
        t["holm_rejected"] = r
    for hid, t in tests.items():
        ok = t["holm_rejected"] and t["enough"] and t["as_predicted"] > t["against"]
        predictions[hid] = {"confirmed": ok, "test": t}
    gap = fc._interval([a - b for a, b in zip(*found["noise"].values(), strict=True)])
    predictions["H83"] = {"confirmed": gap["enough"] and gap["low"] >= NOISE_LOSS, "mixed_minus_sharp": gap}
    out = {}
    for hid in sorted(predictions):
        p = predictions[hid]
        verdict = hb._verdict(p.pop("confirmed"))
        out[hid] = {"verdict": verdict, "stated_probability": FORECAST[hid], **p}
        if not gate["pass"]:
            out[hid] |= {"verdict": "VOID", "verdict_without_control": verdict}
    return {"control": gate, "predictions": out}


def describe(cells: list[dict]) -> dict:
    """Figures without a prediction."""
    losses = {}
    for sessions in (MANY, FEW):
        for arm in ARMS:
            rows = [c["fits"][f"{arm}/{sessions}"] for c in cells]
            losses[f"{arm}/{sessions}"] = {
                **{what: hb._mean([r[what] for r in rows]) for what in ("all", "rates")},
                "against_mixed": {what: ratio(cells, what, sessions, arm, "mixed") for what in ("all", "rates")},
                "a_rate_at_an_edge": sum(bool(set(r["at_edge"]) & set(RATES)) for r in rows),
                "not_converged": sum(not r["converged"] for r in rows),
            }
    planned = {}
    for cycle in cycles():
        planned[cycle] = {}
        for what in ("all", "rates"):
            rows = [
                (c["information"][cycle][what], c["information"][c["plans"][f"chosen_{what}"]][what]) for c in cells
            ]
            blind = any(a is None for a, _b in rows)
            planned[cycle][what] = None if blind else exp(hb._mean([log(a / b) for a, b in rows]))
    return {
        "losses": losses,
        "planned_sessions_over_the_best_cycle": planned,
        "rejected": {f"{k}/{a}": int(sum(rejected(cells, k, a))) for k in KINDS for a in ("mixed", "sharp")},
    }


# ---------------------------------------------------------------------------------------------
# plumbing
# ---------------------------------------------------------------------------------------------


def _files() -> dict:
    files = dict(fc._files())
    files["r44_runner"] = files.pop("runner")
    return {"runner": Path(__file__), **files, "hybrid_check": Path(ck.__file__)}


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
        "scope": ck.HYBRID_CHECK_SCOPE,
        "setting": {
            "base_seed": seed,
            "levels": [hc.LEVELS[k] for k in LEVELS],
            "bases": bases,
            "design_digest": hc.design_digest(bases),
            "free": list(FREE),
            "guess": {name: getattr(hb.DEFAULT, name) for name in FREE},
            "readings": READINGS,
            "many": MANY,
            "few": FEW,
            "information": INFORMATION,
            "cut": CUT,
            "fixed": [MIXED, OTHER, SHARP],
            "wrong": {k: list(v) for k, v in KINDS.items() if v},
            "alpha": ALPHA,
            "level": LEVEL,
        },
        "provenance": before,
        "control": decision["control"],
        "predictions": decision["predictions"],
        "forecast": fc.ht.forecast_score(decision["predictions"]),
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
