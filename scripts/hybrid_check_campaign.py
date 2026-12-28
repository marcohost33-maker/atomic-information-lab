"""Runner for the pre-registered R45 campaign (docs/HYBRID_CHECK_PROTOCOL.md): does the estimated model fit?

R44 estimated the hybrid model and assumed that the readings come from it. ``hybrid_check.py`` tests that assumption on
the sessions the parameters were estimated from. This run asks on 64 new base settings

* how often the check rejects a right model, with simulation and without,
* how often it finds four wrong assumptions inside the model family and three errors outside it, next to competitors
  that are simpler (fewer measures) or know more (which parameter is wrong), and
* what the errors it misses cost.

One work unit is one cell: a base setting, a noise level and a kind of laboratory. ``right`` runs at all three levels,
every other kind at one level per base setting, in turn.

Modes
-----
``--journal FILE``   the registered run; restartable, writes docs/HYBRID_CHECK_RESULTS.json at the end
``--explore FILE``   the same functions on *pilot* base settings, fewer of them; writes FILE
``--settings``       print the drawn base settings and the digest of the design (nothing is estimated)

Every random stream is derived from the base seed with ``stream_seed``; ``--jobs`` and restarts
change the wall-clock time, never a number.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from math import erfc, fsum, sqrt
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
for folder in ("src", "scripts", "tests"):
    sys.path.insert(0, str(ROOT / folder))

import hybrid_blind as hb  # noqa: E402
import hybrid_contest as hc  # noqa: E402
import hybrid_fit_campaign as fc  # noqa: E402
from run_journal import run_journalled, write_atomic  # noqa: E402

from atomic_information_lab import hybrid_check as ck  # noqa: E402
from atomic_information_lab import hybrid_fit as hf  # noqa: E402
from atomic_information_lab.hybrid import simulate_session  # noqa: E402
from atomic_information_lab.paired import holm, sign_test, stream_seed  # noqa: E402

SCHEMA = "ail-hybrid-check-v1"
STATUS = "pre-registered; base settings never run before"
BASE_SEED = 4520261228  # round 45, 2026-12-28; never used before this run
PILOT_SEED = 900050  # exploration; draws other base settings
RESULTS = ROOT / "docs" / "HYBRID_CHECK_RESULTS.json"
PROTOCOL = ROOT / "docs" / "HYBRID_CHECK_PROTOCOL.md"

# ---------------------------------------------------------------------------------------------
# design and constants (docs/HYBRID_CHECK_PROTOCOL.md)
# ---------------------------------------------------------------------------------------------

LEVELS = fc.LEVELS
EXPLORE_BASES = 15
FREE = hf.FREE
SESSIONS = 24
READINGS = fc.READINGS
REPLICATES = 19
FRESH = 60  # sessions on which the cost of an error is measured
KNOWN_SESSIONS = 6  # negative control: sessions of the exact test with known parameters
ALPHA = 0.05  # level of every check
STREAM = {"data": 1, "check": 2, "fresh": 3, "known": 4, "control": 5}
WRONG = {  # inside the family: the parameter that is wrong, of which instrument, and its true over its assumed value
    "noise_common": ("noise", "common", 1.25),
    "noise_rare": ("noise", "rare", 1.5),
    "backaction": ("backaction", "common", 2.5),
    "returning": ("bias_ar", None, 0.97),
}
OUTSIDE = ("glitch", "gain", "day")
KINDS = ("right", *WRONG, *OUTSIDE)
GLITCH = (0.01, 4.0)  # share of the readings, and size in standard deviations of the noise
GAIN = 0.85  # the most frequent instrument that sees the bit shows a one as 0.85
DAY = 2.0  # factor on the noise of every instrument in the first session
GROSS = 3.0  # positive control: the noise of every instrument in every session

LEVEL = 0.05  # Holm over the two sign tests
KNOWN_LIMIT = 21  # negative control: rejections of 192 exact tests; more have probability 3e-4
SIMULATED_MOST = 0.115  # H69: upper end of the interval; reached by 13 of 192
QUICK_MOST = 0.05  # H70: its own level
POWER_LOSS = -0.05  # H73: lower end of the interval of quick minus simulated
RELATIVE = 0.7  # H74: rejections of the check over those of the test that knows the parameter
NAMED = 0.75  # H75: lower end of the interval
MISSED = 0.3  # nats per session, H76: about three times what the estimation costs
FORECAST: dict[str, float] = {  # stated probabilities, set after the exploration on pilot settings
    "H69": 0.7,
    "H70": 0.88,
    "H71": 0.99,
    "H72": 0.97,
    "H73": 0.8,
    "H74": 0.85,
    "H75": 0.93,
    "H76": 0.8,
}


# ---------------------------------------------------------------------------------------------
# laboratories
# ---------------------------------------------------------------------------------------------


def with_noise(model, factor: float):
    return hf.with_parameters(model, {f"noise:{a.name}": factor * a.noise_var for a in model.actions})


def instrument(model, plan, which: str) -> str:
    """The ``common`` or ``rare`` instrument of a plan, or the most frequent one that ``sees`` the bit; ties by name."""
    blind = {a.name for a in model.actions if a.reads_reference}
    used = sorted(set(plan) - blind if which == "sees" else set(plan))
    return min(used, key=lambda a: plan.count(a) if which == "rare" else -plan.count(a))


def wrong_parameter(model, plan, kind: str) -> str:
    name, which, _factor = WRONG[kind]
    return name if which is None else f"{name}:{instrument(model, plan, which)}"


def laboratory(model, plan, kind: str, session: int):
    """The model that produces session ``session`` in a laboratory of this kind, as far as it is one of the family."""
    if kind in WRONG:
        name = wrong_parameter(model, plan, kind)
        return hf.with_parameters(model, {name: WRONG[kind][2] * hf.hybrid_parameters(model)[name]})
    if kind == "day" and session == 0:
        return with_noise(model, DAY)
    return model


def readings(model, plan, kind: str, session: int, seed: int) -> tuple[float, ...]:
    s = simulate_session(laboratory(model, plan, kind, session), plan, seed)
    if kind == "gain":
        name, shown = instrument(model, plan, "sees"), GAIN
        return tuple(
            y - (1.0 - shown) * x if a == name else y for y, x, a in zip(s.readings, s.states, plan, strict=True)
        )
    if kind == "glitch":
        rng, (share, size) = random.Random(stream_seed(seed, 1)), GLITCH
        noise = {a.name: sqrt(a.noise_var) for a in model.actions}
        jumps = [rng.choice((-size, size)) if rng.random() < share else 0.0 for _ in plan]
        return tuple(y + j * noise[a] for y, j, a in zip(s.readings, jumps, plan, strict=True))
    return s.readings


# ---------------------------------------------------------------------------------------------
# one cell
# ---------------------------------------------------------------------------------------------


def quick(nominal) -> float:
    """The p-value of the quick check made of some of the measures only: Bonferroni over their nominal p-values."""
    return min(1.0, len(nominal) * min(nominal))


def knowing(model, plan, kind: str, data, fitted) -> dict:
    """Likelihood-ratio test of the one parameter that is wrong, estimated together with the others from the truth."""
    name = wrong_parameter(model, plan, kind)
    real = hf.hybrid_parameters(laboratory(model, plan, kind, 0))
    names = (*FREE, name)
    u = [hf._to_coordinate(n, real[n]) for n in names]
    target = hf._Target(model, data, names, "one-gaussian", 1.0, u, None)
    found = hf._maximise(target, u, guess=u)
    ratio = 2.0 * (found.value - hf.hybrid_log_likelihood(fitted, data, likelihood="one-gaussian"))
    return {
        "parameter": name,
        "ratio": ratio,
        "p_value": erfc(sqrt(max(0.0, ratio) / 2.0)),
        "converged": found.converged,
    }


def _work(job) -> dict:
    begun = time.process_time()
    index, level, kind, seed, st = job
    model, plan = hb.model_of(st), tuple(st["long_cycle"]) * hc.LONG_REPEAT
    where = (index, level, KINDS.index(kind))
    data = tuple(
        (plan, readings(model, plan, kind, i, stream_seed(seed, STREAM["data"], *where, i))) for i in range(SESSIONS)
    )
    guess = fc.guess_of(model)
    c = ck.check_hybrid(guess, data, replicates=REPLICATES, seed=stream_seed(seed, STREAM["check"], *where))
    fitted = hf.with_parameters(model, c.values)
    nominal = [d.nominal for d in c.departures]
    out = {
        "base": index,
        "level": level,
        "noise_factor": hc.LEVELS[level],
        "kind": kind,
        "sessions": len(data),
        "readings": len(plan),
        "truth": {n: getattr(model, n) for n in FREE},
        "values": c.values,
        "at_edge": list(c.at_edge),
        "converged": c.converged,
        "unfinished": c.unfinished,
        "measures": {
            d.name: {"value": d.value, "nominal": d.nominal, "p_value": d.p_value, "where": d.where}
            for d in c.departures
        },
        "score_tests": c.score_tests,
        "simulated": list(c.simulated),
        "p_simulated": c.p_value,
        "p_quick": quick(nominal),
    }
    if kind in WRONG:
        out["knowing"] = knowing(model, plan, kind, data, fitted)
    if kind in WRONG or kind == "right":
        real = laboratory(model, plan, kind, 0)
        fresh = [
            (plan, simulate_session(real, plan, stream_seed(seed, STREAM["fresh"], *where, i)).readings)
            for i in range(FRESH)
        ]
        lost = hf.hybrid_log_likelihood(real, fresh, likelihood="one-gaussian")
        out["cost"] = (lost - hf.hybrid_log_likelihood(fitted, fresh, likelihood="one-gaussian")) / FRESH
    if kind == "right":
        own = [
            (plan, simulate_session(model, plan, stream_seed(seed, STREAM["known"], *where, i)).readings)
            for i in range(KNOWN_SESSIONS)
        ]
        exact = ck.check_hybrid(model, own, (), replicates=REPLICATES, seed=stream_seed(seed, STREAM["known"], *where))
        loud = with_noise(model, GROSS)
        gross = [
            (plan, simulate_session(loud, plan, stream_seed(seed, STREAM["control"], *where, i)).readings)
            for i in range(SESSIONS)
        ]
        out["p_known"], out["p_gross"] = exact.p_value, ck.check_hybrid(guess, gross).p_value
    out["seconds"] = time.process_time() - begun
    return out


def work_list(bases: list[dict], seed: int) -> list[list]:
    """``right`` at every level, every other kind at one level per base setting, in turn."""
    out = []
    for b in bases:
        for j, kind in enumerate(KINDS):
            levels = LEVELS if kind == "right" else (LEVELS[(b["index"] + j) % len(LEVELS)],)
            out += [[b["index"], level, kind, seed, hc.cell_setting(b, level)] for level in levels]
    return out


# ---------------------------------------------------------------------------------------------
# control and verdicts
# ---------------------------------------------------------------------------------------------


def of(cells: list[dict], kinds) -> list[dict]:
    return [c for c in cells if c["kind"] in kinds]


def rejects(cell: dict, check: str) -> bool:
    """Whether a check rejects at ``ALPHA``: ``quick``, ``simulated``, and the simpler or better informed ones."""
    nominal = [m["nominal"] for m in cell["measures"].values()]
    p = {
        "quick": lambda: cell["p_quick"],
        "simulated": lambda: cell["p_simulated"],
        "without_scores": lambda: quick(nominal[:-1]),
        "scores_only": lambda: nominal[-1],
        "knowing": lambda: cell["knowing"]["p_value"],
    }[check]()
    return p <= ALPHA


def control(cells: list[dict]) -> dict:
    right = of(cells, ("right",))
    known, missed = sum(c["p_known"] <= ALPHA for c in right), sum(c["p_gross"] > ALPHA for c in right)
    enough = len(right) == len(LEVELS) * hc.N_BASES
    return {
        "cells": len(right),
        "rejected_with_known_parameters": known,
        "most": KNOWN_LIMIT,
        "gross_errors_missed": missed,
        "pass": known <= KNOWN_LIMIT and missed == 0,
        "enough": enough,
    }


def compare(cells: list[dict], kinds, more: str, less: str) -> dict:
    """Sign test per base setting: rejections of one check minus those of another, summed over ``kinds``."""
    groups: dict = {}
    for c in of(cells, kinds):
        groups[c["base"]] = groups.get(c["base"], 0) + rejects(c, more) - rejects(c, less)
    values = [float(v) for _b, v in sorted(groups.items())]
    s = sign_test(values, [0.0] * len(values))
    return {
        "more": more,
        "less": less,
        "kinds": list(kinds),
        "cells": len(of(cells, kinds)),
        "rejected": {k: sum(rejects(c, k) for c in of(cells, kinds)) for k in (more, less)},
        "as_predicted": s.positive,
        "against": s.negative,
        "p_value": s.p_value,
        "enough": s.positive + s.negative >= fc.MIN_CLUSTERS,
    }


def named(cell: dict) -> bool:
    return cell["measures"]["assumption"]["where"] == cell["knowing"]["parameter"]


def decide(cells: list[dict]) -> dict:
    gate = control(cells)
    right, inside, wrong = of(cells, ("right",)), of(cells, WRONG), [c for c in cells if c["kind"] != "right"]
    predictions: dict = {}
    level = fc._share([rejects(c, "simulated") for c in right])
    predictions["H69"] = {"confirmed": level["high"] <= SIMULATED_MOST, "rejected": level}
    known = fc._interval(
        fc._by_base(right, lambda c: hb._mean([float(len(c["measures"]) * p <= ALPHA) for p in c["simulated"]]))
    )
    predictions["H70"] = {"confirmed": known["enough"] and known["high"] <= QUICK_MOST, "rejected": known}
    tests = {
        "H71": compare(cells, tuple(WRONG), "quick", "without_scores"),
        "H72": compare(cells, OUTSIDE, "quick", "scores_only"),
    }
    for t, r in zip(tests.values(), holm([t["p_value"] for t in tests.values()], LEVEL), strict=True):
        t["holm_rejected"] = r
    for hid, t in tests.items():
        ok = t["holm_rejected"] and t["enough"] and t["as_predicted"] > t["against"]
        predictions[hid] = {"confirmed": ok, "test": t}
    gap = fc._interval(fc._by_base(wrong, lambda c: float(rejects(c, "quick") - rejects(c, "simulated"))))
    predictions["H73"] = {"confirmed": gap["enough"] and gap["low"] >= POWER_LOSS, "quick_minus_simulated": gap}
    found = {k: sum(rejects(c, k) for c in inside) for k in ("quick", "knowing")}
    ratio = found["quick"] / found["knowing"] if found["knowing"] else None
    predictions["H74"] = {
        "confirmed": ratio is not None and ratio >= RELATIVE,
        "cells": len(inside),
        "rejected": found,
        "ratio": ratio,
    }
    hits = fc._share([named(c) for c in inside if rejects(c, "quick")] or [False])
    predictions["H75"] = {"confirmed": hits["low"] >= NAMED, "named_right": hits}
    missed = fc._interval([c["cost"] for c in inside if not rejects(c, "quick")])
    predictions["H76"] = {"confirmed": missed["enough"] and missed["high"] <= MISSED, "cost_of_the_missed": missed}
    out = {}
    for hid in sorted(predictions):
        p = predictions[hid]
        verdict = hb._verdict(p.pop("confirmed"))
        out[hid] = {"verdict": verdict, "stated_probability": FORECAST[hid], **p}
        if not gate["pass"]:
            out[hid] |= {"verdict": "VOID", "verdict_without_control": verdict}
    return {"control": gate, "predictions": out}


def describe(cells: list[dict]) -> dict:
    """Figures reported without a prediction."""
    out: dict = {"kinds": {}, "levels": {}}
    for kind in KINDS:
        rows = of(cells, (kind,))
        checks = ["quick", "simulated", "without_scores", "scores_only", *(["knowing"] if kind in WRONG else [])]
        out["kinds"][kind] = {
            "cells": len(rows),
            "rejected": {k: sum(rejects(c, k) for c in rows) for k in checks},
            "single": {
                m: sum(c["measures"][m]["p_value"] <= ALPHA for c in rows) for m in ck.DEPARTURES
            },  # one measure alone, simulated
            "seconds": hb._mean([c["seconds"] for c in rows]),
        }
        if "cost" in rows[0]:
            both = {True: [], False: []}
            for c in rows:
                both[rejects(c, "quick")].append(c["cost"])
            out["kinds"][kind]["cost"] = {
                "mean": hb._mean([c["cost"] for c in rows]),
                "median": median(c["cost"] for c in rows),
                "mean_if_rejected": hb._mean(both[True]) if both[True] else None,
                "mean_if_missed": hb._mean(both[False]) if both[False] else None,
            }
        if kind in WRONG:
            out["kinds"][kind]["named_right"] = sum(named(c) for c in rows if rejects(c, "quick"))
    for level in LEVELS:
        rows = [c for c in cells if c["level"] == level]
        out["levels"][f"x{hc.LEVELS[level]:g}"] = {
            k: {"cells": len(g), "rejected": {q: sum(rejects(c, q) for c in g) for q in ("quick", "simulated")}}
            for k, g in (("right", of(rows, ("right",))), ("wrong", [c for c in rows if c["kind"] != "right"]))
        }
    sets = [p for c in of(cells, ("right",)) for p in c["simulated"]]
    out["quick_on_simulated"] = {
        f"{a:g}": sum(len(ck.DEPARTURES) * p <= a for p in sets) / len(sets) for a in (0.2, 0.1, 0.05, 0.01)
    }
    out["not_converged"] = sum(not c["converged"] for c in cells)
    out["cells_with_an_edge"] = sum(bool(c["at_edge"]) for c in cells)
    out["unfinished_simulated"] = sum(c["unfinished"] for c in cells)
    return out


# ---------------------------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------------------------


def _files() -> dict:
    files = dict(fc._files())
    files["r44_runner"] = files.pop("runner")
    module = ROOT / "src" / "atomic_information_lab" / "hybrid_check.py"
    return {"runner": Path(__file__), **files, "hybrid_check": module}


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
    cells = sorted(cells, key=lambda c: (c["base"], KINDS.index(c["kind"]), c["level"]))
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
            "sessions": SESSIONS,
            "readings": READINGS,
            "replicates": REPLICATES,
            "fresh": FRESH,
            "known_sessions": KNOWN_SESSIONS,
            "alpha": ALPHA,
            "wrong": {k: list(v) for k, v in WRONG.items()},
            "glitch": list(GLITCH),
            "gain": GAIN,
            "day": DAY,
            "gross": GROSS,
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
